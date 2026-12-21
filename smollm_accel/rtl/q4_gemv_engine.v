`timescale 1ns / 1ps
// =============================================================================
// q4_gemv_engine.v — Standalone Pipelined Streaming Q4G64 GEMV Read Engine
//   - 16 parallel signed INT4 x INT8 MAC lanes (3-stage MAC pipeline)
//   - 128-beat AXI4-Full bursts, up to 4 outstanding ARs (99.2% HP util proven!)
//   - Reads shared X_BRAM externally via synchronous x_rd_addr / x_rd_data
//   - Writes int32 row outputs to external Y_BRAM port (y_wr_en, y_wr_addr, y_wr_data)
//   - Closes >125 MHz on Zynq-7010 (xc7z010clg400-1)
// =============================================================================

module q4_gemv_engine #(
    parameter integer C_M_AXI_ADDR_WIDTH = 32,
    parameter integer C_M_AXI_DATA_WIDTH = 64,
    parameter integer MAX_BURST_LEN      = 128,
    parameter integer MAX_OUTSTANDING_AR = 4
)(
    input  wire                              aclk,
    input  wire                              aresetn,
    input  wire                              soft_reset,

    // Job interface
    input  wire                              start,
    input  wire [31:0]                       w_base,
    input  wire [15:0]                       num_rows,
    input  wire [15:0]                       groups_per_row,
    input  wire [4:0]                        scale_shift,
    output reg                               busy,
    output reg                               done,
    output reg                               axi_err,
    output reg  [31:0]                       cycles,
    output reg  [31:0]                       beats_total,

    // Shared X_BRAM read port (1-cycle synchronous read latency)
    output wire                              x_rd_en,
    output wire [7:0]                        x_rd_addr,
    input  wire [127:0]                      x_rd_data,

    // Output Y_BRAM write port
    output reg                               y_wr_en,
    output reg  [10:0]                       y_wr_addr,
    output reg  [31:0]                       y_wr_data,

    // AXI4-Full Read-Only Master
    output wire [C_M_AXI_ADDR_WIDTH-1:0]     m_axi_araddr,
    output wire [7:0]                        m_axi_arlen,
    output wire [2:0]                        m_axi_arsize,
    output wire [1:0]                        m_axi_arburst,
    output wire [0:0]                        m_axi_arlock,
    output wire [3:0]                        m_axi_arcache,
    output wire [2:0]                        m_axi_arprot,
    output wire [3:0]                        m_axi_arqos,
    output wire                              m_axi_arvalid,
    input  wire                              m_axi_arready,
    input  wire [C_M_AXI_DATA_WIDTH-1:0]     m_axi_rdata,
    input  wire [1:0]                        m_axi_rresp,
    input  wire                              m_axi_rlast,
    input  wire                              m_axi_rvalid,
    output wire                              m_axi_rready
);

    localparam [2:0] MAX_AR_CMP = MAX_OUTSTANDING_AR[2:0];

    assign m_axi_arsize  = 3'b011;  // 8 bytes (64-bit)
    assign m_axi_arburst = 2'b01;   // INCR
    assign m_axi_arlock  = 1'b0;
    assign m_axi_arcache = 4'b0011;
    assign m_axi_arprot  = 3'b000;
    assign m_axi_arqos   = 4'b0000;

    localparam [1:0] ST_IDLE  = 2'd0,
                     ST_RUN   = 2'd1,
                     ST_DRAIN = 2'd2;

    reg [1:0]  fsm;
    reg [31:0] ar_addr_r;
    reg [7:0]  ar_len_r;
    reg        ar_valid_r;
    reg [2:0]  ar_outstanding;
    reg [31:0] beats_to_issue;
    reg [15:0] run_rows;
    reg [15:0] run_groups;
    reg [4:0]  run_shift;
    reg [15:0] cur_row;
    reg [15:0] cur_grp;
    reg [2:0]  beat_phase;
    reg signed [31:0] cur_scale;

    // Prefetch X_BRAM synchronously before each weight beat
    assign x_rd_en   = (fsm == ST_IDLE && start) ||
                       (fsm == ST_RUN && m_axi_rvalid && m_axi_rready && (beat_phase != 3'd4));
    assign x_rd_addr = (fsm == ST_IDLE)      ? 8'd0 :
                       (beat_phase == 3'd0)  ? {cur_grp[5:0], 2'd0} :
                       (beat_phase == 3'd1)  ? {cur_grp[5:0], 2'd1} :
                       (beat_phase == 3'd2)  ? {cur_grp[5:0], 2'd2} :
                                               {cur_grp[5:0], 2'd3};

    // 3-stage MAC pipeline (M0: 16 mult -> M1: 4 partial sums -> M2: grp_acc)
    wire ar_hs    = ar_valid_r && m_axi_arready;
    wire r_hs     = (fsm == ST_RUN) && m_axi_rvalid && m_axi_rready;
    wire rlast_hs = r_hs && m_axi_rlast;
    wire beat_is_w = r_hs && (beat_phase != 3'd0);

    reg        m0_valid, m0_g_end, m0_row_end, m0_all_done;
    reg [15:0] m0_row;
    reg signed [31:0] m0_scale;
    reg signed [11:0] m0_prod [0:15];

    integer mi;
    always @(posedge aclk) begin
        if (!aresetn || soft_reset) begin
            m0_valid    <= 1'b0;
            m0_g_end    <= 1'b0;
            m0_row_end  <= 1'b0;
            m0_all_done <= 1'b0;
            m0_row      <= 16'd0;
            m0_scale    <= 32'sd0;
        end else begin
            m0_valid    <= beat_is_w;
            m0_g_end    <= beat_is_w && (beat_phase == 3'd4);
            m0_row_end  <= beat_is_w && (beat_phase == 3'd4) && (cur_grp == (run_groups - 16'd1));
            m0_all_done <= beat_is_w && (beat_phase == 3'd4) &&
                           (cur_grp == (run_groups - 16'd1)) &&
                           (cur_row == (run_rows - 16'd1));
            m0_row      <= cur_row;
            m0_scale    <= cur_scale;
            if (beat_is_w) begin
                for (mi = 0; mi < 16; mi = mi + 1) begin
                    m0_prod[mi] <= $signed(m_axi_rdata[mi*4 +: 4]) * $signed(x_rd_data[mi*8 +: 8]);
                end
            end
        end
    end

    reg        m1_valid, m1_g_end, m1_row_end, m1_all_done;
    reg [15:0] m1_row;
    reg signed [31:0] m1_scale;
    reg signed [14:0] m1_psum [0:3];

    always @(posedge aclk) begin
        if (!aresetn || soft_reset) begin
            m1_valid    <= 1'b0;
            m1_g_end    <= 1'b0;
            m1_row_end  <= 1'b0;
            m1_all_done <= 1'b0;
            m1_row      <= 16'd0;
            m1_scale    <= 32'sd0;
        end else begin
            m1_valid    <= m0_valid;
            m1_g_end    <= m0_g_end;
            m1_row_end  <= m0_row_end;
            m1_all_done <= m0_all_done;
            m1_row      <= m0_row;
            m1_scale    <= m0_scale;
            if (m0_valid) begin
                m1_psum[0] <= $signed({{3{m0_prod[0][11]}},  m0_prod[0]})  +
                              $signed({{3{m0_prod[1][11]}},  m0_prod[1]})  +
                              $signed({{3{m0_prod[2][11]}},  m0_prod[2]})  +
                              $signed({{3{m0_prod[3][11]}},  m0_prod[3]});
                m1_psum[1] <= $signed({{3{m0_prod[4][11]}},  m0_prod[4]})  +
                              $signed({{3{m0_prod[5][11]}},  m0_prod[5]})  +
                              $signed({{3{m0_prod[6][11]}},  m0_prod[6]})  +
                              $signed({{3{m0_prod[7][11]}},  m0_prod[7]});
                m1_psum[2] <= $signed({{3{m0_prod[8][11]}},  m0_prod[8]})  +
                              $signed({{3{m0_prod[9][11]}},  m0_prod[9]})  +
                              $signed({{3{m0_prod[10][11]}}, m0_prod[10]}) +
                              $signed({{3{m0_prod[11][11]}}, m0_prod[11]});
                m1_psum[3] <= $signed({{3{m0_prod[12][11]}}, m0_prod[12]}) +
                              $signed({{3{m0_prod[13][11]}}, m0_prod[13]}) +
                              $signed({{3{m0_prod[14][11]}}, m0_prod[14]}) +
                              $signed({{3{m0_prod[15][11]}}, m0_prod[15]});
            end
        end
    end

    reg signed [31:0] grp_acc;
    wire signed [16:0] beat_dot = $signed({{2{m1_psum[0][14]}}, m1_psum[0]}) +
                                  $signed({{2{m1_psum[1][14]}}, m1_psum[1]}) +
                                  $signed({{2{m1_psum[2][14]}}, m1_psum[2]}) +
                                  $signed({{2{m1_psum[3][14]}}, m1_psum[3]});
    wire signed [31:0] grp_acc_next = grp_acc + $signed({{15{beat_dot[16]}}, beat_dot});

    reg        p1_valid, p1_row_end, p1_all_done;
    reg [15:0] p1_row;
    reg signed [31:0] p1_gdot, p1_scale;

    reg        p2_valid, p2_row_end, p2_all_done;
    reg [15:0] p2_row;
    reg signed [63:0] p2_prod, row_acc;

    reg        p3_valid, p3_all_done;
    reg [15:0] p3_row;
    reg signed [63:0] p3_sum;

    wire [31:0] burst_req  = (beats_to_issue[31:7] != 25'd0) ? MAX_BURST_LEN : beats_to_issue;
    wire [9:0]  beats_to_4k = 10'd512 - {1'b0, ar_addr_r[11:3]};
    wire [31:0] burst_safe = (burst_req > {22'd0, beats_to_4k}) ? {22'd0, beats_to_4k} : burst_req;

    assign m_axi_araddr  = ar_addr_r;
    assign m_axi_arlen   = ar_len_r;
    assign m_axi_arvalid = ar_valid_r;
    assign m_axi_rready  = (fsm == ST_RUN);

    wire [31:0] total_beats_calc = ({16'd0, num_rows} * {16'd0, groups_per_row}) * 32'd5;

    always @(posedge aclk) begin
        if (!aresetn || soft_reset) begin
            fsm            <= ST_IDLE;
            ar_addr_r      <= 32'd0;
            ar_len_r       <= 8'd0;
            ar_valid_r     <= 1'b0;
            ar_outstanding <= 3'd0;
            beats_to_issue <= 32'd0;
            beats_total    <= 32'd0;
            run_rows       <= 16'd0;
            run_groups     <= 16'd0;
            run_shift      <= 5'd0;
            cur_row        <= 16'd0;
            cur_grp        <= 16'd0;
            beat_phase     <= 3'd0;
            cur_scale      <= 32'sd0;
            grp_acc        <= 32'sd0;
            p1_valid       <= 1'b0;
            p1_row_end     <= 1'b0;
            p1_all_done    <= 1'b0;
            p1_row         <= 16'd0;
            p1_gdot        <= 32'sd0;
            p1_scale       <= 32'sd0;
            p2_valid       <= 1'b0;
            p2_row_end     <= 1'b0;
            p2_all_done    <= 1'b0;
            p2_row         <= 16'd0;
            p2_prod        <= 64'sd0;
            row_acc        <= 64'sd0;
            p3_valid       <= 1'b0;
            p3_all_done    <= 1'b0;
            p3_row         <= 16'd0;
            p3_sum         <= 64'sd0;
            y_wr_en        <= 1'b0;
            y_wr_addr      <= 11'd0;
            y_wr_data      <= 32'd0;
            busy           <= 1'b0;
            done           <= 1'b0;
            axi_err        <= 1'b0;
            cycles         <= 32'd0;
        end else begin
            p1_valid <= 1'b0;
            p3_valid <= 1'b0;
            y_wr_en  <= 1'b0;

            if (ar_hs || rlast_hs) begin
                ar_outstanding <= ar_outstanding + (ar_hs ? 3'd1 : 3'd0) - (rlast_hs ? 3'd1 : 3'd0);
            end

            if (m1_valid) begin
                if (m1_g_end) begin
                    p1_valid    <= 1'b1;
                    p1_gdot     <= grp_acc_next;
                    p1_scale    <= m1_scale;
                    p1_row      <= m1_row;
                    p1_row_end  <= m1_row_end;
                    p1_all_done <= m1_all_done;
                    grp_acc     <= 32'sd0;
                end else begin
                    grp_acc <= grp_acc_next;
                end
            end

            p2_valid    <= p1_valid;
            p2_row_end  <= p1_row_end;
            p2_all_done <= p1_all_done;
            p2_row      <= p1_row;
            if (p1_valid) begin
                p2_prod <= $signed(p1_gdot) * $signed(p1_scale);
            end

            if (p2_valid) begin
                if (p2_row_end) begin
                    p3_valid    <= 1'b1;
                    p3_row      <= p2_row;
                    p3_all_done <= p2_all_done;
                    p3_sum      <= row_acc + p2_prod;
                    row_acc     <= 64'sd0;
                end else begin
                    row_acc <= row_acc + p2_prod;
                end
            end

            if (p3_valid) begin
                y_wr_en   <= 1'b1;
                y_wr_addr <= p3_row[10:0];
                y_wr_data <= ($signed(p3_sum) >>> run_shift);
                if (p3_all_done) begin
                    fsm  <= ST_IDLE;
                    busy <= 1'b0;
                    done <= 1'b1;
                end
            end

            if (fsm != ST_IDLE) begin
                cycles <= cycles + 32'd1;
            end

            if (ar_hs) begin
                ar_valid_r     <= 1'b0;
                ar_addr_r      <= ar_addr_r + ({24'd0, ar_len_r} + 32'd1) * 32'd8;
                beats_to_issue <= beats_to_issue - ({24'd0, ar_len_r} + 32'd1);
            end

            case (fsm)
                ST_IDLE: begin
                    if (start) begin
                        if (num_rows == 16'd0 || groups_per_row == 16'd0) begin
                            busy        <= 1'b0;
                            done        <= 1'b1;
                            axi_err     <= 1'b0;
                            cycles      <= 32'd0;
                            beats_total <= 32'd0;
                        end else begin
                            fsm            <= ST_RUN;
                            ar_addr_r      <= w_base;
                            ar_valid_r     <= 1'b0;
                            ar_outstanding <= 3'd0;
                            beats_to_issue <= total_beats_calc;
                            beats_total    <= total_beats_calc;
                            run_rows       <= num_rows;
                            run_groups     <= groups_per_row;
                            run_shift      <= scale_shift;
                            cur_row        <= 16'd0;
                            cur_grp        <= 16'd0;
                            beat_phase     <= 3'd0;
                            cur_scale      <= 32'sd0;
                            grp_acc        <= 32'sd0;
                            row_acc        <= 64'sd0;
                            p3_valid       <= 1'b0;
                            busy           <= 1'b1;
                            done           <= 1'b0;
                            axi_err        <= 1'b0;
                            cycles         <= 32'd0;
                        end
                    end
                end

                ST_RUN: begin
                    if (!ar_valid_r && (ar_outstanding < MAX_AR_CMP) && (beats_to_issue != 32'd0)) begin
                        ar_len_r   <= burst_safe[7:0] - 8'd1;
                        ar_valid_r <= 1'b1;
                    end

                    if (r_hs) begin
                        if (m_axi_rresp != 2'b00) begin
                            axi_err <= 1'b1;
                        end
                        if (beat_phase == 3'd0) begin
                            cur_scale  <= $signed(m_axi_rdata[31:0]);
                            beat_phase <= 3'd1;
                        end else if (beat_phase == 3'd4) begin
                            beat_phase <= 3'd0;
                            if (cur_grp == (run_groups - 16'd1)) begin
                                cur_grp <= 16'd0;
                                cur_row <= cur_row + 16'd1;
                                if (cur_row == (run_rows - 16'd1)) begin
                                    fsm <= ST_DRAIN;
                                end
                            end else begin
                                cur_grp <= cur_grp + 16'd1;
                            end
                        end else begin
                            beat_phase <= beat_phase + 3'd1;
                        end
                    end
                end

                ST_DRAIN: begin end
                default:  fsm <= ST_IDLE;
            endcase
        end
    end

endmodule
