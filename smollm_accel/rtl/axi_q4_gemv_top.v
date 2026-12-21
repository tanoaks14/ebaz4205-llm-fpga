`timescale 1ns / 1ps
// =============================================================================
// axi_q4_gemv_top.v — Streaming Q4G64 Matrix-Vector Multiply Accelerator
// Target: Xilinx Zynq-7010 (EBAZ4205, xc7z010clg400-1)
//
// Weight format (Q4G64, 40 bytes = 5 x 64-bit AXI beats per 64 weights):
//   Beat 0: [31:0]  signed int32 group scale (s_g)
//           [63:32] reserved (0)
//   Beats 1..4: 16 packed signed 4-bit two's-complement weights per beat
//           [3:0]   = weight 0 (LSB), ..., [63:60] = weight 15 (MSB)
//
// Computes for each row m in [0, NUM_ROWS-1]:
//   y[m] = (int32)( (sum_{g=0..G-1} s_g * sum_{i=0..63} w[m,64g+i] * x[64g+i]) >>> SCALE_SHIFT )
//
// Interfaces:
//   - S_AXI_LITE (32-bit, 64 KB window)  <- PS M_AXI_GP0
//       0x0000..0x0023 : Control / Status / Profiling registers
//       0x4000..0x4FFF : Input activation BRAM (1024 x 32b = 4096 x int8)
//       0x8000..0xBFFF : Output accumulator BRAM (4096 x 32b = 4096 x int32)
//   - M_AXI_HP (64-bit AXI4 Read Master) -> PS S_AXI_HP0 (DDR3)
// =============================================================================

module axi_q4_gemv_top #(
    parameter integer C_S_AXI_ADDR_WIDTH = 16,
    parameter integer C_S_AXI_DATA_WIDTH = 32,
    parameter integer C_M_AXI_ADDR_WIDTH = 32,
    parameter integer C_M_AXI_DATA_WIDTH = 64,
    parameter integer MAX_BURST_LEN      = 128, // beats per AXI burst (128 * 8B = 1KB)
    parameter integer MAX_OUTSTANDING_AR = 4    // pipelined AR bursts in flight
)(
    input  wire                              aclk,
    input  wire                              aresetn,

    // AXI4-Lite Slave (Control + X/Y BRAMs)
    input  wire [C_S_AXI_ADDR_WIDTH-1:0]     s_axi_awaddr,
    input  wire [2:0]                        s_axi_awprot,
    input  wire                              s_axi_awvalid,
    output wire                              s_axi_awready,
    input  wire [C_S_AXI_DATA_WIDTH-1:0]     s_axi_wdata,
    input  wire [(C_S_AXI_DATA_WIDTH/8)-1:0] s_axi_wstrb,
    input  wire                              s_axi_wvalid,
    output wire                              s_axi_wready,
    output wire [1:0]                        s_axi_bresp,
    output wire                              s_axi_bvalid,
    input  wire                              s_axi_bready,

    input  wire [C_S_AXI_ADDR_WIDTH-1:0]     s_axi_araddr,
    input  wire [2:0]                        s_axi_arprot,
    input  wire                              s_axi_arvalid,
    output wire                              s_axi_arready,
    output wire [C_S_AXI_DATA_WIDTH-1:0]     s_axi_rdata,
    output wire [1:0]                        s_axi_rresp,
    output wire                              s_axi_rvalid,
    input  wire                              s_axi_rready,

    // AXI4-Full Read-Only Master (to S_AXI_HP0)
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

    localparam [31:0] CORE_VERSION = 32'h5134_0200; // "Q4" v2.0 (128b burst, 4-AR pipe)

    // Constant AXI4 master read attributes
    assign m_axi_arsize  = 3'b011;  // 8 bytes (64-bit)
    assign m_axi_arburst = 2'b01;   // INCR
    assign m_axi_arlock  = 1'b0;
    assign m_axi_arcache = 4'b0011; // Normal Non-cacheable Bufferable
    assign m_axi_arprot  = 3'b000;
    assign m_axi_arqos   = 4'b0000;

    // -------------------------------------------------------------------------
    // On-chip BRAMs
    //   x_bram0..3: four 256 x 32-bit BRAM banks = 4096 int8 activations
    //               (split into 4 banks so Vivado infers RAMB18 instead of FFs!)
    //   y_bram: 4096 words x 32-bit = 4096 int32 row outputs
    // -------------------------------------------------------------------------
    (* ram_style = "block" *) reg [31:0] x_bram0 [0:255];
    (* ram_style = "block" *) reg [31:0] x_bram1 [0:255];
    (* ram_style = "block" *) reg [31:0] x_bram2 [0:255];
    (* ram_style = "block" *) reg [31:0] x_bram3 [0:255];
    (* ram_style = "block" *) reg [31:0] y_bram  [0:4095];

    // -------------------------------------------------------------------------
    // Control / Status Registers
    // -------------------------------------------------------------------------
    reg [31:0] reg_w_base;
    reg [15:0] reg_num_rows;
    reg [15:0] reg_groups_per_row;
    reg [4:0]  reg_scale_shift;
    reg        reg_start_pulse;
    reg        reg_soft_reset;

    reg        stat_busy;
    reg        stat_done;
    reg        stat_axi_err;
    reg [31:0] stat_cycles;
    reg [31:0] stat_beats;

    // -------------------------------------------------------------------------
    // AXI4-Lite Write Channel (single outstanding, independent AW/W capture)
    // -------------------------------------------------------------------------
    reg                          aw_got, w_got;
    reg [C_S_AXI_ADDR_WIDTH-1:0] aw_addr_r;
    reg [31:0]                   w_data_r;
    reg [3:0]                    w_strb_r;
    reg                          b_valid_r;

    assign s_axi_awready = !aw_got && !b_valid_r;
    assign s_axi_wready  = !w_got  && !b_valid_r;
    assign s_axi_bresp   = 2'b00;
    assign s_axi_bvalid  = b_valid_r;

    wire do_reg_write = aw_got && w_got && !b_valid_r;

    always @(posedge aclk) begin
        if (!aresetn) begin
            aw_got             <= 1'b0;
            w_got              <= 1'b0;
            aw_addr_r          <= {C_S_AXI_ADDR_WIDTH{1'b0}};
            w_data_r           <= 32'd0;
            w_strb_r           <= 4'd0;
            b_valid_r          <= 1'b0;
            reg_w_base         <= 32'd0;
            reg_num_rows       <= 16'd0;
            reg_groups_per_row <= 16'd0;
            reg_scale_shift    <= 5'd0;
            reg_start_pulse    <= 1'b0;
            reg_soft_reset     <= 1'b0;
        end else begin
            reg_start_pulse <= 1'b0;
            reg_soft_reset  <= 1'b0;

            if (s_axi_awvalid && s_axi_awready) begin
                aw_got    <= 1'b1;
                aw_addr_r <= s_axi_awaddr;
            end
            if (s_axi_wvalid && s_axi_wready) begin
                w_got    <= 1'b1;
                w_data_r <= s_axi_wdata;
                w_strb_r <= s_axi_wstrb;
            end

            if (do_reg_write) begin
                aw_got    <= 1'b0;
                w_got     <= 1'b0;
                b_valid_r <= 1'b1;

                if (aw_addr_r[15:12] == 4'h0) begin
                    case (aw_addr_r[5:2])
                        4'h0: begin
                            if (w_data_r[0]) reg_start_pulse <= 1'b1;
                            if (w_data_r[1]) reg_soft_reset  <= 1'b1;
                        end
                        4'h2: reg_w_base         <= w_data_r;
                        4'h3: reg_num_rows       <= w_data_r[15:0];
                        4'h4: reg_groups_per_row <= w_data_r[15:0];
                        4'h5: reg_scale_shift    <= w_data_r[4:0];
                        default: ;
                    endcase
                end else if (aw_addr_r[15:12] == 4'h4) begin
                    // X_BRAM write: word index = aw_addr_r[11:2] (0..1023)
                    // Maps into bank aw_addr_r[3:2], row aw_addr_r[11:4]
                    case (aw_addr_r[3:2])
                        2'd0: x_bram0[aw_addr_r[11:4]] <= w_data_r;
                        2'd1: x_bram1[aw_addr_r[11:4]] <= w_data_r;
                        2'd2: x_bram2[aw_addr_r[11:4]] <= w_data_r;
                        2'd3: x_bram3[aw_addr_r[11:4]] <= w_data_r;
                    endcase
                end
            end

            if (b_valid_r && s_axi_bready) begin
                b_valid_r <= 1'b0;
            end
        end
    end

    // -------------------------------------------------------------------------
    // AXI4-Lite Read Channel (registered, 1-cycle BRAM read)
    // -------------------------------------------------------------------------
    reg        ar_busy;
    reg [1:0]  ar_src;      // 0=regs, 1=y_bram
    reg [31:0] ar_reg_data;
    reg [31:0] y_rd_data;
    reg        r_valid_r;

    assign s_axi_arready = !ar_busy && !r_valid_r;
    assign s_axi_rresp   = 2'b00;
    assign s_axi_rvalid  = r_valid_r;
    assign s_axi_rdata   = (ar_src == 2'd1) ? y_rd_data : ar_reg_data;

    always @(posedge aclk) begin
        if (!aresetn) begin
            ar_busy     <= 1'b0;
            ar_src      <= 2'd0;
            ar_reg_data <= 32'd0;
            y_rd_data   <= 32'd0;
            r_valid_r   <= 1'b0;
        end else begin
            if (s_axi_arvalid && s_axi_arready) begin
                ar_busy <= 1'b1;
                if (s_axi_araddr[15:14] == 2'b10) begin
                    // 0x8000..0xBFFF -> Y_BRAM
                    ar_src    <= 2'd1;
                    y_rd_data <= y_bram[s_axi_araddr[13:2]];
                end else begin
                    ar_src <= 2'd0;
                    case (s_axi_araddr[5:2])
                        4'h0: ar_reg_data <= {30'd0, 1'b0, stat_busy};
                        4'h1: ar_reg_data <= {29'd0, stat_axi_err, stat_done, stat_busy};
                        4'h2: ar_reg_data <= reg_w_base;
                        4'h3: ar_reg_data <= {16'd0, reg_num_rows};
                        4'h4: ar_reg_data <= {16'd0, reg_groups_per_row};
                        4'h5: ar_reg_data <= {27'd0, reg_scale_shift};
                        4'h6: ar_reg_data <= stat_cycles;
                        4'h7: ar_reg_data <= CORE_VERSION;
                        4'h8: ar_reg_data <= stat_beats;
                        default: ar_reg_data <= 32'd0;
                    endcase
                end
            end else if (ar_busy) begin
                ar_busy   <= 1'b0;
                r_valid_r <= 1'b1;
            end

            if (r_valid_r && s_axi_rready) begin
                r_valid_r <= 1'b0;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Compute Engine & AXI4 Read Master FSM
    //
    // Beat stream organization per row:
    //   For each group g in [0, groups_per_row-1]:
    //     beat_phase == 0 : scale beat -> latch signed int32 group scale
    //     beat_phase == 1..4 : 16 packed INT4 weights each, dot with x_bram[g*4 + (phase-1)]
    //
    // 16 parallel signed INT4 x INT8 multipliers summed in an adder tree:
    //   prod_i = $signed(w_i) * $signed(x_i)   (signed 4b x 8b -> 12b)
    //   sum16  = sum_{i=0..15} prod_i          (signed 16b)
    //   grp_acc += sum16                       (signed 32b; max +/-65536)
    //
    // Pipeline stage for group scale (keeps Fmax high on Zynq-7010!):
    //   When beat_phase == 4 arrives:
    //     push (grp_acc_next, cur_scale, cur_row, is_row_end) -> scale_pipe
    //   Stage S1: mul64 = $signed(grp_acc) * $signed(cur_scale)
    //   Stage S2: row_acc += mul64; if is_row_end -> write y_bram[row]
    // -------------------------------------------------------------------------
    localparam [1:0] ST_IDLE = 2'd0,
                     ST_RUN  = 2'd1,
                     ST_DRAIN= 2'd2;

    reg [1:0]  fsm;
    reg [31:0] ar_addr_r;
    reg [7:0]  ar_len_r;
    reg        ar_valid_r;
    reg [31:0] beats_to_issue;
    reg [31:0] beats_received;

    reg [15:0] cur_row;
    reg [15:0] cur_grp;
    reg [2:0]  beat_phase;   // 0=scale, 1..4=weights
    reg signed [31:0] cur_scale;
    reg signed [31:0] grp_acc;
    reg [4:0]  run_shift;
    reg [15:0] run_groups;

    // 16 parallel INT4 x INT8 lane MAC (combinational on incoming beat + x_bram read)
    // Note: prefetch all 4 32-bit x_bram banks synchronously using x_rd_addr!
    reg [31:0] x_beat0_r, x_beat1_r, x_beat2_r, x_beat3_r;
    wire [127:0] x_beat_r = {x_beat3_r, x_beat2_r, x_beat1_r, x_beat0_r};

    // Pre-fetch X activation vector synchronously before each weight beat
    wire x_rd_en = (fsm == ST_IDLE && reg_start_pulse) ||
                   (m_axi_rvalid && m_axi_rready && (beat_phase != 3'd4));
    wire [7:0] x_rd_addr = (fsm == ST_IDLE) ? 8'd0 :
                           (beat_phase == 3'd0) ? {cur_grp[5:0], 2'd0} :
                           (beat_phase == 3'd1) ? {cur_grp[5:0], 2'd1} :
                           (beat_phase == 3'd2) ? {cur_grp[5:0], 2'd2} :
                                                  {cur_grp[5:0], 2'd3};

    always @(posedge aclk) begin
        if (x_rd_en) begin
            x_beat0_r <= x_bram0[x_rd_addr];
            x_beat1_r <= x_bram1[x_rd_addr];
            x_beat2_r <= x_bram2[x_rd_addr];
            x_beat3_r <= x_bram3[x_rd_addr];
        end
    end

    // 3-stage pipelined 16-lane signed INT4 x INT8 dot product (closes >125 MHz!)
    //   Stage M0: register 16 x (4b x 8b -> 12b) products (breaks BRAM -> mult path)
    //   Stage M1: register 4 partial sums (4 lanes each -> 14b)
    //   Stage M2: accumulate into grp_acc, and on last beat of group push to p1!
    wire beat_is_w = (fsm == ST_RUN) && m_axi_rvalid && m_axi_rready && (beat_phase != 3'd0);

    reg        m0_valid, m0_g_end, m0_row_end, m0_all_done;
    reg [15:0] m0_row;
    reg signed [31:0] m0_scale;
    reg signed [11:0] m0_prod [0:15];

    integer mi;
    always @(posedge aclk) begin
        if (!aresetn || reg_soft_reset) begin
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
                           (cur_row == (reg_num_rows - 16'd1));
            m0_row      <= cur_row;
            m0_scale    <= cur_scale;
            if (beat_is_w) begin
                for (mi = 0; mi < 16; mi = mi + 1) begin
                    m0_prod[mi] <= $signed(m_axi_rdata[mi*4 +: 4]) * $signed(x_beat_r[mi*8 +: 8]);
                end
            end
        end
    end

    reg        m1_valid, m1_g_end, m1_row_end, m1_all_done;
    reg [15:0] m1_row;
    reg signed [31:0] m1_scale;
    reg signed [14:0] m1_psum [0:3];

    always @(posedge aclk) begin
        if (!aresetn || reg_soft_reset) begin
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

    wire signed [16:0] beat_dot = $signed({{2{m1_psum[0][14]}}, m1_psum[0]}) +
                                  $signed({{2{m1_psum[1][14]}}, m1_psum[1]}) +
                                  $signed({{2{m1_psum[2][14]}}, m1_psum[2]}) +
                                  $signed({{2{m1_psum[3][14]}}, m1_psum[3]});
    wire signed [31:0] grp_acc_next = grp_acc + $signed({{15{beat_dot[16]}}, beat_dot});

    // 2-stage scaling & row-accumulation pipeline
    reg        p1_valid, p1_row_end, p1_all_done;
    reg [15:0] p1_row;
    reg signed [31:0] p1_gdot;
    reg signed [31:0] p1_scale;

    reg        p2_valid, p2_row_end, p2_all_done;
    reg [15:0] p2_row;
    reg signed [63:0] p2_prod;

    reg signed [63:0] row_acc;
    reg        p3_valid, p3_all_done;
    reg [15:0] p3_row;
    reg signed [63:0] p3_sum;

    // Pipelined multi-outstanding AXI AR burst issuer (up to MAX_OUTSTANDING_AR in flight)
    reg [2:0]  ar_outstanding;
    wire [31:0] burst_req = (beats_to_issue >= MAX_BURST_LEN) ? MAX_BURST_LEN : beats_to_issue;

    // Avoid crossing 4KB AXI boundary! (4096B / 8B = 512 beats)
    wire [9:0] beats_to_4k = 10'd512 - {1'b0, ar_addr_r[11:3]};
    wire [31:0] burst_safe = (burst_req > {22'd0, beats_to_4k}) ? {22'd0, beats_to_4k} : burst_req;

    assign m_axi_araddr  = ar_addr_r;
    assign m_axi_arlen   = ar_len_r;
    assign m_axi_arvalid = ar_valid_r;
    assign m_axi_rready  = (fsm == ST_RUN);

    // Total beats = NUM_ROWS * GROUPS_PER_ROW * 5
    wire [31:0] total_beats_calc = ({16'd0, reg_num_rows} * {16'd0, reg_groups_per_row}) * 32'd5;
    wire ar_hs    = ar_valid_r && m_axi_arready;
    wire r_hs     = (fsm == ST_RUN) && m_axi_rvalid && m_axi_rready;
    wire rlast_hs = r_hs && m_axi_rlast;

    always @(posedge aclk) begin
        if (!aresetn || reg_soft_reset) begin
            fsm            <= ST_IDLE;
            ar_addr_r      <= 32'd0;
            ar_len_r       <= 8'd0;
            ar_valid_r     <= 1'b0;
            ar_outstanding <= 3'd0;
            beats_to_issue <= 32'd0;
            beats_received <= 32'd0;
            cur_row        <= 16'd0;
            cur_grp        <= 16'd0;
            beat_phase     <= 3'd0;
            cur_scale      <= 32'sd0;
            grp_acc        <= 32'sd0;
            run_shift      <= 5'd0;
            run_groups     <= 16'd0;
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
            stat_busy      <= 1'b0;
            stat_done      <= 1'b0;
            stat_axi_err   <= 1'b0;
            stat_cycles    <= 32'd0;
            stat_beats     <= 32'd0;
        end else begin
            // Default pipeline valid clears
            p1_valid <= 1'b0;
            p3_valid <= 1'b0;

            // Track in-flight AR bursts cleanly (handles simultaneous AR + RLAST)
            if (ar_hs || rlast_hs) begin
                ar_outstanding <= ar_outstanding + (ar_hs ? 3'd1 : 3'd0) - (rlast_hs ? 3'd1 : 3'd0);
            end

            // Stage M2: accumulate into grp_acc; push to p1 at end of 64-weight group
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

            // Pipeline Stage 1 -> Stage 2: 32x32 signed multiply
            p2_valid    <= p1_valid;
            p2_row_end  <= p1_row_end;
            p2_all_done <= p1_all_done;
            p2_row      <= p1_row;
            if (p1_valid) begin
                p2_prod <= $signed(p1_gdot) * $signed(p1_scale);
            end

            // Pipeline Stage 2 -> Stage 3: 64-bit accumulate only (closes >125 MHz!)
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

            // Pipeline Stage 3: arithmetic shift right -> Y_BRAM write
            if (p3_valid) begin
                y_bram[p3_row[11:0]] <= ($signed(p3_sum) >>> run_shift);
                if (p3_all_done) begin
                    fsm       <= ST_IDLE;
                    stat_busy <= 1'b0;
                    stat_done <= 1'b1;
                end
            end

            // Cycle counter while active
            if (fsm != ST_IDLE) begin
                stat_cycles <= stat_cycles + 32'd1;
            end

            // AR handshake
            if (ar_hs) begin
                ar_valid_r     <= 1'b0;
                ar_addr_r      <= ar_addr_r + ({24'd0, ar_len_r} + 32'd1) * 32'd8;
                beats_to_issue <= beats_to_issue - ({24'd0, ar_len_r} + 32'd1);
            end

            case (fsm)
                ST_IDLE: begin
                    if (reg_start_pulse && (reg_num_rows != 16'd0) && (reg_groups_per_row != 16'd0)) begin
                        fsm            <= ST_RUN;
                        ar_addr_r      <= reg_w_base;
                        ar_valid_r     <= 1'b0;
                        ar_outstanding <= 3'd0;
                        beats_to_issue <= total_beats_calc;
                        beats_received <= 32'd0;
                        cur_row        <= 16'd0;
                        cur_grp        <= 16'd0;
                        beat_phase     <= 3'd0;
                        cur_scale      <= 32'sd0;
                        grp_acc        <= 32'sd0;
                        row_acc        <= 64'sd0;
                        p3_valid       <= 1'b0;
                        run_shift      <= reg_scale_shift;
                        run_groups     <= reg_groups_per_row;
                        stat_busy      <= 1'b1;
                        stat_done      <= 1'b0;
                        stat_axi_err   <= 1'b0;
                        stat_cycles    <= 32'd0;
                        stat_beats     <= total_beats_calc;
                    end
                end

                ST_RUN: begin
                    // Keep up to MAX_OUTSTANDING_AR bursts queued on S_AXI_HP0!
                    if (!ar_valid_r && (ar_outstanding < MAX_OUTSTANDING_AR[2:0]) && (beats_to_issue != 32'd0)) begin
                        ar_len_r   <= burst_safe[7:0] - 8'd1;
                        ar_valid_r <= 1'b1;
                    end

                    if (r_hs) begin
                        beats_received <= beats_received + 32'd1;
                        if (m_axi_rresp != 2'b00) begin
                            stat_axi_err <= 1'b1;
                        end

                        if (beat_phase == 3'd0) begin
                            cur_scale  <= $signed(m_axi_rdata[31:0]);
                            beat_phase <= 3'd1;
                        end else if (beat_phase == 3'd4) begin
                            beat_phase <= 3'd0;
                            if (cur_grp == (run_groups - 16'd1)) begin
                                cur_grp <= 16'd0;
                                cur_row <= cur_row + 16'd1;
                                if (cur_row == (reg_num_rows - 16'd1)) begin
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

                ST_DRAIN: begin
                end

                default: fsm <= ST_IDLE;
            endcase
        end
    end

endmodule
