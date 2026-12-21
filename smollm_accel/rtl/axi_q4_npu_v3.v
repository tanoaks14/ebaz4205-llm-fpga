`timescale 1ns / 1ps
// =============================================================================
// axi_q4_npu_v3.v — EBAZ4205 Dual-HP Mini-NPU with Fused SwiGLU & Writeback DMA
// Target: Xilinx Zynq-7010 (xc7z010clg400-1)
//
// Features:
//   - DUAL 64-bit Q4G64 streaming GEMV engines (32 parallel INT4xINT8 MACs/cycle!)
//       Engine 0 -> S_AXI_HP0 (rows 0 .. M0-1)
//       Engine 1 -> S_AXI_HP1 (rows M0 .. M-1)
//   - Shared banked X_BRAM (4096 x int8, resident across Q/K/V and Gate/Up!)
//   - Full-duplex S_AXI_HP0 Writeback DMA (packs 2 x int32 per 64-bit beat -> DDR3)
//   - Fused Hardware FFN SwiGLU + INT8 Requant:
//       Run gate_proj with CTRL.SAVE_GATE (stores gate[0..M-1] in GATE_BRAM)
//       Run up_proj   with CTRL.DO_SWIGLU (computes silu(gate[i])*up[i] in PL,
//                     clamps to [-128,+127], writes straight into X_BRAM!)
//       Run down_proj with CTRL.WB_ENABLE (writes 576 outputs straight to DDR3!)
//
// Register Map (M_AXI_GP0 base 0x43C0_0000, 64 KB):
//   0x00 CTRL        [0]START [1]SOFT_RST [2]DUAL_PORT [3]WB_EN [4]SAVE_GATE [5]DO_SWIGLU
//   0x04 STATUS      [0]BUSY  [1]DONE     [2]AXI_ERR   [3]WB_DONE
//   0x08 W_BASE_ADDR 8B-aligned physical DDR3 weight address
//   0x0C NUM_ROWS    M (1..4096)
//   0x10 GROUPS      G = K / 64 (1..64)
//   0x14 SCALE_SHIFT arithmetic right shift for GEMV output (0..31)
//   0x18 CYCLES      total PL cycles (engines + optional SwiGLU + writeback)
//   0x1C VERSION     0x5134_0300 ("Q4" v3.0)
//   0x20 BEATS_READ  total 64-bit read beats (eng0 + eng1)
//   0x24 Y_BASE_ADDR 8B-aligned physical DDR3 writeback address
//   0x28 SWIGLU_SHF  right shift for fused SwiGLU -> int8 (0..31)
//   0x2C ENG0_CYCLES engine 0 cycle count
//   0x30 ENG1_CYCLES engine 1 cycle count
//   0x34 WB_CYCLES   writeback DMA cycle count
//   0x4000..0x4FFF   X_BRAM (1024 x 32b = 4096 x int8)
//   0x8000..0xBFFF   Y_BRAM (4096 x 32b; 0..M0-1 in Y0, M0..M-1 in Y1)
// =============================================================================

module axi_q4_npu_v3 #(
    parameter integer C_S_AXI_ADDR_WIDTH = 16,
    parameter integer C_S_AXI_DATA_WIDTH = 32,
    parameter integer C_M_AXI_ADDR_WIDTH = 32,
    parameter integer C_M_AXI_DATA_WIDTH = 64,
    parameter integer MAX_BURST_LEN      = 128,
    parameter integer MAX_OUTSTANDING_AR = 4
)(
    input  wire                              aclk,
    input  wire                              aresetn,

    // AXI4-Lite Slave (M_AXI_GP0)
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

    // AXI4-Full Master 0 (S_AXI_HP0: Engine 0 read + Writeback DMA write)
    output wire [C_M_AXI_ADDR_WIDTH-1:0]     m_axi0_araddr,
    output wire [7:0]                        m_axi0_arlen,
    output wire [2:0]                        m_axi0_arsize,
    output wire [1:0]                        m_axi0_arburst,
    output wire [0:0]                        m_axi0_arlock,
    output wire [3:0]                        m_axi0_arcache,
    output wire [2:0]                        m_axi0_arprot,
    output wire [3:0]                        m_axi0_arqos,
    output wire                              m_axi0_arvalid,
    input  wire                              m_axi0_arready,
    input  wire [C_M_AXI_DATA_WIDTH-1:0]     m_axi0_rdata,
    input  wire [1:0]                        m_axi0_rresp,
    input  wire                              m_axi0_rlast,
    input  wire                              m_axi0_rvalid,
    output wire                              m_axi0_rready,

    output wire [C_M_AXI_ADDR_WIDTH-1:0]     m_axi0_awaddr,
    output wire [7:0]                        m_axi0_awlen,
    output wire [2:0]                        m_axi0_awsize,
    output wire [1:0]                        m_axi0_awburst,
    output wire [0:0]                        m_axi0_awlock,
    output wire [3:0]                        m_axi0_awcache,
    output wire [2:0]                        m_axi0_awprot,
    output wire [3:0]                        m_axi0_awqos,
    output wire                              m_axi0_awvalid,
    input  wire                              m_axi0_awready,
    output wire [C_M_AXI_DATA_WIDTH-1:0]     m_axi0_wdata,
    output wire [(C_M_AXI_DATA_WIDTH/8)-1:0] m_axi0_wstrb,
    output wire                              m_axi0_wlast,
    output wire                              m_axi0_wvalid,
    input  wire                              m_axi0_wready,
    input  wire [1:0]                        m_axi0_bresp,
    input  wire                              m_axi0_bvalid,
    output wire                              m_axi0_bready,

    // AXI4-Full Master 1 (S_AXI_HP1: Engine 1 read-only)
    output wire [C_M_AXI_ADDR_WIDTH-1:0]     m_axi1_araddr,
    output wire [7:0]                        m_axi1_arlen,
    output wire [2:0]                        m_axi1_arsize,
    output wire [1:0]                        m_axi1_arburst,
    output wire [0:0]                        m_axi1_arlock,
    output wire [3:0]                        m_axi1_arcache,
    output wire [2:0]                        m_axi1_arprot,
    output wire [3:0]                        m_axi1_arqos,
    output wire                              m_axi1_arvalid,
    input  wire                              m_axi1_arready,
    input  wire [C_M_AXI_DATA_WIDTH-1:0]     m_axi1_rdata,
    input  wire [1:0]                        m_axi1_rresp,
    input  wire                              m_axi1_rlast,
    input  wire                              m_axi1_rvalid,
    output wire                              m_axi1_rready
);

    localparam [31:0] CORE_VERSION = 32'h5134_0300; // "Q4" v3.0 Dual-HP + WB + SwiGLU

    // -------------------------------------------------------------------------
    // On-chip BRAMs
    //   x0_bram0..3 : 4 x 256 x 32-bit SDP (Engine 0 read, mirrored write)
    //   x1_bram0..3 : 4 x 256 x 32-bit SDP (Engine 1 read, mirrored write)
    //                 (SDP guarantees Vivado wires e0_x_en / e1_x_en to BRAM EN!)
    //   y0_bram     : 2048 x 32-bit (Engine 0 output rows 0..M0-1)
    //   y1_bram     : 2048 x 32-bit (Engine 1 output rows M0..M-1)
    //   gate_bram   : 2048 x 32-bit (stores gate_proj for fused SwiGLU — up to 2048!)
    // -------------------------------------------------------------------------
    (* ram_style = "block" *) reg [31:0] x0_bram0  [0:255];
    (* ram_style = "block" *) reg [31:0] x0_bram1  [0:255];
    (* ram_style = "block" *) reg [31:0] x0_bram2  [0:255];
    (* ram_style = "block" *) reg [31:0] x0_bram3  [0:255];
    (* ram_style = "block" *) reg [31:0] x1_bram0  [0:255];
    (* ram_style = "block" *) reg [31:0] x1_bram1  [0:255];
    (* ram_style = "block" *) reg [31:0] x1_bram2  [0:255];
    (* ram_style = "block" *) reg [31:0] x1_bram3  [0:255];
    (* ram_style = "block" *) reg [31:0] y0_bram   [0:2047];
    (* ram_style = "block" *) reg [31:0] y1_bram   [0:2047];
    (* ram_style = "block" *) reg [31:0] gate_bram [0:2047];

    // -------------------------------------------------------------------------
    // Control / Status Registers
    // -------------------------------------------------------------------------
    reg [31:0] reg_w_base;
    reg [31:0] reg_y_base;
    reg [15:0] reg_num_rows;
    reg [15:0] reg_groups;
    reg [4:0]  reg_scale_shift;
    reg [4:0]  reg_swiglu_shift;
    reg        reg_dual_port;
    reg        reg_wb_en;
    reg        reg_save_gate;
    reg        reg_do_swiglu;
    reg        reg_start_pulse;
    reg        reg_soft_reset;

    reg [15:0] run_m0;
    reg [15:0] run_m1;
    reg [15:0] run_m_total;
    reg        run_wb_en;
    reg        run_save_gate;
    reg        run_do_swiglu;
    reg [4:0]  run_swiglu_shift;
    reg [31:0] run_y_base;

    reg        stat_busy;
    reg        stat_done;
    reg        stat_axi_err;
    reg        stat_wb_done;
    reg [31:0] stat_cycles;
    reg [31:0] stat_wb_cycles;

    // -------------------------------------------------------------------------
    // AXI4-Lite Write Channel
    // -------------------------------------------------------------------------
    reg                          aw_got, w_got;
    reg [C_S_AXI_ADDR_WIDTH-1:0] aw_addr_r;
    reg [31:0]                   w_data_r;
    reg                          b_valid_r;

    assign s_axi_awready = !aw_got && !b_valid_r;
    assign s_axi_wready  = !w_got  && !b_valid_r;
    assign s_axi_bresp   = 2'b00;
    assign s_axi_bvalid  = b_valid_r;

    wire do_reg_write = aw_got && w_got && !b_valid_r;

    // SwiGLU X_BRAM writeback signals (active only when top_fsm == TOP_SWIGLU)
    reg        sw_x_wr_en;
    reg [7:0]  sw_x_wr_row;
    reg [1:0]  sw_x_wr_bank;
    reg [31:0] sw_x_wr_data;

    always @(posedge aclk) begin
        if (!aresetn) begin
            aw_got           <= 1'b0;
            w_got            <= 1'b0;
            aw_addr_r        <= {C_S_AXI_ADDR_WIDTH{1'b0}};
            w_data_r         <= 32'd0;
            b_valid_r        <= 1'b0;
            reg_w_base       <= 32'd0;
            reg_y_base       <= 32'd0;
            reg_num_rows     <= 16'd0;
            reg_groups       <= 16'd0;
            reg_scale_shift  <= 5'd0;
            reg_swiglu_shift <= 5'd12;
            reg_dual_port    <= 1'b1;
            reg_wb_en        <= 1'b0;
            reg_save_gate    <= 1'b0;
            reg_do_swiglu    <= 1'b0;
            reg_start_pulse  <= 1'b0;
            reg_soft_reset   <= 1'b0;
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
            end

            if (do_reg_write) begin
                aw_got    <= 1'b0;
                w_got     <= 1'b0;
                b_valid_r <= 1'b1;

                if (aw_addr_r[15:12] == 4'h0) begin
                    case (aw_addr_r[5:2])
                        4'h0: begin
                            reg_dual_port <= w_data_r[2];
                            reg_wb_en     <= w_data_r[3];
                            reg_save_gate <= w_data_r[4];
                            reg_do_swiglu <= w_data_r[5];
                            if (w_data_r[0]) reg_start_pulse <= 1'b1;
                            if (w_data_r[1]) reg_soft_reset  <= 1'b1;
                        end
                        4'h2: reg_w_base       <= w_data_r;
                        4'h3: reg_num_rows     <= w_data_r[15:0];
                        4'h4: reg_groups       <= w_data_r[15:0];
                        4'h5: reg_scale_shift  <= w_data_r[4:0];
                        4'h9: reg_y_base       <= w_data_r;
                        4'hA: reg_swiglu_shift <= w_data_r[4:0];
                        default: ;
                    endcase
                end
            end

            if (b_valid_r && s_axi_bready) begin
                b_valid_r <= 1'b0;
            end
        end
    end

    // Multiplex mirrored X_BRAM writes between AXI-Lite (CPU) and fused SwiGLU engine
    wire cpu_x_wr = do_reg_write && (aw_addr_r[15:12] == 4'h4);
    always @(posedge aclk) begin
        if (sw_x_wr_en) begin
            case (sw_x_wr_bank)
                2'd0: begin x0_bram0[sw_x_wr_row] <= sw_x_wr_data; x1_bram0[sw_x_wr_row] <= sw_x_wr_data; end
                2'd1: begin x0_bram1[sw_x_wr_row] <= sw_x_wr_data; x1_bram1[sw_x_wr_row] <= sw_x_wr_data; end
                2'd2: begin x0_bram2[sw_x_wr_row] <= sw_x_wr_data; x1_bram2[sw_x_wr_row] <= sw_x_wr_data; end
                2'd3: begin x0_bram3[sw_x_wr_row] <= sw_x_wr_data; x1_bram3[sw_x_wr_row] <= sw_x_wr_data; end
            endcase
        end else if (cpu_x_wr) begin
            case (aw_addr_r[3:2])
                2'd0: begin x0_bram0[aw_addr_r[11:4]] <= w_data_r; x1_bram0[aw_addr_r[11:4]] <= w_data_r; end
                2'd1: begin x0_bram1[aw_addr_r[11:4]] <= w_data_r; x1_bram1[aw_addr_r[11:4]] <= w_data_r; end
                2'd2: begin x0_bram2[aw_addr_r[11:4]] <= w_data_r; x1_bram2[aw_addr_r[11:4]] <= w_data_r; end
                2'd3: begin x0_bram3[aw_addr_r[11:4]] <= w_data_r; x1_bram3[aw_addr_r[11:4]] <= w_data_r; end
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // Dual Q4G64 Streaming Engines (HP0 + HP1)
    // -------------------------------------------------------------------------
    wire        e0_x_en, e1_x_en;
    wire [7:0]  e0_x_addr, e1_x_addr;
    reg  [31:0] e0_xb0, e0_xb1, e0_xb2, e0_xb3;
    reg  [31:0] e1_xb0, e1_xb1, e1_xb2, e1_xb3;
    wire [127:0] e0_x_data = {e0_xb3, e0_xb2, e0_xb1, e0_xb0};
    wire [127:0] e1_x_data = {e1_xb3, e1_xb2, e1_xb1, e1_xb0};

    // Dedicated Simple Dual-Port (1W/1R) BRAM reads per engine
    always @(posedge aclk) begin
        if (e0_x_en) begin
            e0_xb0 <= x0_bram0[e0_x_addr];
            e0_xb1 <= x0_bram1[e0_x_addr];
            e0_xb2 <= x0_bram2[e0_x_addr];
            e0_xb3 <= x0_bram3[e0_x_addr];
        end
    end
    always @(posedge aclk) begin
        if (e1_x_en) begin
            e1_xb0 <= x1_bram0[e1_x_addr];
            e1_xb1 <= x1_bram1[e1_x_addr];
            e1_xb2 <= x1_bram2[e1_x_addr];
            e1_xb3 <= x1_bram3[e1_x_addr];
        end
    end

    wire        e0_busy, e0_done, e0_err;
    wire        e1_busy, e1_done, e1_err;
    wire [31:0] e0_cycles, e0_beats;
    wire [31:0] e1_cycles, e1_beats;
    wire        e0_y_we, e1_y_we;
    wire [10:0] e0_y_wa, e1_y_wa;
    wire [31:0] e0_y_wd, e1_y_wd;

    reg         e0_start, e1_start;
    reg  [31:0] e0_w_base, e1_w_base;
    reg  [15:0] e0_rows, e1_rows;

    q4_gemv_engine #(
        .C_M_AXI_ADDR_WIDTH(C_M_AXI_ADDR_WIDTH),
        .C_M_AXI_DATA_WIDTH(C_M_AXI_DATA_WIDTH),
        .MAX_BURST_LEN(MAX_BURST_LEN),
        .MAX_OUTSTANDING_AR(MAX_OUTSTANDING_AR)
    ) u_eng0 (
        .aclk(aclk), .aresetn(aresetn), .soft_reset(reg_soft_reset),
        .start(e0_start), .w_base(e0_w_base), .num_rows(e0_rows),
        .groups_per_row(reg_groups), .scale_shift(reg_scale_shift),
        .busy(e0_busy), .done(e0_done), .axi_err(e0_err),
        .cycles(e0_cycles), .beats_total(e0_beats),
        .x_rd_en(e0_x_en), .x_rd_addr(e0_x_addr), .x_rd_data(e0_x_data),
        .y_wr_en(e0_y_we), .y_wr_addr(e0_y_wa), .y_wr_data(e0_y_wd),
        .m_axi_araddr(m_axi0_araddr), .m_axi_arlen(m_axi0_arlen),
        .m_axi_arsize(m_axi0_arsize), .m_axi_arburst(m_axi0_arburst),
        .m_axi_arlock(m_axi0_arlock), .m_axi_arcache(m_axi0_arcache),
        .m_axi_arprot(m_axi0_arprot), .m_axi_arqos(m_axi0_arqos),
        .m_axi_arvalid(m_axi0_arvalid), .m_axi_arready(m_axi0_arready),
        .m_axi_rdata(m_axi0_rdata), .m_axi_rresp(m_axi0_rresp),
        .m_axi_rlast(m_axi0_rlast), .m_axi_rvalid(m_axi0_rvalid), .m_axi_rready(m_axi0_rready)
    );

    q4_gemv_engine #(
        .C_M_AXI_ADDR_WIDTH(C_M_AXI_ADDR_WIDTH),
        .C_M_AXI_DATA_WIDTH(C_M_AXI_DATA_WIDTH),
        .MAX_BURST_LEN(MAX_BURST_LEN),
        .MAX_OUTSTANDING_AR(MAX_OUTSTANDING_AR)
    ) u_eng1 (
        .aclk(aclk), .aresetn(aresetn), .soft_reset(reg_soft_reset),
        .start(e1_start), .w_base(e1_w_base), .num_rows(e1_rows),
        .groups_per_row(reg_groups), .scale_shift(reg_scale_shift),
        .busy(e1_busy), .done(e1_done), .axi_err(e1_err),
        .cycles(e1_cycles), .beats_total(e1_beats),
        .x_rd_en(e1_x_en), .x_rd_addr(e1_x_addr), .x_rd_data(e1_x_data),
        .y_wr_en(e1_y_we), .y_wr_addr(e1_y_wa), .y_wr_data(e1_y_wd),
        .m_axi_araddr(m_axi1_araddr), .m_axi_arlen(m_axi1_arlen),
        .m_axi_arsize(m_axi1_arsize), .m_axi_arburst(m_axi1_arburst),
        .m_axi_arlock(m_axi1_arlock), .m_axi_arcache(m_axi1_arcache),
        .m_axi_arprot(m_axi1_arprot), .m_axi_arqos(m_axi1_arqos),
        .m_axi_arvalid(m_axi1_arvalid), .m_axi_arready(m_axi1_arready),
        .m_axi_rdata(m_axi1_rdata), .m_axi_rresp(m_axi1_rresp),
        .m_axi_rlast(m_axi1_rlast), .m_axi_rvalid(m_axi1_rvalid), .m_axi_rready(m_axi1_rready)
    );

    // Write engine results into y0_bram / y1_bram
    always @(posedge aclk) begin
        if (e0_y_we) y0_bram[e0_y_wa] <= e0_y_wd;
        if (e1_y_we) y1_bram[e1_y_wa] <= e1_y_wd;
    end

    // Shared Y_BRAM read port (muxed between CPU AXI-Lite, SwiGLU/GateSave, and WB DMA)
    reg  [11:0] y_rd_idx;
    reg  [11:0] y_rd_idx2; // for WB DMA second int32 word
    reg  [31:0] y_rd_val;
    reg  [31:0] y_rd_val2;
    wire [10:0] y0_ra = (y_rd_idx < run_m0[11:0]) ? y_rd_idx[10:0] : 11'd0;
    wire [10:0] y1_ra = (y_rd_idx >= run_m0[11:0]) ? (y_rd_idx - run_m0[11:0]) : 11'd0;
    reg         y_sel_hi;

    // -------------------------------------------------------------------------
    // Top-level Sequencer FSM: IDLE -> GEMV -> SAVE_GATE / SWIGLU / WB -> IDLE
    // -------------------------------------------------------------------------
    localparam [2:0] TOP_IDLE   = 3'd0,
                     TOP_CALC   = 3'd1,
                     TOP_LAUNCH = 3'd2,
                     TOP_GEMV   = 3'd3,
                     TOP_SAVE   = 3'd4,
                     TOP_SWIGLU = 3'd5,
                     TOP_WB     = 3'd6;

    reg [2:0]  top_fsm;
    reg        run_dual;
    reg [31:0] row_bytes_r;
    reg [31:0] half_off_r;
    reg        e0_seen_done, e1_seen_done;
    reg [15:0] op_idx;
    reg [3:0]  op_sub;
    reg [31:0] gate_rd_val;
    reg signed [31:0] sw_up_r, sw_gate_r;
    reg signed [15:0] sw_sig_q;    // Q15 approximation of sigmoid(x) in [0..32768]
    reg signed [33:0] sw_gl_r;
    reg signed [31:0] sw_gh_r;
    reg signed [31:0] sw_silu_r;
    reg signed [33:0] sw_ll_r, sw_lh_r, sw_hl_r;
    reg signed [31:0] sw_hh_r;
    reg signed [49:0] sw_mid_r;
    reg signed [63:0] sw_edge_r;
    reg signed [63:0] sw_prod_r;
    reg signed [63:0] sw_shift_r;
    reg [7:0]  sw_byte_buf [0:3];
    reg        wb_err;

    // Piecewise-linear Q15 sigmoid for SwiGLU:
    //   Input gate `g` treated as Q8 (so g = 256 means 1.0, g = 1024 means 4.0)
    //   sigmoid(x) ≈ clamp(0.5 + x * 0.125, 0, 1)  [hard-sigmoid — fast, smooth, 1 DSP!]
    //   (For exact silu(x) = x * sigmoid(x), shift g by 3 in Q8 -> Q15!)
    function signed [15:0] hsigmoid_q15(input signed [31:0] g);
        reg signed [31:0] t;
        begin
            // g is ~[-1024..+1024] for [-4..+4]; 16384 + (g * 16)
            t = 32'sd16384 + (g <<< 4);
            if (t < 32'sd0)          hsigmoid_q15 = 16'sd0;
            else if (t > 32'sd32767) hsigmoid_q15 = 16'sd32767;
            else                     hsigmoid_q15 = t[15:0];
        end
    endfunction

    function signed [7:0] clamp_s8(input signed [63:0] v);
        begin
            if (v > 64'sd127)       clamp_s8 = 8'sd127;
            else if (v < -64'sd128) clamp_s8 = -8'sd128;
            else                    clamp_s8 = v[7:0];
        end
    endfunction

    // AXI4 Writeback DMA Master (full-duplex on HP0 AW/W/B)
    assign m_axi0_awsize  = 3'b011; // 8 bytes (2 x int32 per beat)
    assign m_axi0_awburst = 2'b01;  // INCR
    assign m_axi0_awlock  = 1'b0;
    assign m_axi0_awcache = 4'b0011;
    assign m_axi0_awprot  = 3'b000;
    assign m_axi0_awqos   = 4'b0000;
    assign m_axi0_wstrb   = 8'hFF;

    reg [31:0] wb_awaddr;
    reg [7:0]  wb_awlen;
    reg        wb_awvalid;
    reg [63:0] wb_wdata;
    reg        wb_wlast;
    reg        wb_wvalid;
    reg        wb_bready;
    reg [15:0] wb_beats_rem;
    reg [15:0] wb_beat_in_burst;
    reg [15:0] wb_burst_len;
    reg [2:0]  wb_sub;
    reg [31:0] wb_lo_word;

    assign m_axi0_awaddr  = wb_awaddr;
    assign m_axi0_awlen   = wb_awlen;
    assign m_axi0_awvalid = wb_awvalid;
    assign m_axi0_wdata   = wb_wdata;
    assign m_axi0_wlast   = wb_wlast;
    assign m_axi0_wvalid  = wb_wvalid;
    assign m_axi0_bready  = wb_bready;

    // AXI-Lite Read Channel (registered ar_y_idx immune to SmartConnect addr advance!)
    reg [1:0]  ar_state;
    reg        ar_is_y;
    reg [11:0] ar_y_idx;
    reg [31:0] ar_reg_data;
    reg        r_valid_r;

    assign s_axi_arready = (ar_state == 2'd0) && !r_valid_r;
    assign s_axi_rresp   = 2'b00;
    assign s_axi_rvalid  = r_valid_r;
    assign s_axi_rdata   = ar_is_y ? y_rd_val : ar_reg_data;

    // Synchronous Y0/Y1 BRAM reads (ar_y_idx held stable until next AR handshake!)
    reg [31:0] y0_rd_q, y1_rd_q;
    wire [11:0] active_y_idx = (top_fsm == TOP_IDLE) ? ar_y_idx : y_rd_idx;
    wire        active_hi    = (active_y_idx >= run_m0[11:0]);
    wire [10:0] active_y0_a  = active_hi ? 11'd0 : active_y_idx[10:0];
    wire [10:0] active_y1_a  = active_hi ? (active_y_idx - run_m0[11:0]) : 11'd0;

    always @(posedge aclk) begin
        y0_rd_q  <= y0_bram[active_y0_a];
        y1_rd_q  <= y1_bram[active_y1_a];
        y_sel_hi <= active_hi;
    end
    always @(*) begin
        y_rd_val = y_sel_hi ? y1_rd_q : y0_rd_q;
    end

    // Gate BRAM read
    always @(posedge aclk) begin
        gate_rd_val <= gate_bram[op_idx[10:0]];
    end

    // Split row count helper
    wire [15:0] half_hi = (reg_num_rows + 16'd1) >> 1;
    wire [15:0] half_lo = reg_num_rows >> 1;
    // Registered row_bytes = reg_groups * 40 (0 DSPs!)
    always @(posedge aclk) begin
        if (!aresetn || reg_soft_reset) row_bytes_r <= 32'd0;
        else row_bytes_r <= ({16'd0, reg_groups} << 5) + ({16'd0, reg_groups} << 3);
    end

    // SwiGLU partial-product helpers (17x17 -> 1 DSP48E1 each, zero cascade!)
    wire signed [16:0] sw_g_lo = $signed({1'b0, sw_gate_r[15:0]});
    wire signed [15:0] sw_g_hi = $signed(sw_gate_r[31:16]);
    wire signed [16:0] sw_a_lo = $signed({1'b0, sw_silu_r[15:0]});
    wire signed [15:0] sw_a_hi = $signed(sw_silu_r[31:16]);
    wire signed [16:0] sw_b_lo = $signed({1'b0, sw_up_r[15:0]});
    wire signed [15:0] sw_b_hi = $signed(sw_up_r[31:16]);

    // Total beats for writeback (ceil(M / 2)), 4KB-boundary safe!
    wire [15:0] wb_total_beats = (run_m_total + 16'd1) >> 1;
    wire [9:0]  wb_to_4k       = 10'd512 - {1'b0, wb_awaddr[11:3]};
    wire [15:0] wb_cap         = (wb_beats_rem > 16'd64) ? 16'd64 : wb_beats_rem;
    wire [15:0] wb_next_burst  = (wb_cap > {6'd0, wb_to_4k}) ? {6'd0, wb_to_4k} : wb_cap;

    always @(posedge aclk) begin
        if (!aresetn || reg_soft_reset) begin
            top_fsm        <= TOP_IDLE;
            e0_start       <= 1'b0;
            e1_start       <= 1'b0;
            e0_w_base      <= 32'd0;
            e1_w_base      <= 32'd0;
            e0_rows        <= 16'd0;
            e1_rows        <= 16'd0;
            run_m0         <= 16'd0;
            run_m1         <= 16'd0;
            run_m_total    <= 16'd0;
            run_wb_en      <= 1'b0;
            run_save_gate  <= 1'b0;
            run_do_swiglu  <= 1'b0;
            run_swiglu_shift <= 5'd12;
            run_y_base     <= 32'd0;
            run_dual       <= 1'b0;
            half_off_r     <= 32'd0;
            e0_seen_done   <= 1'b0;
            e1_seen_done   <= 1'b0;
            op_idx         <= 16'd0;
            op_sub         <= 4'd0;
            sw_x_wr_en     <= 1'b0;
            sw_x_wr_row    <= 8'd0;
            sw_x_wr_bank   <= 2'd0;
            sw_x_wr_data   <= 32'd0;
            sw_up_r        <= 32'sd0;
            sw_gate_r      <= 32'sd0;
            sw_sig_q       <= 16'sd0;
            sw_gl_r        <= 34'sd0;
            sw_gh_r        <= 32'sd0;
            sw_silu_r      <= 32'sd0;
            sw_ll_r        <= 34'sd0;
            sw_lh_r        <= 34'sd0;
            sw_hl_r        <= 34'sd0;
            sw_hh_r        <= 32'sd0;
            sw_mid_r       <= 50'sd0;
            sw_edge_r      <= 64'sd0;
            sw_prod_r      <= 64'sd0;
            sw_shift_r     <= 64'sd0;
            y_rd_idx       <= 12'd0;
            wb_awaddr      <= 32'd0;
            wb_awlen       <= 8'd0;
            wb_awvalid     <= 1'b0;
            wb_wdata       <= 64'd0;
            wb_wlast       <= 1'b0;
            wb_wvalid      <= 1'b0;
            wb_bready      <= 1'b0;
            wb_beats_rem   <= 16'd0;
            wb_beat_in_burst <= 16'd0;
            wb_burst_len   <= 16'd0;
            wb_sub         <= 3'd0;
            wb_lo_word     <= 32'd0;
            wb_err         <= 1'b0;
            stat_busy      <= 1'b0;
            stat_done      <= 1'b0;
            stat_axi_err   <= 1'b0;
            stat_wb_done   <= 1'b0;
            stat_cycles    <= 32'd0;
            stat_wb_cycles <= 32'd0;
            ar_state       <= 2'd0;
            ar_is_y        <= 1'b0;
            ar_y_idx       <= 12'd0;
            ar_reg_data    <= 32'd0;
            r_valid_r      <= 1'b0;
        end else begin
            e0_start   <= 1'b0;
            e1_start   <= 1'b0;
            sw_x_wr_en <= 1'b0;

            // AXI-Lite Read FSM (2-cycle Y_BRAM read using latched ar_y_idx!)
            if (s_axi_arvalid && s_axi_arready) begin
                ar_y_idx <= s_axi_araddr[13:2];
                ar_state <= 2'd1;
                if (s_axi_araddr[15:14] == 2'b10) begin
                    ar_is_y <= 1'b1;
                end else begin
                    ar_is_y <= 1'b0;
                    case (s_axi_araddr[5:2])
                        4'h0: ar_reg_data <= {26'd0, reg_do_swiglu, reg_save_gate, reg_wb_en, reg_dual_port, 1'b0, stat_busy};
                        4'h1: ar_reg_data <= {28'd0, stat_wb_done, stat_axi_err, stat_done, stat_busy};
                        4'h2: ar_reg_data <= reg_w_base;
                        4'h3: ar_reg_data <= {16'd0, reg_num_rows};
                        4'h4: ar_reg_data <= {16'd0, reg_groups};
                        4'h5: ar_reg_data <= {27'd0, reg_scale_shift};
                        4'h6: ar_reg_data <= stat_cycles;
                        4'h7: ar_reg_data <= CORE_VERSION;
                        4'h8: ar_reg_data <= e0_beats + e1_beats;
                        4'h9: ar_reg_data <= reg_y_base;
                        4'hA: ar_reg_data <= {27'd0, reg_swiglu_shift};
                        4'hB: ar_reg_data <= e0_cycles;
                        4'hC: ar_reg_data <= e1_cycles;
                        4'hD: ar_reg_data <= stat_wb_cycles;
                        default: ar_reg_data <= 32'd0;
                    endcase
                end
            end else if (ar_state == 2'd1) begin
                ar_state <= 2'd2; // ar_y_idx -> BRAM synchronous read edge
            end else if (ar_state == 2'd2) begin
                ar_state  <= 2'd0;
                r_valid_r <= 1'b1; // y0_rd_q / y1_rd_q / y_sel_hi valid & held!
            end
            if (r_valid_r && s_axi_rready) begin
                r_valid_r <= 1'b0;
            end

            // Global cycle counter
            if (top_fsm != TOP_IDLE) begin
                stat_cycles <= stat_cycles + 32'd1;
            end
            if (top_fsm == TOP_WB) begin
                stat_wb_cycles <= stat_wb_cycles + 32'd1;
            end

            case (top_fsm)
                TOP_IDLE: begin
                    if (reg_start_pulse && reg_num_rows != 16'd0 && reg_groups != 16'd0) begin
                        top_fsm          <= TOP_CALC;
                        run_m_total      <= reg_num_rows;
                        run_wb_en        <= reg_wb_en;
                        run_save_gate    <= reg_save_gate;
                        run_do_swiglu    <= reg_do_swiglu;
                        run_swiglu_shift <= reg_swiglu_shift;
                        run_y_base       <= reg_y_base;
                        run_dual         <= reg_dual_port && (reg_num_rows > 16'd1);
                        half_off_r       <= {16'd0, half_hi} * row_bytes_r;
                        stat_busy        <= 1'b1;
                        stat_done        <= 1'b0;
                        stat_axi_err     <= 1'b0;
                        stat_wb_done     <= 1'b0;
                        stat_cycles      <= 32'd0;
                        stat_wb_cycles   <= 32'd0;
                        e0_seen_done     <= 1'b0;
                        e1_seen_done     <= 1'b0;
                        wb_err           <= 1'b0;

                        if (reg_dual_port && (reg_num_rows > 16'd1)) begin
                            run_m0    <= half_hi;
                            run_m1    <= half_lo;
                            e0_rows   <= half_hi;
                            e1_rows   <= half_lo;
                        end else begin
                            run_m0    <= reg_num_rows;
                            run_m1    <= 16'd0;
                            e0_rows   <= reg_num_rows;
                            e1_rows   <= 16'd0;
                        end
                    end
                end

                // Pipeline stage for e1_w_base addition (breaks DSP->DSP critical path!)
                TOP_CALC: begin
                    e0_w_base <= reg_w_base;
                    e1_w_base <= run_dual ? (reg_w_base + half_off_r) : reg_w_base;
                    e0_start  <= 1'b1;
                    e1_start  <= 1'b1;
                    top_fsm   <= TOP_LAUNCH;
                end

                // Wait 1 cycle so engines sample start and clear stale done flags!
                TOP_LAUNCH: begin
                    top_fsm <= TOP_GEMV;
                end

                TOP_GEMV: begin
                    if (e0_done && !e0_busy) e0_seen_done <= 1'b1;
                    if (e1_done && !e1_busy) e1_seen_done <= 1'b1;
                    if ((e0_seen_done || (e0_done && !e0_busy)) &&
                        (e1_seen_done || (e1_done && !e1_busy))) begin
                        stat_axi_err <= e0_err || e1_err;
                        if (run_save_gate) begin
                            top_fsm  <= TOP_SAVE;
                            op_idx   <= 16'd0;
                            op_sub   <= 4'd0;
                            y_rd_idx <= 12'd0;
                        end else if (run_do_swiglu) begin
                            top_fsm  <= TOP_SWIGLU;
                            op_idx   <= 16'd0;
                            op_sub   <= 4'd0;
                            y_rd_idx <= 12'd0;
                        end else if (run_wb_en) begin
                            top_fsm          <= TOP_WB;
                            wb_awaddr        <= run_y_base;
                            wb_beats_rem     <= wb_total_beats;
                            wb_sub           <= 3'd0;
                            y_rd_idx         <= 12'd0;
                        end else begin
                            top_fsm   <= TOP_IDLE;
                            stat_busy <= 1'b0;
                            stat_done <= 1'b1;
                        end
                    end
                end

                // Copy Y0/Y1 -> GATE_BRAM (2 cycles/elem latency safe)
                TOP_SAVE: begin
                    case (op_sub)
                        4'd0: begin y_rd_idx <= op_idx[11:0]; op_sub <= 4'd1; end
                        4'd1: begin op_sub <= 4'd2; end // BRAM read latency
                        4'd2: begin
                            gate_bram[op_idx[10:0]] <= y_rd_val;
                            if (op_idx == run_m_total - 16'd1) begin
                                top_fsm   <= TOP_IDLE;
                                stat_busy <= 1'b0;
                                stat_done <= 1'b1;
                            end else begin
                                op_idx <= op_idx + 16'd1;
                                op_sub <= 4'd0;
                            end
                        end
                        default: op_sub <= 4'd0;
                    endcase
                end

                // Fused SwiGLU: h = clamp_s8( (silu(gate[i]) * up[i]) >>> run_swiglu_shift )
                // Fully pipelined 17x17 DSP48 multiplies -> closes cleanly > 150 MHz!
                // Packs 4 bytes per 32-bit word straight into shared X_BRAM!
                TOP_SWIGLU: begin
                    case (op_sub)
                        4'd0: begin y_rd_idx <= op_idx[11:0]; op_sub <= 4'd1; end
                        4'd1: begin op_sub <= 4'd2; end // wait y_rd_val + gate_rd_val
                        4'd2: begin
                            sw_gate_r <= $signed(gate_rd_val);
                            sw_up_r   <= $signed(y_rd_val);
                            sw_sig_q  <= hsigmoid_q15($signed(gate_rd_val));
                            op_sub    <= 4'd3;
                        end
                        4'd3: begin
                            // Split 32x16 signed multiply into two 1-DSP multiplies
                            sw_gl_r <= sw_g_lo * sw_sig_q;
                            sw_gh_r <= sw_g_hi * sw_sig_q;
                            op_sub  <= 4'd4;
                        end
                        4'd4: begin
                            // silu(gate) in Q0 = (gate * sigmoid_q15) >>> 15 (guaranteed 32b signed)
                            sw_silu_r <= ($signed({{14{sw_gl_r[33]}}, sw_gl_r}) +
                                         ($signed({{16{sw_gh_r[31]}}, sw_gh_r}) <<< 16)) >>> 15;
                            op_sub    <= 4'd5;
                        end
                        4'd5: begin
                            // Split 32x32 signed multiply into four 1-DSP multiplies
                            sw_ll_r <= sw_a_lo * sw_b_lo;
                            sw_lh_r <= sw_a_lo * sw_b_hi;
                            sw_hl_r <= sw_a_hi * sw_b_lo;
                            sw_hh_r <= sw_a_hi * sw_b_hi;
                            op_sub  <= 4'd6;
                        end
                        4'd6: begin
                            sw_mid_r  <= $signed({{16{sw_lh_r[33]}}, sw_lh_r}) +
                                         $signed({{16{sw_hl_r[33]}}, sw_hl_r});
                            sw_edge_r <= $signed({sw_hh_r, 32'd0}) +
                                         $signed({{30{sw_ll_r[33]}}, sw_ll_r});
                            op_sub    <= 4'd7;
                        end
                        4'd7: begin
                            sw_prod_r <= sw_edge_r + ($signed({{14{sw_mid_r[49]}}, sw_mid_r}) <<< 16);
                            op_sub    <= 4'd8;
                        end
                        4'd8: begin
                            sw_shift_r <= sw_prod_r >>> run_swiglu_shift;
                            op_sub     <= 4'd9;
                        end
                        4'd9: begin
                            sw_byte_buf[op_idx[1:0]] <= clamp_s8(sw_shift_r);
                            if (op_idx[1:0] == 2'd3 || op_idx == run_m_total - 16'd1) begin
                                op_sub <= 4'd10;
                            end else begin
                                op_idx <= op_idx + 16'd1;
                                op_sub <= 4'd0;
                            end
                        end
                        4'd10: begin
                            sw_x_wr_en   <= 1'b1;
                            sw_x_wr_row  <= op_idx[11:4];
                            sw_x_wr_bank <= op_idx[3:2];
                            sw_x_wr_data <= {
                                (op_idx[1:0] == 2'd3) ? sw_byte_buf[3] : 8'd0,
                                (op_idx[1:0] >= 2'd2) ? sw_byte_buf[2] : 8'd0,
                                (op_idx[1:0] >= 2'd1) ? sw_byte_buf[1] : 8'd0,
                                sw_byte_buf[0]
                            };
                            if (op_idx == run_m_total - 16'd1) begin
                                top_fsm   <= TOP_IDLE;
                                stat_busy <= 1'b0;
                                stat_done <= 1'b1;
                            end else begin
                                op_idx <= op_idx + 16'd1;
                                op_sub <= 4'd0;
                            end
                        end
                        default: op_sub <= 4'd0;
                    endcase
                end

                // Writeback DMA: packs 2 x int32 per 64-bit beat -> S_AXI_HP0
                TOP_WB: begin
                    case (wb_sub)
                        3'd0: begin
                            if (wb_beats_rem == 16'd0) begin
                                top_fsm      <= TOP_IDLE;
                                stat_busy    <= 1'b0;
                                stat_done    <= 1'b1;
                                stat_wb_done <= 1'b1;
                                stat_axi_err <= stat_axi_err || wb_err;
                            end else begin
                                wb_burst_len     <= wb_next_burst;
                                wb_awlen         <= wb_next_burst[7:0] - 8'd1;
                                wb_awvalid       <= 1'b1;
                                wb_beat_in_burst <= 16'd0;
                                wb_sub           <= 3'd1;
                            end
                        end
                        3'd1: begin
                            if (wb_awvalid && m_axi0_awready) begin
                                wb_awvalid <= 1'b0;
                                wb_sub     <= 3'd2;
                            end
                        end
                        // Read low 32-bit word (even index)
                        3'd2: begin
                            wb_sub <= 3'd3; // BRAM latency
                        end
                        3'd3: begin
                            wb_lo_word <= y_rd_val;
                            y_rd_idx   <= y_rd_idx + 12'd1;
                            wb_sub     <= 3'd4;
                        end
                        // Read high 32-bit word (odd index)
                        3'd4: begin
                            wb_sub <= 3'd5; // BRAM latency
                        end
                        3'd5: begin
                            wb_wdata  <= { (y_rd_idx < run_m_total[11:0]) ? y_rd_val : 32'd0, wb_lo_word };
                            wb_wlast  <= (wb_beat_in_burst == wb_burst_len - 16'd1);
                            wb_wvalid <= 1'b1;
                            y_rd_idx  <= y_rd_idx + 12'd1;
                            wb_sub    <= 3'd6;
                        end
                        3'd6: begin
                            if (wb_wvalid && m_axi0_wready) begin
                                wb_wvalid <= 1'b0;
                                if (wb_wlast) begin
                                    wb_wlast  <= 1'b0;
                                    wb_bready <= 1'b1;
                                    wb_sub    <= 3'd7;
                                end else begin
                                    wb_beat_in_burst <= wb_beat_in_burst + 16'd1;
                                    wb_sub           <= 3'd2;
                                end
                            end
                        end
                        3'd7: begin
                            if (wb_bready && m_axi0_bvalid) begin
                                wb_bready    <= 1'b0;
                                if (m_axi0_bresp != 2'b00) wb_err <= 1'b1;
                                wb_awaddr    <= wb_awaddr + {13'd0, wb_burst_len, 3'd0};
                                wb_beats_rem <= wb_beats_rem - wb_burst_len;
                                wb_sub       <= 3'd0;
                            end
                        end
                    endcase
                end

                default: top_fsm <= TOP_IDLE;
            endcase
        end
    end

endmodule
