`timescale 1ns / 1ps
// =============================================================================
// axi_ternary_loop_npu_v4.v — EBAZ4205 BRAM-Resident 1.58-bit Looped Transformer NPU
// Target: Xilinx Zynq-7010 (xc7z010clg400-1)
//
// Architecture:
//   - 128 parallel 1.58-bit ternary MACs/cycle (2'b01=+1, 2'b11=-1, 2'b00/10=0)
//     -> 16.0 GMAC/s peak @ 125 MHz (zero weight fetches from DDR3 per loop!)
//   - Exact On-Chip Memory (52 / 60 RAMB36E1 = 86.7%, 0 BRAM waste):
//       W_BRAM     : 48 x RAMB36E1 = 192 KiB (6,144 x 256b = 786,432 ternary weights)
//                    Holds FULL shared block: D=256, D_kv=128 (4Q/2KV, hd=64), H=768
//                      Q(256x256)=512w, K(128x256)=256w, V(128x256)=256w, O(256x256)=512w
//                      Gate(768x256)=1536w, Up(768x256)=1536w, Down(256x768)=1536w
//                      Total = 6,144 words EXACT!
//       SCALE_BRAM :  2 x RAMB36E1 (1024 x 64b = 4,096 x int16 per-row scales)
//       Y_BRAM     :  1 x RAMB36E1 (1024 x 32b)
//       GATE_BRAM  :  1 x RAMB36E1 (1024 x 32b)
//       X_MEM      :  0 BRAMs (distributed LUTRAM: 8 chunks x 128 int8 = 1024 x int8)
//   - 7-stage pipelined 128-MAC adder tree + 1 DSP48E1 per-row scale multiply
//   - Full-duplex S_AXI_HP0 DMA (LOAD_W, LOAD_S, WB_EN, 4KB-boundary safe)
//   - Fused hardware SwiGLU (split 17x17 DSP48E1 multiplies, 125 MHz safe)
//   - Autonomous CMD_LOOP_FFN: runs L loops of Gate->Up+SwiGLU->Down->PackX on-chip!
//
// Register Map (M_AXI_GP0 base 0x43C0_0000, 64 KB):
//   0x00 CTRL         [0]START [1]SOFT_RST [3:2]CMD(0=GEMV,1=LOAD_W,2=LOAD_S,3=LOOP_FFN)
//                     [4]WB_EN [5]SAVE_GATE [6]DO_SWIGLU
//   0x04 STATUS       [0]BUSY  [1]DONE     [2]AXI_ERR  [3]WB_DONE
//   0x08 DMA_ADDR     8B-aligned DDR3 phys address for LOAD_W / LOAD_S
//   0x0C DMA_BEATS    64-bit beat count for LOAD_W (<=24576) / LOAD_S (<=1024)
//   0x10 W_WORD_BASE  starting 256b word in W_BRAM (0..6143)
//   0x14 S_BASE       starting int16 scale index in SCALE_BRAM (0..4095)
//   0x18 NUM_ROWS     M (1..1024)
//   0x1C VERSION      0x5434_0400 ("T4" v4.0)
//   0x20 NUM_CHUNKS   K / 128 (1..8)
//   0x24 SCALE_SHIFT  arithmetic right shift for GEMV output (0..31)
//   0x28 Y_BASE_ADDR  8B-aligned DDR3 writeback address (for WB_EN)
//   0x2C SWIGLU_SHF   right shift for fused SwiGLU -> int8 (0..31)
//   0x30 CYCLES       total PL cycles for the command
//   0x34 LOOPS        autonomous FFN loop count (1..64)
//   0x38 LOOP_GATE_W  W_BRAM word base of Gate (768x256)
//   0x3C LOOP_UP_W    W_BRAM word base of Up   (768x256)
//   0x40 LOOP_DOWN_W  W_BRAM word base of Down (256x768)
//   0x44 LOOP_GATE_S  SCALE_BRAM base of Gate
//   0x48 LOOP_UP_S    SCALE_BRAM base of Up
//   0x4C LOOP_DOWN_S  SCALE_BRAM base of Down
//   0x50 LOOP_RES_SHF right shift for Down output -> int8 clamp into X_MEM
//   0x54 TOTAL_MACS   low 32 bits of ternary MACs executed (+128/active cycle)
//   0x4000..0x43FF    X_MEM (256 x 32b = 1024 x int8)
//   0x8000..0x8FFF    Y_BRAM (1024 x 32b, latched ar_y_idx + 2-cycle read FSM)
// =============================================================================

module axi_ternary_loop_npu_v4 #(
    parameter integer C_S_AXI_ADDR_WIDTH = 16,
    parameter integer C_S_AXI_DATA_WIDTH = 32,
    parameter integer C_M_AXI_ADDR_WIDTH = 32,
    parameter integer C_M_AXI_DATA_WIDTH = 64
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

    // AXI4-Full Master (S_AXI_HP0: full-duplex 64-bit read/write)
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
    output wire                              m_axi_rready,

    output wire [C_M_AXI_ADDR_WIDTH-1:0]     m_axi_awaddr,
    output wire [7:0]                        m_axi_awlen,
    output wire [2:0]                        m_axi_awsize,
    output wire [1:0]                        m_axi_awburst,
    output wire [0:0]                        m_axi_awlock,
    output wire [3:0]                        m_axi_awcache,
    output wire [2:0]                        m_axi_awprot,
    output wire [3:0]                        m_axi_awqos,
    output wire                              m_axi_awvalid,
    input  wire                              m_axi_awready,
    output wire [C_M_AXI_DATA_WIDTH-1:0]     m_axi_wdata,
    output wire [(C_M_AXI_DATA_WIDTH/8)-1:0] m_axi_wstrb,
    output wire                              m_axi_wlast,
    output wire                              m_axi_wvalid,
    input  wire                              m_axi_wready,
    input  wire [1:0]                        m_axi_bresp,
    input  wire                              m_axi_bvalid,
    output wire                              m_axi_bready
);

    localparam [31:0] CORE_VERSION = 32'h5434_0400; // "T4" v4.0 BRAM-Resident Ternary

    localparam [1:0] CMD_GEMV     = 2'd0,
                     CMD_LOAD_W   = 2'd1,
                     CMD_LOAD_S   = 2'd2,
                     CMD_LOOP_FFN = 2'd3;

    // -------------------------------------------------------------------------
    // Exact On-Chip BRAMs (52 x RAMB36E1 = 86.7% of xc7z010!)
    //   12 x SDP (2048 x 64-bit) = 48 x RAMB36E1 = 192 KiB W_BRAM
    // -------------------------------------------------------------------------
    (* ram_style = "block" *) reg [63:0] w_b0_q0 [0:2047];
    (* ram_style = "block" *) reg [63:0] w_b0_q1 [0:2047];
    (* ram_style = "block" *) reg [63:0] w_b0_q2 [0:2047];
    (* ram_style = "block" *) reg [63:0] w_b0_q3 [0:2047];
    (* ram_style = "block" *) reg [63:0] w_b1_q0 [0:2047];
    (* ram_style = "block" *) reg [63:0] w_b1_q1 [0:2047];
    (* ram_style = "block" *) reg [63:0] w_b1_q2 [0:2047];
    (* ram_style = "block" *) reg [63:0] w_b1_q3 [0:2047];
    (* ram_style = "block" *) reg [63:0] w_b2_q0 [0:2047];
    (* ram_style = "block" *) reg [63:0] w_b2_q1 [0:2047];
    (* ram_style = "block" *) reg [63:0] w_b2_q2 [0:2047];
    (* ram_style = "block" *) reg [63:0] w_b2_q3 [0:2047];

    (* ram_style = "block" *) reg [63:0] scale_bram [0:1023]; // 4096 x int16 (2 RAMB36)
    (* ram_style = "block" *) reg [31:0] y_bram     [0:1023]; // 1024 x int32 (1 RAMB36)
    (* ram_style = "block" *) reg [31:0] gate_bram  [0:1023]; // 1024 x int32 (1 RAMB36)

    // -------------------------------------------------------------------------
    // AXI4-Lite Write Channel & Control Registers
    // -------------------------------------------------------------------------
    reg [31:0] reg_dma_addr;
    reg [15:0] reg_dma_beats;
    reg [12:0] reg_w_base;
    reg [11:0] reg_s_base;
    reg [15:0] reg_num_rows;
    reg [3:0]  reg_num_chunks;
    reg [4:0]  reg_scale_shift;
    reg [31:0] reg_y_base;
    reg [4:0]  reg_swiglu_shift;
    reg [7:0]  reg_loops;
    reg [12:0] reg_loop_gate_w;
    reg [12:0] reg_loop_up_w;
    reg [12:0] reg_loop_down_w;
    reg [11:0] reg_loop_gate_s;
    reg [11:0] reg_loop_up_s;
    reg [11:0] reg_loop_down_s;
    reg [4:0]  reg_loop_res_shf;
    reg [1:0]  reg_cmd;
    reg        reg_wb_en;
    reg        reg_save_gate;
    reg        reg_do_swiglu;
    reg        reg_start_pulse;
    reg        reg_soft_reset;

    reg                          aw_got, w_got;
    reg [C_S_AXI_ADDR_WIDTH-1:0] aw_addr_r;
    reg [31:0]                   w_data_r;
    reg                          b_valid_r;

    assign s_axi_awready = !aw_got && !b_valid_r;
    assign s_axi_wready  = !w_got  && !b_valid_r;
    assign s_axi_bresp   = 2'b00;
    assign s_axi_bvalid  = b_valid_r;

    wire do_reg_write = aw_got && w_got && !b_valid_r;

    always @(posedge aclk) begin
        if (!aresetn) begin
            aw_got           <= 1'b0;
            w_got            <= 1'b0;
            aw_addr_r        <= {C_S_AXI_ADDR_WIDTH{1'b0}};
            w_data_r         <= 32'd0;
            b_valid_r        <= 1'b0;
            reg_dma_addr     <= 32'd0;
            reg_dma_beats    <= 16'd0;
            reg_w_base       <= 13'd0;
            reg_s_base       <= 12'd0;
            reg_num_rows     <= 16'd0;
            reg_num_chunks   <= 4'd2;
            reg_scale_shift  <= 5'd0;
            reg_y_base       <= 32'd0;
            reg_swiglu_shift <= 5'd10;
            reg_loops        <= 8'd1;
            reg_loop_gate_w  <= 13'd1536;
            reg_loop_up_w    <= 13'd3072;
            reg_loop_down_w  <= 13'd4608;
            reg_loop_gate_s  <= 12'd768;
            reg_loop_up_s    <= 12'd1536;
            reg_loop_down_s  <= 12'd2304;
            reg_loop_res_shf <= 5'd8;
            reg_cmd          <= CMD_GEMV;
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
                    case (aw_addr_r[6:2])
                        5'h00: begin
                            reg_cmd       <= w_data_r[3:2];
                            reg_wb_en     <= w_data_r[4];
                            reg_save_gate <= w_data_r[5];
                            reg_do_swiglu <= w_data_r[6];
                            if (w_data_r[0]) reg_start_pulse <= 1'b1;
                            if (w_data_r[1]) reg_soft_reset  <= 1'b1;
                        end
                        5'h02: reg_dma_addr     <= w_data_r;
                        5'h03: reg_dma_beats    <= w_data_r[15:0];
                        5'h04: reg_w_base       <= w_data_r[12:0];
                        5'h05: reg_s_base       <= w_data_r[11:0];
                        5'h06: reg_num_rows     <= w_data_r[15:0];
                        5'h08: reg_num_chunks   <= w_data_r[3:0];
                        5'h09: reg_scale_shift  <= w_data_r[4:0];
                        5'h0A: reg_y_base       <= w_data_r;
                        5'h0B: reg_swiglu_shift <= w_data_r[4:0];
                        5'h0D: reg_loops        <= w_data_r[7:0];
                        5'h0E: reg_loop_gate_w  <= w_data_r[12:0];
                        5'h0F: reg_loop_up_w    <= w_data_r[12:0];
                        5'h10: reg_loop_down_w  <= w_data_r[12:0];
                        5'h11: reg_loop_gate_s  <= w_data_r[11:0];
                        5'h12: reg_loop_up_s    <= w_data_r[11:0];
                        5'h13: reg_loop_down_s  <= w_data_r[11:0];
                        5'h14: reg_loop_res_shf <= w_data_r[4:0];
                        default: ;
                    endcase
                end
            end

            if (b_valid_r && s_axi_bready) b_valid_r <= 1'b0;
        end
    end

    // -------------------------------------------------------------------------
    // X_MEM: Distributed LUTRAM (0 BRAMs, 1024 x int8 = 8 chunks x 32 words)
    // Simultaneous 1024-bit chunk read feeds all 128 ternary MAC lanes!
    // -------------------------------------------------------------------------
    reg         pl_x_wr_en;
    reg  [2:0]  pl_x_wr_chunk;
    reg  [4:0]  pl_x_wr_word;
    reg  [31:0] pl_x_wr_data;

    wire        cpu_x_wr = do_reg_write && (aw_addr_r[15:10] == 6'b0100_00); // 0x4000..0x43FF
    wire        x_we     = pl_x_wr_en || cpu_x_wr;
    wire [2:0]  x_wc     = pl_x_wr_en ? pl_x_wr_chunk : aw_addr_r[9:7];
    wire [4:0]  x_ww     = pl_x_wr_en ? pl_x_wr_word  : aw_addr_r[6:2];
    wire [31:0] x_wd     = pl_x_wr_en ? pl_x_wr_data  : w_data_r;

    wire [2:0]    mac_x_rd_chunk;
    wire [1023:0] mac_x_rd_data;

    genvar gw;
    generate
        for (gw = 0; gw < 32; gw = gw + 1) begin : gen_x_mem
            (* ram_style = "distributed" *) reg [31:0] mem [0:7];
            always @(posedge aclk) begin
                if (x_we && (x_ww == gw[4:0])) mem[x_wc] <= x_wd;
            end
            assign mac_x_rd_data[gw*32 +: 32] = mem[mac_x_rd_chunk];
        end
    endgenerate

    // -------------------------------------------------------------------------
    // FSM States & Runtime Registers
    // -------------------------------------------------------------------------
    localparam [3:0] ST_IDLE    = 4'd0,
                     ST_LOAD_W  = 4'd1,
                     ST_LOAD_S  = 4'd2,
                     ST_GEMV    = 4'd3,
                     ST_SAVE    = 4'd4,
                     ST_SWIGLU  = 4'd5,
                     ST_PACK_X  = 4'd6,
                     ST_WB      = 4'd7;

    localparam [1:0] LOOP_GATE = 2'd0,
                     LOOP_UP   = 2'd1,
                     LOOP_DOWN = 2'd2;

    reg [3:0]  fsm;
    reg        run_loop_mode;
    reg [1:0]  loop_phase;
    reg [7:0]  loop_iter;
    reg [7:0]  run_loops;
    reg        run_wb_en;
    reg        run_save_gate;
    reg        run_do_swiglu;
    reg [12:0] run_w_base;
    reg [11:0] run_s_base;
    reg [15:0] run_rows;
    reg [3:0]  run_chunks;
    reg [4:0]  run_shift;
    reg [4:0]  run_swiglu_shift;
    reg [4:0]  run_loop_res_shf;
    reg [31:0] run_y_base;

    reg        stat_busy;
    reg        stat_done;
    reg        stat_axi_err;
    reg        stat_wb_done;
    reg [31:0] stat_cycles;
    reg [31:0] stat_total_macs;

    // -------------------------------------------------------------------------
    // AXI4-Full Master (S_AXI_HP0 read for LOAD_W/LOAD_S, write for WB)
    // -------------------------------------------------------------------------
    assign m_axi_arsize  = 3'b011; // 8 bytes
    assign m_axi_arburst = 2'b01;  // INCR
    assign m_axi_arlock  = 1'b0;
    assign m_axi_arcache = 4'b0011;
    assign m_axi_arprot  = 3'b000;
    assign m_axi_arqos   = 4'b0000;

    assign m_axi_awsize  = 3'b011;
    assign m_axi_awburst = 2'b01;
    assign m_axi_awlock  = 1'b0;
    assign m_axi_awcache = 4'b0011;
    assign m_axi_awprot  = 3'b000;
    assign m_axi_awqos   = 4'b0000;
    assign m_axi_wstrb   = 8'hFF;

    reg [31:0] rd_addr_r;
    reg [7:0]  rd_len_r;
    reg        rd_arvalid;
    reg        rd_active;
    reg [15:0] rd_beats_rem;
    reg [15:0] rd_burst_rem;
    reg [15:0] rd_idx;
    reg [12:0] rd_w_base;
    reg [9:0]  rd_s_base;

    assign m_axi_araddr  = rd_addr_r;
    assign m_axi_arlen   = rd_len_r;
    assign m_axi_arvalid = rd_arvalid;
    assign m_axi_rready  = (fsm == ST_LOAD_W || fsm == ST_LOAD_S) && rd_active;

    wire [9:0]  rd_to_4k   = 10'd512 - {1'b0, rd_addr_r[11:3]};
    wire [15:0] rd_cap     = (rd_beats_rem > 16'd64) ? 16'd64 : rd_beats_rem;
    wire [15:0] rd_burst_n = (rd_cap > {6'd0, rd_to_4k}) ? {6'd0, rd_to_4k} : rd_cap;

    wire rd_r_hs = m_axi_rvalid && m_axi_rready;

    // Decode W_BRAM write target (Simple Dual-Port Write Port!)
    // rd_idx up to 24575 (6144 words x 4 beats/word) -> rd_idx[14:2] is 13-bit word offset!
    wire [12:0] wr_w_word = rd_w_base + rd_idx[14:2];
    wire [1:0]  wr_w_bank = wr_w_word[12:11];
    wire [10:0] wr_w_addr = wr_w_word[10:0];
    wire [1:0]  wr_w_quad = rd_idx[1:0];
    wire        wr_w_en   = (fsm == ST_LOAD_W) && rd_r_hs;
    wire        wr_s_en   = (fsm == ST_LOAD_S) && rd_r_hs;

    always @(posedge aclk) begin
        if (wr_w_en) begin
            if (wr_w_bank == 2'd0) begin
                case (wr_w_quad)
                    2'd0: w_b0_q0[wr_w_addr] <= m_axi_rdata;
                    2'd1: w_b0_q1[wr_w_addr] <= m_axi_rdata;
                    2'd2: w_b0_q2[wr_w_addr] <= m_axi_rdata;
                    2'd3: w_b0_q3[wr_w_addr] <= m_axi_rdata;
                endcase
            end else if (wr_w_bank == 2'd1) begin
                case (wr_w_quad)
                    2'd0: w_b1_q0[wr_w_addr] <= m_axi_rdata;
                    2'd1: w_b1_q1[wr_w_addr] <= m_axi_rdata;
                    2'd2: w_b1_q2[wr_w_addr] <= m_axi_rdata;
                    2'd3: w_b1_q3[wr_w_addr] <= m_axi_rdata;
                endcase
            end else begin
                case (wr_w_quad)
                    2'd0: w_b2_q0[wr_w_addr] <= m_axi_rdata;
                    2'd1: w_b2_q1[wr_w_addr] <= m_axi_rdata;
                    2'd2: w_b2_q2[wr_w_addr] <= m_axi_rdata;
                    2'd3: w_b2_q3[wr_w_addr] <= m_axi_rdata;
                endcase
            end
        end
        if (wr_s_en) begin
            scale_bram[rd_s_base + rd_idx[9:0]] <= m_axi_rdata;
        end
    end

    // Writeback DMA registers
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
    reg        wb_err;

    assign m_axi_awaddr  = wb_awaddr;
    assign m_axi_awlen   = wb_awlen;
    assign m_axi_awvalid = wb_awvalid;
    assign m_axi_wdata   = wb_wdata;
    assign m_axi_wlast   = wb_wlast;
    assign m_axi_wvalid  = wb_wvalid;
    assign m_axi_bready  = wb_bready;

    wire [15:0] wb_total_beats = (run_rows + 16'd1) >> 1;
    wire [9:0]  wb_to_4k       = 10'd512 - {1'b0, wb_awaddr[11:3]};
    wire [15:0] wb_cap         = (wb_beats_rem > 16'd64) ? 16'd64 : wb_beats_rem;
    wire [15:0] wb_next_burst  = (wb_cap > {6'd0, wb_to_4k}) ? {6'd0, wb_to_4k} : wb_cap;

    // -------------------------------------------------------------------------
    // 7-Stage Pipelined 128-MAC Ternary Engine (0 Bubbles, 1 DSP48E1)
    // -------------------------------------------------------------------------
    reg        issue_active;
    reg [12:0] cur_w_word;
    reg [15:0] cur_row;
    reg [3:0]  cur_chunk;

    wire [1:0]  rd_bank_now = cur_w_word[12:11];
    wire [10:0] rd_addr_now = cur_w_word[10:0];

    // Stage 0: Synchronous BRAM read across all 3 banks (SDP Read Port!)
    reg [63:0] rb0_q0, rb0_q1, rb0_q2, rb0_q3;
    reg [63:0] rb1_q0, rb1_q1, rb1_q2, rb1_q3;
    reg [63:0] rb2_q0, rb2_q1, rb2_q2, rb2_q3;
    reg        s0_valid, s0_row_end, s0_all_done;
    reg [1:0]  s0_bank;
    reg [15:0] s0_row;
    reg [2:0]  s0_chunk;
    // LUTRAM async read driven directly by s0_chunk -> exact 1-cycle alignment with BRAM output!
    assign mac_x_rd_chunk = s0_chunk;

    always @(posedge aclk) begin
        if (fsm == ST_GEMV && issue_active) begin
            rb0_q0 <= w_b0_q0[rd_addr_now];
            rb0_q1 <= w_b0_q1[rd_addr_now];
            rb0_q2 <= w_b0_q2[rd_addr_now];
            rb0_q3 <= w_b0_q3[rd_addr_now];
            rb1_q0 <= w_b1_q0[rd_addr_now];
            rb1_q1 <= w_b1_q1[rd_addr_now];
            rb1_q2 <= w_b1_q2[rd_addr_now];
            rb1_q3 <= w_b1_q3[rd_addr_now];
            rb2_q0 <= w_b2_q0[rd_addr_now];
            rb2_q1 <= w_b2_q1[rd_addr_now];
            rb2_q2 <= w_b2_q2[rd_addr_now];
            rb2_q3 <= w_b2_q3[rd_addr_now];
        end
    end

    // Stage 1: Bank mux + capture X_MEM[chunk] (aligned with BRAM output!)
    reg         s1_valid, s1_row_end, s1_all_done;
    reg [15:0]  s1_row;
    reg [255:0] s1_w_word;
    reg [1023:0] s1_x_chunk;

    // Stage 2: 128 ternary decode (+x/-x/0) + 32 x 4-input sums (signed 11b)
    reg         s2_valid, s2_row_end, s2_all_done;
    reg [15:0]  s2_row;
    reg signed [10:0] s2_sum [0:31];

    // Stage 3: 8 x 4-input sums (signed 13b)
    reg         s3_valid, s3_row_end, s3_all_done;
    reg [15:0]  s3_row;
    reg signed [12:0] s3_sum [0:7];

    // Stage 4: 2 x 4-input sums (signed 15b) + lookup SCALE_BRAM
    reg         s4_valid, s4_row_end, s4_all_done;
    reg [15:0]  s4_row;
    reg signed [14:0] s4_sum0, s4_sum1;
    reg [63:0]  s4_scale_word;
    reg [1:0]   s4_scale_lane;

    // Stage 5: row_acc accumulate; on row_end latch dot & int16 scale
    reg         s5_valid, s5_all_done;
    reg [15:0]  s5_row;
    reg signed [23:0] row_acc;
    reg signed [23:0] s5_dot;
    reg signed [15:0] s5_scale;

    // Stage 6: 1 DSP48E1 multiply (24x16 -> 40-bit signed)
    reg         s6_valid, s6_all_done;
    reg [15:0]  s6_row;
    reg signed [39:0] s6_prod;

    // Helper: decode single ternary 2-bit weight * signed int8 x -> signed 9-bit
    function signed [8:0] tern_mul(input [1:0] wc, input signed [7:0] xv);
        begin
            case (wc)
                2'b01:   tern_mul = $signed({xv[7], xv});
                2'b11:   tern_mul = -$signed({xv[7], xv});
                default: tern_mul = 9'sd0;
            endcase
        end
    endfunction

    wire [11:0] s3_scale_idx = run_s_base + s3_row[11:0];
    always @(posedge aclk) begin
        if (s3_valid && s3_row_end) begin
            s4_scale_word <= scale_bram[s3_scale_idx[11:2]];
            s4_scale_lane <= s3_scale_idx[1:0];
        end
    end

    wire signed [15:0] s4_scale_sel =
        (s4_scale_lane == 2'd0) ? $signed(s4_scale_word[15:0])  :
        (s4_scale_lane == 2'd1) ? $signed(s4_scale_word[31:16]) :
        (s4_scale_lane == 2'd2) ? $signed(s4_scale_word[47:32]) :
                                  $signed(s4_scale_word[63:48]);

    wire signed [15:0] s4_chunk_sum = $signed({s4_sum0[14], s4_sum0}) + $signed({s4_sum1[14], s4_sum1});
    wire signed [23:0] row_acc_next = row_acc + $signed({{8{s4_chunk_sum[15]}}, s4_chunk_sum});

    // Write Stage 7 results to Y_BRAM
    always @(posedge aclk) begin
        if (s6_valid) begin
            y_bram[s6_row[9:0]] <= ($signed(s6_prod) >>> run_shift);
        end
    end

    // Synchronous read of Y_BRAM & GATE_BRAM
    reg [15:0] op_idx;
    reg [3:0]  op_sub;
    reg [15:0] y_rd_idx;
    reg [31:0] y_rd_val;
    reg [31:0] gate_rd_val;

    // AXI4-Lite Read Channel (registered ar_y_idx + 2-cycle read FSM)
    reg [1:0]  ar_state;
    reg        ar_is_y;
    reg [9:0]  ar_y_idx;
    reg [31:0] ar_reg_data;
    reg        r_valid_r;

    assign s_axi_arready = (ar_state == 2'd0) && !r_valid_r;
    assign s_axi_rresp   = 2'b00;
    assign s_axi_rvalid  = r_valid_r;
    assign s_axi_rdata   = ar_is_y ? y_rd_val : ar_reg_data;

    wire [9:0] active_y_addr = (fsm == ST_IDLE) ? ar_y_idx : y_rd_idx[9:0];
    always @(posedge aclk) begin
        y_rd_val    <= y_bram[active_y_addr];
        gate_rd_val <= gate_bram[op_idx[9:0]];
    end

    // Pipelined SwiGLU signals (split 17x17 single-DSP multiplies, closes >125 MHz!)
    reg signed [31:0] sw_gate_r, sw_up_r;
    reg signed [15:0] sw_sig_q;
    reg signed [33:0] sw_gl_r;
    reg signed [31:0] sw_gh_r;
    reg signed [31:0] sw_silu_r;
    reg signed [33:0] sw_ll_r, sw_lh_r, sw_hl_r;
    reg signed [31:0] sw_hh_r;
    reg signed [49:0] sw_mid_r;
    reg signed [63:0] sw_edge_r, sw_prod_r, sw_shift_r;
    reg [7:0]         sw_byte_buf [0:3];

    wire signed [16:0] sw_g_lo = $signed({1'b0, sw_gate_r[15:0]});
    wire signed [15:0] sw_g_hi = $signed(sw_gate_r[31:16]);
    wire signed [16:0] sw_a_lo = $signed({1'b0, sw_silu_r[15:0]});
    wire signed [15:0] sw_a_hi = $signed(sw_silu_r[31:16]);
    wire signed [16:0] sw_b_lo = $signed({1'b0, sw_up_r[15:0]});
    wire signed [15:0] sw_b_hi = $signed(sw_up_r[31:16]);

    function signed [15:0] hsigmoid_q15(input signed [31:0] g);
        reg signed [31:0] t;
        begin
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

    // -------------------------------------------------------------------------
    // Main Sequential Logic (Pipeline + DMA + Autonomous Loop FSM)
    // -------------------------------------------------------------------------
    integer gi;
    always @(posedge aclk) begin
        if (!aresetn || reg_soft_reset) begin
            fsm              <= ST_IDLE;
            run_loop_mode    <= 1'b0;
            loop_phase       <= LOOP_GATE;
            loop_iter        <= 8'd0;
            run_loops        <= 8'd1;
            run_wb_en        <= 1'b0;
            run_save_gate    <= 1'b0;
            run_do_swiglu    <= 1'b0;
            run_w_base       <= 13'd0;
            run_s_base       <= 12'd0;
            run_rows         <= 16'd0;
            run_chunks       <= 4'd2;
            run_shift        <= 5'd0;
            run_swiglu_shift <= 5'd10;
            run_loop_res_shf <= 5'd8;
            run_y_base       <= 32'd0;
            stat_busy        <= 1'b0;
            stat_done        <= 1'b0;
            stat_axi_err     <= 1'b0;
            stat_wb_done     <= 1'b0;
            stat_cycles      <= 32'd0;
            stat_total_macs  <= 32'd0;

            issue_active     <= 1'b0;
            cur_w_word       <= 13'd0;
            cur_row          <= 16'd0;
            cur_chunk        <= 4'd0;

            s0_valid         <= 1'b0; s0_row_end <= 1'b0; s0_all_done <= 1'b0; s0_bank <= 2'd0; s0_row <= 16'd0; s0_chunk <= 3'd0;
            s1_valid         <= 1'b0; s1_row_end <= 1'b0; s1_all_done <= 1'b0; s1_row  <= 16'd0; s1_w_word <= 256'd0; s1_x_chunk <= 1024'd0;
            s2_valid         <= 1'b0; s2_row_end <= 1'b0; s2_all_done <= 1'b0; s2_row  <= 16'd0;
            s3_valid         <= 1'b0; s3_row_end <= 1'b0; s3_all_done <= 1'b0; s3_row  <= 16'd0;
            s4_valid         <= 1'b0; s4_row_end <= 1'b0; s4_all_done <= 1'b0; s4_row  <= 16'd0; s4_sum0 <= 15'sd0; s4_sum1 <= 15'sd0;
            s5_valid         <= 1'b0; s5_all_done <= 1'b0; s5_row <= 16'd0; row_acc <= 24'sd0; s5_dot <= 24'sd0; s5_scale <= 16'sd0;
            s6_valid         <= 1'b0; s6_all_done <= 1'b0; s6_row <= 16'd0; s6_prod <= 40'sd0;

            rd_addr_r        <= 32'd0; rd_len_r <= 8'd0; rd_arvalid <= 1'b0; rd_active <= 1'b0;
            rd_beats_rem     <= 16'd0; rd_burst_rem <= 16'd0; rd_idx <= 16'd0; rd_w_base <= 13'd0; rd_s_base <= 10'd0;

            wb_awaddr        <= 32'd0; wb_awlen <= 8'd0; wb_awvalid <= 1'b0;
            wb_wdata         <= 64'd0; wb_wlast <= 1'b0; wb_wvalid <= 1'b0; wb_bready <= 1'b0;
            wb_beats_rem     <= 16'd0; wb_beat_in_burst <= 16'd0; wb_burst_len <= 16'd0;
            wb_sub           <= 3'd0; wb_lo_word <= 32'd0; wb_err <= 1'b0;

            op_idx           <= 16'd0; op_sub <= 4'd0; y_rd_idx <= 16'd0;
            pl_x_wr_en       <= 1'b0; pl_x_wr_chunk <= 3'd0; pl_x_wr_word <= 5'd0; pl_x_wr_data <= 32'd0;
            sw_gate_r        <= 32'sd0; sw_up_r <= 32'sd0; sw_sig_q <= 16'sd0;
            sw_gl_r          <= 34'sd0; sw_gh_r <= 32'sd0; sw_silu_r <= 32'sd0;
            sw_ll_r          <= 34'sd0; sw_lh_r <= 34'sd0; sw_hl_r <= 34'sd0; sw_hh_r <= 32'sd0;
            sw_mid_r         <= 50'sd0; sw_edge_r <= 64'sd0; sw_prod_r <= 64'sd0; sw_shift_r <= 64'sd0;

            ar_state         <= 2'd0; ar_is_y <= 1'b0; ar_y_idx <= 10'd0; ar_reg_data <= 32'd0; r_valid_r <= 1'b0;
        end else begin
            pl_x_wr_en <= 1'b0;

            // Default pipeline clears (overridden when stages are valid)
            s0_valid <= 1'b0; s0_all_done <= 1'b0;
            s1_valid <= 1'b0; s1_all_done <= 1'b0;
            s2_valid <= 1'b0; s2_all_done <= 1'b0;
            s3_valid <= 1'b0; s3_all_done <= 1'b0;
            s4_valid <= 1'b0; s4_all_done <= 1'b0;
            s5_valid <= 1'b0; s5_all_done <= 1'b0;
            s6_valid <= 1'b0; s6_all_done <= 1'b0;

            // AXI4-Lite Read FSM
            if (s_axi_arvalid && s_axi_arready) begin
                ar_y_idx <= s_axi_araddr[11:2];
                ar_state <= 2'd1;
                if (s_axi_araddr[15:12] == 4'h8) begin
                    ar_is_y <= 1'b1;
                end else begin
                    ar_is_y <= 1'b0;
                    case (s_axi_araddr[6:2])
                        5'h00: ar_reg_data <= {25'd0, reg_do_swiglu, reg_save_gate, reg_wb_en, reg_cmd, 1'b0, stat_busy};
                        5'h01: ar_reg_data <= {28'd0, stat_wb_done, stat_axi_err, stat_done, stat_busy};
                        5'h02: ar_reg_data <= reg_dma_addr;
                        5'h03: ar_reg_data <= {16'd0, reg_dma_beats};
                        5'h04: ar_reg_data <= {19'd0, reg_w_base};
                        5'h05: ar_reg_data <= {20'd0, reg_s_base};
                        5'h06: ar_reg_data <= {16'd0, reg_num_rows};
                        5'h07: ar_reg_data <= CORE_VERSION;
                        5'h08: ar_reg_data <= {28'd0, reg_num_chunks};
                        5'h09: ar_reg_data <= {27'd0, reg_scale_shift};
                        5'h0A: ar_reg_data <= reg_y_base;
                        5'h0B: ar_reg_data <= {27'd0, reg_swiglu_shift};
                        5'h0C: ar_reg_data <= stat_cycles;
                        5'h0D: ar_reg_data <= {24'd0, reg_loops};
                        5'h0E: ar_reg_data <= {19'd0, reg_loop_gate_w};
                        5'h0F: ar_reg_data <= {19'd0, reg_loop_up_w};
                        5'h10: ar_reg_data <= {19'd0, reg_loop_down_w};
                        5'h11: ar_reg_data <= {20'd0, reg_loop_gate_s};
                        5'h12: ar_reg_data <= {20'd0, reg_loop_up_s};
                        5'h13: ar_reg_data <= {20'd0, reg_loop_down_s};
                        5'h14: ar_reg_data <= {27'd0, reg_loop_res_shf};
                        5'h15: ar_reg_data <= stat_total_macs;
                        default: ar_reg_data <= 32'd0;
                    endcase
                end
            end else if (ar_state == 2'd1) begin
                ar_state <= 2'd2;
            end else if (ar_state == 2'd2) begin
                ar_state  <= 2'd0;
                r_valid_r <= 1'b1;
            end
            if (r_valid_r && s_axi_rready) r_valid_r <= 1'b0;

            if (fsm != ST_IDLE) stat_cycles <= stat_cycles + 32'd1;

            // Advance 128-MAC pipeline continuously
            if (s0_valid) begin
                s1_valid       <= 1'b1;
                s1_row_end     <= s0_row_end;
                s1_all_done    <= s0_all_done;
                s1_row         <= s0_row;
                if (s0_bank == 2'd0)      s1_w_word <= {rb0_q3, rb0_q2, rb0_q1, rb0_q0};
                else if (s0_bank == 2'd1) s1_w_word <= {rb1_q3, rb1_q2, rb1_q1, rb1_q0};
                else                      s1_w_word <= {rb2_q3, rb2_q2, rb2_q1, rb2_q0};
                // Latch X_MEM chunk aligned with BRAM output (mac_x_rd_chunk = s0_chunk)!
                s1_x_chunk     <= mac_x_rd_data;
            end

            if (s1_valid) begin
                s2_valid    <= 1'b1;
                s2_row_end  <= s1_row_end;
                s2_all_done <= s1_all_done;
                s2_row      <= s1_row;
                for (gi = 0; gi < 32; gi = gi + 1) begin
                    s2_sum[gi] <=
                        $signed({{2{1'b0}}, 9'sd0}) +
                        tern_mul(s1_w_word[(gi*4+0)*2 +: 2], $signed(s1_x_chunk[(gi*4+0)*8 +: 8])) +
                        tern_mul(s1_w_word[(gi*4+1)*2 +: 2], $signed(s1_x_chunk[(gi*4+1)*8 +: 8])) +
                        tern_mul(s1_w_word[(gi*4+2)*2 +: 2], $signed(s1_x_chunk[(gi*4+2)*8 +: 8])) +
                        tern_mul(s1_w_word[(gi*4+3)*2 +: 2], $signed(s1_x_chunk[(gi*4+3)*8 +: 8]));
                end
                stat_total_macs <= stat_total_macs + 32'd128;
            end

            if (s2_valid) begin
                s3_valid    <= 1'b1;
                s3_row_end  <= s2_row_end;
                s3_all_done <= s2_all_done;
                s3_row      <= s2_row;
                for (gi = 0; gi < 8; gi = gi + 1) begin
                    s3_sum[gi] <=
                        $signed({{2{s2_sum[gi*4+0][10]}}, s2_sum[gi*4+0]}) +
                        $signed({{2{s2_sum[gi*4+1][10]}}, s2_sum[gi*4+1]}) +
                        $signed({{2{s2_sum[gi*4+2][10]}}, s2_sum[gi*4+2]}) +
                        $signed({{2{s2_sum[gi*4+3][10]}}, s2_sum[gi*4+3]});
                end
            end

            if (s3_valid) begin
                s4_valid    <= 1'b1;
                s4_row_end  <= s3_row_end;
                s4_all_done <= s3_all_done;
                s4_row      <= s3_row;
                s4_sum0     <= $signed({{2{s3_sum[0][12]}}, s3_sum[0]}) +
                               $signed({{2{s3_sum[1][12]}}, s3_sum[1]}) +
                               $signed({{2{s3_sum[2][12]}}, s3_sum[2]}) +
                               $signed({{2{s3_sum[3][12]}}, s3_sum[3]});
                s4_sum1     <= $signed({{2{s3_sum[4][12]}}, s3_sum[4]}) +
                               $signed({{2{s3_sum[5][12]}}, s3_sum[5]}) +
                               $signed({{2{s3_sum[6][12]}}, s3_sum[6]}) +
                               $signed({{2{s3_sum[7][12]}}, s3_sum[7]});
            end

            if (s4_valid) begin
                if (s4_row_end) begin
                    s5_valid    <= 1'b1;
                    s5_all_done <= s4_all_done;
                    s5_row      <= s4_row;
                    s5_dot      <= row_acc_next;
                    s5_scale    <= s4_scale_sel;
                    row_acc     <= 24'sd0;
                end else begin
                    row_acc <= row_acc_next;
                end
            end

            if (s5_valid) begin
                s6_valid    <= 1'b1;
                s6_all_done <= s5_all_done;
                s6_row      <= s5_row;
                s6_prod     <= $signed(s5_dot) * $signed(s5_scale);
            end

            // Main Control FSM
            case (fsm)
                ST_IDLE: begin
                    if (reg_start_pulse) begin
                        stat_busy       <= 1'b1;
                        stat_done       <= 1'b0;
                        stat_axi_err    <= 1'b0;
                        stat_wb_done    <= 1'b0;
                        stat_cycles     <= 32'd0;
                        stat_total_macs <= 32'd0;
                        wb_err          <= 1'b0;
                        run_wb_en       <= reg_wb_en;
                        run_save_gate   <= reg_save_gate;
                        run_do_swiglu   <= reg_do_swiglu;
                        run_shift       <= reg_scale_shift;
                        run_swiglu_shift<= reg_swiglu_shift;
                        run_loop_res_shf<= reg_loop_res_shf;
                        run_y_base      <= reg_y_base;
                        run_loops       <= (reg_loops == 8'd0) ? 8'd1 : reg_loops;
                        row_acc         <= 24'sd0;

                        case (reg_cmd)
                            CMD_LOAD_W: begin
                                fsm          <= ST_LOAD_W;
                                rd_addr_r    <= reg_dma_addr;
                                rd_beats_rem <= reg_dma_beats;
                                rd_idx       <= 16'd0;
                                rd_w_base    <= reg_w_base;
                                rd_arvalid   <= 1'b0;
                                rd_active    <= 1'b0;
                            end
                            CMD_LOAD_S: begin
                                fsm          <= ST_LOAD_S;
                                rd_addr_r    <= reg_dma_addr;
                                rd_beats_rem <= reg_dma_beats;
                                rd_idx       <= 16'd0;
                                rd_s_base    <= reg_s_base[11:2];
                                rd_arvalid   <= 1'b0;
                                rd_active    <= 1'b0;
                            end
                            CMD_LOOP_FFN: begin
                                fsm            <= ST_GEMV;
                                run_loop_mode  <= 1'b1;
                                loop_phase     <= LOOP_GATE;
                                loop_iter      <= 8'd0;
                                run_w_base     <= reg_loop_gate_w;
                                run_s_base     <= reg_loop_gate_s;
                                run_rows       <= 16'd768;
                                run_chunks     <= 4'd2;
                                issue_active   <= 1'b1;
                                cur_w_word     <= reg_loop_gate_w;
                                cur_row        <= 16'd0;
                                cur_chunk      <= 4'd0;
                            end
                            default: begin // CMD_GEMV
                                if (reg_num_rows == 16'd0 || reg_num_chunks == 4'd0) begin
                                    stat_busy <= 1'b0;
                                    stat_done <= 1'b1;
                                end else begin
                                    fsm            <= ST_GEMV;
                                    run_loop_mode  <= 1'b0;
                                    run_w_base     <= reg_w_base;
                                    run_s_base     <= reg_s_base;
                                    run_rows       <= reg_num_rows;
                                    run_chunks     <= reg_num_chunks;
                                    issue_active   <= 1'b1;
                                    cur_w_word     <= reg_w_base;
                                    cur_row        <= 16'd0;
                                    cur_chunk      <= 4'd0;
                                end
                            end
                        endcase
                    end
                end

                // DMA load into W_BRAM or SCALE_BRAM via S_AXI_HP0
                ST_LOAD_W, ST_LOAD_S: begin
                    if (!rd_arvalid && !rd_active) begin
                        if (rd_beats_rem == 16'd0) begin
                            fsm       <= ST_IDLE;
                            stat_busy <= 1'b0;
                            stat_done <= 1'b1;
                        end else begin
                            rd_len_r     <= rd_burst_n[7:0] - 8'd1;
                            rd_burst_rem <= rd_burst_n;
                            rd_arvalid   <= 1'b1;
                        end
                    end else if (rd_arvalid && m_axi_arready) begin
                        rd_arvalid <= 1'b0;
                        rd_active  <= 1'b1;
                        rd_addr_r  <= rd_addr_r + {13'd0, rd_burst_rem, 3'd0};
                    end else if (rd_active && rd_r_hs) begin
                        if (m_axi_rresp != 2'b00) stat_axi_err <= 1'b1;
                        rd_idx       <= rd_idx + 16'd1;
                        rd_beats_rem <= rd_beats_rem - 16'd1;
                        if (rd_burst_rem == 16'd1 || m_axi_rlast) begin
                            rd_active <= 1'b0;
                        end else begin
                            rd_burst_rem <= rd_burst_rem - 16'd1;
                        end
                    end
                end

                // 0-bubble streaming issue from W_BRAM -> 128-MAC pipeline
                ST_GEMV: begin
                    if (issue_active) begin
                        s0_valid    <= 1'b1;
                        s0_bank     <= rd_bank_now;
                        s0_row      <= cur_row;
                        s0_chunk    <= cur_chunk[2:0];
                        s0_row_end  <= (cur_chunk == (run_chunks - 4'd1));
                        s0_all_done <= (cur_chunk == (run_chunks - 4'd1)) && (cur_row == (run_rows - 16'd1));
                        cur_w_word  <= cur_w_word + 13'd1;
                        if (cur_chunk == (run_chunks - 4'd1)) begin
                            cur_chunk <= 4'd0;
                            if (cur_row == (run_rows - 16'd1)) begin
                                issue_active <= 1'b0;
                            end else begin
                                cur_row <= cur_row + 16'd1;
                            end
                        end else begin
                            cur_chunk <= cur_chunk + 4'd1;
                        end
                    end

                    // Wait for final row result to land in Y_BRAM
                    if (s6_valid && s6_all_done) begin
                        if (run_loop_mode) begin
                            op_idx   <= 16'd0;
                            op_sub   <= 4'd0;
                            y_rd_idx <= 16'd0;
                            if (loop_phase == LOOP_GATE)      fsm <= ST_SAVE;
                            else if (loop_phase == LOOP_UP)   fsm <= ST_SWIGLU;
                            else                              fsm <= ST_PACK_X;
                        end else if (run_save_gate) begin
                            fsm      <= ST_SAVE;
                            op_idx   <= 16'd0;
                            op_sub   <= 4'd0;
                            y_rd_idx <= 16'd0;
                        end else if (run_do_swiglu) begin
                            fsm      <= ST_SWIGLU;
                            op_idx   <= 16'd0;
                            op_sub   <= 4'd0;
                            y_rd_idx <= 16'd0;
                        end else if (run_wb_en) begin
                            fsm          <= ST_WB;
                            wb_awaddr    <= run_y_base;
                            wb_beats_rem <= wb_total_beats;
                            wb_sub       <= 3'd0;
                            y_rd_idx     <= 16'd0;
                        end else begin
                            fsm       <= ST_IDLE;
                            stat_busy <= 1'b0;
                            stat_done <= 1'b1;
                        end
                    end
                end

                // Copy Y_BRAM -> GATE_BRAM
                ST_SAVE: begin
                    case (op_sub)
                        4'd0: begin y_rd_idx <= op_idx; op_sub <= 4'd1; end
                        4'd1: begin op_sub <= 4'd2; end
                        4'd2: begin
                            gate_bram[op_idx[9:0]] <= y_rd_val;
                            if (op_idx == run_rows - 16'd1) begin
                                if (run_loop_mode) begin
                                    fsm            <= ST_GEMV;
                                    loop_phase     <= LOOP_UP;
                                    run_w_base     <= reg_loop_up_w;
                                    run_s_base     <= reg_loop_up_s;
                                    run_rows       <= 16'd768;
                                    run_chunks     <= 4'd2;
                                    issue_active   <= 1'b1;
                                    cur_w_word     <= reg_loop_up_w;
                                    cur_row        <= 16'd0;
                                    cur_chunk      <= 4'd0;
                                    row_acc        <= 24'sd0;
                                end else begin
                                    fsm       <= ST_IDLE;
                                    stat_busy <= 1'b0;
                                    stat_done <= 1'b1;
                                end
                            end else begin
                                op_idx <= op_idx + 16'd1;
                                op_sub <= 4'd0;
                            end
                        end
                        default: op_sub <= 4'd0;
                    endcase
                end

                // Fused pipelined SwiGLU -> X_MEM (exact match to V3 formula, 125 MHz safe!)
                ST_SWIGLU: begin
                    case (op_sub)
                        4'd0: begin y_rd_idx <= op_idx; op_sub <= 4'd1; end
                        4'd1: begin op_sub <= 4'd2; end
                        4'd2: begin
                            sw_gate_r <= $signed(gate_rd_val);
                            sw_up_r   <= $signed(y_rd_val);
                            sw_sig_q  <= hsigmoid_q15($signed(gate_rd_val));
                            op_sub    <= 4'd3;
                        end
                        4'd3: begin
                            sw_gl_r <= sw_g_lo * sw_sig_q;
                            sw_gh_r <= sw_g_hi * sw_sig_q;
                            op_sub  <= 4'd4;
                        end
                        4'd4: begin
                            sw_silu_r <= ($signed({{14{sw_gl_r[33]}}, sw_gl_r}) +
                                         ($signed({{16{sw_gh_r[31]}}, sw_gh_r}) <<< 16)) >>> 15;
                            op_sub    <= 4'd5;
                        end
                        4'd5: begin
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
                            if (op_idx[1:0] == 2'd3 || op_idx == run_rows - 16'd1) begin
                                op_sub <= 4'd10;
                            end else begin
                                op_idx <= op_idx + 16'd1;
                                op_sub <= 4'd0;
                            end
                        end
                        4'd10: begin
                            pl_x_wr_en    <= 1'b1;
                            pl_x_wr_chunk <= op_idx[9:7];
                            pl_x_wr_word  <= op_idx[6:2];
                            pl_x_wr_data  <= {
                                (op_idx[1:0] == 2'd3) ? sw_byte_buf[3] : 8'd0,
                                (op_idx[1:0] >= 2'd2) ? sw_byte_buf[2] : 8'd0,
                                (op_idx[1:0] >= 2'd1) ? sw_byte_buf[1] : 8'd0,
                                sw_byte_buf[0]
                            };
                            if (op_idx == run_rows - 16'd1) begin
                                if (run_loop_mode) begin
                                    fsm            <= ST_GEMV;
                                    loop_phase     <= LOOP_DOWN;
                                    run_w_base     <= reg_loop_down_w;
                                    run_s_base     <= reg_loop_down_s;
                                    run_rows       <= 16'd256;
                                    run_chunks     <= 4'd6;
                                    issue_active   <= 1'b1;
                                    cur_w_word     <= reg_loop_down_w;
                                    cur_row        <= 16'd0;
                                    cur_chunk      <= 4'd0;
                                    row_acc        <= 24'sd0;
                                end else begin
                                    fsm       <= ST_IDLE;
                                    stat_busy <= 1'b0;
                                    stat_done <= 1'b1;
                                end
                            end else begin
                                op_idx <= op_idx + 16'd1;
                                op_sub <= 4'd0;
                            end
                        end
                        default: op_sub <= 4'd0;
                    endcase
                end

                // Pack Down(256) Y_BRAM -> clamp_s8(y >>> loop_res_shf) -> X_MEM[0..255]
                ST_PACK_X: begin
                    case (op_sub)
                        4'd0: begin y_rd_idx <= op_idx; op_sub <= 4'd1; end
                        4'd1: begin op_sub <= 4'd2; end
                        4'd2: begin
                            sw_byte_buf[op_idx[1:0]] <= clamp_s8($signed({{32{y_rd_val[31]}}, y_rd_val}) >>> run_loop_res_shf);
                            if (op_idx[1:0] == 2'd3 || op_idx == run_rows - 16'd1) begin
                                op_sub <= 4'd3;
                            end else begin
                                op_idx <= op_idx + 16'd1;
                                op_sub <= 4'd0;
                            end
                        end
                        4'd3: begin
                            pl_x_wr_en    <= 1'b1;
                            pl_x_wr_chunk <= op_idx[9:7];
                            pl_x_wr_word  <= op_idx[6:2];
                            pl_x_wr_data  <= {
                                (op_idx[1:0] == 2'd3) ? sw_byte_buf[3] : 8'd0,
                                (op_idx[1:0] >= 2'd2) ? sw_byte_buf[2] : 8'd0,
                                (op_idx[1:0] >= 2'd1) ? sw_byte_buf[1] : 8'd0,
                                sw_byte_buf[0]
                            };
                            if (op_idx == run_rows - 16'd1) begin
                                if ((loop_iter + 8'd1) < run_loops) begin
                                    loop_iter      <= loop_iter + 8'd1;
                                    loop_phase     <= LOOP_GATE;
                                    fsm            <= ST_GEMV;
                                    run_w_base     <= reg_loop_gate_w;
                                    run_s_base     <= reg_loop_gate_s;
                                    run_rows       <= 16'd768;
                                    run_chunks     <= 4'd2;
                                    issue_active   <= 1'b1;
                                    cur_w_word     <= reg_loop_gate_w;
                                    cur_row        <= 16'd0;
                                    cur_chunk      <= 4'd0;
                                    row_acc        <= 24'sd0;
                                end else if (run_wb_en) begin
                                    fsm          <= ST_WB;
                                    wb_awaddr    <= run_y_base;
                                    wb_beats_rem <= wb_total_beats;
                                    wb_sub       <= 3'd0;
                                    y_rd_idx     <= 16'd0;
                                end else begin
                                    fsm       <= ST_IDLE;
                                    stat_busy <= 1'b0;
                                    stat_done <= 1'b1;
                                end
                            end else begin
                                op_idx <= op_idx + 16'd1;
                                op_sub <= 4'd0;
                            end
                        end
                        default: op_sub <= 4'd0;
                    endcase
                end

                // Writeback DMA: packs 2 x int32 per 64-bit beat -> S_AXI_HP0
                ST_WB: begin
                    case (wb_sub)
                        3'd0: begin
                            if (wb_beats_rem == 16'd0) begin
                                fsm          <= ST_IDLE;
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
                            if (wb_awvalid && m_axi_awready) begin
                                wb_awvalid <= 1'b0;
                                wb_sub     <= 3'd2;
                            end
                        end
                        3'd2: wb_sub <= 3'd3; // BRAM read latency
                        3'd3: begin
                            wb_lo_word <= y_rd_val;
                            y_rd_idx   <= y_rd_idx + 16'd1;
                            wb_sub     <= 3'd4;
                        end
                        3'd4: wb_sub <= 3'd5; // BRAM read latency
                        3'd5: begin
                            wb_wdata  <= { (y_rd_idx < run_rows) ? y_rd_val : 32'd0, wb_lo_word };
                            wb_wlast  <= (wb_beat_in_burst == wb_burst_len - 16'd1);
                            wb_wvalid <= 1'b1;
                            y_rd_idx  <= y_rd_idx + 16'd1;
                            wb_sub    <= 3'd6;
                        end
                        3'd6: begin
                            if (wb_wvalid && m_axi_wready) begin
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
                            if (wb_bready && m_axi_bvalid) begin
                                wb_bready    <= 1'b0;
                                if (m_axi_bresp != 2'b00) wb_err <= 1'b1;
                                wb_awaddr    <= wb_awaddr + {13'd0, wb_burst_len, 3'd0};
                                wb_beats_rem <= wb_beats_rem - wb_burst_len;
                                wb_sub       <= 3'd0;
                            end
                        end
                    endcase
                end

                default: fsm <= ST_IDLE;
            endcase
        end
    end

endmodule
