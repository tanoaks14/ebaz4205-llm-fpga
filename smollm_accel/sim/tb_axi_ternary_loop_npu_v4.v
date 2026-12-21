`timescale 1ns / 1ps
module tb_axi_ternary_loop_npu_v4;
    // Full shared block layout inside W_BRAM (6,144 words x 256b = 24,576 x 64b beats = 192 KiB):
    //   Q:    word    0.. 511 (256x256, 2 chunks), scale    0.. 255
    //   K:    word  512.. 767 (128x256, 2 chunks), scale  256.. 383
    //   V:    word  768..1023 (128x256, 2 chunks), scale  384.. 511
    //   O:    word 1024..1535 (256x256, 2 chunks), scale  512.. 767
    //   Gate: word 1536..3071 (768x256, 2 chunks), scale  768..1535
    //   Up:   word 3072..4607 (768x256, 2 chunks), scale 1536..2303
    //   Down: word 4608..6143 (256x768, 6 chunks), scale 2304..2559
    localparam integer TOTAL_WORDS = 6144;
    localparam integer TOTAL_WBEATS = TOTAL_WORDS * 4; // 24576
    localparam integer TOTAL_SCALES = 2560;
    localparam integer TOTAL_SBEATS = TOTAL_SCALES / 4; // 640

    localparam [31:0] DDR_W_BASE = 32'h0A00_0000;
    localparam [31:0] DDR_S_BASE = 32'h0A04_0000; // beat offset 32768
    localparam [31:0] DDR_Y_BASE = 32'h0A05_0000; // beat offset 40960

    localparam integer SHIFT      = 6;
    localparam integer SW_SHF     = 10;
    localparam integer RES_SHF    = 8;

    reg aclk = 0, aresetn = 0;
    always #4 aclk = ~aclk; // 125 MHz

    reg  [15:0] s_axi_awaddr=0, s_axi_araddr=0;
    reg  [2:0]  s_axi_awprot=0, s_axi_arprot=0;
    reg         s_axi_awvalid=0, s_axi_wvalid=0, s_axi_bready=0, s_axi_arvalid=0, s_axi_rready=0;
    reg  [31:0] s_axi_wdata=0;
    reg  [3:0]  s_axi_wstrb=4'hF;
    wire        s_axi_awready, s_axi_wready, s_axi_bvalid, s_axi_arready, s_axi_rvalid;
    wire [1:0]  s_axi_bresp, s_axi_rresp;
    wire [31:0] s_axi_rdata;

    wire [31:0] m_araddr, m_awaddr;
    wire [7:0]  m_arlen, m_awlen;
    wire [2:0]  m_arsize, m_arprot, m_awsize, m_awprot;
    wire [1:0]  m_arburst, m_awburst;
    wire [0:0]  m_arlock, m_awlock;
    wire [3:0]  m_arcache, m_arqos, m_awcache, m_awqos;
    wire        m_arvalid, m_rready, m_awvalid, m_wvalid, m_wlast, m_bready;
    wire [63:0] m_wdata;
    wire [7:0]  m_wstrb;
    wire        m_arready, m_awready, m_wready;
    reg         m_rvalid=0, m_rlast=0, m_bvalid=0;
    reg  [63:0] m_rdata=0;
    reg  [1:0]  m_rresp=0, m_bresp=0;

    axi_ternary_loop_npu_v4 dut (
        .aclk(aclk), .aresetn(aresetn),
        .s_axi_awaddr(s_axi_awaddr), .s_axi_awprot(s_axi_awprot),
        .s_axi_awvalid(s_axi_awvalid), .s_axi_awready(s_axi_awready),
        .s_axi_wdata(s_axi_wdata), .s_axi_wstrb(s_axi_wstrb),
        .s_axi_wvalid(s_axi_wvalid), .s_axi_wready(s_axi_wready),
        .s_axi_bresp(s_axi_bresp), .s_axi_bvalid(s_axi_bvalid), .s_axi_bready(s_axi_bready),
        .s_axi_araddr(s_axi_araddr), .s_axi_arprot(s_axi_arprot),
        .s_axi_arvalid(s_axi_arvalid), .s_axi_arready(s_axi_arready),
        .s_axi_rdata(s_axi_rdata), .s_axi_rresp(s_axi_rresp),
        .s_axi_rvalid(s_axi_rvalid), .s_axi_rready(s_axi_rready),
        .m_axi_araddr(m_araddr), .m_axi_arlen(m_arlen), .m_axi_arsize(m_arsize),
        .m_axi_arburst(m_arburst), .m_axi_arlock(m_arlock), .m_axi_arcache(m_arcache),
        .m_axi_arprot(m_arprot), .m_axi_arqos(m_arqos), .m_axi_arvalid(m_arvalid),
        .m_axi_arready(m_arready), .m_axi_rdata(m_rdata), .m_axi_rresp(m_rresp),
        .m_axi_rlast(m_rlast), .m_axi_rvalid(m_rvalid), .m_axi_rready(m_rready),
        .m_axi_awaddr(m_awaddr), .m_axi_awlen(m_awlen), .m_axi_awsize(m_awsize),
        .m_axi_awburst(m_awburst), .m_axi_awlock(m_awlock), .m_axi_awcache(m_awcache),
        .m_axi_awprot(m_awprot), .m_axi_awqos(m_awqos), .m_axi_awvalid(m_awvalid),
        .m_axi_awready(m_awready), .m_axi_wdata(m_wdata), .m_axi_wstrb(m_wstrb),
        .m_axi_wlast(m_wlast), .m_axi_wvalid(m_wvalid), .m_axi_wready(m_wready),
        .m_axi_bresp(m_bresp), .m_axi_bvalid(m_bvalid), .m_axi_bready(m_bready)
    );

    // Flat behavioral DDR3 (65536 x 64b = 512 KiB starting at 0x0A00_0000)
    reg [63:0] ddr [0:65535];
    reg r_act=0, w_act=0;
    reg [15:0] r_idx=0, w_idx=0;
    reg [7:0]  r_rem=0;
    integer ar_count = 0;
    assign m_arready = !r_act;
    assign m_awready = !w_act;
    assign m_wready  = w_act;

    always @(posedge aclk) begin
        if (!aresetn) begin r_act<=0; m_rvalid<=0; m_rlast<=0; end
        else if (m_arvalid && m_arready) begin
            ar_count <= ar_count + 1;
            r_act<=1; r_idx<=(m_araddr-DDR_W_BASE)>>3; r_rem<=m_arlen;
            m_rvalid<=1; m_rdata<=ddr[(m_araddr-DDR_W_BASE)>>3]; m_rlast<=(m_arlen==0);
        end else if (r_act && m_rvalid && m_rready) begin
            if (r_rem==0) begin r_act<=0; m_rvalid<=0; m_rlast<=0; end
            else begin r_idx<=r_idx+1; r_rem<=r_rem-1; m_rdata<=ddr[r_idx+1]; m_rlast<=(r_rem==1); end
        end
    end

    always @(posedge aclk) begin
        if (!aresetn) begin w_act<=0; m_bvalid<=0; end
        else begin
            if (m_awvalid && m_awready) begin w_act<=1; w_idx<=(m_awaddr-DDR_W_BASE)>>3; end
            if (w_act && m_wvalid && m_wready) begin
                ddr[w_idx] <= m_wdata;
                w_idx <= w_idx + 1;
                if (m_wlast) begin w_act<=0; m_bvalid<=1; end
            end
            if (m_bvalid && m_bready) m_bvalid <= 0;
        end
    end

    task aw(input [15:0] a, input [31:0] d);
        begin @(posedge aclk); s_axi_awaddr<=a; s_axi_awvalid<=1; s_axi_wdata<=d; s_axi_wvalid<=1; s_axi_bready<=1;
        while (!(s_axi_awready && s_axi_wready)) @(posedge aclk); @(posedge aclk); s_axi_awvalid<=0; s_axi_wvalid<=0;
        while (!s_axi_bvalid) @(posedge aclk); @(posedge aclk); s_axi_bready<=0; end
    endtask

    task ar(input [15:0] a, output [31:0] d);
        begin @(posedge aclk); s_axi_araddr<=a; s_axi_arvalid<=1; s_axi_rready<=1;
        while (!s_axi_arready) @(posedge aclk); @(posedge aclk);
        s_axi_arvalid<=0; s_axi_araddr<=16'h8FFC; // simulate SmartConnect advancing addr!
        while (!s_axi_rvalid) @(posedge aclk); d=s_axi_rdata; @(posedge aclk); s_axi_rready<=0; end
    endtask

    // Behavioral golden helpers
    reg signed [7:0]  x_ref [0:1023];
    reg signed [15:0] s_ref [0:TOTAL_SCALES-1];
    reg signed [31:0] y_gate[0:767], y_up[0:767], y_down[0:255], y_q[0:255];

    function signed [31:0] tern_dot_word(input integer w_word_idx, input integer x_chunk_idx);
        integer q, k, base;
        reg [63:0] b64;
        reg [1:0]  wc;
        reg signed [31:0] acc;
        begin
            acc = 0;
            for (q = 0; q < 4; q = q + 1) begin
                b64 = ddr[w_word_idx * 4 + q];
                for (k = 0; k < 32; k = k + 1) begin
                    wc = b64[k*2 +: 2];
                    base = x_chunk_idx * 128 + q * 32 + k;
                    if (wc == 2'b01)      acc = acc + $signed(x_ref[base]);
                    else if (wc == 2'b11) acc = acc - $signed(x_ref[base]);
                end
            end
            tern_dot_word = acc;
        end
    endfunction

    task golden_gemv(input integer wb, input integer sb, input integer M, input integer chunks, input integer is_target);
        integer r, c;
        reg signed [23:0] dot;
        reg signed [39:0] prod;
        begin
            for (r = 0; r < M; r = r + 1) begin
                dot = 0;
                for (c = 0; c < chunks; c = c + 1)
                    dot = dot + tern_dot_word(wb + r * chunks + c, c);
                prod = $signed(dot) * $signed(s_ref[sb + r]);
                if (is_target == 0)      y_q[r]    = prod >>> SHIFT;
                else if (is_target == 1) y_gate[r] = prod >>> SHIFT;
                else if (is_target == 2) y_up[r]   = prod >>> SHIFT;
                else                     y_down[r] = prod >>> SHIFT;
            end
        end
    endtask

    function signed [7:0] ref_swiglu_b(input signed [31:0] g, input signed [31:0] u);
        reg signed [31:0] t, silu_e;
        reg signed [15:0] sig_e;
        reg signed [63:0] prod_e, sh_e;
        begin
            t = 32'sd16384 + (g <<< 4);
            if (t < 0) sig_e = 16'sd0;
            else if (t > 32767) sig_e = 16'sd32767;
            else sig_e = t[15:0];
            silu_e = (g * $signed(sig_e)) >>> 15;
            prod_e = $signed(silu_e) * u;
            sh_e   = prod_e >>> SW_SHF;
            if (sh_e > 64'sd127) ref_swiglu_b = 8'sd127;
            else if (sh_e < -64'sd128) ref_swiglu_b = -8'sd128;
            else ref_swiglu_b = sh_e[7:0];
        end
    endfunction

    function signed [7:0] ref_clamp_b(input signed [31:0] y);
        reg signed [63:0] sh;
        begin
            sh = $signed({{32{y[31]}}, y}) >>> RES_SHF;
            if (sh > 64'sd127) ref_clamp_b = 8'sd127;
            else if (sh < -64'sd128) ref_clamp_b = -8'sd128;
            else ref_clamp_b = sh[7:0];
        end
    endfunction

    integer i, j, r, lp, seed, errs, ar_before;
    reg [63:0] bw;
    reg [31:0] rd, cyc, macs;
    reg signed [7:0] x_init [0:1023];

    initial begin
        seed = 32'h4444_0400;
        // Fill all 24,576 weight beats (all 3 BRAM banks: 0..6143 words!)
        for (i = 0; i < TOTAL_WBEATS; i = i + 1) begin
            bw = 64'd0;
            for (j = 0; j < 32; j = j + 1) begin
                case ($random(seed) & 3)
                    0: bw[j*2 +: 2] = 2'b01; // +1
                    1: bw[j*2 +: 2] = 2'b11; // -1
                    default: bw[j*2 +: 2] = 2'b00; // 0
                endcase
            end
            ddr[i] = bw;
        end
        // Fill all 2,560 int16 scales
        for (i = 0; i < TOTAL_SCALES; i = i + 1) begin
            s_ref[i] = ($random(seed) % 200) - 100;
            if (s_ref[i] == 0) s_ref[i] = 17;
        end
        for (i = 0; i < TOTAL_SBEATS; i = i + 1) begin
            ddr[32768 + i] = {s_ref[i*4+3], s_ref[i*4+2], s_ref[i*4+1], s_ref[i*4+0]};
        end
        // Fill X_MEM
        for (i = 0; i < 1024; i = i + 1) begin
            x_ref[i]  = ($random(seed) % 120) - 60;
            x_init[i] = x_ref[i];
        end

        repeat(10) @(posedge aclk); aresetn = 1; repeat(5) @(posedge aclk);

        // 1. VERSION check
        ar(16'h001C, rd);
        $display("TEST 1 VERSION = 0x%08x (expect 0x54340400)", rd);
        if (rd !== 32'h5434_0400) $fatal(1);

        // 2. Load ALL 6,144 words across banks 0, 1, 2 + ALL 2,560 scales via HP0 DMA
        aw(16'h0008, DDR_W_BASE);
        aw(16'h000C, TOTAL_WBEATS);
        aw(16'h0010, 0);
        aw(16'h0000, 32'h05); // START | CMD_LOAD_W(1)
        rd = 0; while ((rd & 2) == 0) ar(16'h0004, rd);
        ar(16'h0030, cyc);
        $display("TEST 2a LOAD_W (%0d beats = 192 KiB across 3 banks): cycles=%0d status=0x%x", TOTAL_WBEATS, cyc, rd);
        if (rd & 4) $fatal(1);

        aw(16'h0008, DDR_S_BASE);
        aw(16'h000C, TOTAL_SBEATS);
        aw(16'h0014, 0);
        aw(16'h0000, 32'h09); // START | CMD_LOAD_S(2)
        rd = 0; while ((rd & 2) == 0) ar(16'h0004, rd);
        ar(16'h0030, cyc);
        $display("TEST 2b LOAD_S (%0d beats = 2560 scales): cycles=%0d status=0x%x", TOTAL_SBEATS, cyc, rd);
        if (rd & 4) $fatal(1);

        // Load X_MEM[0..1023]
        for (i = 0; i < 1024; i = i + 4)
            aw(16'h4000 + i, {x_ref[i+3], x_ref[i+2], x_ref[i+1], x_ref[i]});

        // 3a. CMD_GEMV Q-style (M=32, K=256 / 2 chunks, bank 0) + WB DMA + Y_BRAM readback
        golden_gemv(0, 0, 32, 2, 0);
        aw(16'h0010, 0); aw(16'h0014, 0); aw(16'h0018, 32); aw(16'h0020, 2); aw(16'h0024, SHIFT);
        aw(16'h0028, DDR_Y_BASE);
        aw(16'h0000, 32'h11); // START | CMD_GEMV(0) | WB_EN
        rd = 0; while ((rd & 2) == 0) ar(16'h0004, rd);
        ar(16'h0030, cyc); ar(16'h0054, macs);
        errs = 0;
        for (r = 0; r < 32; r = r + 1) begin
            ar(16'h8000 + r*4, rd);
            if ($signed(rd) !== y_q[r]) begin $display("GEMV Q YBRAM r=%0d got=%0d exp=%0d", r, $signed(rd), y_q[r]); errs = errs + 1; end
        end
        for (r = 0; r < 32; r = r + 2) begin
            if ($signed(ddr[40960 + r/2][31:0]) !== y_q[r] || $signed(ddr[40960 + r/2][63:32]) !== y_q[r+1]) begin
                $display("GEMV Q WB r=%0d mismatch", r); errs = errs + 1;
            end
        end
        $display("TEST 3a GEMV (M=32 K=256, bank 0, +WB): cycles=%0d macs=%0d errs=%0d", cyc, macs, errs);
        if (errs) $fatal(1);

        // 3b. CMD_GEMV Down-style (M=16, K=768 / 6 chunks, bank 2!)
        golden_gemv(4608, 2304, 16, 6, 3);
        aw(16'h0010, 4608); aw(16'h0014, 2304); aw(16'h0018, 16); aw(16'h0020, 6);
        aw(16'h0000, 32'h11); // START | CMD_GEMV(0) | WB_EN
        rd = 0; while ((rd & 2) == 0) ar(16'h0004, rd);
        ar(16'h0030, cyc); ar(16'h0054, macs);
        errs = 0;
        for (r = 0; r < 16; r = r + 1) begin
            ar(16'h8000 + r*4, rd);
            if ($signed(rd) !== y_down[r]) begin $display("GEMV DOWN YBRAM r=%0d got=%0d exp=%0d", r, $signed(rd), y_down[r]); errs = errs + 1; end
        end
        $display("TEST 3b GEMV (M=16 K=768, bank 2, +WB): cycles=%0d macs=%0d errs=%0d", cyc, macs, errs);
        if (errs) $fatal(1);

        // 4. Fused Gate -> Up+SwiGLU -> Down (manual sequence)
        golden_gemv(1536, 768, 768, 2, 1);
        golden_gemv(3072, 1536, 768, 2, 2);
        for (i = 0; i < 768; i = i + 1) x_ref[i] = ref_swiglu_b(y_gate[i], y_up[i]);
        golden_gemv(4608, 2304, 256, 6, 3);

        aw(16'h002C, SW_SHF);
        // Gate + SAVE_GATE
        aw(16'h0010, 1536); aw(16'h0014, 768); aw(16'h0018, 768); aw(16'h0020, 2);
        aw(16'h0000, 32'h21); // START | SAVE_GATE
        rd = 0; while ((rd & 2) == 0) ar(16'h0004, rd);
        // Up + DO_SWIGLU
        aw(16'h0010, 3072); aw(16'h0014, 1536); aw(16'h0018, 768); aw(16'h0020, 2);
        aw(16'h0000, 32'h41); // START | DO_SWIGLU
        rd = 0; while ((rd & 2) == 0) ar(16'h0004, rd);
        // Down + WB
        aw(16'h0010, 4608); aw(16'h0014, 2304); aw(16'h0018, 256); aw(16'h0020, 6);
        aw(16'h0000, 32'h11); // START | WB_EN
        rd = 0; while ((rd & 2) == 0) ar(16'h0004, rd);
        errs = 0;
        for (r = 0; r < 256; r = r + 1) begin
            ar(16'h8000 + r*4, rd);
            if ($signed(rd) !== y_down[r]) begin
                if (errs < 8) $display("FUSED r=%0d got=%0d exp=%0d", r, $signed(rd), y_down[r]);
                errs = errs + 1;
            end
        end
        $display("TEST 4 FUSED (Gate->Up+SwiGLU->Down): errs=%0d/256", errs);
        if (errs) $fatal(1);

        // 5. Autonomous CMD_LOOP_FFN (L=4 loops, ZERO DDR3 AR reads during loops!)
        for (i = 0; i < 1024; i = i + 1) begin
            x_ref[i] = x_init[i];
        end
        for (i = 0; i < 1024; i = i + 4)
            aw(16'h4000 + i, {x_ref[i+3], x_ref[i+2], x_ref[i+1], x_ref[i]});

        for (lp = 0; lp < 4; lp = lp + 1) begin
            golden_gemv(1536, 768, 768, 2, 1);
            golden_gemv(3072, 1536, 768, 2, 2);
            for (i = 0; i < 768; i = i + 1) x_ref[i] = ref_swiglu_b(y_gate[i], y_up[i]);
            golden_gemv(4608, 2304, 256, 6, 3);
            for (i = 0; i < 256; i = i + 1) x_ref[i] = ref_clamp_b(y_down[i]);
        end

        aw(16'h0034, 4);    // LOOPS = 4
        aw(16'h0038, 1536); // Gate W
        aw(16'h003C, 3072); // Up W
        aw(16'h0040, 4608); // Down W
        aw(16'h0044, 768);  // Gate S
        aw(16'h0048, 1536); // Up S
        aw(16'h004C, 2304); // Down S
        aw(16'h0050, RES_SHF);
        aw(16'h0028, DDR_Y_BASE);

        ar_before = ar_count;
        aw(16'h0000, 32'h1D); // START | CMD_LOOP_FFN(3) | WB_EN
        rd = 0; while ((rd & 2) == 0) ar(16'h0004, rd);
        ar(16'h0030, cyc);

        errs = 0;
        for (r = 0; r < 256; r = r + 1) begin
            ar(16'h8000 + r*4, rd);
            if ($signed(rd) !== y_down[r]) begin
                if (errs < 8) $display("LOOP YBRAM r=%0d got=%0d exp=%0d", r, $signed(rd), y_down[r]);
                errs = errs + 1;
            end
        end
        for (r = 0; r < 256; r = r + 2) begin
            if ($signed(ddr[40960 + r/2][31:0]) !== y_down[r] || $signed(ddr[40960 + r/2][63:32]) !== y_down[r+1]) begin
                if (errs < 8) $display("LOOP WB r=%0d mismatch", r);
                errs = errs + 1;
            end
        end
        $display("TEST 5 LOOP_FFN (L=4): cycles=%0d DDR_ARs=%0d (expect 0!) errs=%0d/256",
                 cyc, ar_count - ar_before, errs);
        if (errs != 0 || (ar_count - ar_before) != 0) $fatal(1);

        $display("PASS V4: ALL BRAM-RESIDENT TERNARY + FUSED SWIGLU + LOOP_FFN TESTS PASSED!");
        $finish;
    end
endmodule
