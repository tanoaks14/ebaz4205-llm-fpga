`timescale 1ns / 1ps
module tb_axi_q4_npu_v3;
    localparam integer M = 16;          // even split: 8 rows HP0 + 8 rows HP1
    localparam integer G = 2;           // K = 128
    localparam integer K = G * 64;
    localparam integer SHIFT = 6;
    localparam integer SW_SHF = 10;
    localparam integer TOTAL_BEATS = M * G * 5;
    localparam [31:0]  W_GATE_BASE = 32'h0A00_0000;
    localparam [31:0]  W_UP_BASE   = 32'h0A00_1000;
    localparam [31:0]  Y_WB_BASE   = 32'h0A00_2000;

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

    wire [31:0] m0_araddr, m1_araddr, m0_awaddr;
    wire [7:0]  m0_arlen, m1_arlen, m0_awlen;
    wire [2:0]  m0_arsize, m1_arsize, m0_arprot, m1_arprot, m0_awsize, m0_awprot;
    wire [1:0]  m0_arburst, m1_arburst, m0_awburst;
    wire [0:0]  m0_arlock, m1_arlock, m0_awlock;
    wire [3:0]  m0_arcache, m1_arcache, m0_arqos, m1_arqos, m0_awcache, m0_awqos;
    wire        m0_arvalid, m1_arvalid, m0_rready, m1_rready, m0_awvalid, m0_wvalid, m0_wlast, m0_bready;
    wire [63:0] m0_wdata;
    wire [7:0]  m0_wstrb;
    wire        m0_arready, m1_arready, m0_awready, m0_wready;
    reg         m0_rvalid=0, m1_rvalid=0, m0_rlast=0, m1_rlast=0, m0_bvalid=0;
    reg  [63:0] m0_rdata=0, m1_rdata=0;
    reg  [1:0]  m0_rresp=0, m1_rresp=0, m0_bresp=0;

    axi_q4_npu_v3 dut (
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
        .m_axi0_araddr(m0_araddr), .m_axi0_arlen(m0_arlen), .m_axi0_arsize(m0_arsize),
        .m_axi0_arburst(m0_arburst), .m_axi0_arlock(m0_arlock), .m_axi0_arcache(m0_arcache),
        .m_axi0_arprot(m0_arprot), .m_axi0_arqos(m0_arqos), .m_axi0_arvalid(m0_arvalid),
        .m_axi0_arready(m0_arready), .m_axi0_rdata(m0_rdata), .m_axi0_rresp(m0_rresp),
        .m_axi0_rlast(m0_rlast), .m_axi0_rvalid(m0_rvalid), .m_axi0_rready(m0_rready),
        .m_axi0_awaddr(m0_awaddr), .m_axi0_awlen(m0_awlen), .m_axi0_awsize(m0_awsize),
        .m_axi0_awburst(m0_awburst), .m_axi0_awlock(m0_awlock), .m_axi0_awcache(m0_awcache),
        .m_axi0_awprot(m0_awprot), .m_axi0_awqos(m0_awqos), .m_axi0_awvalid(m0_awvalid),
        .m_axi0_awready(m0_awready), .m_axi0_wdata(m0_wdata), .m_axi0_wstrb(m0_wstrb),
        .m_axi0_wlast(m0_wlast), .m_axi0_wvalid(m0_wvalid), .m_axi0_wready(m0_wready),
        .m_axi0_bresp(m0_bresp), .m_axi0_bvalid(m0_bvalid), .m_axi0_bready(m0_bready),
        .m_axi1_araddr(m1_araddr), .m_axi1_arlen(m1_arlen), .m_axi1_arsize(m1_arsize),
        .m_axi1_arburst(m1_arburst), .m_axi1_arlock(m1_arlock), .m_axi1_arcache(m1_arcache),
        .m_axi1_arprot(m1_arprot), .m_axi1_arqos(m1_arqos), .m_axi1_arvalid(m1_arvalid),
        .m_axi1_arready(m1_arready), .m_axi1_rdata(m1_rdata), .m_axi1_rresp(m1_rresp),
        .m_axi1_rlast(m1_rlast), .m_axi1_rvalid(m1_rvalid), .m_axi1_rready(m1_rready)
    );

    // Unified flat behavioral DDR3 (2048 x 64b = 16KB starting at 0x0A00_0000)
    reg [63:0] ddr [0:2047];
    reg r0_act=0, r1_act=0, w0_act=0;
    reg [10:0] r0_idx=0, r1_idx=0, w0_idx=0;
    reg [7:0]  r0_rem=0, r1_rem=0;
    assign m0_arready = !r0_act;
    assign m1_arready = !r1_act;
    assign m0_awready = !w0_act;
    assign m0_wready  = w0_act;

    always @(posedge aclk) begin
        if (!aresetn) begin r0_act<=0; m0_rvalid<=0; m0_rlast<=0; end
        else if (m0_arvalid && m0_arready) begin
            r0_act<=1; r0_idx<=(m0_araddr-W_GATE_BASE)>>3; r0_rem<=m0_arlen;
            m0_rvalid<=1; m0_rdata<=ddr[(m0_araddr-W_GATE_BASE)>>3]; m0_rlast<=(m0_arlen==0);
        end else if (r0_act && m0_rvalid && m0_rready) begin
            if (r0_rem==0) begin r0_act<=0; m0_rvalid<=0; m0_rlast<=0; end
            else begin r0_idx<=r0_idx+1; r0_rem<=r0_rem-1; m0_rdata<=ddr[r0_idx+1]; m0_rlast<=(r0_rem==1); end
        end
    end

    always @(posedge aclk) begin
        if (!aresetn) begin r1_act<=0; m1_rvalid<=0; m1_rlast<=0; end
        else if (m1_arvalid && m1_arready) begin
            r1_act<=1; r1_idx<=(m1_araddr-W_GATE_BASE)>>3; r1_rem<=m1_arlen;
            m1_rvalid<=1; m1_rdata<=ddr[(m1_araddr-W_GATE_BASE)>>3]; m1_rlast<=(m1_arlen==0);
        end else if (r1_act && m1_rvalid && m1_rready) begin
            if (r1_rem==0) begin r1_act<=0; m1_rvalid<=0; m1_rlast<=0; end
            else begin r1_idx<=r1_idx+1; r1_rem<=r1_rem-1; m1_rdata<=ddr[r1_idx+1]; m1_rlast<=(r1_rem==1); end
        end
    end

    always @(posedge aclk) begin
        if (!aresetn) begin w0_act<=0; m0_bvalid<=0; end
        else begin
            if (m0_awvalid && m0_awready) begin w0_act<=1; w0_idx<=(m0_awaddr-W_GATE_BASE)>>3; end
            if (w0_act && m0_wvalid && m0_wready) begin
                ddr[w0_idx] <= m0_wdata;
                w0_idx <= w0_idx + 1;
                if (m0_wlast) begin w0_act<=0; m0_bvalid<=1; end
            end
            if (m0_bvalid && m0_bready) m0_bvalid <= 0;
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
        s_axi_arvalid<=0; s_axi_araddr<=16'h8004; // simulate SmartConnect advancing addr!
        while (!s_axi_rvalid) @(posedge aclk); d=s_axi_rdata; @(posedge aclk); s_axi_rready<=0; end
    endtask

    integer r, g, b, i, idx, seed, errs;
    reg signed [7:0] x[0:K-1];
    reg signed [31:0] exp_g[0:M-1], exp_u[0:M-1], sc, gd;
    reg signed [63:0] rs;
    reg [63:0] wb;
    reg [31:0] rd, cyc_1p, cyc_2p, cyc_wb;

    initial begin
        seed = 32'h3030_3030;
        for (i=0;i<K;i=i+1) x[i] = ($random(seed) & 8'hFF);

        // Fill gate weights at 0x0A00_0000
        idx = 0;
        for (r=0;r<M;r=r+1) begin
            rs = 0;
            for (g=0;g<G;g=g+1) begin
                sc = (($random(seed) % 501) - 250); if (sc==0) sc=11;
                ddr[idx] = {32'd0, sc}; idx=idx+1; gd=0;
                for (b=0;b<4;b=b+1) begin
                    wb=0;
                    for (i=0;i<16;i=i+1) begin wb[i*4+:4]=($random(seed)&4'hF); gd=gd+$signed(wb[i*4+:4])*$signed(x[g*64+b*16+i]); end
                    ddr[idx]=wb; idx=idx+1;
                end
                rs = rs + $signed(gd)*$signed(sc);
            end
            exp_g[r] = rs >>> SHIFT;
        end
        // Fill up weights at 0x0A00_1000 (beat offset 512)
        idx = 512;
        for (r=0;r<M;r=r+1) begin
            rs = 0;
            for (g=0;g<G;g=g+1) begin
                sc = (($random(seed) % 501) - 250); if (sc==0) sc=13;
                ddr[idx] = {32'd0, sc}; idx=idx+1; gd=0;
                for (b=0;b<4;b=b+1) begin
                    wb=0;
                    for (i=0;i<16;i=i+1) begin wb[i*4+:4]=($random(seed)&4'hF); gd=gd+$signed(wb[i*4+:4])*$signed(x[g*64+b*16+i]); end
                    ddr[idx]=wb; idx=idx+1;
                end
                rs = rs + $signed(gd)*$signed(sc);
            end
            exp_u[r] = rs >>> SHIFT;
        end

        repeat(10) @(posedge aclk); aresetn=1; repeat(5) @(posedge aclk);
        ar(16'h001C, rd);
        $display("VERSION = 0x%08x (expect 0x51340300)", rd);
        if (rd !== 32'h5134_0300) $fatal(1);

        for (i=0;i<K;i=i+4) aw(16'h4000+i, {x[i+3],x[i+2],x[i+1],x[i]});

        // TEST 1: Single-port (HP0 only)
        aw(16'h0008, W_GATE_BASE); aw(16'h000C, M); aw(16'h0010, G); aw(16'h0014, SHIFT);
        aw(16'h0000, 32'h01); // START (DUAL=0)
        rd=0; while ((rd&2)==0) ar(16'h0004, rd);
        ar(16'h0018, cyc_1p);
        errs=0;
        for (r=0;r<M;r=r+1) begin ar(16'h8000+r*4, rd); if ($signed(rd)!==exp_g[r]) begin $display("1P MISMATCH r=%0d got=%0d exp=%0d", r, $signed(rd), exp_g[r]); errs=errs+1; end end
        $display("TEST 1 (1-PORT HP0): cycles=%0d errs=%0d", cyc_1p, errs);
        if (errs) $fatal(1);

        // TEST 2: Dual-port (HP0 + HP1) + Writeback DMA!
        aw(16'h0024, Y_WB_BASE);
        aw(16'h0000, 32'h0D); // START | DUAL_PORT | WB_EN
        rd=0; while ((rd&2)==0) ar(16'h0004, rd);
        ar(16'h0018, cyc_2p); ar(16'h0034, cyc_wb);
        errs=0;
        for (r=0;r<M;r=r+1) begin
            ar(16'h8000+r*4, rd);
            if ($signed(rd)!==exp_g[r]) begin $display("2P YBRAM MISMATCH r=%0d got=%0d exp=%0d", r, $signed(rd), exp_g[r]); errs=errs+1; end
        end
        // Verify Writeback DMA bytes in DDR3 at 0x0A00_2000 (beat offset 1024)!
        for (r=0;r<M;r=r+2) begin
            if ($signed(ddr[1024 + r/2][31:0]) !== exp_g[r] || $signed(ddr[1024 + r/2][63:32]) !== exp_g[r+1]) begin
                $display("WB DMA MISMATCH r=%0d: got={%0d,%0d} exp={%0d,%0d}", r, $signed(ddr[1024+r/2][63:32]), $signed(ddr[1024+r/2][31:0]), exp_g[r+1], exp_g[r]);
                errs=errs+1;
            end
        end
        $display("TEST 2 (DUAL-HP + WB DMA): cycles=%0d (wb=%0d) errs=%0d speedup=%.2fx", cyc_2p, cyc_wb, errs, (1.0*cyc_1p)/(cyc_2p - cyc_wb));
        if (errs) $fatal(1);

        // TEST 3: Fused SwiGLU (gate SAVE_GATE -> up DO_SWIGLU -> check completion)
        aw(16'h0028, SW_SHF);
        aw(16'h0008, W_GATE_BASE);
        aw(16'h0000, 32'h15); // START | DUAL_PORT | SAVE_GATE
        rd=0; while ((rd&2)==0) ar(16'h0004, rd);
        aw(16'h0008, W_UP_BASE);
        aw(16'h0000, 32'h25); // START | DUAL_PORT | DO_SWIGLU
        rd=0; while ((rd&2)==0) ar(16'h0004, rd);
        ar(16'h0018, rd);
        // Verify fused SwiGLU outputs written straight into X_BRAM!
        errs = 0;
        for (r=0;r<M;r=r+1) begin : chk_sw
            reg signed [31:0] t, silu_e;
            reg signed [15:0] sig_e;
            reg signed [63:0] prod_e, sh_e;
            reg signed [7:0]  exp_b, got_b;
            reg [31:0] w;
            t = 32'sd16384 + ($signed(exp_g[r]) <<< 4);
            if (t < 0) sig_e = 16'sd0;
            else if (t > 32767) sig_e = 16'sd32767;
            else sig_e = t[15:0];
            silu_e = ($signed(exp_g[r]) * $signed(sig_e)) >>> 15;
            prod_e = $signed(silu_e) * $signed(exp_u[r]);
            sh_e   = prod_e >>> SW_SHF;
            if (sh_e > 64'sd127) exp_b = 8'sd127;
            else if (sh_e < -64'sd128) exp_b = -8'sd128;
            else exp_b = sh_e[7:0];
            case (r[3:2])
                2'd0: w = dut.x0_bram0[r[11:4]];
                2'd1: w = dut.x0_bram1[r[11:4]];
                2'd2: w = dut.x0_bram2[r[11:4]];
                2'd3: w = dut.x0_bram3[r[11:4]];
            endcase
            got_b = $signed(w[r[1:0]*8 +: 8]);
            if (got_b !== exp_b) begin
                $display("SWIGLU MISMATCH r=%0d got=%0d exp=%0d (g=%0d u=%0d)", r, got_b, exp_b, exp_g[r], exp_u[r]);
                errs = errs + 1;
            end
        end
        $display("TEST 3 (FUSED SWIGLU): cycles=%0d errs=%0d (X_BRAM BIT-EXACT in PL!)", rd, errs);
        if (errs) $fatal(1);
        $display("PASS V3: ALL DUAL-HP + WB DMA + FUSED SWIGLU TESTS PASSED!");
        $finish;
    end
endmodule
