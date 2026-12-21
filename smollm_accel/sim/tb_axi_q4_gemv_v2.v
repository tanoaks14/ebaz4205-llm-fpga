`timescale 1ns / 1ps
module tb_axi_q4_gemv_v2;
    localparam integer NUM_ROWS = 11;
    localparam integer GROUPS   = 9;
    localparam integer K        = GROUPS * 64;
    localparam integer SHIFT    = 8;
    localparam [31:0]  W_BASE   = 32'h0A00_0F80;
    localparam integer TOTAL_BEATS = NUM_ROWS * GROUPS * 5;

    reg aclk = 0, aresetn = 0;
    always #4 aclk = ~aclk;

    reg  [15:0] s_axi_awaddr=0, s_axi_araddr=0;
    reg  [2:0]  s_axi_awprot=0, s_axi_arprot=0;
    reg         s_axi_awvalid=0, s_axi_wvalid=0, s_axi_bready=0, s_axi_arvalid=0, s_axi_rready=0;
    reg  [31:0] s_axi_wdata=0;
    reg  [3:0]  s_axi_wstrb=4'hF;
    wire        s_axi_awready, s_axi_wready, s_axi_bvalid, s_axi_arready, s_axi_rvalid;
    wire [1:0]  s_axi_bresp, s_axi_rresp;
    wire [31:0] s_axi_rdata;
    wire [31:0] m_axi_araddr;
    wire [7:0]  m_axi_arlen;
    wire [2:0]  m_axi_arsize, m_axi_arprot;
    wire [1:0]  m_axi_arburst;
    wire [0:0]  m_axi_arlock;
    wire [3:0]  m_axi_arcache, m_axi_arqos;
    wire        m_axi_arvalid, m_axi_rready, m_axi_arready;
    reg         m_axi_rvalid=0, m_axi_rlast=0;
    reg  [63:0] m_axi_rdata=0;
    reg  [1:0]  m_axi_rresp=0;

    axi_q4_gemv_top dut (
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
        .m_axi_araddr(m_axi_araddr), .m_axi_arlen(m_axi_arlen),
        .m_axi_arsize(m_axi_arsize), .m_axi_arburst(m_axi_arburst),
        .m_axi_arlock(m_axi_arlock), .m_axi_arcache(m_axi_arcache),
        .m_axi_arprot(m_axi_arprot), .m_axi_arqos(m_axi_arqos),
        .m_axi_arvalid(m_axi_arvalid), .m_axi_arready(m_axi_arready),
        .m_axi_rdata(m_axi_rdata), .m_axi_rresp(m_axi_rresp),
        .m_axi_rlast(m_axi_rlast), .m_axi_rvalid(m_axi_rvalid), .m_axi_rready(m_axi_rready)
    );

    reg [63:0] ddr_mem [0:TOTAL_BEATS-1];
    reg [31:0] arq_addr [0:3];
    reg [7:0]  arq_len  [0:3];
    reg [2:0]  arq_cnt = 0;
    reg [1:0]  arq_wr = 0, arq_rd = 0;
    assign     m_axi_arready = (arq_cnt < 3'd4);
    reg        rd_active = 0;
    reg [31:0] rd_idx = 0;
    reg [7:0]  rd_rem = 0;
    integer    ar_count = 0, boundary_errors = 0, max_q = 0;

    always @(posedge aclk) begin
        if (!aresetn) begin
            arq_cnt <= 0; arq_wr <= 0; arq_rd <= 0;
            rd_active <= 0; m_axi_rvalid <= 0; m_axi_rlast <= 0;
        end else begin
            if (m_axi_arvalid && m_axi_arready) begin
                if (((m_axi_araddr & 32'hFFF) + ((m_axi_arlen + 1) * 8)) > 4096) begin
                    $display("ERROR: 4KB boundary crossed! addr=0x%08x len=%0d", m_axi_araddr, m_axi_arlen);
                    boundary_errors = boundary_errors + 1;
                end
                arq_addr[arq_wr] <= m_axi_araddr;
                arq_len[arq_wr]  <= m_axi_arlen;
                arq_wr <= arq_wr + 2'd1;
                ar_count = ar_count + 1;
                if (arq_cnt + 1 > max_q) max_q = arq_cnt + 1;
            end
            if (m_axi_arvalid && m_axi_arready && !(!rd_active && arq_cnt > 0))
                arq_cnt <= arq_cnt + 3'd1;
            else if (!(m_axi_arvalid && m_axi_arready) && (!rd_active && arq_cnt > 0))
                arq_cnt <= arq_cnt - 3'd1;

            if (!rd_active && arq_cnt > 0) begin
                rd_active    <= 1;
                rd_idx       <= (arq_addr[arq_rd] - W_BASE) >> 3;
                rd_rem       <= arq_len[arq_rd];
                arq_rd       <= arq_rd + 2'd1;
                m_axi_rvalid <= 1;
                m_axi_rdata  <= ddr_mem[(arq_addr[arq_rd] - W_BASE) >> 3];
                m_axi_rlast  <= (arq_len[arq_rd] == 0);
            end else if (rd_active && m_axi_rvalid && m_axi_rready) begin
                if (rd_rem == 0) begin
                    rd_active    <= 0;
                    m_axi_rvalid <= 0;
                    m_axi_rlast  <= 0;
                end else begin
                    rd_idx       <= rd_idx + 1;
                    rd_rem       <= rd_rem - 1;
                    m_axi_rdata  <= ddr_mem[rd_idx + 1];
                    m_axi_rlast  <= (rd_rem == 1);
                end
            end
        end
    end

    task aw(input [15:0] a, input [31:0] d);
        begin @(posedge aclk); s_axi_awaddr<=a; s_axi_awvalid<=1; s_axi_wdata<=d; s_axi_wvalid<=1; s_axi_bready<=1;
        while (!(s_axi_awready && s_axi_wready)) @(posedge aclk); @(posedge aclk); s_axi_awvalid<=0; s_axi_wvalid<=0;
        while (!s_axi_bvalid) @(posedge aclk); @(posedge aclk); s_axi_bready<=0; end
    endtask
    task ar(input [15:0] a, output [31:0] d);
        begin @(posedge aclk); s_axi_araddr<=a; s_axi_arvalid<=1; s_axi_rready<=1;
        while (!s_axi_arready) @(posedge aclk); @(posedge aclk); s_axi_arvalid<=0;
        while (!s_axi_rvalid) @(posedge aclk); d=s_axi_rdata; @(posedge aclk); s_axi_rready<=0; end
    endtask

    integer r, g, b, i, idx, seed, errs;
    reg signed [7:0] x[0:K-1];
    reg signed [31:0] exp[0:NUM_ROWS-1], sc, gd;
    reg signed [63:0] rs;
    reg [63:0] wb;
    reg [31:0] rd, cycles, beats;

    initial begin
        seed = 32'h20260200;
        for (i=0;i<K;i=i+1) x[i] = ($random(seed) & 8'hFF);
        idx = 0;
        for (r=0;r<NUM_ROWS;r=r+1) begin
            rs = 0;
            for (g=0;g<GROUPS;g=g+1) begin
                sc = (($random(seed) % 2001) - 1000);
                if (sc == 0) sc = 19;
                ddr_mem[idx] = {32'd0, sc}; idx = idx + 1;
                gd = 0;
                for (b=0;b<4;b=b+1) begin
                    wb = 0;
                    for (i=0;i<16;i=i+1) begin
                        wb[i*4+:4] = ($random(seed) & 4'hF);
                        gd = gd + $signed(wb[i*4+:4]) * $signed(x[g*64+b*16+i]);
                    end
                    ddr_mem[idx] = wb; idx = idx + 1;
                end
                rs = rs + $signed(gd) * $signed(sc);
            end
            exp[r] = rs >>> SHIFT;
        end
        repeat(10) @(posedge aclk); aresetn=1; repeat(5) @(posedge aclk);
        ar(16'h001C, rd);
        $display("VERSION = 0x%08x (expect 0x51340200)", rd);
        if (rd !== 32'h5134_0200) $fatal(1);

        for (i=0;i<K;i=i+4) aw(16'h4000+i, {x[i+3],x[i+2],x[i+1],x[i]});
        aw(16'h0008, W_BASE); aw(16'h000C, NUM_ROWS); aw(16'h0010, GROUPS); aw(16'h0014, SHIFT);
        aw(16'h0000, 1);
        rd=0; while ((rd&2)==0) ar(16'h0004, rd);
        ar(16'h0018, cycles); ar(16'h0020, beats);
        $display("DONE! cycles=%0d beats=%0d util=%.1f%% bursts=%0d max_outstanding=%0d",
                 cycles, beats, (100.0*TOTAL_BEATS)/cycles, ar_count, max_q);
        errs = 0;
        for (r=0;r<NUM_ROWS;r=r+1) begin
            ar(16'h8000+r*4, rd);
            if ($signed(rd) !== exp[r]) begin
                $display("MISMATCH row %0d: got=%0d exp=%0d", r, $signed(rd), exp[r]); errs=errs+1;
            end
        end
        if (errs==0 && boundary_errors==0) $display("PASS V2: 11/11 BIT-EXACT, 0 BOUNDARY ERRORS!");
        else begin $display("FAIL V2: errs=%0d boundary=%0d", errs, boundary_errors); $fatal(1); end
        $finish;
    end
endmodule
