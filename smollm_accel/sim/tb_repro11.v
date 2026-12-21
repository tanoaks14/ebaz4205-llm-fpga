`timescale 1ns / 1ps
module tb_repro11;
    localparam integer NUM_ROWS = 11;
    localparam integer GROUPS   = 9;
    localparam integer K        = GROUPS * 64;
    localparam integer SHIFT    = 8;
    localparam [31:0]  W_BASE   = 32'h033C_4000;
    localparam integer TOTAL_BEATS = NUM_ROWS * GROUPS * 5;

    reg aclk = 0, aresetn = 0;
    always #5 aclk = ~aclk;

    reg [15:0] s_axi_awaddr=0, s_axi_araddr=0;
    reg [2:0]  s_axi_awprot=0, s_axi_arprot=0;
    reg        s_axi_awvalid=0, s_axi_wvalid=0, s_axi_bready=0, s_axi_arvalid=0, s_axi_rready=0;
    reg [31:0] s_axi_wdata=0;
    reg [3:0]  s_axi_wstrb=4'hF;
    wire       s_axi_awready, s_axi_wready, s_axi_bvalid, s_axi_arready, s_axi_rvalid;
    wire [1:0] s_axi_bresp, s_axi_rresp;
    wire [31:0] s_axi_rdata;
    wire [31:0] m_axi_araddr;
    wire [7:0]  m_axi_arlen;
    wire [2:0]  m_axi_arsize, m_axi_arprot;
    wire [1:0]  m_axi_arburst;
    wire [0:0]  m_axi_arlock;
    wire [3:0]  m_axi_arcache, m_axi_arqos;
    wire        m_axi_arvalid, m_axi_rready;
    reg         m_axi_arready=1, m_axi_rvalid=0, m_axi_rlast=0;
    reg [63:0]  m_axi_rdata=0;
    reg [1:0]   m_axi_rresp=0;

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
    reg rd_active=0; reg [31:0] rd_idx=0; reg [7:0] rd_rem=0;
    reg [31:0] gap=0;
    // Simulate realistic DDR3 pauses between bursts (and even mid-burst!)
    always @(posedge aclk) begin
        if (!aresetn) begin rd_active<=0; m_axi_rvalid<=0; m_axi_rlast<=0; gap<=0; end
        else if (m_axi_arvalid && m_axi_arready && !rd_active) begin
            rd_active<=1; rd_idx<=(m_axi_araddr-W_BASE)>>3; rd_rem<=m_axi_arlen;
            gap<=5; m_axi_rvalid<=0; m_axi_rlast<=0;
        end else if (rd_active) begin
            if (gap > 0) begin gap <= gap - 1; m_axi_rvalid <= 0; end
            else if (!m_axi_rvalid) begin
                m_axi_rvalid<=1; m_axi_rdata<=ddr_mem[rd_idx]; m_axi_rlast<=(rd_rem==0);
            end else if (m_axi_rready) begin
                if (rd_rem==0) begin rd_active<=0; m_axi_rvalid<=0; m_axi_rlast<=0; end
                else begin
                    rd_idx<=rd_idx+1; rd_rem<=rd_rem-1;
                    m_axi_rdata<=ddr_mem[rd_idx+1]; m_axi_rlast<=(rd_rem==1);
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

    // EXACT same PRNG as smollm_fpga_test.c!
    integer r,g,b,i,idx,errs;
    reg [31:0] s, lo, hi, rd, pack32;
    reg signed [7:0] x[0:K-1];
    reg signed [31:0] expected_y[0:NUM_ROWS-1], sc, gdot;
    reg signed [63:0] row_sum;
    reg [63:0] wb;
    function signed [3:0] sx4(input [3:0] v); sx4 = v; endfunction

    initial begin
        s = 32'hCAFEBABE;
        for (i=0;i<K;i=i+1) begin s = s*32'd1664525 + 32'd1013904223; x[i] = s[31:24]; end
        idx = 0;
        for (r=0;r<NUM_ROWS;r=r+1) begin
            row_sum = 0;
            for (g=0;g<GROUPS;g=g+1) begin
                s = s*32'd1664525 + 32'd1013904223;
                sc = $signed({21'd0, s[30:20]}) - 32'sd1024;
                if (sc == 0) sc = 17;
                ddr_mem[idx] = {32'd0, sc}; idx = idx + 1;
                gdot = 0;
                for (b=0;b<4;b=b+1) begin
                    s = s*32'd1664525 + 32'd1013904223; lo = s;
                    s = s*32'd1664525 + 32'd1013904223; hi = s;
                    wb = {hi, lo};
                    ddr_mem[idx] = wb; idx = idx + 1;
                    for (i=0;i<16;i=i+1) gdot = gdot + $signed(wb[i*4+:4]) * $signed(x[g*64+b*16+i]);
                end
                row_sum = row_sum + ($signed(gdot) * $signed(sc));
            end
            expected_y[r] = row_sum >>> SHIFT;
        end
        repeat(10) @(posedge aclk); aresetn=1; repeat(5) @(posedge aclk);
        for (i=0;i<K;i=i+4) begin pack32={x[i+3],x[i+2],x[i+1],x[i]}; aw(16'h4000+i, pack32); end
        aw(16'h0008, W_BASE); aw(16'h000C, NUM_ROWS); aw(16'h0010, GROUPS); aw(16'h0014, SHIFT);
        aw(16'h0000, 1);
        rd=0; while ((rd&2)==0) ar(16'h0004, rd);
        errs=0;
        for (r=0;r<NUM_ROWS;r=r+1) begin
            ar(16'h8000+r*4, rd);
            if ($signed(rd) !== expected_y[r]) begin
                $display("MISMATCH row %0d: got=%0d exp=%0d", r, $signed(rd), expected_y[r]); errs=errs+1;
            end else $display("OK row %2d: %0d", r, $signed(rd));
        end
        $display(errs==0 ? "XSIM PASS 11/11!" : "XSIM FAIL errs=%0d", errs);
        $finish;
    end
endmodule
