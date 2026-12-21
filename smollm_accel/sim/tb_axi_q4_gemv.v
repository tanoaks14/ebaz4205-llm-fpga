`timescale 1ns / 1ps
// Bit-exact self-checking testbench for axi_q4_gemv_top
// Tests multi-row, multi-group signed INT4 x INT8 GEMV including:
//   - negative weights (-8..+7), negative activations (-128..+127)
//   - negative and positive group scales (int32)
//   - AXI4 burst splits (non-multiple of MAX_BURST_LEN=16)
//   - SCALE_SHIFT right arithmetic shift
//   - 4KB boundary crossing

module tb_axi_q4_gemv;
    localparam integer NUM_ROWS = 5;
    localparam integer GROUPS   = 9;          // 9 * 64 = 576 (exact SmolLM2-135M hidden dim!)
    localparam integer K        = GROUPS * 64;
    localparam integer SHIFT    = 8;
    localparam [31:0]  W_BASE   = 32'h0A00_0F80; // intentionally near a 4KB boundary!
    localparam integer TOTAL_BEATS = NUM_ROWS * GROUPS * 5;

    reg aclk = 0;
    reg aresetn = 0;
    always #4 aclk = ~aclk; // 125 MHz

    // AXI4-Lite
    reg  [15:0] s_axi_awaddr = 0;
    reg  [2:0]  s_axi_awprot = 0;
    reg         s_axi_awvalid = 0;
    wire        s_axi_awready;
    reg  [31:0] s_axi_wdata = 0;
    reg  [3:0]  s_axi_wstrb = 4'hF;
    reg         s_axi_wvalid = 0;
    wire        s_axi_wready;
    wire [1:0]  s_axi_bresp;
    wire        s_axi_bvalid;
    reg         s_axi_bready = 0;
    reg  [15:0] s_axi_araddr = 0;
    reg  [2:0]  s_axi_arprot = 0;
    reg         s_axi_arvalid = 0;
    wire        s_axi_arready;
    wire [31:0] s_axi_rdata;
    wire [1:0]  s_axi_rresp;
    wire        s_axi_rvalid;
    reg         s_axi_rready = 0;

    // AXI4-Full read master
    wire [31:0] m_axi_araddr;
    wire [7:0]  m_axi_arlen;
    wire [2:0]  m_axi_arsize;
    wire [1:0]  m_axi_arburst;
    wire [0:0]  m_axi_arlock;
    wire [3:0]  m_axi_arcache;
    wire [2:0]  m_axi_arprot;
    wire [3:0]  m_axi_arqos;
    wire        m_axi_arvalid;
    reg         m_axi_arready = 1;
    reg  [63:0] m_axi_rdata = 0;
    reg  [1:0]  m_axi_rresp = 0;
    reg         m_axi_rlast = 0;
    reg         m_axi_rvalid = 0;
    wire        m_axi_rready;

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

    // Simple AXI4 DDR3 behavioral slave memory (indexed by beat offset from W_BASE)
    reg [63:0] ddr_mem [0:TOTAL_BEATS-1];
    reg        rd_active = 0;
    reg [31:0] rd_idx = 0;
    reg [7:0]  rd_rem = 0;
    reg [31:0] boundary_errors = 0;

    always @(posedge aclk) begin
        if (!aresetn) begin
            rd_active    <= 0;
            m_axi_rvalid <= 0;
            m_axi_rlast  <= 0;
        end else begin
            if (m_axi_arvalid && m_axi_arready && !rd_active) begin
                // Check 4KB boundary crossing!
                if (((m_axi_araddr & 32'hFFF) + ((m_axi_arlen + 1) * 8)) > 4096) begin
                    $display("ERROR: AXI AR burst crossed 4KB boundary! addr=0x%08x len=%0d", m_axi_araddr, m_axi_arlen);
                    boundary_errors <= boundary_errors + 1;
                end
                rd_active    <= 1;
                rd_idx       <= (m_axi_araddr - W_BASE) >> 3;
                rd_rem       <= m_axi_arlen;
                m_axi_rvalid <= 1;
                m_axi_rdata  <= ddr_mem[(m_axi_araddr - W_BASE) >> 3];
                m_axi_rlast  <= (m_axi_arlen == 0);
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

    // AXI-Lite helper tasks
    task axil_write(input [15:0] addr, input [31:0] data);
        begin
            @(posedge aclk);
            s_axi_awaddr  <= addr;
            s_axi_awvalid <= 1;
            s_axi_wdata   <= data;
            s_axi_wvalid  <= 1;
            s_axi_bready  <= 1;
            while (!(s_axi_awready && s_axi_wready)) @(posedge aclk);
            @(posedge aclk);
            s_axi_awvalid <= 0;
            s_axi_wvalid  <= 0;
            while (!s_axi_bvalid) @(posedge aclk);
            @(posedge aclk);
            s_axi_bready  <= 0;
        end
    endtask

    task axil_read(input [15:0] addr, output [31:0] data);
        begin
            @(posedge aclk);
            s_axi_araddr  <= addr;
            s_axi_arvalid <= 1;
            s_axi_rready  <= 1;
            while (!s_axi_arready) @(posedge aclk);
            @(posedge aclk);
            s_axi_arvalid <= 0;
            while (!s_axi_rvalid) @(posedge aclk);
            data = s_axi_rdata;
            @(posedge aclk);
            s_axi_rready  <= 0;
        end
    endtask

    // Golden arrays
    reg signed [7:0]  x_vec [0:K-1];
    reg signed [31:0] expected_y [0:NUM_ROWS-1];

    integer r, g, b, i, idx, seed;
    reg signed [31:0] scale_val;
    reg signed [31:0] gdot;
    reg signed [63:0] row_sum;
    reg signed [3:0]  w4;
    reg [63:0]        wbeat;
    reg [31:0]        pack32, rd_val, cycles, beats;
    integer           errors;

    initial begin
        seed = 32'h12345678;
        // Generate deterministic signed activations x in [-128, 127]
        for (i = 0; i < K; i = i + 1) begin
            x_vec[i] = ($random(seed) & 8'hFF);
        end

        // Generate Q4G64 weights & golden expected_y
        idx = 0;
        for (r = 0; r < NUM_ROWS; r = r + 1) begin
            row_sum = 64'sd0;
            for (g = 0; g < GROUPS; g = g + 1) begin
                scale_val = (($random(seed) % 2001) - 1000); // signed scale [-1000..1000]
                if (scale_val == 0) scale_val = 17;
                ddr_mem[idx] = {32'd0, scale_val};
                idx = idx + 1;
                gdot = 32'sd0;
                for (b = 0; b < 4; b = b + 1) begin
                    wbeat = 64'd0;
                    for (i = 0; i < 16; i = i + 1) begin
                        w4 = ($random(seed) & 4'hF); // signed [-8..+7]
                        wbeat[i*4 +: 4] = w4;
                        gdot = gdot + ($signed(w4) * $signed(x_vec[g*64 + b*16 + i]));
                    end
                    ddr_mem[idx] = wbeat;
                    idx = idx + 1;
                end
                row_sum = row_sum + ($signed(gdot) * $signed(scale_val));
            end
            expected_y[r] = row_sum >>> SHIFT;
        end

        // Reset
        repeat (10) @(posedge aclk);
        aresetn = 1;
        repeat (5) @(posedge aclk);

        // Check version
        axil_read(16'h001C, rd_val);
        $display("VERSION = 0x%08x", rd_val);
        if (rd_val !== 32'h5134_0100) begin
            $display("FAIL: unexpected version");
            $fatal(1);
        end

        // Load X vector into X_BRAM (0x4000..)
        for (i = 0; i < K; i = i + 4) begin
            pack32 = {x_vec[i+3], x_vec[i+2], x_vec[i+1], x_vec[i]};
            axil_write(16'h4000 + i, pack32);
        end

        // Program registers and start
        axil_write(16'h0008, W_BASE);
        axil_write(16'h000C, NUM_ROWS);
        axil_write(16'h0010, GROUPS);
        axil_write(16'h0014, SHIFT);
        axil_write(16'h0000, 32'h0000_0001); // START

        // Poll DONE
        rd_val = 0;
        while ((rd_val & 32'h2) == 0) begin
            axil_read(16'h0004, rd_val);
        end

        axil_read(16'h0018, cycles);
        axil_read(16'h0020, beats);
        $display("DONE! cycles=%0d beats=%0d (ideal=%0d, util=%.1f%%)",
                 cycles, beats, TOTAL_BEATS, (100.0 * TOTAL_BEATS) / cycles);

        // Verify outputs bit-for-bit
        errors = 0;
        for (r = 0; r < NUM_ROWS; r = r + 1) begin
            axil_read(16'h8000 + r * 4, rd_val);
            if ($signed(rd_val) !== expected_y[r]) begin
                $display("MISMATCH row %0d: got=%0d expected=%0d", r, $signed(rd_val), expected_y[r]);
                errors = errors + 1;
            end else begin
                $display("OK row %0d: %0d", r, $signed(rd_val));
            end
        end

        if (errors == 0 && boundary_errors == 0) begin
            $display("PASS: ALL %0d ROWS BIT-EXACT, 0 BOUNDARY ERRORS!", NUM_ROWS);
        end else begin
            $display("FAIL: errors=%0d boundary_errors=%0d", errors, boundary_errors);
            $fatal(1);
        end
        $finish;
    end
endmodule
