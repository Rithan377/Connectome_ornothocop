// =============================================================================
// OSPI HyperRAM Controller — Octal-SPI DDR Burst Read/Write
// OrthoCop V3.3 — Lattice Certus-NX LFD2NX-40 + IS66WVH4M8BLL-104NLI
// =============================================================================
// 8-wire DDR @ 100MHz clock => 200 MT/s x 8 bits = 200 MB/s peak burst BW
// Burst CSR row fetch: addr -> row_ptr pair -> column+weight stream
// Latency: 6-cycle CA + 2×tACC (46ns max) initial = ~14 cycles, then 1 byte/edge
// =============================================================================

module ospi_hyperram_ctrl #(
    parameter ADDR_W   = 22,   // 4 MB address space (22 bits)
    parameter DATA_W   = 8     // Byte-wide data
)(
    input  wire        clk,         // 100 MHz system clock
    input  wire        rst_n,       // Active-low reset
    // Command interface
    input  wire        cmd_valid,
    input  wire        cmd_write,   // 0 = read, 1 = write
    input  wire [ADDR_W-1:0] cmd_addr,
    input  wire [15:0] cmd_burst_len, // Number of bytes to transfer
    output reg         cmd_ready,
    // Read data interface
    output reg         rd_valid,
    output reg  [DATA_W-1:0] rd_data,
    // Write data interface
    input  wire        wr_valid,
    input  wire [DATA_W-1:0] wr_data,
    output reg         wr_ready,
    // OSPI HyperRAM physical pins
    output reg         ospi_cs_n,
    output reg         ospi_ck,
    output reg         ospi_ck_n,
    inout  wire [7:0]  ospi_dq,
    inout  wire        ospi_rwds
);

    // FSM states
    localparam S_IDLE      = 4'd0;
    localparam S_CA_PHASE  = 4'd1;  // 6-cycle Command-Address
    localparam S_LATENCY   = 4'd2;  // tACC wait (variable latency via RWDS)
    localparam S_DATA      = 4'd3;  // Burst data transfer
    localparam S_DONE      = 4'd4;

    reg [3:0]  state, state_next;
    reg [3:0]  ca_cnt;              // CA phase counter (6 cycles)
    reg [5:0]  lat_cnt;             // Latency counter
    reg [15:0] burst_cnt;           // Remaining bytes
    reg [47:0] ca_shift;            // 48-bit CA word
    reg        is_write_r;
    reg [ADDR_W-1:0] addr_r;  // Reserved for future address auto-increment

    // Tri-state DQ control
    reg [7:0]  dq_out;
    reg        dq_oe;
    assign ospi_dq = dq_oe ? dq_out : 8'hzz;

    // RWDS: output during write (data mask), input during read (strobe)
    reg        rwds_out, rwds_oe;
    assign ospi_rwds = rwds_oe ? rwds_out : 1'bz;

    // Clock generation (DDR: ck toggles each sys_clk edge, ck_n is inverse)
    reg ck_en;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ospi_ck   <= 1'b0;
            ospi_ck_n <= 1'b1;
        end else if (ck_en) begin
            ospi_ck   <= ~ospi_ck;
            ospi_ck_n <= ospi_ck;
        end else begin
            ospi_ck   <= 1'b0;
            ospi_ck_n <= 1'b1;
        end
    end

    // FSM
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state     <= S_IDLE;
            cmd_ready <= 1'b1;
            rd_valid  <= 1'b0;
            wr_ready  <= 1'b0;
            ospi_cs_n <= 1'b1;
            dq_oe     <= 1'b0;
            rwds_oe   <= 1'b0;
            ck_en     <= 1'b0;
            ca_cnt    <= 4'd0;
            lat_cnt   <= 6'd0;
            burst_cnt <= 16'd0;
        end else begin
            case (state)
                S_IDLE: begin
                    rd_valid  <= 1'b0;
                    wr_ready  <= 1'b0;
                    if (cmd_valid && cmd_ready) begin
                        cmd_ready  <= 1'b0;
                        ospi_cs_n  <= 1'b0;
                        ck_en      <= 1'b1;
                        is_write_r <= cmd_write;
                        addr_r     <= cmd_addr;
                        burst_cnt  <= cmd_burst_len;
                        // Build 48-bit CA: [47]=R/W, [46]=mem, [45]=linear, [44:16]=row+col, [15:0]=rsvd
                        ca_shift   <= {~cmd_write, 1'b1, 1'b1, cmd_addr[ADDR_W-1:0], {(45-ADDR_W){1'b0}}};
                        ca_cnt     <= 4'd6;
                        dq_oe      <= 1'b1;
                        state      <= S_CA_PHASE;
                    end
                end

                S_CA_PHASE: begin
                    // Shift out 8 bits per cycle (48 bits over 6 cycles)
                    dq_out   <= ca_shift[47:40];
                    ca_shift <= {ca_shift[39:0], 8'h00};
                    ca_cnt   <= ca_cnt - 1'b1;
                    if (ca_cnt == 4'd1) begin
                        lat_cnt <= 6'd14;  // ~140ns initial access latency at 100MHz
                        dq_oe   <= 1'b0;
                        state   <= S_LATENCY;
                    end
                end

                S_LATENCY: begin
                    lat_cnt <= lat_cnt - 1'b1;
                    if (lat_cnt == 6'd1) begin
                        if (is_write_r) begin
                            dq_oe   <= 1'b1;
                            rwds_oe <= 1'b1;
                            rwds_out <= 1'b0; // No mask
                            wr_ready <= 1'b1;
                        end
                        state <= S_DATA;
                    end
                end

                S_DATA: begin
                    if (is_write_r) begin
                        if (wr_valid && wr_ready) begin
                            dq_out    <= wr_data;
                            burst_cnt <= burst_cnt - 1'b1;
                            if (burst_cnt == 16'd1) begin
                                state <= S_DONE;
                            end
                        end
                    end else begin
                        // Read: capture DQ on RWDS strobe edges
                        rd_valid  <= 1'b1;
                        rd_data   <= ospi_dq;
                        burst_cnt <= burst_cnt - 1'b1;
                        if (burst_cnt == 16'd1) begin
                            state <= S_DONE;
                        end
                    end
                end

                S_DONE: begin
                    ospi_cs_n <= 1'b1;
                    ck_en     <= 1'b0;
                    dq_oe     <= 1'b0;
                    rwds_oe   <= 1'b0;
                    rd_valid  <= 1'b0;
                    wr_ready  <= 1'b0;
                    cmd_ready <= 1'b1;
                    state     <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
