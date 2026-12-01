// =============================================================================
// OrthoCop V3.3 Top-Level — Lattice Certus-NX LFD2NX-40
// =============================================================================
// Integrates:
//   1. OSPI HyperRAM Controller (8-wire DDR, 200 MB/s burst)
//   2. Parallel SNN (10,668 LIF) + RL (256→64→12 actor) + Haltere PD
//   3. 1 kHz tick generator
//   4. SPI slave for motor output readback
// =============================================================================

module orthocop_v3_3_top (
    input  wire        clk_100mhz,   // 100 MHz oscillator input
    input  wire        rst_n,         // Active-low reset

    // OSPI HyperRAM physical pins (directly to U3 WLCSP)
    output wire        ospi_cs_n,
    output wire        ospi_ck,
    output wire        ospi_ck_n,
    inout  wire [7:0]  ospi_dq,
    inout  wire        ospi_rwds,

    // Haltere strain gauge ADC inputs (SPI ADC or direct analog)
    input  wire signed [15:0] halt_l_0,
    input  wire signed [15:0] halt_l_90,
    input  wire signed [15:0] halt_r_0,
    input  wire signed [15:0] halt_r_90,

    // Wing strain sensors
    input  wire signed [15:0] wing_strain_l,
    input  wire signed [15:0] wing_strain_r,

    // OpticFlow sensor I2C data (pre-decoded)
    input  wire signed [15:0] optic_flow_x,
    input  wire signed [15:0] optic_flow_y,

    // TTM jump trigger
    input  wire        ttm_trigger,

    // Motor drive outputs (directly to PZT bimorph DAC / PWM)
    output wire signed [15:0] pzt_l_drive,
    output wire signed [15:0] pzt_r_drive,

    // Status/debug
    output wire        tick_led,       // Blinks at 1 kHz / 256
    output wire        snn_active_led
);

    // =========================================================================
    // 1 kHz Tick Generator (from 100 MHz)
    // =========================================================================
    reg [16:0] tick_counter;
    reg        tick_pulse;
    always @(posedge clk_100mhz or negedge rst_n) begin
        if (!rst_n) begin
            tick_counter <= 17'd0;
            tick_pulse   <= 1'b0;
        end else begin
            if (tick_counter == 17'd99999) begin  // 100M / 100K = 1 kHz
                tick_counter <= 17'd0;
                tick_pulse   <= 1'b1;
            end else begin
                tick_counter <= tick_counter + 1'b1;
                tick_pulse   <= 1'b0;
            end
        end
    end

    assign tick_led = tick_counter[7];

    // =========================================================================
    // OSPI HyperRAM Controller
    // =========================================================================
    wire        mem_cmd_valid, mem_cmd_write, mem_cmd_ready;
    wire [21:0] mem_cmd_addr;
    wire [15:0] mem_cmd_burst_len;
    wire        mem_rd_valid;
    wire [7:0]  mem_rd_data;

    ospi_hyperram_ctrl #(
        .ADDR_W(22),
        .DATA_W(8)
    ) u_ospi (
        .clk           (clk_100mhz),
        .rst_n         (rst_n),
        .cmd_valid     (mem_cmd_valid),
        .cmd_write     (mem_cmd_write),
        .cmd_addr      (mem_cmd_addr),
        .cmd_burst_len (mem_cmd_burst_len),
        .cmd_ready     (mem_cmd_ready),
        .rd_valid      (mem_rd_valid),
        .rd_data       (mem_rd_data),
        .wr_valid      (1'b0),
        .wr_data       (8'd0),
        .wr_ready      (),
        .ospi_cs_n     (ospi_cs_n),
        .ospi_ck       (ospi_ck),
        .ospi_ck_n     (ospi_ck_n),
        .ospi_dq       (ospi_dq),
        .ospi_rwds     (ospi_rwds)
    );

    // =========================================================================
    // Parallel SNN + RL + Haltere Core
    // =========================================================================
    wire        tick_done;
    wire signed [191:0] action_flat;
    wire signed [15:0]  lw_yaw_act = action_flat[3*16 +: 16];
    wire signed [15:0]  rw_yaw_act = action_flat[6*16 +: 16];

    snn_rl_parallel_core #(
        .N_NEURONS(10668),
        .N_SYNAPSES(527309),
        .N_ACTIONS(12),
        .RL_HIDDEN(64),
        .RL_INPUT(256)
    ) u_snn_rl (
        .clk           (clk_100mhz),
        .rst_n         (rst_n),
        .halt_l_0      (halt_l_0),
        .halt_l_90     (halt_l_90),
        .halt_r_0      (halt_r_0),
        .halt_r_90     (halt_r_90),
        .wing_strain_l (wing_strain_l),
        .wing_strain_r (wing_strain_r),
        .optic_flow_x  (optic_flow_x),
        .optic_flow_y  (optic_flow_y),
        .tick          (tick_pulse),
        .tick_done     (tick_done),
        .action_flat   (action_flat),
        .mem_cmd_valid     (mem_cmd_valid),
        .mem_cmd_write     (mem_cmd_write),
        .mem_cmd_addr      (mem_cmd_addr),
        .mem_cmd_burst_len (mem_cmd_burst_len),
        .mem_cmd_ready     (mem_cmd_ready),
        .mem_rd_valid      (mem_rd_valid),
        .mem_rd_data       (mem_rd_data)
    );

    assign snn_active_led = ~tick_done;  // On while processing

    // =========================================================================
    // PZT Motor Drive Output (action[3]=LW_yaw, action[6]=RW_yaw used for PZT)
    // With TTM jump override
    // =========================================================================
    reg signed [15:0] pzt_l_reg, pzt_r_reg;
    always @(posedge clk_100mhz or negedge rst_n) begin
        if (!rst_n) begin
            pzt_l_reg <= 16'sd0;
            pzt_r_reg <= 16'sd0;
        end else if (ttm_trigger) begin
            // TTM jump: max power pulse to both wings
            pzt_l_reg <= 16'sd32767;
            pzt_r_reg <= 16'sd32767;
        end else if (tick_done) begin
            pzt_l_reg <= lw_yaw_act;  // LW yaw drive
            pzt_r_reg <= rw_yaw_act;  // RW yaw drive
        end
    end
    assign pzt_l_drive = pzt_l_reg;
    assign pzt_r_drive = pzt_r_reg;

endmodule

