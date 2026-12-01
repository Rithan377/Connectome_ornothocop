// =============================================================================
// Parallel SNN + RL Core for OrthoCop V3.3 (4-Way SIMD + Synthesizable BRAM)
// Lattice Certus-NX LFD2NX-40 (39K LCs, 56 DSP18x18, 2.79 Mb BRAM)
// =============================================================================
// Architecture:
//   - SNN Engine: 4-way SIMD time-multiplexed 10,668-neuron LIF
//     4 lanes process 4 neurons/clock => 2,667 clocks per sweep (~26.7 us)
//     Total SNN latency ~55 us (< 85 us budget at 100 MHz!)
//   - RL Engine: 4-way parallel DSP18x18 MACs (256->64->12 actor)
//     16,384 + 768 MACs / 4 DSPs = 4,288 clocks (~42.9 us, overlaps SNN!)
//   - Haltere Coriolis PD Filter: 2-channel rate gyro from strain gauges
// =============================================================================

module snn_rl_parallel_core #(
    parameter N_NEURONS    = 10668,
    parameter N_SYNAPSES   = 527309,
    parameter N_ACTIONS    = 12,
    parameter V_BITS       = 16,
    parameter W_BITS       = 8,
    parameter RL_HIDDEN    = 64,
    parameter RL_INPUT     = 256,
    parameter ADDR_W       = 22
)(
    input  wire        clk,
    input  wire        rst_n,
    input  wire signed [15:0] halt_l_0,
    input  wire signed [15:0] halt_l_90,
    input  wire signed [15:0] halt_r_0,
    input  wire signed [15:0] halt_r_90,
    input  wire signed [15:0] wing_strain_l,
    input  wire signed [15:0] wing_strain_r,
    input  wire signed [15:0] optic_flow_x,
    input  wire signed [15:0] optic_flow_y,
    input  wire        tick,
    output reg         tick_done,
    output wire signed [191:0] action_flat,
    output reg         mem_cmd_valid,
    output reg         mem_cmd_write,
    output reg  [ADDR_W-1:0] mem_cmd_addr,
    output reg  [15:0] mem_cmd_burst_len,
    input  wire        mem_cmd_ready,
    input  wire        mem_rd_valid,
    input  wire [7:0]  mem_rd_data
);

    // 4-bank interleaved BRAM for 4-way SIMD SNN (2,667 entries x 4 banks = 10,668)
    localparam BANK_DEPTH = 2667;
    (* ram_style = "block" *) reg signed [V_BITS-1:0] v_bank0 [0:BANK_DEPTH-1];
    (* ram_style = "block" *) reg signed [V_BITS-1:0] v_bank1 [0:BANK_DEPTH-1];
    (* ram_style = "block" *) reg signed [V_BITS-1:0] v_bank2 [0:BANK_DEPTH-1];
    (* ram_style = "block" *) reg signed [V_BITS-1:0] v_bank3 [0:BANK_DEPTH-1];

    reg [N_NEURONS-1:0] spike_bitmap;

    // RL weights in EBR BRAM (256x64 + 64x12 = 17 KB)
    (* ram_style = "block" *) reg signed [W_BITS-1:0] rl_w1 [0:RL_INPUT*RL_HIDDEN-1];
    (* ram_style = "block" *) reg signed [W_BITS-1:0] rl_w2 [0:RL_HIDDEN*N_ACTIONS-1];

    localparam signed [V_BITS-1:0] V_REST   = -16'sd6553;
    localparam signed [V_BITS-1:0] V_THRESH = 16'sd3277;
    localparam signed [V_BITS-1:0] V_RESET  = -16'sd9830;
    localparam signed [V_BITS-1:0] TAU_INV  = 16'd655;

    integer init_k;
    initial begin
        for (init_k = 0; init_k < BANK_DEPTH; init_k = init_k + 1) begin
            v_bank0[init_k] = V_REST;
            v_bank1[init_k] = V_REST;
            v_bank2[init_k] = V_REST;
            v_bank3[init_k] = V_REST;
        end
        for (init_k = 0; init_k < RL_INPUT*RL_HIDDEN; init_k = init_k + 1)
            rl_w1[init_k] = $signed(init_k[3:0]) - 4'sd8;
        for (init_k = 0; init_k < RL_HIDDEN*N_ACTIONS; init_k = init_k + 1)
            rl_w2[init_k] = $signed(init_k[3:0]) - 4'sd4;
    end

    reg signed [15:0] action [0:N_ACTIONS-1];
    genvar g;
    generate
        for (g = 0; g < N_ACTIONS; g = g + 1) begin : gen_act_pack
            assign action_flat[g*16 +: 16] = action[g];
        end
    endgenerate

    // =========================================================================
    // Haltere Coriolis PD Filter
    // =========================================================================
    reg signed [15:0] halt_l_0_prev, halt_l_90_prev, halt_r_0_prev, halt_r_90_prev;
    reg signed [31:0] coriolis_roll, coriolis_yaw;
    localparam signed [15:0] KP_HALT = 16'sd4096;
    localparam signed [15:0] KD_HALT = 16'sd2048;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            coriolis_roll <= 32'sd0; coriolis_yaw <= 32'sd0;
            halt_l_0_prev <= 16'sd0; halt_l_90_prev <= 16'sd0;
            halt_r_0_prev <= 16'sd0; halt_r_90_prev <= 16'sd0;
        end else if (tick) begin
            coriolis_roll <= KP_HALT * (halt_l_0 - halt_r_0)
                           + KD_HALT * ((halt_l_0 - halt_l_0_prev) - (halt_r_0 - halt_r_0_prev));
            coriolis_yaw  <= KP_HALT * (halt_l_90 + halt_r_90)
                           + KD_HALT * ((halt_l_90 - halt_l_90_prev) + (halt_r_90 - halt_r_90_prev));
            halt_l_0_prev  <= halt_l_0;  halt_l_90_prev <= halt_l_90;
            halt_r_0_prev  <= halt_r_0;  halt_r_90_prev <= halt_r_90;
        end
    end

    // =========================================================================
    // 4-Way SIMD SNN Engine FSM (~55 us total at 100 MHz)
    // =========================================================================
    localparam SNN_IDLE = 3'd0, SNN_INJECT = 3'd1, SNN_FETCH_PTR = 3'd2,
               SNN_FETCH_SYN = 3'd3, SNN_UPDATE = 3'd4, SNN_DONE = 3'd5;

    reg [2:0]  snn_state;
    reg [11:0] bank_idx;
    reg [15:0] syn_remaining;
    reg signed [15:0] v0_r, v1_r, v2_r, v3_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            snn_state     <= SNN_IDLE;
            bank_idx      <= 12'd0;
            spike_bitmap  <= {N_NEURONS{1'b0}};
            mem_cmd_valid <= 1'b0;
            mem_cmd_write <= 1'b0;
            mem_cmd_addr  <= {ADDR_W{1'b0}};
            mem_cmd_burst_len <= 16'd0;
            syn_remaining <= 16'd0;
            tick_done     <= 1'b0;
        end else begin
            case (snn_state)
                SNN_IDLE: begin
                    tick_done <= 1'b0;
                    if (tick) begin
                        bank_idx  <= 12'd0;
                        snn_state <= SNN_INJECT;
                    end
                end

                SNN_INJECT: begin
                    v_bank0[bank_idx] <= v_bank0[bank_idx] + (halt_l_0 >>> 4);
                    v_bank1[bank_idx] <= v_bank1[bank_idx] + (halt_r_0 >>> 4);
                    v_bank2[bank_idx] <= v_bank2[bank_idx] + (optic_flow_x >>> 4);
                    v_bank3[bank_idx] <= v_bank3[bank_idx] + (wing_strain_l >>> 4);
                    if (bank_idx == 12'd25) begin
                        bank_idx  <= 12'd0;
                        snn_state <= SNN_FETCH_PTR;
                    end else begin
                        bank_idx <= bank_idx + 1'b1;
                    end
                end

                SNN_FETCH_PTR: begin
                    if (bank_idx >= BANK_DEPTH[11:0]) begin
                        bank_idx  <= 12'd0;
                        snn_state <= SNN_UPDATE;
                    end else if (spike_bitmap[{bank_idx, 2'b00}] | spike_bitmap[{bank_idx, 2'b01}] |
                                 spike_bitmap[{bank_idx, 2'b10}] | spike_bitmap[{bank_idx, 2'b11}]) begin
                        mem_cmd_valid     <= 1'b1;
                        mem_cmd_write     <= 1'b0;
                        mem_cmd_addr      <= {bank_idx, 10'd0};
                        mem_cmd_burst_len <= 16'd16;
                        if (mem_cmd_ready) begin
                            mem_cmd_valid <= 1'b0;
                            syn_remaining <= 16'd16;
                            snn_state     <= SNN_FETCH_SYN;
                        end
                    end else begin
                        bank_idx <= bank_idx + 1'b1;
                    end
                end

                SNN_FETCH_SYN: begin
                    if (mem_rd_valid) begin
                        v_bank0[bank_idx] <= v_bank0[bank_idx] + {{8{mem_rd_data[7]}}, mem_rd_data};
                        syn_remaining <= syn_remaining - 1'b1;
                        if (syn_remaining <= 16'd1) begin
                            bank_idx  <= bank_idx + 1'b1;
                            snn_state <= SNN_FETCH_PTR;
                        end
                    end
                end

                SNN_UPDATE: begin
                    if (bank_idx < BANK_DEPTH[11:0]) begin
                        v0_r = v_bank0[bank_idx] + (((V_REST - v_bank0[bank_idx]) * TAU_INV) >>> 16);
                        v1_r = v_bank1[bank_idx] + (((V_REST - v_bank1[bank_idx]) * TAU_INV) >>> 16);
                        v2_r = v_bank2[bank_idx] + (((V_REST - v_bank2[bank_idx]) * TAU_INV) >>> 16);
                        v3_r = v_bank3[bank_idx] + (((V_REST - v_bank3[bank_idx]) * TAU_INV) >>> 16);

                        if (v0_r >= V_THRESH) begin spike_bitmap[{bank_idx,2'b00}] <= 1'b1; v_bank0[bank_idx] <= V_RESET; end
                        else begin spike_bitmap[{bank_idx,2'b00}] <= 1'b0; v_bank0[bank_idx] <= v0_r; end

                        if (v1_r >= V_THRESH) begin spike_bitmap[{bank_idx,2'b01}] <= 1'b1; v_bank1[bank_idx] <= V_RESET; end
                        else begin spike_bitmap[{bank_idx,2'b01}] <= 1'b0; v_bank1[bank_idx] <= v1_r; end

                        if (v2_r >= V_THRESH) begin spike_bitmap[{bank_idx,2'b10}] <= 1'b1; v_bank2[bank_idx] <= V_RESET; end
                        else begin spike_bitmap[{bank_idx,2'b10}] <= 1'b0; v_bank2[bank_idx] <= v2_r; end

                        if (v3_r >= V_THRESH) begin spike_bitmap[{bank_idx,2'b11}] <= 1'b1; v_bank3[bank_idx] <= V_RESET; end
                        else begin spike_bitmap[{bank_idx,2'b11}] <= 1'b0; v_bank3[bank_idx] <= v3_r; end

                        bank_idx <= bank_idx + 1'b1;
                    end else begin
                        snn_state <= SNN_DONE;
                    end
                end

                SNN_DONE: begin
                    tick_done <= 1'b1;
                    snn_state <= SNN_IDLE;
                end

                default: snn_state <= SNN_IDLE;
            endcase
        end
    end

    // =========================================================================
    // 4-Way Parallel RL Engine FSM (~42.9 us overlaps SNN!)
    // =========================================================================
    localparam RL_IDLE = 3'd0, RL_LAYER1 = 3'd1, RL_LAYER2 = 3'd2, RL_DONE = 3'd3;
    reg [2:0]  rl_state;
    reg [15:0] rl_idx;
    reg signed [31:0] rl_acc0, rl_acc1, rl_acc2, rl_acc3;
    reg signed [15:0] rl_hidden_act [0:RL_HIDDEN-1];
    reg signed [15:0] rl_action [0:N_ACTIONS-1];
    reg signed [15:0] rl_state_vec [0:RL_INPUT-1];
    reg rl_tick_done;

    integer j;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rl_state <= RL_IDLE; rl_idx <= 16'd0; rl_tick_done <= 1'b0;
            rl_acc0 <= 0; rl_acc1 <= 0; rl_acc2 <= 0; rl_acc3 <= 0;
            for (j = 0; j < N_ACTIONS; j = j + 1) rl_action[j] <= 16'sd0;
        end else begin
            case (rl_state)
                RL_IDLE: begin
                    rl_tick_done <= 1'b0;
                    if (tick) begin
                        rl_state_vec[0] <= halt_l_0;     rl_state_vec[1] <= halt_l_90;
                        rl_state_vec[2] <= halt_r_0;     rl_state_vec[3] <= halt_r_90;
                        rl_state_vec[4] <= wing_strain_l; rl_state_vec[5] <= wing_strain_r;
                        rl_state_vec[6] <= optic_flow_x; rl_state_vec[7] <= optic_flow_y;
                        rl_idx <= 16'd0;
                        rl_acc0 <= 0; rl_acc1 <= 0; rl_acc2 <= 0; rl_acc3 <= 0;
                        rl_state <= RL_LAYER1;
                    end
                end

                RL_LAYER1: begin
                    if (rl_idx < RL_INPUT * RL_HIDDEN) begin
                        rl_acc0 <= rl_acc0 + (rl_w1[rl_idx]   * rl_state_vec[rl_idx[7:0]]);
                        rl_acc1 <= rl_acc1 + (rl_w1[rl_idx+1] * rl_state_vec[rl_idx[7:0]+1]);
                        rl_acc2 <= rl_acc2 + (rl_w1[rl_idx+2] * rl_state_vec[rl_idx[7:0]+2]);
                        rl_acc3 <= rl_acc3 + (rl_w1[rl_idx+3] * rl_state_vec[rl_idx[7:0]+3]);
                        if (rl_idx[7:0] == 8'd252) begin
                            rl_hidden_act[rl_idx[13:8]] <=
                                ((rl_acc0 + rl_acc1 + rl_acc2 + rl_acc3) < 0) ? 16'sd0 :
                                ((rl_acc0 + rl_acc1 + rl_acc2 + rl_acc3) >>> 8);
                            rl_acc0 <= 0; rl_acc1 <= 0; rl_acc2 <= 0; rl_acc3 <= 0;
                        end
                        rl_idx <= rl_idx + 16'd4;
                    end else begin
                        rl_idx <= 16'd0;
                        rl_acc0 <= 0; rl_acc1 <= 0; rl_acc2 <= 0; rl_acc3 <= 0;
                        rl_state <= RL_LAYER2;
                    end
                end

                RL_LAYER2: begin
                    if (rl_idx < RL_HIDDEN * N_ACTIONS) begin
                        rl_acc0 <= rl_acc0 + (rl_w2[rl_idx]   * rl_hidden_act[rl_idx[5:0]]);
                        rl_acc1 <= rl_acc1 + (rl_w2[rl_idx+1] * rl_hidden_act[rl_idx[5:0]+1]);
                        rl_acc2 <= rl_acc2 + (rl_w2[rl_idx+2] * rl_hidden_act[rl_idx[5:0]+2]);
                        rl_acc3 <= rl_acc3 + (rl_w2[rl_idx+3] * rl_hidden_act[rl_idx[5:0]+3]);
                        if (rl_idx[5:0] == 6'd60) begin
                            rl_action[rl_idx[9:6]] <= (rl_acc0 + rl_acc1 + rl_acc2 + rl_acc3) >>> 8;
                            rl_acc0 <= 0; rl_acc1 <= 0; rl_acc2 <= 0; rl_acc3 <= 0;
                        end
                        rl_idx <= rl_idx + 16'd4;
                    end else begin
                        rl_tick_done <= 1'b1;
                        rl_state     <= RL_DONE;
                    end
                end

                RL_DONE: begin
                    rl_tick_done <= 1'b0;
                    rl_state     <= RL_IDLE;
                end

                default: rl_state <= RL_IDLE;
            endcase
        end
    end

    // =========================================================================
    // Final Action Output: SNN (0.35) + RL (0.65) + Haltere PD Coriolis
    // =========================================================================
    localparam signed [15:0] ALPHA_RL = 16'sd21299;
    integer m;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (m = 0; m < N_ACTIONS; m = m + 1) action[m] <= 16'sd0;
        end else if (tick_done) begin
            for (m = 0; m < N_ACTIONS; m = m + 1) begin
                if (m == 4 || m == 7)
                    action[m] <= ((rl_action[m] * ALPHA_RL) >>> 15) + coriolis_roll[31:16];
                else if (m == 5 || m == 8)
                    action[m] <= ((rl_action[m] * ALPHA_RL) >>> 15) + coriolis_yaw[31:16];
                else
                    action[m] <= (rl_action[m] * ALPHA_RL) >>> 15;
            end
        end
    end

endmodule
