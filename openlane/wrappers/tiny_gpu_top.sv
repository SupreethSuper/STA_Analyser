// Synthesis top for adam-maj/tiny-gpu.
//
// The `gpu` module exposes its memory interfaces as *unpacked arrays* of ports
// (`output wire [7:0] data_mem_read_address [3:0]`).  That is legal
// SystemVerilog but a poor chip boundary: each tool flattens such a port to its
// own naming scheme, so the DEF pin names, the SDC `get_ports` patterns and the
// netlist all disagree.  This wrapper flattens them once, here, into packed
// vectors with names that are stable across Yosys, OpenROAD and OpenSTA.
//
// Channel i of a flattened bus occupies bits [(i+1)*W-1 : i*W].
//
// The memories themselves stay off-chip, which is what makes this design a
// clean standard-cell target: no SRAM macro, no macro placement, no blackbox.
`default_nettype none
`timescale 1ns / 1ns

module tiny_gpu_top #(
    parameter DATA_MEM_ADDR_BITS       = 8,
    parameter DATA_MEM_DATA_BITS       = 8,
    parameter DATA_MEM_NUM_CHANNELS    = 4,
    parameter PROGRAM_MEM_ADDR_BITS    = 8,
    parameter PROGRAM_MEM_DATA_BITS    = 16,
    parameter PROGRAM_MEM_NUM_CHANNELS = 1,
    parameter NUM_CORES                = 2,
    parameter THREADS_PER_BLOCK        = 4
) (
    input  wire clk,
    input  wire reset,

    // kernel execution
    input  wire start,
    output wire done,

    // device control register
    input  wire       device_control_write_enable,
    input  wire [7:0] device_control_data,

    // program memory
    output wire [PROGRAM_MEM_NUM_CHANNELS-1:0]                        program_mem_read_valid,
    output wire [PROGRAM_MEM_NUM_CHANNELS*PROGRAM_MEM_ADDR_BITS-1:0]  program_mem_read_address,
    input  wire [PROGRAM_MEM_NUM_CHANNELS-1:0]                        program_mem_read_ready,
    input  wire [PROGRAM_MEM_NUM_CHANNELS*PROGRAM_MEM_DATA_BITS-1:0]  program_mem_read_data,

    // data memory
    output wire [DATA_MEM_NUM_CHANNELS-1:0]                           data_mem_read_valid,
    output wire [DATA_MEM_NUM_CHANNELS*DATA_MEM_ADDR_BITS-1:0]        data_mem_read_address,
    input  wire [DATA_MEM_NUM_CHANNELS-1:0]                           data_mem_read_ready,
    input  wire [DATA_MEM_NUM_CHANNELS*DATA_MEM_DATA_BITS-1:0]        data_mem_read_data,
    output wire [DATA_MEM_NUM_CHANNELS-1:0]                           data_mem_write_valid,
    output wire [DATA_MEM_NUM_CHANNELS*DATA_MEM_ADDR_BITS-1:0]        data_mem_write_address,
    output wire [DATA_MEM_NUM_CHANNELS*DATA_MEM_DATA_BITS-1:0]        data_mem_write_data,
    input  wire [DATA_MEM_NUM_CHANNELS-1:0]                           data_mem_write_ready
);
    wire [PROGRAM_MEM_ADDR_BITS-1:0] pm_raddr [PROGRAM_MEM_NUM_CHANNELS-1:0];
    wire [PROGRAM_MEM_DATA_BITS-1:0] pm_rdata [PROGRAM_MEM_NUM_CHANNELS-1:0];
    wire [DATA_MEM_ADDR_BITS-1:0]    dm_raddr [DATA_MEM_NUM_CHANNELS-1:0];
    wire [DATA_MEM_DATA_BITS-1:0]    dm_rdata [DATA_MEM_NUM_CHANNELS-1:0];
    wire [DATA_MEM_ADDR_BITS-1:0]    dm_waddr [DATA_MEM_NUM_CHANNELS-1:0];
    wire [DATA_MEM_DATA_BITS-1:0]    dm_wdata [DATA_MEM_NUM_CHANNELS-1:0];

    genvar i;
    generate
        for (i = 0; i < PROGRAM_MEM_NUM_CHANNELS; i = i + 1) begin : g_pmem
            assign program_mem_read_address[(i+1)*PROGRAM_MEM_ADDR_BITS-1 -: PROGRAM_MEM_ADDR_BITS]
                 = pm_raddr[i];
            assign pm_rdata[i]
                 = program_mem_read_data[(i+1)*PROGRAM_MEM_DATA_BITS-1 -: PROGRAM_MEM_DATA_BITS];
        end
        for (i = 0; i < DATA_MEM_NUM_CHANNELS; i = i + 1) begin : g_dmem
            assign data_mem_read_address[(i+1)*DATA_MEM_ADDR_BITS-1 -: DATA_MEM_ADDR_BITS]
                 = dm_raddr[i];
            assign data_mem_write_address[(i+1)*DATA_MEM_ADDR_BITS-1 -: DATA_MEM_ADDR_BITS]
                 = dm_waddr[i];
            assign data_mem_write_data[(i+1)*DATA_MEM_DATA_BITS-1 -: DATA_MEM_DATA_BITS]
                 = dm_wdata[i];
            assign dm_rdata[i]
                 = data_mem_read_data[(i+1)*DATA_MEM_DATA_BITS-1 -: DATA_MEM_DATA_BITS];
        end
    endgenerate

    gpu #(
        .DATA_MEM_ADDR_BITS       (DATA_MEM_ADDR_BITS),
        .DATA_MEM_DATA_BITS       (DATA_MEM_DATA_BITS),
        .DATA_MEM_NUM_CHANNELS    (DATA_MEM_NUM_CHANNELS),
        .PROGRAM_MEM_ADDR_BITS    (PROGRAM_MEM_ADDR_BITS),
        .PROGRAM_MEM_DATA_BITS    (PROGRAM_MEM_DATA_BITS),
        .PROGRAM_MEM_NUM_CHANNELS (PROGRAM_MEM_NUM_CHANNELS),
        .NUM_CORES                (NUM_CORES),
        .THREADS_PER_BLOCK        (THREADS_PER_BLOCK)
    ) u_gpu (
        .clk                         (clk),
        .reset                       (reset),
        .start                       (start),
        .done                        (done),
        .device_control_write_enable (device_control_write_enable),
        .device_control_data         (device_control_data),
        .program_mem_read_valid      (program_mem_read_valid),
        .program_mem_read_address    (pm_raddr),
        .program_mem_read_ready      (program_mem_read_ready),
        .program_mem_read_data       (pm_rdata),
        .data_mem_read_valid         (data_mem_read_valid),
        .data_mem_read_address       (dm_raddr),
        .data_mem_read_ready         (data_mem_read_ready),
        .data_mem_read_data          (dm_rdata),
        .data_mem_write_valid        (data_mem_write_valid),
        .data_mem_write_address      (dm_waddr),
        .data_mem_write_data         (dm_wdata),
        .data_mem_write_ready        (data_mem_write_ready)
    );
endmodule

`default_nettype wire
