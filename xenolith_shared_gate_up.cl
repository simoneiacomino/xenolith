#include "xenolith_f16_ops.h"
#include "xenolith_gate_up.h"

#pragma OPENCL EXTENSION cl_intel_subgroup_local_block_io : enable
typedef struct {
    uint words[2][2][4][8][16]; /* projection, K16 half, 16-channel band, packed pair, lane */
} shared_weight_panel;

static inline __attribute__((always_inline)) void shared_fill_panel(
        __local shared_weight_panel *panels, int first_block, int first_col,
        __global const uchar *gate_q, __global const half *gate_d,
        __global const uchar *up_q, __global const half *up_d) {
    int lane = get_sub_group_local_id();
    /* Eight subgroups divide four K32 blocks and four bands of 16 columns. */
    for (int task = get_sub_group_id(); task < 16; task += 8) {
        int t = task / 4;
        int c = (task % 4) * 16 + lane;
        #pragma unroll
        for (int side = 0; side < 2; ++side) {
            int8 gate = xe_gate_up_weights(gate_q, gate_d, first_col + c, first_block + t, side);
            int8 up = xe_gate_up_weights(up_q, up_d, first_col + c, first_block + t, side);
            intel_sub_group_block_write8(&panels[t].words[0][side][task % 4][0][0], as_uint8(gate));
            intel_sub_group_block_write8(&panels[t].words[1][side][task % 4][0][0], as_uint8(up));
        }
    }
}

static inline __attribute__((always_inline)) void shared_product(
        __global const uchar *gate_q, __global const half *gate_d,
        __global const uchar *up_q, __global const half *up_d,
        __global const half *x, __global half *out, int rows, int columns,
        int stage_weights, __local shared_weight_panel *panels) {
    int sg = get_sub_group_id(), lane = get_sub_group_local_id();
    int row = get_group_id(0) * 64 + (sg / 2) * 16;
    int first_col = get_group_id(1) * 64;
    int local_col = (sg % 2) * 32 + lane;
    float8 gate[2][2] = {{0}}, up[2][2] = {{0}};
    for (int first = 0; first < 88; first += 4) {
        if (stage_weights) {
            shared_fill_panel(panels, first, first_col, gate_q, gate_d, up_q, up_d);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        #pragma unroll 1
        for (int t = 0; t < 4; ++t) {
            int block = first + t;
            #pragma unroll
            for (int side = 0; side < 2; ++side) {
                short8 a[2];
                for (int r = 0; r < 2; ++r)
                    a[r] = xe_f16_read_8x16(x, 2816 * 2, rows, block * 32 + side * 16, row + r * 8);
                for (int j = 0; j < 2; ++j) {
                    int c = local_col + j * 16;
                    int8 g, u;
                    if (stage_weights) {
                        int band = (sg % 2) * 2 + j;
                        g = as_int8(intel_sub_group_block_read8(&panels[t].words[0][side][band][0][0]));
                        u = as_int8(intel_sub_group_block_read8(&panels[t].words[1][side][band][0][0]));
                    } else {
                        g = xe_gate_up_weights(gate_q, gate_d, first_col + c, block, side);
                        u = xe_gate_up_weights(up_q, up_d, first_col + c, block, side);
                    }
                    for (int r = 0; r < 2; ++r) {
                        gate[r][j] = intel_sub_group_f16_f16_matrix_mad_k16(a[r], g, gate[r][j]);
                        up[r][j] = intel_sub_group_f16_f16_matrix_mad_k16(a[r], u, up[r][j]);
                    }
                }
            }
        }
        if (stage_weights && first + 4 < 88)
            barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < 16 && row + r < rows; ++r)
        for (int j = 0; j < 2; ++j)
            out[(size_t)(row + r) * columns + first_col + local_col + j * 16] =
                xe_gate_up_activation(gate[r / 8][j][r % 8], up[r / 8][j][r % 8]);
}

/* Whole workgroups share the weights. A partial final workgroup uses only
 * the subgroups that own live rows and reads its weights directly. */
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xe_f16_shared_gate_up_2d(__global const uchar *gate_q, __global const half *gate_d,
                                 __global const uchar *up_q, __global const half *up_d,
                                 __global const half *x, __global half *out, int rows, int columns) {
    __local shared_weight_panel panels[4];
    int first_row = get_group_id(0) * 64;
    if (rows - first_row >= 64) {
        shared_product(gate_q, gate_d, up_q, up_d, x, out, rows, columns, 1, panels);
    } else if (first_row + (get_sub_group_id() / 2) * 16 < rows) {
        shared_product(gate_q, gate_d, up_q, up_d, x, out, rows, columns, 0, 0);
    }
}
