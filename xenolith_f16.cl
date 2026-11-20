#pragma OPENCL EXTENSION cl_khr_fp16 : enable
/* The offline compiler emits an import. The device compiler resolves it. */
float8 __attribute__((overloadable))
intel_sub_group_f16_f16_matrix_mad_k16(short8 a, int8 b, float8 acc);

inline int xe_f16_q4_value(__global const uchar *wq, int n, int b, int k, int blocks) {
    size_t base = ((size_t)(n>>3)*blocks+b)*128;
    int low = k&15;
    uchar byte = wq[base+(low>>2)*32+(n&7)*4+(low&3)];
    return (int)(k<16 ? byte&15 : byte>>4)-8;
}

/* SG16 computes M8xN16. Four independent subgroups cover M32xN16. A lane
 * carries one A value per row and a packed K16 B column, as in qualified
 * short8/int8 -> float8 HFDPAS fixtures. No cross-workitem local storage. */
inline void xe_f16_q4_body(__global const uchar *wq, __global const half *wd,
                           __global const half *activation, __global float *out,
                           int rows, int columns, int blocks, int mbase) {
    int lane = get_sub_group_local_id();
    int m0 = mbase + get_sub_group_id()*8;
    int n = get_group_id(1)*16+lane;
    float8 accum = (float8)(0.0f);
    for (int b = 0; b < blocks; ++b) {
        half scale = n < columns ? wd[((size_t)(n>>3)*blocks+b)*8+(n&7)] : (half)0;
        for (int h = 0; h < 2; ++h) {
            short8 a;
            int8 weights;
            for (int r = 0; r < 8; ++r) {
                int m = m0+r;
                a[r] = as_short(m < rows ? activation[(size_t)m*blocks*32+b*32+h*16+lane] : (half)0);
            }
            for (int p = 0; p < 8; ++p) {
                int k = h*16+p*2;
                half2 pair = (half2)(0);
                if (n < columns) {
                    pair.s0 = convert_half_rte((float)xe_f16_q4_value(wq,n,b,k,blocks)*convert_float(scale));
                    pair.s1 = convert_half_rte((float)xe_f16_q4_value(wq,n,b,k+1,blocks)*convert_float(scale));
                }
                weights[p] = as_int(pair);
            }
            accum = intel_sub_group_f16_f16_matrix_mad_k16(a,weights,accum);
        }
    }
    if (n < columns) for (int r = 0; r < 8; ++r) {
        int m = m0+r;
        if (m < rows) out[(size_t)m*columns+n] = accum[r];
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64,1,1)))
__kernel void xe_f16_q4_dense(__global const uchar *wq, __global const half *wd,
                              __global const half *activation, __global float *out,
                              int rows, int columns, int blocks) {
    xe_f16_q4_body(wq,wd,activation,out,rows,columns,blocks,get_group_id(0)*32);
}

/* Consume compact, already-produced route descriptors, with one WG per tile.
 * M16/M8 descriptors mask their tile end in addition to the expert tail. */
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64,1,1)))
__kernel void xe_f16_q4_descriptors(__global const uchar *wq, __global const half *wd,
                                    __global const half *activation, __global float *out,
                                    __global const int *counts, __global const int *offsets,
                                    __global const int *tile_expert, __global const int *tile_m0,
                                    int columns, int blocks, int tile_height) {
    int tile = get_group_id(0);
    int expert = tile_expert[tile];
    if (expert < 0) return;
    int mbase = tile_m0[tile];
    int limit = min(counts[expert], mbase + tile_height);
    if (mbase >= limit) return;
    size_t weight_groups = (size_t)expert * ((columns + 7) / 8) * blocks;
    int offset = offsets[expert];
    xe_f16_q4_body(wq + weight_groups * 128, wd + weight_groups * 8,
                   activation + (size_t)offset * blocks * 32,
                   out + (size_t)offset * columns, limit, columns, blocks, mbase);
}

/* Three monotonic active prefixes, two model projection shapes. Records retain
 * Level Zero's 12-byte groups plus one explicit padding word per record. */
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64,1,1)))
__kernel void xe_f16_descriptor_args(__global const int *tiles,
                                     __global uint *records, int tile_rows) {
    if (get_local_id(0) != 0) return;
    const int bases[] = {0, 256, 384}, capacities[] = {256, 128, 128};
    const uint columns[] = {1408, 2816};
    for (int pass = 0; pass < 3; pass++) {
        // Small M16 batches reset only the first region.
        int lo = 0, hi = tile_rows && pass > 0 ? 0 : capacities[pass];
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (tiles[bases[pass] + mid] >= 0) lo = mid + 1;
            else hi = mid;
        }
        for (int shape = 0; shape < 2; shape++) {
            int at = (shape * 3 + pass) * 4;
            records[at] = max(1, lo); // An empty region launches one sentinel.
            records[at + 1] = columns[shape] / 16;
            records[at + 2] = 1;
            records[at + 3] = 0;
        }
    }
}
