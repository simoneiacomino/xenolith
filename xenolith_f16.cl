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

/* Full M32 x N64 workgroups. Each subgroup keeps four M8 x N16
 * accumulators and consumes both halves of a packed Q4_0 block. */
static inline __attribute__((always_inline)) void xe_f16_q4_tile(
        __global const uchar *wq, __global const half *wd,
        __global const half *activation, __global float *out,
        int columns, int blocks, int row, int col, int valid, int half_unpack) {
    int lane = get_sub_group_local_id();
    float8 acc[2][2] = {{0}};
    for (int b = 0; b < blocks; ++b) {
        uchar16 packed[2];
        float scale[2];
        for (int j = 0; j < 2; ++j) {
            int n = col + j * 16;
            size_t group = (size_t)(n / 8) * blocks + b;
            __global const uint *src = (__global const uint *)(wq + group * 128) + (n % 8);
            packed[j] = as_uchar16((uint4)(src[0], src[8], src[16], src[24]));
            scale[j] = wd[group * 8 + (n % 8)];
        }
        #pragma unroll
        for (int side = 0; side < 2; ++side) {
            short8 a[2];
            for (int i = 0; i < 2; ++i) {
                for (int r = 0; r < 8; ++r) {
                    size_t m = row + min(i * 8 + r, valid - 1);
                    a[i][r] = as_short(activation[(m * blocks + b) * 32 + side * 16 + lane]);
                }
            }
            for (int j = 0; j < 2; ++j) {
                uchar16 nibble = side ? packed[j] >> 4 : packed[j] & (uchar16)15;
                int8 w;
                if (half_unpack) {
                    /* Half values from 1024 to 1039 are exact consecutive integers. */
                    half16 integer = as_half16((ushort16)0x6400 | convert_ushort16(nibble)) - (half)1032;
                    w = as_int8(integer * convert_half_rte(scale[j]));
                } else {
                    float16 weight = convert_float16(convert_int16(nibble) - 8) * scale[j];
                    w = as_int8(convert_half16_rte(weight));
                }
                for (int i = 0; i < 2; ++i)
                    acc[i][j] = intel_sub_group_f16_f16_matrix_mad_k16(a[i], w, acc[i][j]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 16; ++r)
        if (r < valid)
            for (int j = 0; j < 2; ++j)
                out[(size_t)(row + r) * columns + col + j * 16] = acc[r / 8][j][r % 8];
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64,1,1)))
__kernel void xe_f16_q4_dense_m512(__global const uchar *wq, __global const half *wd,
                                  __global const half *activation, __global float *out,
                                  int rows, int columns, int blocks) {
    int sg = get_sub_group_id();
    xe_f16_q4_tile(wq, wd, activation, out, columns, blocks, get_group_id(0) * 32 + (sg / 2) * 16,
                   get_group_id(1) * 64 + (sg % 2) * 32 + get_sub_group_local_id(), 16, 0);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64,1,1)))
__kernel void xe_f16_q4_dense_m512_half(__global const uchar *wq, __global const half *wd,
                                  __global const half *activation, __global float *out,
                                  int rows, int columns, int blocks) {
    int sg = get_sub_group_id();
    xe_f16_q4_tile(wq, wd, activation, out, columns, blocks, get_group_id(0) * 32 + (sg / 2) * 16,
                   get_group_id(1) * 64 + (sg % 2) * 32 + get_sub_group_local_id(), 16, 1);
}

static inline __attribute__((always_inline)) void xe_f16_dense_tail_body(
        __global const uchar *wq, __global const half *wd,
        __global const half *activation, __global float *out,
        int rows, int columns, int blocks, int half_unpack) {
    int sg = get_sub_group_id();
    int row = get_group_id(0) * 32 + (sg / 2) * 16;
    int col = get_group_id(1) * 64 + (sg % 2) * 32 + get_sub_group_local_id();
    int remaining = rows - row;
    if (remaining <= 0) return;
    if (remaining >= 16)
        xe_f16_q4_tile(wq, wd, activation, out, columns, blocks, row, col, 16, half_unpack);
    else
        xe_f16_q4_tile(wq, wd, activation, out, columns, blocks, row, col, remaining, half_unpack);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64,1,1)))
__kernel void xe_f16_q4_dense_tail(__global const uchar *wq, __global const half *wd,
                                  __global const half *activation, __global float *out,
                                  int rows, int columns, int blocks) {
    xe_f16_dense_tail_body(wq, wd, activation, out, rows, columns, blocks, 0);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64,1,1)))
__kernel void xe_f16_q4_dense_tail_half(__global const uchar *wq, __global const half *wd,
                                  __global const half *activation, __global float *out,
                                  int rows, int columns, int blocks) {
    xe_f16_dense_tail_body(wq, wd, activation, out, rows, columns, blocks, 1);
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

/* Each descriptor covers up to 32 packed rows belonging to one expert.
 * The empty list still supplies one legal, inactive indirect workgroup. */
__attribute__((reqd_work_group_size(1,1,1)))
__kernel void xe_f16_expert_tiles(__global const int *counts, __global const int *offsets,
                                   __global int2 *tiles, __global uint *groups) {
    int n = 0;
    for (int expert = 0; expert < 128; ++expert)
        for (int m = 0; m < counts[expert]; m += 32)
            tiles[n++] = (int2)(expert, offsets[expert] + m);
    if (!n) tiles[0] = (int2)(-1, 0);
    groups[0] = max(1, n);
    groups[1] = 704 / 64;
    groups[2] = 1;
    groups[4] = max(1, n);
    groups[5] = 2816 / 64;
    groups[6] = 1;
}

/* Both routed projections consume the same list of expert-local row tiles. */
static inline __attribute__((always_inline)) void xe_f16_down_body(
        __global const uchar *wq, __global const half *wd,
        __global const half *input, __global float *out,
        __global const int2 *tiles, __global const int *offsets, int half_unpack) {
    int2 tile = tiles[get_group_id(0)];
    if (tile.x < 0) return;
    int sg = get_sub_group_id();
    int row = tile.y + (sg / 2) * 16;
    int valid = min(16, offsets[tile.x + 1] - row);
    if (valid <= 0) return;
    size_t groups = (size_t)tile.x * (2816 / 8) * 22;
    int col = get_group_id(1) * 64 + (sg % 2) * 32 + get_sub_group_local_id();
    xe_f16_q4_tile(wq + groups * 128, wd + groups * 8, input, out,
                   2816, 22, row, col, valid, half_unpack);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64,1,1)))
__kernel void xe_f16_routed_down(__global const uchar *wq, __global const half *wd,
                                 __global const half *input, __global float *out,
                                 __global const int2 *tiles, __global const int *offsets) {
    xe_f16_down_body(wq, wd, input, out, tiles, offsets, 0);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64,1,1)))
__kernel void xe_f16_routed_down_half(__global const uchar *wq, __global const half *wd,
                                      __global const half *input, __global float *out,
                                      __global const int2 *tiles, __global const int *offsets) {
    xe_f16_down_body(wq, wd, input, out, tiles, offsets, 1);
}

typedef struct {
    uchar16 bytes;
    half scale;
} xe_gate_up_q4_block;

inline uchar16 xe_gate_up_bytes(__global const uchar *q, size_t group, int col) {
    uint4 packed;
    for (int i = 0; i < 4; ++i)
        packed[i] = *(__global const uint *)(q + group * 128 + i * 32 + (col & 7) * 4);
    return as_uchar16(packed);
}

inline xe_gate_up_q4_block xe_gate_up_load(__global const uchar *q, __global const half *d,
                                           int col, int block) {
    size_t group = (size_t)(col >> 3) * 88 + block;
    return (xe_gate_up_q4_block){ xe_gate_up_bytes(q, group, col), d[group * 8 + (col & 7)] };
}

inline int8 xe_gate_up_unpack_half(xe_gate_up_q4_block block, int side) {
    uchar16 nibble = side ? block.bytes >> 4 : block.bytes & (uchar16)15;
    half16 integer = as_half16((ushort16)0x6400 | convert_ushort16(nibble)) - (half)1032;
    return as_int8(integer * block.scale);
}

inline int8 xe_gate_up_weights(__global const uchar *q, __global const half *d,
                               int col, int block, int side) {
    size_t group = (size_t)(col >> 3) * 88 + block;
    uchar16 bytes = xe_gate_up_bytes(q, group, col);
    uchar16 nibble = side ? bytes >> 4 : bytes & (uchar16)15;
    int16 values = convert_int16(nibble) - 8;
    float scale = d[group * 8 + (col & 7)];
    return as_int8(convert_half16_rte(convert_float16(values) * scale));
}

inline half xe_gate_up_activation(float gate, float up) {
    float gelu;
    if (gate <= -10.f) gelu = 0.f;
    else if (gate >= 10.f) gelu = gate;
    else {
        float x = convert_half(gate);
        float t = 0.7978845608028654f * (x + 0.044715f*x*x*x);
        gelu = convert_half(0.5f*x*(1.f+tanh(t)));
    }
    return convert_half_rte(gelu * up);
}

/* Four SG16 tiles of M16xN32 cover M32xN64. Both projections reuse the
 * same input fragment, accumulate separately in FP32 and store one FP16 H. */
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64,1,1)))
__kernel void xe_f16_gate_up(__global const uchar *gate_q, __global const half *gate_d,
                             __global const uchar *up_q, __global const half *up_d,
                             __global const half *input, __global half *output,
                             __global const int2 *tiles, __global const int *offsets,
                             int columns, int expert_stride) {
    int row_base = get_group_id(0) * 32, limit = 512;
    if (expert_stride) {
        int2 tile = tiles[get_group_id(0)];
        if (tile.x < 0) return;
        size_t groups = (size_t)tile.x * expert_stride / 8 * 88;
        gate_q += groups * 128;
        up_q += groups * 128;
        gate_d += groups * 8;
        up_d += groups * 8;
        row_base = tile.y;
        limit = offsets[tile.x + 1];
    }
    int sg = get_sub_group_id(), lane = get_sub_group_local_id();
    int row = row_base + (sg / 2) * 16;
    int column = get_group_id(1) * 64 + (sg % 2) * 32 + lane;
    float8 gate[2][2], up[2][2];
    for (int r = 0; r < 2; ++r)
        for (int j = 0; j < 2; ++j) {
            gate[r][j] = (float8)0;
            up[r][j] = (float8)0;
        }
    for (int b = 0; b < 88; ++b) {
        #pragma unroll
        for (int side = 0; side < 2; ++side) {
            short8 x[2];
            for (int r = 0; r < 2; ++r)
                for (int i = 0; i < 8; ++i) {
                    int m = row + r*8 + i;
                    x[r][i] = m < limit ? as_short(input[(size_t)m*2816 + b*32 + side*16 + lane]) : 0;
                }
            for (int j = 0; j < 2; ++j) {
                int8 wg = xe_gate_up_weights(gate_q, gate_d, column + j*16, b, side);
                int8 wu = xe_gate_up_weights(up_q, up_d, column + j*16, b, side);
                for (int r = 0; r < 2; ++r) {
                    gate[r][j] = intel_sub_group_f16_f16_matrix_mad_k16(x[r], wg, gate[r][j]);
                    up[r][j] = intel_sub_group_f16_f16_matrix_mad_k16(x[r], wu, up[r][j]);
                }
            }
        }
    }
    for (int r = 0; r < 16 && row + r < limit; ++r)
        for (int j = 0; j < 2; ++j) {
            size_t dest = (size_t)(row+r)*columns + column + j*16;
            output[dest] = xe_gate_up_activation(gate[r/8][j][r%8], up[r/8][j][r%8]);
        }
}

#ifdef XE_F16_BLOCK_READ_2D
void __attribute__((overloadable)) intel_sub_group_2d_block_read_16b_8r16x1c(
        __global void *, int, int, int, int2, __private ushort *);

static inline short8 xe_f16_read_8x16(__global const half *input, int pitch_bytes,
                                     int rows, int x, int y) {
    short8 values;
    intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)input,
        pitch_bytes, rows, pitch_bytes, (int2)(x, y), (__private ushort *)&values);
    return values;
}
#endif

static inline __attribute__((always_inline)) void xe_f16_gate_up_tile(
        __global const uchar *gate_q, __global const half *gate_d,
        __global const uchar *up_q, __global const half *up_d,
        __global const half *input, __global half *output,
        int row, int limit, int column, int columns, int lane, int row_blocks, int half_unpack) {
    float8 gate[2][2], up[2][2];
    for (int r = 0; r < row_blocks; ++r)
        for (int j = 0; j < 2; ++j) {
            gate[r][j] = (float8)0;
            up[r][j] = (float8)0;
        }
    for (int b = 0; b < 88; ++b) {
        xe_gate_up_q4_block packed_gate[2], packed_up[2];
        if (half_unpack) {
            for (int j = 0; j < 2; ++j) {
                packed_gate[j] = xe_gate_up_load(gate_q, gate_d, column + j*16, b);
                packed_up[j] = xe_gate_up_load(up_q, up_d, column + j*16, b);
            }
        }
        #pragma unroll
        for (int side = 0; side < 2; ++side) {
            short8 x[2];
            for (int r = 0; r < row_blocks; ++r) {
#ifdef XE_F16_BLOCK_READ_2D
                if (half_unpack) {
                    /* The packed expert ends at limit. The surface returns zero for later rows. */
                    x[r] = xe_f16_read_8x16(input, 2816 * 2, limit, b * 32 + side * 16, row + r * 8);
                    continue;
                }
#endif
                for (int i = 0; i < 8; ++i) {
                    int m = row + r*8 + i;
                    x[r][i] = m < limit ? as_short(input[(size_t)m*2816 + b*32 + side*16 + lane]) : 0;
                }
            }
            for (int j = 0; j < 2; ++j) {
                int8 wg = half_unpack ? xe_gate_up_unpack_half(packed_gate[j], side)
                                      : xe_gate_up_weights(gate_q, gate_d, column + j*16, b, side);
                int8 wu = half_unpack ? xe_gate_up_unpack_half(packed_up[j], side)
                                      : xe_gate_up_weights(up_q, up_d, column + j*16, b, side);
                for (int r = 0; r < row_blocks; ++r) {
                    gate[r][j] = intel_sub_group_f16_f16_matrix_mad_k16(x[r], wg, gate[r][j]);
                    up[r][j] = intel_sub_group_f16_f16_matrix_mad_k16(x[r], wu, up[r][j]);
                }
            }
        }
    }
    for (int r = 0; r < 8 * row_blocks && row + r < limit; ++r)
        for (int j = 0; j < 2; ++j) {
            size_t dest = (size_t)(row+r)*columns + column + j*16;
            output[dest] = xe_gate_up_activation(gate[r/8][j][r%8], up[r/8][j][r%8]);
        }
}

/* A routed subgroup with at most eight live rows needs one M8 band. */
static inline __attribute__((always_inline)) void xe_f16_routed_gate_up_body(__global const uchar *gate_q, __global const half *gate_d,
                             __global const uchar *up_q, __global const half *up_d,
                             __global const half *input, __global half *output,
                             __global const int2 *tiles, __global const int *offsets,
                             int columns, int expert_stride, int half_unpack) {
    int row_base = get_group_id(0) * 32, limit = 512;
    if (expert_stride) {
        int2 tile = tiles[get_group_id(0)];
        if (tile.x < 0) return;
        size_t groups = (size_t)tile.x * expert_stride / 8 * 88;
        gate_q += groups * 128;
        up_q += groups * 128;
        gate_d += groups * 8;
        up_d += groups * 8;
        row_base = tile.y;
        limit = offsets[tile.x + 1];
    }
    int sg = get_sub_group_id(), lane = get_sub_group_local_id();
    int row = row_base + (sg / 2) * 16;
    int column = get_group_id(1) * 64 + (sg % 2) * 32 + lane;
    if (row >= limit) return;
    if (limit - row <= 8)
        xe_f16_gate_up_tile(gate_q, gate_d, up_q, up_d, input, output, row, limit, column, columns, lane, 1, half_unpack);
    else
        xe_f16_gate_up_tile(gate_q, gate_d, up_q, up_d, input, output, row, limit, column, columns, lane, 2, half_unpack);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64,1,1)))
__kernel void xe_f16_routed_gate_up(__global const uchar *gate_q, __global const half *gate_d,
                             __global const uchar *up_q, __global const half *up_d,
                             __global const half *input, __global half *output,
                             __global const int2 *tiles, __global const int *offsets,
                             int columns, int expert_stride) {
    xe_f16_routed_gate_up_body(gate_q, gate_d, up_q, up_d, input, output, tiles, offsets,
                               columns, expert_stride, 0);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64,1,1)))
__kernel void xe_f16_routed_gate_up_half(__global const uchar *gate_q, __global const half *gate_d,
                             __global const uchar *up_q, __global const half *up_d,
                             __global const half *input, __global half *output,
                             __global const int2 *tiles, __global const int *offsets,
                             int columns, int expert_stride) {
    xe_f16_routed_gate_up_body(gate_q, gate_d, up_q, up_d, input, output, tiles, offsets,
                               columns, expert_stride, 1);
}

/* Four SG16s produce different rows of the same 32 output columns.
 * Each subgroup unpacks one K32 block for all four consumers. */
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64,1,1)))
__kernel void xe_f16_q4_dense_slm_half(__global const uchar *wq, __global const half *wd,
                                      __global const half *activation, __global float *out,
                                      int rows, int columns, int blocks) {
    __local int panel[4][2][2][8][16];
    int sg = get_sub_group_id(), lane = get_sub_group_local_id();
    int first_row = get_group_id(0) * 64;
    int col = get_group_id(1) * 32 + lane;
    int row = first_row + sg * 16;
    /* Only complete workgroups amortize the panel across all four row bands. */
    if (rows - first_row < 64) {
        int valid = min(16, rows - row);
        if (valid > 0)
            xe_f16_q4_tile(wq, wd, activation, out, columns, blocks, row, col, valid, 1);
        return;
    }
    float8 acc[2][2] = {{0}};
    for (int first = 0; first < blocks; first += 4) {
        int count = min(4, blocks - first);
        if (sg < count) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int n = col + j * 16;
                size_t group = (size_t)(n / 8) * blocks + first + sg;
                xe_gate_up_q4_block weight = {xe_gate_up_bytes(wq, group, n), wd[group * 8 + (n & 7)]};
                #pragma unroll
                for (int side = 0; side < 2; ++side) {
                    int8 fragment = xe_gate_up_unpack_half(weight, side);
                    #pragma unroll
                    for (int p = 0; p < 8; ++p)
                        panel[sg][side][j][p][lane] = fragment[p];
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int t = 0; t < count; ++t) {
            #pragma unroll
            for (int side = 0; side < 2; ++side) {
                short8 a[2];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
#ifdef XE_F16_BLOCK_READ_2D
                    a[i] = xe_f16_read_8x16(activation, blocks * 64, rows,
                        (first + t) * 32 + side * 16, row + i * 8);
#else
                    for (int r = 0; r < 8; ++r) {
                        size_t m = row + i * 8 + r;
                        a[i][r] = as_short(activation[(m * blocks + first + t) * 32 + side * 16 + lane]);
                    }
#endif
                }
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int8 w;
                    #pragma unroll
                    for (int p = 0; p < 8; ++p)
                        w[p] = panel[t][side][j][p][lane];
                    for (int i = 0; i < 2; ++i)
                        acc[i][j] = intel_sub_group_f16_f16_matrix_mad_k16(a[i], w, acc[i][j]);
                }
            }
        }
        if (first + 4 < blocks)
            barrier(CLK_LOCAL_MEM_FENCE);
    }
    #pragma unroll
    for (int r = 0; r < 16; ++r)
        for (int j = 0; j < 2; ++j)
            out[(size_t)(row + r) * columns + col + j * 16] = acc[r / 8][j][r % 8];
}
