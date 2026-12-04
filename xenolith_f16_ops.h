#pragma OPENCL EXTENSION cl_khr_fp16 : enable
/* The offline compiler emits an import. The device compiler resolves it. */
float8 __attribute__((overloadable))
intel_sub_group_f16_f16_matrix_mad_k16(short8 a, int8 b, float8 acc);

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
