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
