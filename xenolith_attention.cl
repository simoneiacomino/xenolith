#pragma OPENCL EXTENSION cl_khr_fp16 : enable

/* Keep the vendor builtin imports visible to older offline frontends.
 * The Level Zero device compiler resolves them when it loads the module. */
float8 __attribute__((overloadable))
intel_sub_group_f16_f16_matrix_mad_k16(short8 a, int8 b, float8 acc);
void __attribute__((overloadable))
intel_sub_group_2d_block_read_32b_8r16x1c(__global void *, int, int, int, int2, __private uint *);
void __attribute__((overloadable))
intel_sub_group_2d_block_read_transform_16b_16r16x1c(__global void *, int, int, int, int2, __private uint *);
void __attribute__((overloadable))
intel_sub_group_2d_block_read_transpose_32b_16r8x1c(__global void *, int, int, int, int2, __private uint *);
void __attribute__((overloadable))
intel_sub_group_2d_block_write_32b_8r16x1c(__global void *, int, int, int, int2, __private uint *);

#define MATRIX_WG __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(64,1,1)))

// Each subgroup owns 32 query rows and 64 output columns, within one query head.
// Four A and four B fragments feed sixteen repeat-8 DPAS per reduction step.
static inline __attribute__((always_inline)) void product(
        __global const float *left, __global const half *right, __global float *out,
        int m, int n, int capacity, int pv) {
    const int pitch = max(16, (n+15)/16*16);
    const int width = pv ? pitch : 512, output_width = pv ? 512 : pitch;
    const int sg = get_sub_group_id(), h = get_group_id(2);
    const int col = get_group_id(0)*128 + (sg%2)*64;
    const int row = get_group_id(1)*64 + (sg/2)*32;
    if (row >= m || col >= output_width || (!pv && !n)) return;
    __global float *a_surface = (__global float *)(left + (size_t)h*m*width);
    __global half *b_surface = (__global half *)(right + (size_t)(h/8)*capacity*512);
    __global float *dst = out + (size_t)h*m*output_width;
    float8 acc[4][4];
    #pragma unroll
    for (int i=0;i<4;i++) {
        #pragma unroll
        for (int j=0;j<4;j++) acc[i][j]=(float8)0;
    }
    #pragma unroll 1
    for (int k=0; k<(pv ? n : 512); k+=16) {
        short8 a[4];
        int8 b[4];
        #pragma unroll
        for (int i=0;i<4;i++) {
            float8 f;
            intel_sub_group_2d_block_read_32b_8r16x1c(a_surface,width*4,m,width*4,
                (int2)(k,row+8*i),(__private uint *)&f);
            a[i]=as_short8(convert_half8_rte(f));
        }
        #pragma unroll
        for (int j=0;j<4;j++) {
            if (pv) {
                intel_sub_group_2d_block_read_transform_16b_16r16x1c(b_surface,1024,n,1024,
                    (int2)(col+16*j,k),(__private uint *)&b[j]);
            } else {
                intel_sub_group_2d_block_read_transpose_32b_16r8x1c(b_surface,1024,n,1024,
                    (int2)(k/2,col+16*j),(__private uint *)&b[j]);
            }
        }
        #pragma unroll
        for (int i=0;i<4;i++) {
            #pragma unroll
            for (int j=0;j<4;j++)
                acc[i][j]=intel_sub_group_f16_f16_matrix_mad_k16(a[i],b[j],acc[i][j]);
        }
    }
    #pragma unroll
    for (int i=0;i<4;i++) {
        #pragma unroll
        for (int j=0;j<4;j++) {
            intel_sub_group_2d_block_write_32b_8r16x1c(dst,output_width*4,m,output_width*4,
                (int2)(col+16*j,row+8*i),(__private uint *)&acc[i][j]);
        }
    }
}

MATRIX_WG __kernel void qk(__global const float *q, __global const half *keys,
                          __global float *score, int m, int n, int capacity) {
    product(q, keys, score, m, n, capacity, 0);
}

MATRIX_WG __kernel void pv(__global const float *probability, __global const half *values,
                          __global float *out, int m, int n, int capacity) {
    product(probability, values, out, m, n, capacity, 1);
}

__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(256,1,1)))
__kernel void softmax(__global const float *scores, __global float *probabilities,
                      int m, int n, int offset) {
    const int pitch=max(16,(n+15)/16*16);
    const int row=get_group_id(0), valid=min(n,offset+row%m+1);
    const int tid=get_local_id(0), sg=get_sub_group_id(), lane=get_sub_group_local_id();
    __local float maxima[16], sums[16];
    float values[32], top=-INFINITY;
    #pragma unroll
    for (int i=0;i<32;i++) {
        int col=tid+256*i;
        values[i]=col<valid ? scores[(size_t)row*pitch+col] : -INFINITY;
        top=fmax(top,values[i]);
    }
    top=sub_group_reduce_max(top);
    if (!lane) maxima[sg]=top;
    barrier(CLK_LOCAL_MEM_FENCE);
    top=sub_group_reduce_max(maxima[lane]);
    float sum=0;
    #pragma unroll
    for (int i=0;i<32;i++) {
        values[i]=tid+256*i<valid ? exp(values[i]-top) : 0.0f;
        sum+=values[i];
    }
    sum=sub_group_reduce_add(sum);
    if (!lane) sums[sg]=sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    sum=sub_group_reduce_add(sums[lane]);
    float inv=valid ? 1.0f/sum : 0.0f;
    #pragma unroll
    for (int i=0;i<32;i++) {
        int col=tid+256*i;
        if(col<pitch) probabilities[(size_t)row*pitch+col]=values[i]*inv;
    }
}
