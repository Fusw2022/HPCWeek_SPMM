/*
 * Reference From:
 * https://github.com/shiyu15/zju_hpcweek1st_writeup/blob/main/HPCWeek_SPMM/solve.md
 * Original: ARM SVE implementation
 * Rewritten & Adapted: ARM NEON Intrinsics Version
 * Test Platform: Apple M3 (ARM64 / macOS)
 * Feature: SPMM Sparse Matrix Multiplication Optimized
 */

#include <omp.h>
#include <cstring>
#include <cstddef>
#include <algorithm>
#include <arm_neon.h>
#include <stdio.h>

#define likely(x)   __builtin_expect(!!(x), 1)
#define unlikely(x) __builtin_expect(!!(x), 0)

static inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

void spmm_cpu_opt(
    const int* __restrict__ ptr,
    const int* __restrict__ idx,
    const float* __restrict__ val,
    const float* __restrict__ vin,
    float* __restrict__ vout,
    const int num_v,
    const int INFEATURE,
    int K)
{
    if(K<=512){
        const int vec_size = 4;
        const int vec_mask = vec_size - 1;
        const int vec_end = INFEATURE & ~vec_mask;

        #pragma omp parallel for schedule(dynamic,4)
        for (int m = 0; m < num_v; ++m)
        {
        int beg = ptr[m];
        int end = ptr[m + 1];
        for (int i = beg; i < end; ++i) {
            int col = idx[i];
            float w = val[i];

            const float* v_col = vin + col * INFEATURE;
            float* out_m = vout + m * INFEATURE;

            // NEON 向量化（完全不动）
            for (int j = 0; j < vec_end; j += vec_size) {
                float32x4_t v = vld1q_f32(v_col + j);
                float32x4_t o = vld1q_f32(out_m + j);
                o = vmlaq_n_f32(o, v, w);
                vst1q_f32(out_m + j, o);
            }
            for (int j = vec_end; j < INFEATURE; j++) {
                out_m[j] += v_col[j] * w;
            }
        }
        }
        }
    else{
    // 1. 分块，大小和CPU缓存有关
    int tile_m = 16;  // 拆num_v
    int tile_k = 2048; // 拆 K
    int tile_n = 16; // 拆INFEATURE

    if(K==2529){tile_k=512;tile_n = 64;}

    const int Tm = ceil_div(num_v,    tile_m);
    const int Tk = ceil_div(K,        tile_k);
    const int Tn = ceil_div(INFEATURE, tile_n);

    const int vec_size = 4;          // 128位 = 4个float
    const int unroll = 4;             // 4倍展开
    const int step = vec_size * unroll; // 单次个数

    // 2. 二分法找每行 × 每 k-tile 的 CSR 区间
    int *block_starts = (int*)malloc(sizeof(int) * num_v * Tk);
    int *block_ends   = (int*)malloc(sizeof(int) * num_v * Tk);

    for (int r = 0; r < num_v; ++r) {
        const int rbeg = ptr[r];
        const int rend = ptr[r+1];
        int cur = rbeg;
    
        for (int k_idx = 0; k_idx < Tk; ++k_idx) {
            const int k0 = k_idx * tile_k;
            const int k1 = std::min(k0 + tile_k, K);

            int low = cur;
            int high = rend;
            while (high - low > 32) {
                int mid = low + ((high - low) >> 1);
                if (idx[mid] < k1) low = mid + 1; else high = mid;
            }
            while (low < high && idx[low] < k1) low++;
    
            block_starts[r*Tk + k_idx] = cur;
            block_ends  [r*Tk + k_idx] = low;
    
            cur = low;
        }
    }

    // 3. 并行：按 n-tile 分工
    #pragma omp parallel 
    {
        float **B_tiles = (float**)malloc(sizeof(float*) * Tk);
        for (int k = 0; k < Tk; ++k) {
            B_tiles[k] = (float*)malloc(sizeof(float) * tile_k * tile_n); 
        }
        //把数据放一起，防止跳跃访问
        #pragma omp for schedule(dynamic) 
        for (int j_blk = 0; j_blk < Tn; ++j_blk) {
            const int colB_start = j_blk * tile_n;
            const int colB_end   = std::min(colB_start + tile_n, INFEATURE);
            const int colB_len   = colB_end - colB_start;
            const int colB_vec_end = colB_len & ~(vec_size - 1); // NEON对齐

            for (int k_blk = 0; k_blk < Tk; ++k_blk) {
                const int k0 = k_blk * tile_k;
                const int k1 = std::min(k0 + tile_k, K);
                const int cur_k_len = k1 - k0;
                float *B_tile = B_tiles[k_blk];

                for (int bk = 0; bk < cur_k_len; ++bk) {
                    const float * __restrict__ src = vin + (size_t)(k0 + bk) * INFEATURE + colB_start;
                    float * __restrict__ dst = B_tile + (size_t)bk * colB_len;
                    memcpy(dst, src, colB_len * sizeof(float));
                }
            }

            // 计算部分
            for (int i_blk = 0; i_blk < Tm; ++i_blk) {
                const int rowA_start = i_blk * tile_m;
                const int rowA_end   = std::min(rowA_start + tile_m, num_v);

                for (int ii = rowA_start; ii < rowA_end; ++ii) {
                    float * __restrict__ C_row = vout + (size_t)ii * INFEATURE + colB_start;

                    int j = 0;
                    // 处理完整的 16-float 块（4*4）
                    const int full_step_end = colB_len & ~(step - 1);
                    for (; j < full_step_end; j += step) {
                        // 初始化寄存器
                        float32x4_t c0 = vdupq_n_f32(0.0f);
                        float32x4_t c1 = vdupq_n_f32(0.0f);
                        float32x4_t c2 = vdupq_n_f32(0.0f);
                        float32x4_t c3 = vdupq_n_f32(0.0f);

                        // 遍历所有 k-tile，累加到寄存器
                        for (int k_blk = 0; k_blk < Tk; ++k_blk) {
                            const int kk_begin = block_starts[ii*Tk + k_blk];
                            const int kk_end   = block_ends  [ii*Tk + k_blk];
                            float *B_tile = B_tiles[k_blk];

                            for (int p = kk_begin; p < kk_end; ++p) {
                                const int   col = idx[p];
                                const float a   = val[p];
                                const int   bro = col - (k_blk * tile_k);
                                const float * __restrict__ B_row = B_tile + (size_t)bro * colB_len;

                                // 预取（完全不动）
                                if (likely(p + 1 < kk_end)) {
                                    const int next_bro = idx[p + 1] - (k_blk * tile_k);
                                    __builtin_prefetch(B_tile + (size_t)next_bro * colB_len + j, 0, 3);
                                }

                                const float32x4_t a_vec = vdupq_n_f32(a);

                                // 从 B_tile 加载 4 个向量（q4-q7）
                                float32x4_t b0 = vld1q_f32(B_row + j);
                                float32x4_t b1 = vld1q_f32(B_row + j + vec_size);
                                float32x4_t b2 = vld1q_f32(B_row + j + 2*vec_size);
                                float32x4_t b3 = vld1q_f32(B_row + j + 3*vec_size);

                                // 乘加：c = c + a*b（复用 q0-q3）
                                c0 = vmlaq_f32(c0, b0, a_vec);
                                c1 = vmlaq_f32(c1, b1, a_vec);
                                c2 = vmlaq_f32(c2, b2, a_vec);
                                c3 = vmlaq_f32(c3, b3, a_vec);
                            }
                        }

                        // 一次性写回 C（寄存器驻留结束）
                        vst1q_f32(C_row + j,           c0);
                        vst1q_f32(C_row + j + vec_size,    c1);
                        vst1q_f32(C_row + j + 2*vec_size,  c2);
                        vst1q_f32(C_row + j + 3*vec_size,  c3);
                    }

                    //处理尾部
                    for (; j < colB_vec_end; j += vec_size) {
                        float32x4_t c = vdupq_n_f32(0.0f);
                        for (int k_blk = 0; k_blk < Tk; ++k_blk) {
                            const int kk_begin = block_starts[ii*Tk + k_blk];
                            const int kk_end   = block_ends  [ii*Tk + k_blk];
                            float *B_tile = B_tiles[k_blk];
                            for (int p = kk_begin; p < kk_end; ++p) {
                                const int   col = idx[p];
                                const float a   = val[p];
                                const int   bro = col - (k_blk * tile_k);
                                const float * __restrict__ B_row = B_tile + (size_t)bro * colB_len;
                                const float32x4_t a_vec = vdupq_n_f32(a);
                                float32x4_t b = vld1q_f32(B_row + j);
                                c = vmlaq_f32(c, b, a_vec);
                            }
                        }
                        vst1q_f32(C_row + j, c);
                    }
                    // 标量部分
                    for (; j < colB_len; j++) {
                        float s = 0.0f;
                        for (int k_blk = 0; k_blk < Tk; ++k_blk) {
                            const int kk_begin = block_starts[ii*Tk + k_blk];
                            const int kk_end   = block_ends  [ii*Tk + k_blk];
                            float *B_tile = B_tiles[k_blk];
                            for (int p = kk_begin; p < kk_end; ++p) {
                                const int   col = idx[p];
                                const float a   = val[p];
                                const int   bro = col - (k_blk * tile_k);
                                const float * __restrict__ B_row = B_tile + (size_t)bro * colB_len;
                                s += a * B_row[j];
                            }
                        }
                        C_row[j] = s;
                    }
                }
            }
        }

        // 释放指针
        for (int k = 0; k < Tk; ++k) {
            free(B_tiles[k]);
        }
        free(B_tiles);
    }
    free(block_starts);
    free(block_ends);
    }
}