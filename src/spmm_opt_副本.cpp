#include <vector>
#include <algorithm>
#include <cstring>
#include <omp.h>
#include <arm_neon.h>

void spmm_cpu_opt2(
    const int* __restrict__ ptr,
    const int* __restrict__ idx,
    const float* __restrict__ val,
    const float* __restrict__ vin,
    float* __restrict__ vout,
    int num_v,
    int INFEATURE,
    int k
) {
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