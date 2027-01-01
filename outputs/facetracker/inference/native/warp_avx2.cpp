#include <cstdint>
#include <immintrin.h>

namespace {
// Gather packed BGR bytes. At the final pixel, read one byte earlier so that
// the fourth byte of the 32-bit load also belongs to the image.
inline __m256i gather_bgr(const uint8_t* image, __m256i index, __m256i last) {
    const __m256i at_end = _mm256_cmpeq_epi32(index, last);
    const __m256i bytes = _mm256_add_epi32(index, _mm256_slli_epi32(index, 1));
    const __m256i safe = _mm256_add_epi32(bytes, at_end);
    const __m256i word = _mm256_i32gather_epi32(reinterpret_cast<const int*>(image), safe, 1);
    return _mm256_srlv_epi32(word, _mm256_and_si256(at_end, _mm256_set1_epi32(8)));
}

inline __m256 channel(__m256i bgr, int shift) {
    return _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(bgr, shift), _mm256_set1_epi32(255)));
}

inline __m256i upper_pixel(__m256 value, __m256i lower) {
    // Matches left + (x > left) in the scalar sampler, including exact integers.
    const __m256 above = _mm256_cmp_ps(value, _mm256_cvtepi32_ps(lower), _CMP_GT_OQ);
    return _mm256_sub_epi32(lower, _mm256_castps_si256(above));
}
}

int warp_row_avx2(const uint8_t* bgr, int width, int height, const float* affine,
                  int out_width, int row, int plane, float scale, float offset, float* nchw) {
    const __m256 zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.f);
    const __m256 max_x = _mm256_set1_ps(float(width-1)), max_y = _mm256_set1_ps(float(height-1));
    const __m256 ax = _mm256_set1_ps(affine[0]), ay = _mm256_set1_ps(affine[3]);
    const __m256 bx = _mm256_set1_ps(affine[1]*row), by = _mm256_set1_ps(affine[4]*row);
    const __m256 cx = _mm256_set1_ps(affine[2]), cy = _mm256_set1_ps(affine[5]);
    const __m256i pitch = _mm256_set1_epi32(width), last = _mm256_set1_epi32(width*height-1);
    const __m256i lanes = _mm256_setr_epi32(0,1,2,3,4,5,6,7);
    const __m256 gain = _mm256_set1_ps(scale), bias = _mm256_set1_ps(offset);
    int col = 0;
    for (; col+8 <= out_width; col+=8) {
        const __m256 columns = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_set1_epi32(col), lanes));
        const __m256 x = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(ax,columns),bx),cx);
        const __m256 y = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(ay,columns),by),cy);
        const __m256 in_x = _mm256_and_ps(_mm256_cmp_ps(x,zero,_CMP_GE_OQ), _mm256_cmp_ps(x,max_x,_CMP_LE_OQ));
        const __m256 in_y = _mm256_and_ps(_mm256_cmp_ps(y,zero,_CMP_GE_OQ), _mm256_cmp_ps(y,max_y,_CMP_LE_OQ));
        const __m256 inside = _mm256_and_ps(in_x,in_y);
        const __m256 sx = _mm256_and_ps(x,inside), sy = _mm256_and_ps(y,inside);
        const __m256i left = _mm256_cvttps_epi32(sx), top = _mm256_cvttps_epi32(sy);
        const __m256i right = upper_pixel(sx,left), bottom = upper_pixel(sy,top);
        const __m256 lx = _mm256_sub_ps(_mm256_cvtepi32_ps(right),sx);
        const __m256 ty = _mm256_sub_ps(_mm256_cvtepi32_ps(bottom),sy);
        const __m256 rx = _mm256_sub_ps(one,lx), bottom_weight = _mm256_sub_ps(one,ty);
        const __m256 tl = _mm256_mul_ps(lx,ty), tr = _mm256_mul_ps(rx,ty);
        const __m256 bl = _mm256_mul_ps(lx,bottom_weight), br = _mm256_mul_ps(rx,bottom_weight);
        const __m256i top_row = _mm256_mullo_epi32(pitch,top), bottom_row = _mm256_mullo_epi32(pitch,bottom);
        const __m256i a = gather_bgr(bgr,_mm256_add_epi32(top_row,left),last);
        const __m256i b = gather_bgr(bgr,_mm256_add_epi32(top_row,right),last);
        const __m256i c = gather_bgr(bgr,_mm256_add_epi32(bottom_row,left),last);
        const __m256i d = gather_bgr(bgr,_mm256_add_epi32(bottom_row,right),last);
        for (int ch=0; ch<3; ++ch) {
            const int shift = ch*8;
            // Keep the scalar multiply/add order before flooring the interpolated byte.
            __m256 sum = _mm256_add_ps(_mm256_mul_ps(tl,channel(a,shift)),_mm256_mul_ps(tr,channel(b,shift)));
            sum = _mm256_add_ps(sum,_mm256_mul_ps(bl,channel(c,shift)));
            sum = _mm256_add_ps(sum,_mm256_mul_ps(br,channel(d,shift)));
            const __m256 pixel = _mm256_and_ps(inside, _mm256_floor_ps(sum));
            _mm256_storeu_ps(nchw+(2-ch)*plane+row*out_width+col, _mm256_add_ps(_mm256_mul_ps(pixel,gain),bias));
        }
    }
    return col;
}
