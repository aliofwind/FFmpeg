/*
 * SIMD reconstruction kernels for AVS1 / AVS+.
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or modify it
 * under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation; either version 2.1 of the License, or
 * (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 * Lesser General Public License for more details.
 */

#include "config.h"
#include "libavutil/attributes.h"
#include "libavutil/cpu.h"
#include "libavutil/error.h"
#include "libavutil/intreadwrite.h"
#include "libavutil/x86/cpu.h"
#include "libavcodec/cavsdsp.h"

#if HAVE_INTRINSICS_SSE2 && defined(__SSE2__)
#include <emmintrin.h>

static av_always_inline __m128i select16(__m128i mask, __m128i a, __m128i b)
{
    return _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b));
}

static av_always_inline __m128i load8(const uint8_t *p)
{
    return _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i *)p), _mm_setzero_si128());
}

static av_always_inline void store8(uint8_t *p, __m128i a)
{
    _mm_storel_epi64((__m128i *)p, _mm_packus_epi16(a, a));
}

static av_always_inline __m128i abs16(__m128i a)
{
    __m128i sign = _mm_srai_epi16(a, 15);
    return _mm_sub_epi16(_mm_xor_si128(a, sign), sign);
}

static av_always_inline __m128i clip16(__m128i a, int tc)
{
    return _mm_max_epi16(_mm_set1_epi16(-tc), _mm_min_epi16(a, _mm_set1_epi16(tc)));
}

/* Eight independent edge samples. Weak filtering must use the newly clipped
 * P0/Q0 for the P1/Q1 update, but the original samples for its predicates. */
static av_always_inline void filter8(__m128i p[6], int alpha, int beta, int tc,
                                    __m128i active, int strong, int chroma)
{
    const __m128i a = _mm_set1_epi16(alpha), b = _mm_set1_epi16(beta);
    const __m128i four = _mm_set1_epi16(4), two = _mm_set1_epi16(2);
    __m128i p0 = p[2], q0 = p[3], dp = abs16(_mm_sub_epi16(p[0], p0));
    __m128i dq = abs16(_mm_sub_epi16(p[5], q0));
    __m128i d = abs16(_mm_sub_epi16(p0, q0));
    __m128i mask = _mm_and_si128(active, _mm_cmpgt_epi16(a, d));
    mask = _mm_and_si128(mask, _mm_cmpgt_epi16(b, abs16(_mm_sub_epi16(p[1], p0))));
    mask = _mm_and_si128(mask, _mm_cmpgt_epi16(b, abs16(_mm_sub_epi16(p[4], q0))));
    if (!_mm_movemask_epi8(mask))
        return;
    if (strong) {
        __m128i s = _mm_add_epi16(_mm_add_epi16(p0, q0), two);
        __m128i near = _mm_cmpgt_epi16(_mm_set1_epi16((alpha >> 2) + 2), d);
        __m128i mp = _mm_and_si128(mask, _mm_and_si128(near, _mm_cmpgt_epi16(b, dp)));
        __m128i mq = _mm_and_si128(mask, _mm_and_si128(near, _mm_cmpgt_epi16(b, dq)));
        __m128i pp = _mm_srli_epi16(_mm_add_epi16(_mm_slli_epi16(p[1], 1), s), 2);
        __m128i qq = _mm_srli_epi16(_mm_add_epi16(_mm_slli_epi16(p[4], 1), s), 2);
        p[2] = select16(mask, select16(mp, _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(p[1], p0), s), 2), pp), p0);
        p[3] = select16(mask, select16(mq, _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(p[4], q0), s), 2), qq), q0);
        if (!chroma) {
            p[1] = select16(mp, pp, p[1]);
            p[4] = select16(mq, qq, p[4]);
        }
    } else {
        __m128i diff = _mm_sub_epi16(q0, p0);
        __m128i delta = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(
            _mm_add_epi16(_mm_slli_epi16(diff, 1), diff), _mm_sub_epi16(p[1], p[4])), four), 3);
        delta = _mm_and_si128(mask, clip16(delta, tc));
        p[2] = _mm_min_epi16(_mm_set1_epi16(255), _mm_max_epi16(_mm_setzero_si128(), _mm_add_epi16(p0, delta)));
        p[3] = _mm_min_epi16(_mm_set1_epi16(255), _mm_max_epi16(_mm_setzero_si128(), _mm_sub_epi16(q0, delta)));
        if (!chroma) {
            __m128i mp = _mm_and_si128(mask, _mm_cmpgt_epi16(b, dp));
            __m128i mq = _mm_and_si128(mask, _mm_cmpgt_epi16(b, dq));
            diff = _mm_sub_epi16(p[2], p[1]);
            delta = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(
                _mm_add_epi16(_mm_slli_epi16(diff, 1), diff), _mm_sub_epi16(p[0], p[3])), four), 3);
            p[1] = _mm_add_epi16(p[1], _mm_and_si128(mp, clip16(delta, tc)));
            diff = _mm_sub_epi16(p[4], p[3]);
            delta = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(
                _mm_add_epi16(_mm_slli_epi16(diff, 1), diff), _mm_sub_epi16(p[2], p[5])), four), 3);
            p[4] = _mm_sub_epi16(p[4], _mm_and_si128(mq, clip16(delta, tc)));
        }
    }
}

static av_always_inline void transpose8(__m128i r[8])
{
    __m128i t[8], u[8];
    for (int i = 0; i < 4; i++) {
        t[2*i]   = _mm_unpacklo_epi8(r[2*i], r[2*i+1]);
        t[2*i+1] = _mm_unpackhi_epi8(r[2*i], r[2*i+1]);
    }
    u[0] = _mm_unpacklo_epi16(t[0], t[2]);
    u[1] = _mm_unpackhi_epi16(t[0], t[2]);
    u[2] = _mm_unpacklo_epi16(t[4], t[6]);
    u[3] = _mm_unpackhi_epi16(t[4], t[6]);
    t[0] = _mm_unpacklo_epi32(u[0], u[2]);
    t[1] = _mm_unpackhi_epi32(u[0], u[2]);
    t[2] = _mm_unpacklo_epi32(u[1], u[3]);
    t[3] = _mm_unpackhi_epi32(u[1], u[3]);
    for (int i = 0; i < 4; i++) {
        r[2*i]   = t[i];
        r[2*i+1] = _mm_srli_si128(t[i], 8);
    }
}

static av_always_inline void deblock(uint8_t *d, ptrdiff_t stride, int alpha,
                                    int beta, int tc, int bs1, int bs2,
                                    int vertical, int chroma)
{
    const int strong = bs1 == 2;
    const int length = chroma ? 8 : 16;
    for (int offset = 0; offset < length; offset += 8) {
        __m128i p[6], r[8], active;
        if (chroma)
            active = _mm_set_epi16(bs2 ? -1 : 0, bs2 ? -1 : 0, bs2 ? -1 : 0, bs2 ? -1 : 0,
                                  bs1 ? -1 : 0, bs1 ? -1 : 0, bs1 ? -1 : 0, bs1 ? -1 : 0);
        else
            active = _mm_set1_epi16((offset ? bs2 : bs1) ? -1 : 0);
        if (!strong && !_mm_movemask_epi8(active))
            continue;
        if (strong)
            active = _mm_set1_epi16(-1);
        if (vertical) {
            /* Exactly six source bytes per row; no reads outside the C footprint. */
            for (int i = 0; i < 8; i++) {
                const uint8_t *s = d + (offset+i)*stride - 3;
                r[i] = _mm_cvtsi64_si128((int64_t)((uint64_t)AV_RN32(s) | (uint64_t)AV_RN16(s+4) << 32));
            }
            transpose8(r);
            for (int i = 0; i < 6; i++)
                p[i] = _mm_unpacklo_epi8(r[i], _mm_setzero_si128());
        } else {
            for (int i = 0; i < 6; i++)
                p[i] = load8(d + offset + (i-3)*stride);
        }
        filter8(p, alpha, beta, tc, active, strong, chroma);
        if (vertical) {
            for (int i = 0; i < 6; i++)
                r[i] = _mm_packus_epi16(p[i], p[i]);
            r[6] = r[7] = _mm_setzero_si128();
            transpose8(r);
            for (int i = 0; i < 8; i++) {
                /* Only P1/P0/Q0/Q1 can change. */
                AV_WN32(d + (offset+i)*stride - 2, _mm_cvtsi128_si32(_mm_srli_si128(r[i], 1)));
            }
        } else {
            for (int i = 1; i <= 4; i++)
                store8(d + offset + (i-3)*stride, p[i]);
        }
    }
}

#define FILTER(name, v, c) \
static void cavs_filter_##name##_sse2(uint8_t *d, ptrdiff_t stride, int a, int b, int tc, int bs1, int bs2) \
{ deblock(d, stride, a, b, tc, bs1, bs2, v, c); }
FILTER(lv, 1, 0)
FILTER(lh, 0, 0)
FILTER(cv, 1, 1)
FILTER(ch, 0, 1)

static av_always_inline __m128i lowpass8(const uint8_t *s)
{
    return _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(load8(s), load8(s+2)),
                         _mm_add_epi16(_mm_slli_epi16(load8(s+1), 1), _mm_set1_epi16(2))), 2);
}

static void pred_vert_sse2(uint8_t *d, uint8_t *top, uint8_t *left, ptrdiff_t stride)
{
    __m128i a = _mm_loadl_epi64((const __m128i *)(top+1));
    for (int y = 0; y < 8; y++)
        _mm_storel_epi64((__m128i *)(d+y*stride), a);
}

static void pred_horiz_sse2(uint8_t *d, uint8_t *top, uint8_t *left, ptrdiff_t stride)
{
    __m128i l = _mm_loadl_epi64((const __m128i *)(left+1));
    __m128i a, b, rows[4];
    l = _mm_unpacklo_epi8(l,l);
    a = _mm_unpacklo_epi16(l,l);
    b = _mm_unpackhi_epi16(l,l);
    rows[0] = _mm_unpacklo_epi32(a,a);
    rows[1] = _mm_unpackhi_epi32(a,a);
    rows[2] = _mm_unpacklo_epi32(b,b);
    rows[3] = _mm_unpackhi_epi32(b,b);
    for (int i = 0; i < 4; i++) {
        _mm_storel_epi64((__m128i *)(d+2*i*stride), rows[i]);
        _mm_storel_epi64((__m128i *)(d+(2*i+1)*stride), _mm_srli_si128(rows[i],8));
    }
}

static void pred_dc_sse2(uint8_t *d, uint8_t *top, uint8_t *left, ptrdiff_t stride)
{
    for (int y = 0; y < 8; y++)
        _mm_storel_epi64((__m128i *)(d+y*stride), _mm_set1_epi8(128));
}

static void pred_lp_sse2(uint8_t *d, uint8_t *top, uint8_t *left, ptrdiff_t stride)
{
    __m128i t = lowpass8(top);
    for (int y = 0; y < 8; y++) {
        int l = (left[y] + 2*left[y+1] + left[y+2] + 2) >> 2;
        store8(d+y*stride, _mm_srli_epi16(_mm_add_epi16(t, _mm_set1_epi16(l)), 1));
    }
}

static void pred_lp_top_sse2(uint8_t *d, uint8_t *top, uint8_t *left, ptrdiff_t stride)
{
    __m128i t = lowpass8(top);
    for (int y = 0; y < 8; y++)
        store8(d+y*stride, t);
}

static void pred_lp_left_sse2(uint8_t *d, uint8_t *top, uint8_t *left, ptrdiff_t stride)
{
    for (int y = 0; y < 8; y++) {
        int l = (left[y] + 2*left[y+1] + left[y+2] + 2) >> 2;
        _mm_storel_epi64((__m128i *)(d+y*stride), _mm_set1_epi8(l));
    }
}

static void pred_down_left_sse2(uint8_t *d, uint8_t *top, uint8_t *left, ptrdiff_t stride)
{
    for (int y = 0; y < 8; y++)
        store8(d+y*stride, _mm_srli_epi16(_mm_add_epi16(lowpass8(top+y+1), lowpass8(left+y+1)), 1));
}

static void pred_down_right_sse2(uint8_t *d, uint8_t *top, uint8_t *left, ptrdiff_t stride)
{
    uint8_t line[24];
    __m128i t = lowpass8(top), l = lowpass8(left);
    uint8_t tb[8], lb[8];
    store8(tb, t);
    store8(lb, l);
    for (int i = 0; i < 7; i++) {
        line[8+i] = tb[i];
        line[6-i] = lb[i];
    }
    line[7] = (left[1] + 2*top[0] + top[1] + 2) >> 2;
    for (int y = 0; y < 8; y++)
        _mm_storel_epi64((__m128i *)(d+y*stride), _mm_loadl_epi64((const __m128i *)(line+7-y)));
}

static void pred_plane_sse2(uint8_t *d, uint8_t *top, uint8_t *left, ptrdiff_t stride)
{
    int ih = 0, iv = 0;
    __m128i x = _mm_setr_epi16(-3, -2, -1, 0, 1, 2, 3, 4);
    for (int i = 0; i < 4; i++) {
        ih += (i+1) * (top[5+i] - top[3-i]);
        iv += (i+1) * (left[5+i] - left[3-i]);
    }
    ih = (17*ih + 16) >> 5;
    iv = (17*iv + 16) >> 5;
    x = _mm_add_epi16(_mm_mullo_epi16(x, _mm_set1_epi16(ih)),
                     _mm_set1_epi16(((top[8]+left[8]) << 4) - 3*iv + 16));
    for (int y = 0; y < 8; y++) {
        store8(d+y*stride, _mm_srai_epi16(x, 5));
        x = _mm_add_epi16(x, _mm_set1_epi16(iv));
    }
}

/* QPEL uses 32-bit lanes for the wide quarter-sample intermediates. */
#define V __m128i
#define LANES 4
#define SUFFIX sse2
#define TARGET
#define Z() _mm_setzero_si128()
#define SET(x) _mm_set1_epi32(x)
#define ADD(a,b) _mm_add_epi32(a,b)
#define SUB(a,b) _mm_sub_epi32(a,b)
#define SHL(a,n) _mm_slli_epi32(a,n)
#define SAR(a,n) _mm_srai_epi32(a,n)
#define LOAD(p) _mm_unpacklo_epi16(_mm_unpacklo_epi8(_mm_cvtsi32_si128(AV_RN32(p)), Z()), Z())
#define STORE(p,a,avg) do { \
    __m128i t = _mm_packs_epi32(a,a); \
    t = _mm_packus_epi16(t,t); \
    if (avg) t = _mm_avg_epu8(t, _mm_cvtsi32_si128(AV_RN32(p))); \
    AV_WN32(p, _mm_cvtsi128_si32(t)); \
} while (0)
#include "cavs_qpel_simd.h"

static av_always_inline __m128i mul32(__m128i a, __m128i b)
{
    __m128i lo = _mm_mul_epu32(a, b);
    __m128i hi = _mm_mul_epu32(_mm_srli_si128(a, 4), _mm_srli_si128(b, 4));
    return _mm_unpacklo_epi64(_mm_unpacklo_epi32(lo, hi),
                             _mm_unpackhi_epi32(lo, hi));
}

static int dequant_sse2(int16_t *dst, const int16_t *level, const uint8_t *run,
                        const uint8_t *scan, const uint8_t *weight,
                        int mul, int shift, int count)
{
    int pos = -1;
    /* Sparse weighted coefficients are faster in the scalar 64-bit loop. */
    if (weight)
        return ff_cavs_dequant_c(dst,level,run,scan,weight,mul,shift,count);
    const int round = 1 << (shift-1);
    while (count >= 4) {
        int index[4], valid = 4;
        int32_t values[4];
        __m128i l, result;
        count -= 4;
        for (int j = 3; j >= 0; j--) {
            pos += run[count+j];
            if ((unsigned)pos > 63) {
                valid = 3-j;
                break;
            }
            index[j] = scan[pos];
        }
        if (valid < 4) {
            for (int j = 3; j >= 4-valid; j--) {
                dst[index[j]] = (level[count+j]*mul + round) >> shift;
            }
            return AVERROR_INVALIDDATA;
        }
        l = _mm_loadl_epi64((const __m128i *)(level+count));
        l = _mm_unpacklo_epi16(l, _mm_srai_epi16(l, 15));
        result = _mm_sra_epi32(_mm_add_epi32(mul32(l, _mm_set1_epi32(mul)), _mm_set1_epi32(round)),
                               _mm_cvtsi32_si128(shift));
        _mm_storeu_si128((__m128i *)values, result);
        for (int j = 3; j >= 0; j--)
            dst[index[j]] = values[j];
    }
    while (--count >= 0) {
        pos += run[count];
        if ((unsigned)pos > 63)
            return AVERROR_INVALIDDATA;
        dst[scan[pos]] = (level[count]*mul + round) >> shift;
    }
    return 0;
}

#if HAVE_AVX2 && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define V __m256i
#define LANES 8
#define SUFFIX avx2
#define TARGET __attribute__((target("avx2")))
#define Z() _mm256_setzero_si256()
#define SET(x) _mm256_set1_epi32(x)
#define ADD(a,b) _mm256_add_epi32(a,b)
#define SUB(a,b) _mm256_sub_epi32(a,b)
#define SHL(a,n) _mm256_slli_epi32(a,n)
#define SAR(a,n) _mm256_srai_epi32(a,n)
#define LOAD(p) _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(p)))
#define STORE(p,a,avg) do { \
    __m128i t = _mm_packs_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a,1)); \
    t = _mm_packus_epi16(t,t); \
    if (avg) t = _mm_avg_epu8(t, _mm_loadl_epi64((const __m128i *)(p))); \
    _mm_storel_epi64((__m128i *)(p), t); \
} while (0)
#include "cavs_qpel_simd.h"
#define CAVS_AVX2 1

static __attribute__((target("avx2"))) int
dequant_avx2(int16_t *dst, const int16_t *level, const uint8_t *run,
             const uint8_t *scan, const uint8_t *weight,
             int mul, int shift, int count)
{
    int pos = -1;
    /* Sparse weighted coefficients are faster in the scalar 64-bit loop. */
    if (weight)
        return ff_cavs_dequant_c(dst,level,run,scan,weight,mul,shift,count);
    const int round = 1 << (shift-1);
    while (count >= 8) {
        int index[8], valid = 8;
        int32_t values[8];
        __m256i l, result;
        count -= 8;
        for (int j = 7; j >= 0; j--) {
            pos += run[count+j];
            if ((unsigned)pos > 63) {
                valid = 7-j;
                break;
            }
            index[j] = scan[pos];
        }
        if (valid < 8) {
            for (int j = 7; j >= 8-valid; j--) {
                dst[index[j]] = (level[count+j]*mul + round) >> shift;
            }
            return AVERROR_INVALIDDATA;
        }
        l = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(level+count)));
        result = _mm256_sra_epi32(_mm256_add_epi32(_mm256_mullo_epi32(l,_mm256_set1_epi32(mul)),
                                                 _mm256_set1_epi32(round)),_mm_cvtsi32_si128(shift));
        _mm256_storeu_si256((__m256i *)values,result);
        for (int j = 7; j >= 0; j--)
            dst[index[j]] = values[j];
    }
    while (--count >= 0) {
        pos += run[count];
        if ((unsigned)pos > 63)
            return AVERROR_INVALIDDATA;
        dst[scan[pos]] = (level[count]*mul + round) >> shift;
    }
    return 0;
}
#else
#define CAVS_AVX2 0
#endif
#endif

av_cold void ff_cavsdsp_init_simd(CAVSDSPContext *c)
{
#if HAVE_INTRINSICS_SSE2 && defined(__SSE2__)
    int flags = av_get_cpu_flags();
    if (X86_SSE2(flags)) {
        /* Keep the established SSE2 IDCT and fast integer/axis MC kernels. */
        for (int size = 0; size < 2; size++)
            for (int xy = 1; xy < 16; xy++) {
                if (HAVE_SSE2_EXTERNAL && (xy == 2 || xy == 4 || xy == 8 || xy == 12))
                    continue;
                c->put_cavs_qpel_pixels_tab[size][xy] = put_qpel_sse2[size][xy];
                c->avg_cavs_qpel_pixels_tab[size][xy] = avg_qpel_sse2[size][xy];
            }
        c->cavs_filter_lv = cavs_filter_lv_sse2;
        c->cavs_filter_lh = cavs_filter_lh_sse2;
        c->cavs_filter_cv = cavs_filter_cv_sse2;
        c->cavs_filter_ch = cavs_filter_ch_sse2;
        c->intra_pred_l[INTRA_L_VERT] = pred_vert_sse2;
        c->intra_pred_l[INTRA_L_HORIZ] = pred_horiz_sse2;
        c->intra_pred_l[INTRA_L_LP] = pred_lp_sse2;
        c->intra_pred_l[INTRA_L_DOWN_LEFT] = pred_down_left_sse2;
        c->intra_pred_l[INTRA_L_DOWN_RIGHT] = pred_down_right_sse2;
        c->intra_pred_l[INTRA_L_LP_LEFT] = pred_lp_left_sse2;
        c->intra_pred_l[INTRA_L_LP_TOP] = pred_lp_top_sse2;
        c->intra_pred_l[INTRA_L_DC_128] = pred_dc_sse2;
        c->intra_pred_c[INTRA_C_LP] = pred_lp_sse2;
        c->intra_pred_c[INTRA_C_HORIZ] = pred_horiz_sse2;
        c->intra_pred_c[INTRA_C_VERT] = pred_vert_sse2;
        c->intra_pred_c[INTRA_C_PLANE] = pred_plane_sse2;
        c->intra_pred_c[INTRA_C_LP_LEFT] = pred_lp_left_sse2;
        c->intra_pred_c[INTRA_C_LP_TOP] = pred_lp_top_sse2;
        c->intra_pred_c[INTRA_C_DC_128] = pred_dc_sse2;
        c->dequant = dequant_sse2;
    }
#if CAVS_AVX2
    if (X86_AVX2(flags)) {
        c->dequant = dequant_avx2;
        for (int size = 0; size < 2; size++)
            for (int xy = 1; xy < 16; xy++) {
                if (HAVE_SSE2_EXTERNAL && (xy == 2 || xy == 4 || xy == 8 || xy == 12))
                    continue;
                c->put_cavs_qpel_pixels_tab[size][xy] = put_qpel_avx2[size][xy];
                c->avg_cavs_qpel_pixels_tab[size][xy] = avg_qpel_avx2[size][xy];
            }
    }
#endif
#endif
}
