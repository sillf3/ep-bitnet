#pragma once
/*
 * EP-BitNet v5 CPU Acceleration Kernels (Zero-Dependency C++20 + AVX2 / AVX-512 VNNI)
 *
 * Implements 5 bit-identical BitLinear (W1.58/2-bit x A8) GEMV backends on the exact same
 * canonical 2-bit packed weights (4 ternary weights {-1, 0, +1} per uint8):
 *   1. SCALAR_TERNARY : Pure C++ multiplication-free add/sub reference (exact ground truth)
 *   2. FP32_SIMD      : Honest C++ AVX2/AVX-512 FMA float32 baseline (4-row tiled)
 *   3. AVX2_VPSIGNB   : Universal AVX2 multiplication-free 2-bit unpack + VPSIGNB + VPMADDUBSW
 *   4. AVX2_TMAC_LUT  : Microsoft T-MAC style 4-bit register LUT (VPSHUFB, 32-row tiled, 0 mults)
 *   5. AVX512_VNNI    : Native Zen-5/IceLake+ 512-bit 2-bit VPDPBUSD using sum(w*q) = sum(u*q) - sum(q)
 *
 * All 2-bit integer backends guarantee 0 integer error vs SCALAR_TERNARY.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace epzip {

enum class GemvBackend : int {
    SCALAR_TERNARY = 0,
    FP32_SIMD      = 1,
    AVX2_VPSIGNB   = 2,
    AVX2_TMAC_LUT  = 3,
    AVX512_VNNI    = 4,
};

inline const char* backend_name(GemvBackend b) {
    switch (b) {
        case GemvBackend::SCALAR_TERNARY: return "SCALAR_TERNARY";
        case GemvBackend::FP32_SIMD:      return "FP32_SIMD";
        case GemvBackend::AVX2_VPSIGNB:   return "AVX2_VPSIGNB";
        case GemvBackend::AVX2_TMAC_LUT:  return "AVX2_TMAC_LUT";
        case GemvBackend::AVX512_VNNI:    return "AVX512_VNNI";
    }
    return "UNKNOWN";
}

inline GemvBackend parse_backend(const char* s) {
    if (std::strcmp(s, "scalar") == 0) return GemvBackend::SCALAR_TERNARY;
    if (std::strcmp(s, "fp32") == 0) return GemvBackend::FP32_SIMD;
    if (std::strcmp(s, "avx2") == 0 || std::strcmp(s, "avx2_vpsignb") == 0) return GemvBackend::AVX2_VPSIGNB;
    if (std::strcmp(s, "tmac") == 0 || std::strcmp(s, "avx2_tmac") == 0) return GemvBackend::AVX2_TMAC_LUT;
    if (std::strcmp(s, "avx512") == 0 || std::strcmp(s, "avx512_vnni") == 0) return GemvBackend::AVX512_VNNI;
#ifdef __AVX512VNNI__
    return GemvBackend::AVX512_VNNI;
#else
    return GemvBackend::AVX2_VPSIGNB;
#endif
}

// 64-byte aligned buffer helper for zero-penalty AVX2/AVX-512 loads
template <typename T>
struct AlignedVec {
    T* ptr = nullptr;
    size_t n = 0;

    AlignedVec() = default;
    ~AlignedVec() { clear(); }
    AlignedVec(const AlignedVec&) = delete;
    AlignedVec& operator=(const AlignedVec&) = delete;
    AlignedVec(AlignedVec&& o) noexcept : ptr(o.ptr), n(o.n) { o.ptr = nullptr; o.n = 0; }
    AlignedVec& operator=(AlignedVec&& o) noexcept {
        if (this != &o) { clear(); ptr = o.ptr; n = o.n; o.ptr = nullptr; o.n = 0; }
        return *this;
    }

    void resize(size_t count) {
        clear();
        n = count;
        if (count == 0) return;
        size_t bytes = ((count * sizeof(T) + 63) / 64) * 64;
#ifdef _WIN32
        ptr = static_cast<T*>(_aligned_malloc(bytes, 64));
#else
        ptr = static_cast<T*>(std::aligned_alloc(64, bytes));
#endif
        std::memset(ptr, 0, bytes);
    }

    void clear() {
        if (ptr) {
#ifdef _WIN32
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
            ptr = nullptr;
            n = 0;
        }
    }

    T& operator[](size_t i) { return ptr[i]; }
    const T& operator[](size_t i) const { return ptr[i]; }
    T* data() { return ptr; }
    const T* data() const { return ptr; }
    size_t size() const { return n; }
};

// Quantized activation packet shared across fused projections (e.g. QKV or GateUp)
struct QuantActInt8 {
    alignas(64) int8_t q[2048];
    float inv_scale = 1.0f;   // 1.0f / scale  (= amax / 127.0f)
    int32_t sum_q = 0;        // sum_j q[j] for exact VPDPBUSD offset correction
    int K = 0;
};

// Matches PyTorch _ActQuantInt8STE exactly (round-half-to-even via cvtps_epi32)
inline void quantize_act_int8(const float* x, int K, QuantActInt8& out, float eps = 1e-5f) {
    out.K = K;
    float amax = eps;
#ifdef __AVX512F__
    __m512 vmax = _mm512_set1_ps(eps);
    const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    int j = 0;
    for (; j + 16 <= K; j += 16) {
        vmax = _mm512_max_ps(vmax, _mm512_and_ps(_mm512_loadu_ps(x + j), abs_mask));
    }
    amax = _mm512_reduce_max_ps(vmax);
    for (; j < K; ++j) { float a = std::fabs(x[j]); if (a > amax) amax = a; }
#elif defined(__AVX2__)
    __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 vmax = _mm256_set1_ps(eps);
    int j = 0;
    for (; j + 8 <= K; j += 8) {
        __m256 v = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + j));
        vmax = _mm256_max_ps(vmax, v);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, vmax);
    for (int i = 0; i < 8; ++i) if (tmp[i] > amax) amax = tmp[i];
    for (; j < K; ++j) { float a = std::fabs(x[j]); if (a > amax) amax = a; }
#else
    for (int j = 0; j < K; ++j) { float a = std::fabs(x[j]); if (a > amax) amax = a; }
#endif
    float scale = 127.0f / amax;
    out.inv_scale = amax / 127.0f;
    int32_t s_sum = 0;

#ifdef __AVX512F__
    const __m512 vscale = _mm512_set1_ps(scale);
    const __m512 vmin = _mm512_set1_ps(-127.0f);
    const __m512 vmax_c = _mm512_set1_ps(127.0f);
    __m512i vsum = _mm512_setzero_si512();
    int k = 0;
    for (; k + 16 <= K; k += 16) {
        __m512 v = _mm512_mul_ps(_mm512_loadu_ps(x + k), vscale);
        v = _mm512_min_ps(_mm512_max_ps(v, vmin), vmax_c);
        __m512i vi = _mm512_cvtps_epi32(v);
        vsum = _mm512_add_epi32(vsum, vi);
        _mm_store_si128(reinterpret_cast<__m128i*>(out.q + k), _mm512_cvtepi32_epi8(vi));
    }
    s_sum = _mm512_reduce_add_epi32(vsum);
    for (; k < K; ++k) {
        int v = std::max(-127, std::min(127, static_cast<int>(std::nearbyintf(x[k] * scale))));
        out.q[k] = static_cast<int8_t>(v);
        s_sum += v;
    }
#elif defined(__AVX2__)
    const __m256 vscale = _mm256_set1_ps(scale);
    const __m256 vmin = _mm256_set1_ps(-127.0f);
    const __m256 vmax_c = _mm256_set1_ps(127.0f);
    __m256i vsum = _mm256_setzero_si256();
    int k = 0;
    for (; k + 16 <= K; k += 16) {
        __m256 v0 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(x + k), vscale), vmin), vmax_c);
        __m256 v1 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(x + k + 8), vscale), vmin), vmax_c);
        __m256i i0 = _mm256_cvtps_epi32(v0);
        __m256i i1 = _mm256_cvtps_epi32(v1);
        vsum = _mm256_add_epi32(vsum, _mm256_add_epi32(i0, i1));
        __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
        __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
        _mm_store_si128(reinterpret_cast<__m128i*>(out.q + k), _mm_packs_epi16(p0, p1));
    }
    alignas(32) int32_t sum_lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(sum_lanes), vsum);
    for (int t = 0; t < 8; ++t) s_sum += sum_lanes[t];
    for (; k < K; ++k) {
        int v = std::max(-127, std::min(127, static_cast<int>(std::nearbyintf(x[k] * scale))));
        out.q[k] = static_cast<int8_t>(v);
        s_sum += v;
    }
#else
    for (int k = 0; k < K; ++k) {
        int v = std::max(-127, std::min(127, static_cast<int>(std::nearbyintf(x[k] * scale))));
        out.q[k] = static_cast<int8_t>(v);
        s_sum += v;
    }
#endif
    out.sum_q = s_sum;
}

// Holds one BitLinear matrix (or a vertically fused group like QKV / GateUp with per-row gamma!)
struct BitLinearMatrix {
    int M = 0;              // out_features (multiple of 32)
    int K = 0;              // in_features  (multiple of 64)
    std::vector<float> row_gamma; // per-row gamma (supports fused matrices with distinct gammas!)

    // Canonical 2-bit packed (4 consecutive weights per byte, u = w + 1 in {0,1,2})
    AlignedVec<uint8_t> packed_canon;

    // Repacked 2-bit for AVX2_VPSIGNB (128-weight = 32-byte stripes + 64-weight = 16-byte tail)
    AlignedVec<uint8_t> packed_avx2;

    // Repacked 2-bit for AVX2_TMAC_LUT: [M/32, K/4, 32] bytes (32 output rows x 4 cols per 32-byte vector)
    AlignedVec<uint8_t> packed_tmac;

    // Repacked 2-bit for AVX512_VNNI (256-weight = 64-byte blocks + 128-weight + 64-weight tail)
    AlignedVec<uint8_t> packed_avx512;

    // Optional FP32 unpacked weights (ONLY built when FP32_SIMD benchmark is requested!)
    AlignedVec<float> fp32_weights;

    // Helper: decode canonical weight w(r, c) in {-1, 0, +1}
    inline int8_t get_canon_w(int r, int c) const {
        uint8_t b = packed_canon[static_cast<size_t>(r) * (K / 4) + (c >> 2)];
        uint8_t u = (b >> ((c & 3) * 2)) & 3u;
        return static_cast<int8_t>(static_cast<int>(u) - 1);
    }

    inline uint8_t get_canon_u(int r, int c) const {
        uint8_t b = packed_canon[static_cast<size_t>(r) * (K / 4) + (c >> 2)];
        return (b >> ((c & 3) * 2)) & 3u;
    }

    void build_repacked(bool build_fp32 = false) {
        const int row_bytes = K / 4;

        // 1. AVX2 stripe layout: for each 128-weight block, byte[j] packs u[j], u[j+32], u[j+64], u[j+96]
        //    For any remaining 64-weight block, byte[j] (j=0..15) packs u[j], u[j+16], u[j+32], u[j+48]
        packed_avx2.resize(static_cast<size_t>(M) * row_bytes);
        for (int r = 0; r < M; ++r) {
            uint8_t* dst = packed_avx2.data() + static_cast<size_t>(r) * row_bytes;
            int c = 0;
            int off = 0;
            for (; c + 128 <= K; c += 128, off += 32) {
                for (int j = 0; j < 32; ++j) {
                    uint8_t u0 = get_canon_u(r, c + j);
                    uint8_t u1 = get_canon_u(r, c + j + 32);
                    uint8_t u2 = get_canon_u(r, c + j + 64);
                    uint8_t u3 = get_canon_u(r, c + j + 96);
                    dst[off + j] = static_cast<uint8_t>(u0 | (u1 << 2) | (u2 << 4) | (u3 << 6));
                }
            }
            for (; c + 64 <= K; c += 64, off += 16) {
                for (int j = 0; j < 16; ++j) {
                    uint8_t u0 = get_canon_u(r, c + j);
                    uint8_t u1 = get_canon_u(r, c + j + 16);
                    uint8_t u2 = get_canon_u(r, c + j + 32);
                    uint8_t u3 = get_canon_u(r, c + j + 48);
                    dst[off + j] = static_cast<uint8_t>(u0 | (u1 << 2) | (u2 << 4) | (u3 << 6));
                }
            }
        }

        // 2. AVX2 T-MAC LUT layout: [M/32, K/4, 32] bytes
        //    Each byte for local row lr in [0..31] holds low nibble = (u[4g], u[4g+1]), high nibble = (u[4g+2], u[4g+3])
        if (M % 32 == 0) {
            packed_tmac.resize(static_cast<size_t>(M) * row_bytes);
            const int n_tiles = M / 32;
            const int n_g = K / 4;
            for (int t = 0; t < n_tiles; ++t) {
                for (int g = 0; g < n_g; ++g) {
                    uint8_t* dst = packed_tmac.data() + (static_cast<size_t>(t) * n_g + g) * 32;
                    for (int lr = 0; lr < 32; ++lr) {
                        int r = t * 32 + lr;
                        uint8_t u0 = get_canon_u(r, g * 4 + 0);
                        uint8_t u1 = get_canon_u(r, g * 4 + 1);
                        uint8_t u2 = get_canon_u(r, g * 4 + 2);
                        uint8_t u3 = get_canon_u(r, g * 4 + 3);
                        uint8_t lo_nib = static_cast<uint8_t>(u0 | (u1 << 2));
                        uint8_t hi_nib = static_cast<uint8_t>(u2 | (u3 << 2));
                        dst[lr] = static_cast<uint8_t>(lo_nib | (hi_nib << 4));
                    }
                }
            }
        }

        // 3. AVX-512 VNNI stripe layout: 256-weight (64-byte) blocks + 128-weight (32-byte) + 64-weight (16-byte)
        packed_avx512.resize(static_cast<size_t>(M) * row_bytes);
        for (int r = 0; r < M; ++r) {
            uint8_t* dst = packed_avx512.data() + static_cast<size_t>(r) * row_bytes;
            int c = 0;
            int off = 0;
            for (; c + 256 <= K; c += 256, off += 64) {
                for (int j = 0; j < 64; ++j) {
                    uint8_t u0 = get_canon_u(r, c + j);
                    uint8_t u1 = get_canon_u(r, c + j + 64);
                    uint8_t u2 = get_canon_u(r, c + j + 128);
                    uint8_t u3 = get_canon_u(r, c + j + 192);
                    dst[off + j] = static_cast<uint8_t>(u0 | (u1 << 2) | (u2 << 4) | (u3 << 6));
                }
            }
            for (; c + 128 <= K; c += 128, off += 32) {
                for (int j = 0; j < 32; ++j) {
                    uint8_t u0 = get_canon_u(r, c + j);
                    uint8_t u1 = get_canon_u(r, c + j + 32);
                    uint8_t u2 = get_canon_u(r, c + j + 64);
                    uint8_t u3 = get_canon_u(r, c + j + 96);
                    dst[off + j] = static_cast<uint8_t>(u0 | (u1 << 2) | (u2 << 4) | (u3 << 6));
                }
            }
            for (; c + 64 <= K; c += 64, off += 16) {
                for (int j = 0; j < 16; ++j) {
                    uint8_t u0 = get_canon_u(r, c + j);
                    uint8_t u1 = get_canon_u(r, c + j + 16);
                    uint8_t u2 = get_canon_u(r, c + j + 32);
                    uint8_t u3 = get_canon_u(r, c + j + 48);
                    dst[off + j] = static_cast<uint8_t>(u0 | (u1 << 2) | (u2 << 4) | (u3 << 6));
                }
            }
        }

        if (build_fp32) {
            ensure_fp32();
        }
    }

    void ensure_fp32() {
        if (fp32_weights.size() == static_cast<size_t>(M) * K) return;
        fp32_weights.resize(static_cast<size_t>(M) * K);
        for (int r = 0; r < M; ++r) {
            float g = row_gamma[r];
            float* dst = fp32_weights.data() + static_cast<size_t>(r) * K;
            for (int c = 0; c < K; ++c) {
                dst[c] = static_cast<float>(get_canon_w(r, c)) * g;
            }
        }
    }
};

// Fuse multiple BitLinear matrices sharing the exact same input dimension K (e.g. Q,K,V or Gate,Up)
inline BitLinearMatrix fuse_bitlinear_vertical(const std::vector<BitLinearMatrix*>& mats, bool build_fp32 = false) {
    BitLinearMatrix out;
    out.K = mats[0]->K;
    out.M = 0;
    for (auto* m : mats) out.M += m->M;
    const int row_bytes = out.K / 4;
    out.row_gamma.reserve(out.M);
    out.packed_canon.resize(static_cast<size_t>(out.M) * row_bytes);
    size_t dst_off = 0;
    for (auto* m : mats) {
        for (float g : m->row_gamma) out.row_gamma.push_back(g);
        size_t nb = static_cast<size_t>(m->M) * row_bytes;
        std::memcpy(out.packed_canon.data() + dst_off, m->packed_canon.data(), nb);
        dst_off += nb;
    }
    out.build_repacked(build_fp32);
    return out;
}

// ============================================================================
// Backend 1: Pure C++ Multiplication-Free Scalar Reference (0 mults in inner loop)
// ============================================================================
inline void gemv_scalar_ternary(const BitLinearMatrix& W, const QuantActInt8& act, float* y, int num_threads = 1) {
    const int M = W.M;
    const int K = W.K;
    const int row_bytes = K / 4;
    const int8_t* q = act.q;
    const float inv_s = act.inv_scale;

    #pragma omp parallel for schedule(static) if (num_threads > 1 && M >= 256) num_threads(num_threads)
    for (int r = 0; r < M; ++r) {
        const uint8_t* row = W.packed_canon.data() + static_cast<size_t>(r) * row_bytes;
        int32_t acc = 0;
        for (int b = 0; b < row_bytes; ++b) {
            uint8_t p = row[b];
            int c = b << 2;
            uint8_t u0 = p & 3u;
            uint8_t u1 = (p >> 2) & 3u;
            uint8_t u2 = (p >> 4) & 3u;
            uint8_t u3 = (p >> 6) & 3u;
            if (u0 == 2u) acc += q[c];     else if (u0 == 0u) acc -= q[c];
            if (u1 == 2u) acc += q[c + 1]; else if (u1 == 0u) acc -= q[c + 1];
            if (u2 == 2u) acc += q[c + 2]; else if (u2 == 0u) acc -= q[c + 2];
            if (u3 == 2u) acc += q[c + 3]; else if (u3 == 0u) acc -= q[c + 3];
        }
        y[r] = static_cast<float>(acc) * (W.row_gamma[r] * inv_s);
    }
}

// ============================================================================
// Backend 2: Honest Same-Language C++ FP32 AVX2/AVX-512 FMA Baseline (4-row tiled)
// ============================================================================
inline void gemv_fp32_simd(const BitLinearMatrix& W, const float* x_q_fp32, float* y, int num_threads = 1) {
    const int M = W.M;
    const int K = W.K;
    const float* wf = W.fp32_weights.data();

    #pragma omp parallel for schedule(static) if (num_threads > 1 && M >= 256) num_threads(num_threads)
    for (int r = 0; r < M; r += 4) {
        const float* w0 = wf + static_cast<size_t>(r + 0) * K;
        const float* w1 = wf + static_cast<size_t>(r + 1) * K;
        const float* w2 = wf + static_cast<size_t>(r + 2) * K;
        const float* w3 = wf + static_cast<size_t>(r + 3) * K;
#ifdef __AVX512F__
        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps();
        __m512 a3 = _mm512_setzero_ps();
        for (int c = 0; c < K; c += 16) {
            __m512 vx = _mm512_loadu_ps(x_q_fp32 + c);
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + c), vx, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w1 + c), vx, a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(w2 + c), vx, a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(w3 + c), vx, a3);
        }
        y[r + 0] = _mm512_reduce_add_ps(a0);
        y[r + 1] = _mm512_reduce_add_ps(a1);
        y[r + 2] = _mm512_reduce_add_ps(a2);
        y[r + 3] = _mm512_reduce_add_ps(a3);
#elif defined(__AVX2__)
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        for (int c = 0; c < K; c += 8) {
            __m256 vx = _mm256_loadu_ps(x_q_fp32 + c);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + c), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + c), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + c), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + c), vx, a3);
        }
        auto hsum256 = [](__m256 v) -> float {
            __m128 lo = _mm256_castps256_ps128(v);
            __m128 hi = _mm256_extractf128_ps(v, 1);
            __m128 s = _mm_add_ps(lo, hi);
            s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
            return _mm_cvtss_f32(s);
        };
        y[r + 0] = hsum256(a0);
        y[r + 1] = hsum256(a1);
        y[r + 2] = hsum256(a2);
        y[r + 3] = hsum256(a3);
#else
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int c = 0; c < K; ++c) {
            float vx = x_q_fp32[c];
            s0 += w0[c] * vx; s1 += w1[c] * vx; s2 += w2[c] * vx; s3 += w3[c] * vx;
        }
        y[r + 0] = s0; y[r + 1] = s1; y[r + 2] = s2; y[r + 3] = s3;
#endif
    }
}

// ============================================================================
// Backend 3: Universal AVX2 2-Bit Multiplication-Free VPSIGNB + VPMADDUBSW (4-row tiled)
// Zero multiplications: VPSIGNB applies {-1, 0, +1} sign/zero directly to int8 activations!
// ============================================================================
#ifdef __AVX2__
inline int32_t hsum_epi16_to_i32(__m256i acc16) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i acc32 = _mm256_madd_epi16(acc16, ones16);
    __m128i lo = _mm256_castsi256_si128(acc32);
    __m128i hi = _mm256_extracti128_si256(acc32, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

inline void gemv_avx2_vpsignb(const BitLinearMatrix& W, const QuantActInt8& act, float* y, int num_threads = 1) {
    const int M = W.M;
    const int K = W.K;
    const int row_bytes = K / 4;
    const int8_t* q = act.q;
    const float inv_s = act.inv_scale;
    const __m256i mask3 = _mm256_set1_epi8(3);
    const __m256i ones8 = _mm256_set1_epi8(1);

    #pragma omp parallel for schedule(static) if (num_threads > 1 && M >= 256) num_threads(num_threads)
    for (int r = 0; r < M; r += 4) {
        const uint8_t* p0 = W.packed_avx2.data() + static_cast<size_t>(r + 0) * row_bytes;
        const uint8_t* p1 = W.packed_avx2.data() + static_cast<size_t>(r + 1) * row_bytes;
        const uint8_t* p2 = W.packed_avx2.data() + static_cast<size_t>(r + 2) * row_bytes;
        const uint8_t* p3 = W.packed_avx2.data() + static_cast<size_t>(r + 3) * row_bytes;

        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        __m256i acc2 = _mm256_setzero_si256();
        __m256i acc3 = _mm256_setzero_si256();

        int c = 0;
        int off = 0;
        for (; c + 128 <= K; c += 128, off += 32) {
            __m256i q0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q + c + 0));
            __m256i q1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q + c + 32));
            __m256i q2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q + c + 64));
            __m256i q3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q + c + 96));

            auto accum_row = [&](const uint8_t* ptr, __m256i& acc) {
                __m256i pk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + off));
                __m256i w0 = _mm256_sub_epi8(_mm256_and_si256(pk, mask3), ones8);
                __m256i w1 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(pk, 2), mask3), ones8);
                __m256i w2 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(pk, 4), mask3), ones8);
                __m256i w3 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(pk, 6), mask3), ones8);

                __m256i s0 = _mm256_maddubs_epi16(ones8, _mm256_sign_epi8(q0, w0));
                __m256i s1 = _mm256_maddubs_epi16(ones8, _mm256_sign_epi8(q1, w1));
                __m256i s2 = _mm256_maddubs_epi16(ones8, _mm256_sign_epi8(q2, w2));
                __m256i s3 = _mm256_maddubs_epi16(ones8, _mm256_sign_epi8(q3, w3));
                acc = _mm256_add_epi16(acc, _mm256_add_epi16(_mm256_add_epi16(s0, s1), _mm256_add_epi16(s2, s3)));
            };
            accum_row(p0, acc0);
            accum_row(p1, acc1);
            accum_row(p2, acc2);
            accum_row(p3, acc3);
        }

        int32_t d0 = hsum_epi16_to_i32(acc0);
        int32_t d1 = hsum_epi16_to_i32(acc1);
        int32_t d2 = hsum_epi16_to_i32(acc2);
        int32_t d3 = hsum_epi16_to_i32(acc3);

        // Clean 64-weight tail (e.g. K = 704 = 5*128 + 64)
        for (; c + 64 <= K; c += 64, off += 16) {
            __m128i q0 = _mm_load_si128(reinterpret_cast<const __m128i*>(q + c + 0));
            __m128i q1 = _mm_load_si128(reinterpret_cast<const __m128i*>(q + c + 16));
            __m128i q2 = _mm_load_si128(reinterpret_cast<const __m128i*>(q + c + 32));
            __m128i q3 = _mm_load_si128(reinterpret_cast<const __m128i*>(q + c + 48));
            const __m128i m3_128 = _mm_set1_epi8(3);
            const __m128i o8_128 = _mm_set1_epi8(1);
            const __m128i o16_128 = _mm_set1_epi16(1);

            auto accum_tail = [&](const uint8_t* ptr) -> int32_t {
                __m128i pk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr + off));
                __m128i w0 = _mm_sub_epi8(_mm_and_si128(pk, m3_128), o8_128);
                __m128i w1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(pk, 2), m3_128), o8_128);
                __m128i w2 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(pk, 4), m3_128), o8_128);
                __m128i w3 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(pk, 6), m3_128), o8_128);
                __m128i s = _mm_add_epi16(
                    _mm_add_epi16(_mm_maddubs_epi16(o8_128, _mm_sign_epi8(q0, w0)),
                                  _mm_maddubs_epi16(o8_128, _mm_sign_epi8(q1, w1))),
                    _mm_add_epi16(_mm_maddubs_epi16(o8_128, _mm_sign_epi8(q2, w2)),
                                  _mm_maddubs_epi16(o8_128, _mm_sign_epi8(q3, w3))));
                __m128i s32 = _mm_madd_epi16(s, o16_128);
                s32 = _mm_add_epi32(s32, _mm_shuffle_epi32(s32, _MM_SHUFFLE(1, 0, 3, 2)));
                s32 = _mm_add_epi32(s32, _mm_shuffle_epi32(s32, _MM_SHUFFLE(2, 3, 0, 1)));
                return _mm_cvtsi128_si32(s32);
            };
            d0 += accum_tail(p0);
            d1 += accum_tail(p1);
            d2 += accum_tail(p2);
            d3 += accum_tail(p3);
        }

        y[r + 0] = static_cast<float>(d0) * (W.row_gamma[r + 0] * inv_s);
        y[r + 1] = static_cast<float>(d1) * (W.row_gamma[r + 1] * inv_s);
        y[r + 2] = static_cast<float>(d2) * (W.row_gamma[r + 2] * inv_s);
        y[r + 3] = static_cast<float>(d3) * (W.row_gamma[r + 3] * inv_s);
    }
}

// ============================================================================
// Backend 4: AVX2 T-MAC Register-LUT (VPSHUFB, 32 Output Rows in Parallel, 0 mults)
// Precomputes 16-entry split-byte int16 LUT per activation pair (q[2p], q[2p+1]).
// ============================================================================
inline void gemv_avx2_tmac_lut(const BitLinearMatrix& W, const QuantActInt8& act, float* y, int num_threads = 1) {
    const int M = W.M;
    const int K = W.K;
    const int n_pairs = K / 2;
    const int n_g = K / 4;
    const int n_tiles = M / 32;
    const float inv_s = act.inv_scale;

    // Build split-byte 16-entry int16 LUTs once per token (tiny: K/2 * 32 bytes <= 16 KB -> stays in L1!)
    alignas(64) uint8_t lut_lo[1024 * 16];
    alignas(64) uint8_t lut_hi[1024 * 16];
    for (int p = 0; p < n_pairs; ++p) {
        int16_t a0 = static_cast<int16_t>(act.q[2 * p]);
        int16_t a1 = static_cast<int16_t>(act.q[2 * p + 1]);
        uint8_t* lo = lut_lo + p * 16;
        uint8_t* hi = lut_hi + p * 16;
        for (int u1 = 0; u1 < 3; ++u1) {
            int16_t t1 = static_cast<int16_t>((u1 - 1) * a1);
            for (int u0 = 0; u0 < 3; ++u0) {
                int16_t val = static_cast<int16_t>((u0 - 1) * a0 + t1);
                int idx = u0 | (u1 << 2);
                lo[idx] = static_cast<uint8_t>(val & 0xFF);
                hi[idx] = static_cast<uint8_t>((static_cast<uint16_t>(val) >> 8) & 0xFF);
            }
        }
    }

    const __m256i mask0f = _mm256_set1_epi8(0x0F);

    #pragma omp parallel for schedule(static) if (num_threads > 1 && n_tiles >= 8) num_threads(num_threads)
    for (int t = 0; t < n_tiles; ++t) {
        const uint8_t* tile_base = W.packed_tmac.data() + static_cast<size_t>(t) * n_g * 32;

        // 4 int32 vectors hold exact sums for all 32 rows:
        // lane0 of acc_lo -> rows 0..7;  lane0 of acc_hi -> rows 8..15
        // lane1 of acc_lo -> rows 16..23; lane1 of acc_hi -> rows 24..31
        __m256i sum_0_7   = _mm256_setzero_si256();
        __m256i sum_8_15  = _mm256_setzero_si256();
        __m256i sum_16_23 = _mm256_setzero_si256();
        __m256i sum_24_31 = _mm256_setzero_si256();

        // Process in blocks of 16 groups (= 64 cols -> max int16 mag = 64*127 = 8128 < 32767, ZERO overflow!)
        for (int gb = 0; gb < n_g; gb += 16) {
            __m256i acc_lo = _mm256_setzero_si256();
            __m256i acc_hi = _mm256_setzero_si256();
            for (int g = gb; g < gb + 16; ++g) {
                __m256i pk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile_base + g * 32));
                __m256i n0 = _mm256_and_si256(pk, mask0f);
                __m256i n1 = _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0f);

                // Pair 2*g
                __m256i L0_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut_lo + (2 * g) * 16)));
                __m256i L0_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut_hi + (2 * g) * 16)));
                __m256i r0_lo = _mm256_shuffle_epi8(L0_lo, n0);
                __m256i r0_hi = _mm256_shuffle_epi8(L0_hi, n0);
                acc_lo = _mm256_add_epi16(acc_lo, _mm256_unpacklo_epi8(r0_lo, r0_hi));
                acc_hi = _mm256_add_epi16(acc_hi, _mm256_unpackhi_epi8(r0_lo, r0_hi));

                // Pair 2*g + 1
                __m256i L1_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut_lo + (2 * g + 1) * 16)));
                __m256i L1_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut_hi + (2 * g + 1) * 16)));
                __m256i r1_lo = _mm256_shuffle_epi8(L1_lo, n1);
                __m256i r1_hi = _mm256_shuffle_epi8(L1_hi, n1);
                acc_lo = _mm256_add_epi16(acc_lo, _mm256_unpacklo_epi8(r1_lo, r1_hi));
                acc_hi = _mm256_add_epi16(acc_hi, _mm256_unpackhi_epi8(r1_lo, r1_hi));
            }
            // Widen exact int16 -> int32
            sum_0_7   = _mm256_add_epi32(sum_0_7,   _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_lo)));
            sum_8_15  = _mm256_add_epi32(sum_8_15,  _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_hi)));
            sum_16_23 = _mm256_add_epi32(sum_16_23, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_lo, 1)));
            sum_24_31 = _mm256_add_epi32(sum_24_31, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_hi, 1)));
        }

        alignas(32) int32_t out_i[32];
        _mm256_store_si256(reinterpret_cast<__m256i*>(out_i + 0),  sum_0_7);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out_i + 8),  sum_8_15);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out_i + 16), sum_16_23);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out_i + 24), sum_24_31);

        int base_r = t * 32;
        for (int lr = 0; lr < 32; ++lr) {
            y[base_r + lr] = static_cast<float>(out_i[lr]) * (W.row_gamma[base_r + lr] * inv_s);
        }
    }
}
#endif // __AVX2__

// ============================================================================
// Backend 5: Native AVX-512 VNNI 2-Bit VPDPBUSD (8-row tiled, 256 weights / cache line!)
// Exact algebraic identity: sum_j (u_j - 1) * q_j = sum_j (u_j * q_j) - sum_q
// Also folds 128-weight tail directly into the 512-bit accumulator (zero extra reductions!)
// ============================================================================
#ifdef __AVX512VNNI__
inline void gemv_avx512_vnni(const BitLinearMatrix& W, const QuantActInt8& act, float* y, int num_threads = 1) {
    const int M = W.M;
    const int K = W.K;
    const int row_bytes = K / 4;
    const int8_t* q = act.q;
    const int32_t sum_q = act.sum_q;
    const float inv_s = act.inv_scale;

    const __m512i mask3_512 = _mm512_set1_epi8(3);
    const __m256i mask3_256 = _mm256_set1_epi8(3);
    const __m128i mask3_128 = _mm_set1_epi8(3);

    #pragma omp parallel for schedule(static) if (num_threads > 1 && M >= 256) num_threads(num_threads)
    for (int r = 0; r < M; r += 8) {
        const uint8_t* ptrs[8];
        for (int u = 0; u < 8; ++u) ptrs[u] = W.packed_avx512.data() + static_cast<size_t>(r + u) * row_bytes;

        __m512i acc[8];
        for (int u = 0; u < 8; ++u) acc[u] = _mm512_setzero_si512();

        int c = 0;
        int off = 0;
        // Main 512-bit loop: 1 cache line (64 bytes) = 256 ternary weights x 8 rows!
        for (; c + 256 <= K; c += 256, off += 64) {
            __m512i q0 = _mm512_load_si512(reinterpret_cast<const void*>(q + c + 0));
            __m512i q1 = _mm512_load_si512(reinterpret_cast<const void*>(q + c + 64));
            __m512i q2 = _mm512_load_si512(reinterpret_cast<const void*>(q + c + 128));
            __m512i q3 = _mm512_load_si512(reinterpret_cast<const void*>(q + c + 192));

            #pragma GCC unroll 8
            for (int u = 0; u < 8; ++u) {
                __m512i pk = _mm512_loadu_si512(reinterpret_cast<const void*>(ptrs[u] + off));
                acc[u] = _mm512_dpbusd_epi32(acc[u], _mm512_and_si512(pk, mask3_512), q0);
                acc[u] = _mm512_dpbusd_epi32(acc[u], _mm512_and_si512(_mm512_srli_epi16(pk, 2), mask3_512), q1);
                acc[u] = _mm512_dpbusd_epi32(acc[u], _mm512_and_si512(_mm512_srli_epi16(pk, 4), mask3_512), q2);
                acc[u] = _mm512_dpbusd_epi32(acc[u], _mm512_and_si512(_mm512_srli_epi16(pk, 6), mask3_512), q3);
            }
        }

        // Fold 128-weight block directly into 512-bit acc[0..7] (2x 512-bit VNNI ops, zero extra reduce!)
        for (; c + 128 <= K; c += 128, off += 32) {
            __m512i q01 = _mm512_load_si512(reinterpret_cast<const void*>(q + c + 0));
            __m512i q23 = _mm512_load_si512(reinterpret_cast<const void*>(q + c + 64));

            #pragma GCC unroll 8
            for (int u = 0; u < 8; ++u) {
                __m256i pk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[u] + off));
                __m256i u0 = _mm256_and_si256(pk, mask3_256);
                __m256i u1 = _mm256_and_si256(_mm256_srli_epi16(pk, 2), mask3_256);
                __m256i u2 = _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask3_256);
                __m256i u3 = _mm256_and_si256(_mm256_srli_epi16(pk, 6), mask3_256);
                __m512i u01 = _mm512_inserti64x4(_mm512_castsi256_si512(u0), u1, 1);
                __m512i u23 = _mm512_inserti64x4(_mm512_castsi256_si512(u2), u3, 1);
                acc[u] = _mm512_dpbusd_epi32(acc[u], u01, q01);
                acc[u] = _mm512_dpbusd_epi32(acc[u], u23, q23);
            }
        }

        // Fold 64-weight tail directly into 512-bit acc[0..7] (1x 512-bit VNNI op!)
        for (; c + 64 <= K; c += 64, off += 16) {
            __m512i q0123 = _mm512_load_si512(reinterpret_cast<const void*>(q + c));
            #pragma GCC unroll 8
            for (int u = 0; u < 8; ++u) {
                __m128i pk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[u] + off));
                __m128i u0 = _mm_and_si128(pk, mask3_128);
                __m128i u1 = _mm_and_si128(_mm_srli_epi16(pk, 2), mask3_128);
                __m128i u2 = _mm_and_si128(_mm_srli_epi16(pk, 4), mask3_128);
                __m128i u3 = _mm_and_si128(_mm_srli_epi16(pk, 6), mask3_128);
                __m256i lo = _mm256_inserti128_si256(_mm256_castsi128_si256(u0), u1, 1);
                __m256i hi = _mm256_inserti128_si256(_mm256_castsi128_si256(u2), u3, 1);
                __m512i u0123 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                acc[u] = _mm512_dpbusd_epi32(acc[u], u0123, q0123);
            }
        }

        #pragma GCC unroll 8
        for (int u = 0; u < 8; ++u) {
            int32_t d = _mm512_reduce_add_epi32(acc[u]);
            y[r + u] = static_cast<float>(d - sum_q) * (W.row_gamma[r + u] * inv_s);
        }
    }
}
#endif // __AVX512VNNI__

// Unified BitLinear dispatch
inline void bitlinear_gemv(
    const BitLinearMatrix& W,
    const QuantActInt8& act,
    const float* x_q_fp32,  // only needed if backend == FP32_SIMD
    float* y,
    GemvBackend backend,
    int num_threads = 1
) {
    switch (backend) {
        case GemvBackend::SCALAR_TERNARY:
            gemv_scalar_ternary(W, act, y, num_threads);
            break;
        case GemvBackend::FP32_SIMD:
            gemv_fp32_simd(W, x_q_fp32, y, num_threads);
            break;
        case GemvBackend::AVX2_VPSIGNB:
#ifdef __AVX2__
            gemv_avx2_vpsignb(W, act, y, num_threads);
#else
            gemv_scalar_ternary(W, act, y, num_threads);
#endif
            break;
        case GemvBackend::AVX2_TMAC_LUT:
#ifdef __AVX2__
            gemv_avx2_tmac_lut(W, act, y, num_threads);
#else
            gemv_scalar_ternary(W, act, y, num_threads);
#endif
            break;
        case GemvBackend::AVX512_VNNI:
#ifdef __AVX512VNNI__
            gemv_avx512_vnni(W, act, y, num_threads);
#elif defined(__AVX2__)
            gemv_avx2_vpsignb(W, act, y, num_threads);
#else
            gemv_scalar_ternary(W, act, y, num_threads);
#endif
            break;
    }
}

// Helper for FP32 baseline: reconstruct dequantized x_q_fp32 = q * inv_scale
inline void dequantize_act_fp32(const QuantActInt8& act, float* dst) {
    const float inv_s = act.inv_scale;
    for (int j = 0; j < act.K; ++j) {
        dst[j] = static_cast<float>(act.q[j]) * inv_s;
    }
}

} // namespace epzip
