/*
 * epzip — Zero-Dependency Native C++20 + AVX2 / AVX-512 Engine for EP-BitNet v5-Hippocampus
 *
 * Complete streaming inference & bit-exact 32-bit arithmetic compression/decompression engine:
 *   - 1.58-bit Slow Neocortex (real 2-bit packed weights + fused QKV & GateUp + 5 GEMV backends)
 *   - Surprise-Gated Delta Fast-Weight Hippocampus (SIMD-vectorized O(1) state matrix S)
 *   - O(1) Hash-Chained OnlineEpisodicPrior (~160 KB) + 1.41 MB CompactStaticPrior
 *   - Causal Surprise-Gap OOD Gate (exact match to PyTorch V5_Hippocampus_OOD_BitNet)
 *   - Bit-exact 32-bit integer streaming arithmetic coder
 *
 * Subcommands:
 *   epzip bench-kernels <model.epzmodel> [threads]
 *   epzip verify-logits <model.epzmodel> <input.bin> <out_logits.f32> [backend] [threads]
 *   epzip compress      <model.epzmodel> <input_file> <output.epz> [backend] [threads]
 *   epzip decompress    <model.epzmodel> <input.epz> <output_file> [backend] [threads]
 *   epzip bench-e2e     <model.epzmodel> <input_file> [max_bytes] [backend] [threads]
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "bitlinear_kernels.hpp"
#include "priors_and_ac.hpp"

namespace epzip {

using Clock = std::chrono::steady_clock;

// ============================================================================
// Small Dense Vector / SIMD Helpers (RMSNorm, SiLU, Sigmoid, Linear, Delta S)
// ============================================================================
inline float silu_f(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float softplus_f(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

// IEEE FP32-accurate (<1.5e-7 rel err) vectorized exp/SiLU/Sigmoid/SwiGLU (AVX-512 / AVX2)
#ifdef __AVX512F__
inline __m512 exp512_ps(__m512 x) {
    x = _mm512_max_ps(_mm512_set1_ps(-87.0f), _mm512_min_ps(_mm512_set1_ps(88.0f), x));
    const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);
    __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(fx, ln2_hi, x);
    r = _mm512_fnmadd_ps(fx, ln2_lo, r);
    __m512 p = _mm512_set1_ps(1.0f / 720.0f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 120.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    __m512i ki = _mm512_cvtps_epi32(fx);
    __m512 pow2k = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(ki, _mm512_set1_epi32(127)), 23));
    return _mm512_mul_ps(p, pow2k);
}
#endif

#ifdef __AVX2__
inline __m256 exp256_ps(__m256 x) {
    x = _mm256_max_ps(_mm256_set1_ps(-87.0f), _mm256_min_ps(_mm256_set1_ps(88.0f), x));
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, ln2_hi, x);
    r = _mm256_fnmadd_ps(fx, ln2_lo, r);
    __m256 p = _mm256_set1_ps(1.0f / 720.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    __m256i ki = _mm256_cvtps_epi32(fx);
    __m256 pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23));
    return _mm256_mul_ps(p, pow2k);
}
#endif

inline void silu_inplace(float* v, int n) {
    int i = 0;
#ifdef __AVX512F__
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 zero = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m512 x = _mm512_loadu_ps(v + i);
        __m512 e = exp512_ps(_mm512_sub_ps(zero, x));
        _mm512_storeu_ps(v + i, _mm512_div_ps(x, _mm512_add_ps(one, e)));
    }
#elif defined(__AVX2__)
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_loadu_ps(v + i);
        __m256 e = exp256_ps(_mm256_sub_ps(zero, x));
        _mm256_storeu_ps(v + i, _mm256_div_ps(x, _mm256_add_ps(one, e)));
    }
#endif
    for (; i < n; ++i) v[i] = silu_f(v[i]);
}

inline void sigmoid_inplace(float* v, int n) {
    int i = 0;
#ifdef __AVX512F__
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 zero = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m512 x = _mm512_loadu_ps(v + i);
        __m512 e = exp512_ps(_mm512_sub_ps(zero, x));
        _mm512_storeu_ps(v + i, _mm512_div_ps(one, _mm512_add_ps(one, e)));
    }
#elif defined(__AVX2__)
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_loadu_ps(v + i);
        __m256 e = exp256_ps(_mm256_sub_ps(zero, x));
        _mm256_storeu_ps(v + i, _mm256_div_ps(one, _mm256_add_ps(one, e)));
    }
#endif
    for (; i < n; ++i) v[i] = sigmoid_f(v[i]);
}

inline void swiglu_vec(const float* gate, const float* up, float* out, int n) {
    int i = 0;
#ifdef __AVX512F__
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 zero = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m512 g = _mm512_loadu_ps(gate + i);
        __m512 u = _mm512_loadu_ps(up + i);
        __m512 e = exp512_ps(_mm512_sub_ps(zero, g));
        __m512 sg = _mm512_div_ps(g, _mm512_add_ps(one, e));
        _mm512_storeu_ps(out + i, _mm512_mul_ps(sg, u));
    }
#elif defined(__AVX2__)
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 u = _mm256_loadu_ps(up + i);
        __m256 e = exp256_ps(_mm256_sub_ps(zero, g));
        __m256 sg = _mm256_div_ps(g, _mm256_add_ps(one, e));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(sg, u));
    }
#endif
    for (; i < n; ++i) out[i] = silu_f(gate[i]) * up[i];
}

inline void rms_norm(const float* x, const float* w, float* out, int n, float eps = 1e-6f) {
    float ss = 0.0f;
#ifdef __AVX2__
    __m256 vacc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        vacc = _mm256_fmadd_ps(vx, vx, vacc);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, vacc);
    for (int t = 0; t < 8; ++t) ss += tmp[t];
    for (; i < n; ++i) ss += x[i] * x[i];
#else
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
#endif
    float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
#ifdef __AVX2__
    __m256 vinv = _mm256_set1_ps(inv_rms);
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        __m256 vx = _mm256_loadu_ps(x + j);
        __m256 vw = _mm256_loadu_ps(w + j);
        _mm256_storeu_ps(out + j, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
    }
    for (; j < n; ++j) out[j] = x[j] * inv_rms * w[j];
#else
    for (int j = 0; j < n; ++j) out[j] = x[j] * inv_rms * w[j];
#endif
}

inline void dense_linear(const float* x, const float* W, const float* b, float* y, int out_f, int in_f) {
    for (int r = 0; r < out_f; ++r) {
        const float* wr = W + static_cast<size_t>(r) * in_f;
        float acc = (b != nullptr) ? b[r] : 0.0f;
#ifdef __AVX2__
        __m256 va = _mm256_setzero_ps();
        int c = 0;
        for (; c + 8 <= in_f; c += 8) {
            va = _mm256_fmadd_ps(_mm256_loadu_ps(wr + c), _mm256_loadu_ps(x + c), va);
        }
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, va);
        for (int t = 0; t < 8; ++t) acc += tmp[t];
        for (; c < in_f; ++c) acc += wr[c] * x[c];
#else
        for (int c = 0; c < in_f; ++c) acc += wr[c] * x[c];
#endif
        y[r] = acc;
    }
}

// Fast 4-row tiled AVX2/AVX-512 dense GEMV for lm_head (256 x D)
inline void dense_lm_head(const float* x, const float* W, float* y, int V, int D) {
    for (int r = 0; r < V; r += 4) {
        const float* w0 = W + static_cast<size_t>(r + 0) * D;
        const float* w1 = W + static_cast<size_t>(r + 1) * D;
        const float* w2 = W + static_cast<size_t>(r + 2) * D;
        const float* w3 = W + static_cast<size_t>(r + 3) * D;
#ifdef __AVX512F__
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        for (int c = 0; c < D; c += 16) {
            __m512 vx = _mm512_loadu_ps(x + c);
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
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int c = 0; c < D; c += 8) {
            __m256 vx = _mm256_loadu_ps(x + c);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + c), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + c), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + c), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + c), vx, a3);
        }
        auto hs = [](__m256 v) {
            __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
            s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
            return _mm_cvtss_f32(s);
        };
        y[r + 0] = hs(a0); y[r + 1] = hs(a1); y[r + 2] = hs(a2); y[r + 3] = hs(a3);
#else
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int c = 0; c < D; ++c) {
            float vx = x[c]; s0 += w0[c] * vx; s1 += w1[c] * vx; s2 += w2[c] * vx; s3 += w3[c] * vx;
        }
        y[r + 0] = s0; y[r + 1] = s1; y[r + 2] = s2; y[r + 3] = s3;
#endif
    }
}

struct EntropyFiLMWeights {
    std::vector<float> w0, b0; // (16, ent_dim), (16)
    std::vector<float> w2, b2; // (2*D, 16),     (2*D)
};

inline void apply_film(const float* h_in, const float* e_feat, const EntropyFiLMWeights& f, float* h_out, int D, int ent_dim) {
    float mid[16];
    dense_linear(e_feat, f.w0.data(), f.b0.data(), mid, 16, ent_dim);
    for (int i = 0; i < 16; ++i) mid[i] = silu_f(mid[i]);
    alignas(64) float gb[2048]; // 2*D <= 2048
    dense_linear(mid, f.w2.data(), f.b2.data(), gb, 2 * D, 16);
    for (int i = 0; i < D; ++i) {
        h_out[i] = h_in[i] * (1.0f + gb[i]) + gb[D + i];
    }
}

struct GateMLP {
    std::vector<float> w0, b0; // (32, D + ent_dim), (32)
    std::vector<float> w2, b2; // (1, 32),           (1)

    inline float forward(const float* h, const float* e_feat, int D, int ent_dim) const {
        alignas(64) float in[1088];
        std::memcpy(in, h, D * sizeof(float));
        std::memcpy(in + D, e_feat, ent_dim * sizeof(float));
        float mid[32];
        dense_linear(in, w0.data(), b0.data(), mid, 32, D + ent_dim);
        for (int i = 0; i < 32; ++i) mid[i] = silu_f(mid[i]);
        float out = b2[0];
        for (int i = 0; i < 32; ++i) out += w2[i] * mid[i];
        return out;
    }
};

// ============================================================================
// Layer & Full Model Container
// ============================================================================
struct DeltaLayer {
    std::vector<float> norm1, norm2;
    std::vector<float> conv_w, conv_b; // (D, 4), (D)
    std::vector<float> conv_norm;      // (D)
    std::vector<float> decay_w, decay_b;
    std::vector<float> eta_w, eta_b;
    std::vector<float> ent_gate_w, ent_gate_b;
    std::vector<float> out_norm;       // (dh)
    std::vector<float> down_norm;      // (ffn_hidden)
    EntropyFiLMWeights film1, film2;

    // Raw individual BitLinear matrices + vertically fused QKV and GateUp for speed!
    BitLinearMatrix q_proj, k_proj, v_proj, g_proj, o_proj;
    BitLinearMatrix gate_proj, up_proj, down_proj;
    BitLinearMatrix qkv_fused;    // (3*D, D)
    BitLinearMatrix gateup_fused; // (2*H_ffn, D)
};

struct ProfileTimers {
    double static_prior_us = 0.0;
    double episodic_prior_us = 0.0;
    double bitlinear_us = 0.0;
    double delta_state_us = 0.0;
    double norms_film_head_us = 0.0;
    double ac_us = 0.0;
    uint64_t steps = 0;
};

struct EPZipModel {
    int d_model = 0, n_layers = 0, n_heads = 0, head_dim = 0, ffn_hidden = 0, vocab_size = 256, ent_dim = 6;
    int use_static = 1, use_episodic = 1, use_ood_gate = 1, episodic_window = 2048;
    int fix_episodic_entropy = 0, ood_gate_source = 0, episodic_long_window = 0, episodic_long_order3 = 0;
    float episodic_decay = 0.998f, ood_ema_rho = 0.96f, ood_gate_threshold = 1.4f, ood_gate_slope = 2.5f, ood_neural_damp = 0.55f;
    float episodic_long_decay = 0.99998f;

    CompactStaticPrior static_prior;
    std::vector<float> byte_emb;    // (256, D)
    std::vector<float> ent_in_w, ent_in_b;
    std::vector<float> final_norm;  // (D)
    std::vector<float> lm_head;     // (256, D)
    GateMLP prior_gate, episodic_gate;
    std::vector<DeltaLayer> layers;

    struct State {
        CompactStaticPrior::State static_st;
        OnlineEpisodicPrior epi;
        std::vector<std::vector<float>> conv_buf; // per layer: D * 3
        std::vector<AlignedVec<float>>  S;        // per layer: H * dh * dh
        float prev_neural_lp[256];
        float ood_ema_d = 0.0f;
        int step_idx = 0;
    };

    bool load(const std::string& path, bool build_fp32 = false) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[4];
        f.read(magic, 4);
        bool is_v2 = (std::memcmp(magic, "EPZ2", 4) == 0);
        if (!is_v2 && std::memcmp(magic, "EPZ1", 4) != 0) return false;

        int32_t hi[12];
        float hf[5];
        f.read(reinterpret_cast<char*>(hi), sizeof(hi));
        f.read(reinterpret_cast<char*>(hf), sizeof(hf));

        d_model         = hi[0];
        n_layers        = hi[1];
        n_heads         = hi[2];
        head_dim        = d_model / n_heads;
        ffn_hidden      = hi[3];
        vocab_size      = hi[4];
        ent_dim         = hi[5];
        use_static      = hi[6];
        use_episodic    = hi[7];
        use_ood_gate    = hi[8];
        episodic_window = hi[9];
        int num_rows    = hi[10];
        int top_k       = hi[11];

        episodic_decay     = hf[0];
        ood_ema_rho        = hf[1];
        ood_gate_threshold = hf[2];
        ood_gate_slope     = hf[3];
        ood_neural_damp    = hf[4];

        fix_episodic_entropy = 0;
        episodic_long_order3 = 0;
        ood_gate_source = 0;
        episodic_long_window = 0;
        episodic_long_decay = 0.99998f;
        if (is_v2) {
            int32_t hi2[3];
            float hf2 = 0.99998f;
            f.read(reinterpret_cast<char*>(hi2), sizeof(hi2));
            f.read(reinterpret_cast<char*>(&hf2), sizeof(hf2));
            fix_episodic_entropy = (hi2[0] & 1);
            episodic_long_order3 = ((hi2[0] >> 1) & 1);
            ood_gate_source      = hi2[1];
            episodic_long_window = hi2[2];
            episodic_long_decay  = hf2;
        }
        // Optional runtime overrides for controlled Short-Only vs Dual-Scale vs 3L benchmarking
        if (const char* env_lw = std::getenv("EPZIP_LONG_WINDOW")) {
            episodic_long_window = std::atoi(env_lw);
        }
        if (const char* env_l3 = std::getenv("EPZIP_LONG_ORDER3")) {
            episodic_long_order3 = std::atoi(env_l3);
        }

        auto read_f32 = [&](std::vector<float>& v, size_t n) {
            v.resize(n);
            f.read(reinterpret_cast<char*>(v.data()), n * sizeof(float));
        };

        if (use_static) {
            int32_t pm_i[5];
            float pm_f[5];
            f.read(reinterpret_cast<char*>(pm_i), sizeof(pm_i));
            f.read(reinterpret_cast<char*>(pm_f), sizeof(pm_f));
            static_prior.r_hi = pm_i[0];
            static_prior.k3_len = pm_i[1];
            static_prior.k4_len = pm_i[2];
            static_prior.row_off_3 = pm_i[3];
            static_prior.row_off_4 = pm_i[4];
            static_prior.top_k = top_k;
            static_prior.surprise_threshold = pm_f[0];
            static_prior.mean_surprise = pm_f[1];
            static_prior.std_surprise  = pm_f[2];
            static_prior.mean_entropy  = pm_f[3];
            static_prior.std_entropy   = pm_f[4];

            static_prior.base_logp_q.resize(257 * 256);
            static_prior.topk_ids.resize(static_cast<size_t>(static_prior.r_hi) * top_k);
            static_prior.topk_logp_q.resize(static_cast<size_t>(static_prior.r_hi) * top_k);
            f.read(reinterpret_cast<char*>(static_prior.base_logp_q.data()), static_prior.base_logp_q.size());
            f.read(reinterpret_cast<char*>(static_prior.topk_ids.data()), static_prior.topk_ids.size());
            f.read(reinterpret_cast<char*>(static_prior.topk_logp_q.data()), static_prior.topk_logp_q.size());

            std::vector<uint16_t> tl_u16(static_prior.r_hi), ent_u16(num_rows);
            f.read(reinterpret_cast<char*>(tl_u16.data()), tl_u16.size() * 2);
            f.read(reinterpret_cast<char*>(ent_u16.data()), ent_u16.size() * 2);
            static_prior.tail_logp.resize(static_prior.r_hi);
            for (int i = 0; i < static_prior.r_hi; ++i) static_prior.tail_logp[i] = fp16_to_fp32(tl_u16[i]);
            static_prior.all_entropy.resize(num_rows);
            for (int i = 0; i < num_rows; ++i) static_prior.all_entropy[i] = fp16_to_fp32(ent_u16[i]);

            static_prior.map2.resize(65536);
            static_prior.keys3.resize(static_prior.k3_len);
            static_prior.keys4.resize(static_prior.k4_len);
            f.read(reinterpret_cast<char*>(static_prior.map2.data()), 65536 * 2);
            f.read(reinterpret_cast<char*>(static_prior.keys3.data()), static_prior.k3_len * 4);
            f.read(reinterpret_cast<char*>(static_prior.keys4.data()), static_prior.k4_len * 4);
            static_prior.finalize();
        }

        read_f32(byte_emb, static_cast<size_t>(vocab_size) * d_model);
        read_f32(ent_in_w, static_cast<size_t>(d_model) * ent_dim);
        read_f32(ent_in_b, d_model);
        read_f32(final_norm, d_model);
        read_f32(lm_head, static_cast<size_t>(vocab_size) * d_model);

        if (use_static) {
            read_f32(prior_gate.w0, 32ULL * (d_model + ent_dim));
            read_f32(prior_gate.b0, 32);
            read_f32(prior_gate.w2, 32);
            read_f32(prior_gate.b2, 1);
        }
        if (use_episodic) {
            read_f32(episodic_gate.w0, 32ULL * (d_model + ent_dim));
            read_f32(episodic_gate.b0, 32);
            read_f32(episodic_gate.w2, 32);
            read_f32(episodic_gate.b2, 1);
        }

        auto read_bitlinear = [&](BitLinearMatrix& m, int out_f, int in_f, bool repack_now) {
            m.M = out_f;
            m.K = in_f;
            float gamma = 1.0f;
            f.read(reinterpret_cast<char*>(&gamma), sizeof(float));
            m.row_gamma.assign(out_f, gamma);
            m.packed_canon.resize(static_cast<size_t>(out_f) * (in_f / 4));
            f.read(reinterpret_cast<char*>(m.packed_canon.data()), m.packed_canon.size());
            if (repack_now) m.build_repacked(build_fp32);
        };

        layers.resize(n_layers);
        for (int i = 0; i < n_layers; ++i) {
            auto& L = layers[i];
            read_f32(L.norm1, d_model);
            read_f32(L.norm2, d_model);
            read_f32(L.conv_w, d_model * 4);
            read_f32(L.conv_b, d_model);
            read_f32(L.conv_norm, d_model);
            read_f32(L.decay_w, n_heads * d_model);
            read_f32(L.decay_b, n_heads);
            read_f32(L.eta_w, n_heads * d_model);
            read_f32(L.eta_b, n_heads);
            read_f32(L.ent_gate_w, n_heads * 2 * ent_dim);
            read_f32(L.ent_gate_b, n_heads * 2);
            read_f32(L.out_norm, head_dim);
            read_f32(L.down_norm, ffn_hidden);
            read_f32(L.film1.w0, 16ULL * ent_dim);
            read_f32(L.film1.b0, 16);
            read_f32(L.film1.w2, 2ULL * d_model * 16);
            read_f32(L.film1.b2, 2ULL * d_model);
            read_f32(L.film2.w0, 16ULL * ent_dim);
            read_f32(L.film2.b0, 16);
            read_f32(L.film2.w2, 2ULL * d_model * 16);
            read_f32(L.film2.b2, 2ULL * d_model);

            // Read 8 BitLinear matrices; fuse QKV and GateUp for single activation quant + cache locality!
            read_bitlinear(L.q_proj, d_model, d_model, false);
            read_bitlinear(L.k_proj, d_model, d_model, false);
            read_bitlinear(L.v_proj, d_model, d_model, false);
            read_bitlinear(L.g_proj, d_model, d_model, true);
            read_bitlinear(L.o_proj, d_model, d_model, true);
            read_bitlinear(L.gate_proj, ffn_hidden, d_model, false);
            read_bitlinear(L.up_proj, ffn_hidden, d_model, false);
            read_bitlinear(L.down_proj, d_model, ffn_hidden, true);

            L.qkv_fused    = fuse_bitlinear_vertical({&L.q_proj, &L.k_proj, &L.v_proj}, build_fp32);
            L.gateup_fused = fuse_bitlinear_vertical({&L.gate_proj, &L.up_proj}, build_fp32);
        }
        return f.good();
    }

    void ensure_fp32_all() {
        for (auto& L : layers) {
            L.qkv_fused.ensure_fp32();
            L.g_proj.ensure_fp32();
            L.o_proj.ensure_fp32();
            L.gateup_fused.ensure_fp32();
            L.down_proj.ensure_fp32();
        }
    }

    State init_state() const {
        State st;
        if (use_episodic) {
            st.epi.init(episodic_window, episodic_decay, fix_episodic_entropy != 0,
                        episodic_long_window, episodic_long_decay, episodic_long_order3 != 0);
        }
        st.conv_buf.resize(n_layers);
        st.S.resize(n_layers);
        for (int i = 0; i < n_layers; ++i) {
            st.conv_buf[i].assign(d_model * 3, 0.0f);
            st.S[i].resize(static_cast<size_t>(n_heads) * head_dim * head_dim);
        }
        float uni_lp = -std::log(256.0f);
        for (int v = 0; v < 256; ++v) st.prev_neural_lp[v] = uni_lp;
        st.ood_ema_d = 0.0f;
        st.step_idx = 0;
        return st;
    }

    // Exact single-byte O(1) streaming step matching PyTorch EPBitNetModel.forward_step()!
    void forward_step(
        int x_t,
        State& st,
        float logits_out[256],
        GemvBackend backend,
        int num_threads = 1,
        ProfileTimers* prof = nullptr,
        float* out_tau = nullptr
    ) const {
        const int D = d_model;
        const int H = n_heads;
        const int dh = head_dim;
        const int Hff = ffn_hidden;
        const bool need_fp32_x = (backend == GemvBackend::FP32_SIMD);

        float log_p_stat[256], log_p_epi[256];
        float ent_stat = 0, surp_stat = 0, e_stat[3] = {0, 0, 0};
        float ent_epi = 0, surp_epi = 0, e_epi[3] = {0, 0, 0};
        alignas(32) float e_feat[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        auto t0 = prof ? Clock::now() : Clock::time_point{};
        if (use_static) {
            static_prior.step(x_t, st.static_st, log_p_stat, ent_stat, surp_stat, e_stat);
        }
        if (prof) {
            auto t1 = Clock::now();
            prof->static_prior_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
            t0 = t1;
        }
        if (use_episodic) {
            st.epi.step(x_t, log_p_epi, ent_epi, surp_epi, e_epi);
        }
        if (prof) {
            auto t1 = Clock::now();
            prof->episodic_prior_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
            t0 = t1;
        }

        if (use_static && use_episodic) {
            e_feat[0] = e_stat[0]; e_feat[1] = e_stat[1]; e_feat[2] = e_stat[2];
            e_feat[3] = e_epi[0];  e_feat[4] = e_epi[1];  e_feat[5] = e_stat[0] - e_epi[0];
        } else if (use_static) {
            e_feat[0] = e_stat[0]; e_feat[1] = e_stat[1]; e_feat[2] = e_stat[2];
        } else if (use_episodic) {
            e_feat[0] = e_epi[0];  e_feat[1] = e_epi[1];  e_feat[2] = e_epi[2];
        }

        alignas(64) float x[1024], h[1024], h_raw[1024], h_c[1024];
        alignas(64) float qkv[3072], g_out[1024], mix_y[1024], mix_out[1024];
        alignas(64) float gu[4096], ffn_act[2048], ffn_normed[2048], ffn_out[1024];
        alignas(64) float x_fp32_tmp[2048];
        QuantActInt8 qact;

        // Embedding + entropy input projection
        const float* emb = byte_emb.data() + static_cast<size_t>(x_t) * D;
        alignas(64) float ent_emb[1024];
        dense_linear(e_feat, ent_in_w.data(), ent_in_b.data(), ent_emb, D, ent_dim);
        for (int i = 0; i < D; ++i) x[i] = emb[i] + ent_emb[i];

        if (prof) {
            auto t1 = Clock::now();
            prof->norms_film_head_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
        }

        // 6 SurpriseGatedDeltaBlocks
        for (int li = 0; li < n_layers; ++li) {
            const auto& L = layers[li];
            auto ta = prof ? Clock::now() : Clock::time_point{};

            // Norm1 + FiLM1
            rms_norm(x, L.norm1.data(), h, D);
            apply_film(h, e_feat, L.film1, h, D, ent_dim);

            // Causal Depthwise Conv1d (k=4) + SiLU + conv_norm
            float* cbuf = st.conv_buf[li].data();
            const float* cw = L.conv_w.data();
            const float* cb = L.conv_b.data();
            for (int d = 0; d < D; ++d) {
                float b0 = cbuf[d * 3 + 0];
                float b1 = cbuf[d * 3 + 1];
                float b2 = cbuf[d * 3 + 2];
                float co = b0 * cw[d * 4 + 0] + b1 * cw[d * 4 + 1] + b2 * cw[d * 4 + 2] + h[d] * cw[d * 4 + 3] + cb[d];
                cbuf[d * 3 + 0] = b1;
                cbuf[d * 3 + 1] = b2;
                cbuf[d * 3 + 2] = h[d];
                h_raw[d] = co;
            }
            silu_inplace(h_raw, D);
            rms_norm(h_raw, L.conv_norm.data(), h_c, D);

            if (prof) {
                auto tb = Clock::now();
                prof->norms_film_head_us += std::chrono::duration<double, std::micro>(tb - ta).count();
                ta = tb;
            }

            // Fused QKV BitLinear (1 quantize + 1 GEMV for Q, K, V!)
            quantize_act_int8(h_c, D, qact);
            if (need_fp32_x) dequantize_act_fp32(qact, x_fp32_tmp);
            bitlinear_gemv(L.qkv_fused, qact, x_fp32_tmp, qkv, backend, num_threads);

            // g_proj BitLinear
            quantize_act_int8(h, D, qact);
            if (need_fp32_x) dequantize_act_fp32(qact, x_fp32_tmp);
            bitlinear_gemv(L.g_proj, qact, x_fp32_tmp, g_out, backend, num_threads);

            if (prof) {
                auto tb = Clock::now();
                prof->bitlinear_us += std::chrono::duration<double, std::micro>(tb - ta).count();
                ta = tb;
            }

            // Vectorized SiLU on Q, K and Sigmoid on g_out
            float* q_vec = qkv;
            float* k_vec = qkv + D;
            float* v_vec = qkv + 2 * D;
            silu_inplace(q_vec, D);
            silu_inplace(k_vec, D);
            sigmoid_inplace(g_out, D);

            // Decay & Eta logits + surprise modulation
            float d_log[16], w_log[16], ent_mod[32];
            dense_linear(h_raw, L.decay_w.data(), L.decay_b.data(), d_log, H, D);
            dense_linear(h_raw, L.eta_w.data(),   L.eta_b.data(),   w_log, H, D);
            dense_linear(e_feat, L.ent_gate_w.data(), L.ent_gate_b.data(), ent_mod, 2 * H, ent_dim);

            // Per-head Gated Delta Fast-Weight Recurrence (AVX2/AVX-512 FMA vectorized!)
            float* S_layer = st.S[li].data();
            for (int hi = 0; hi < H; ++hi) {
                float* qh = q_vec + hi * dh;
                float* kh = k_vec + hi * dh;
                const float* vh = v_vec + hi * dh;
                float* yh = mix_y + hi * dh;
                float* Sh = S_layer + static_cast<size_t>(hi) * dh * dh;

                // L2 normalize qh and kh (matching F.normalize(p=2, dim=-1, eps=1e-12))
                float nq = 0.0f, nk = 0.0f;
                for (int j = 0; j < dh; ++j) { nq += qh[j] * qh[j]; nk += kh[j] * kh[j]; }
                float inv_nq = 1.0f / std::max(std::sqrt(nq), 1e-12f);
                float inv_nk = 1.0f / std::max(std::sqrt(nk), 1e-12f);
                for (int j = 0; j < dh; ++j) { qh[j] *= inv_nq; kh[j] *= inv_nk; }

                float log_alpha = -softplus_f(d_log[hi] + ent_mod[hi]);
                float alpha = std::exp(std::max(-30.0f, std::min(0.0f, log_alpha)));
                float eta = sigmoid_f(w_log[hi] + ent_mod[H + hi]);

                // Pass 1: S_dec = alpha * S, v_pred = k^T @ S_dec  (single pass over Sh!)
                alignas(64) float v_pred[128];
                std::memset(v_pred, 0, dh * sizeof(float));
#ifdef __AVX512F__
                __m512 valpha = _mm512_set1_ps(alpha);
                for (int r = 0; r < dh; ++r) {
                    float* srow = Sh + r * dh;
                    __m512 vk = _mm512_set1_ps(kh[r]);
                    for (int c = 0; c < dh; c += 16) {
                        __m512 sv = _mm512_mul_ps(_mm512_load_ps(srow + c), valpha);
                        _mm512_store_ps(srow + c, sv);
                        __m512 vp = _mm512_load_ps(v_pred + c);
                        _mm512_store_ps(v_pred + c, _mm512_fmadd_ps(vk, sv, vp));
                    }
                }
#elif defined(__AVX2__)
                __m256 valpha = _mm256_set1_ps(alpha);
                for (int r = 0; r < dh; ++r) {
                    float* srow = Sh + r * dh;
                    __m256 vk = _mm256_set1_ps(kh[r]);
                    for (int c = 0; c < dh; c += 8) {
                        __m256 sv = _mm256_mul_ps(_mm256_load_ps(srow + c), valpha);
                        _mm256_store_ps(srow + c, sv);
                        __m256 vp = _mm256_load_ps(v_pred + c);
                        _mm256_store_ps(v_pred + c, _mm256_fmadd_ps(vk, sv, vp));
                    }
                }
#else
                for (int r = 0; r < dh; ++r) {
                    float* srow = Sh + r * dh;
                    float kr = kh[r];
                    for (int c = 0; c < dh; ++c) {
                        float sv = srow[c] * alpha;
                        srow[c] = sv;
                        v_pred[c] += kr * sv;
                    }
                }
#endif
                // u = eta * (v - v_pred)
                alignas(64) float u[128];
                for (int c = 0; c < dh; ++c) u[c] = eta * (vh[c] - v_pred[c]);

                // Pass 2: S += k @ u^T, y = q^T @ S  (fused single pass over Sh!)
                std::memset(yh, 0, dh * sizeof(float));
#ifdef __AVX512F__
                for (int r = 0; r < dh; ++r) {
                    float* srow = Sh + r * dh;
                    __m512 vk = _mm512_set1_ps(kh[r]);
                    __m512 vq = _mm512_set1_ps(qh[r]);
                    for (int c = 0; c < dh; c += 16) {
                        __m512 sv = _mm512_fmadd_ps(vk, _mm512_load_ps(u + c), _mm512_load_ps(srow + c));
                        _mm512_store_ps(srow + c, sv);
                        __m512 yv = _mm512_loadu_ps(yh + c);
                        _mm512_storeu_ps(yh + c, _mm512_fmadd_ps(vq, sv, yv));
                    }
                }
#elif defined(__AVX2__)
                for (int r = 0; r < dh; ++r) {
                    float* srow = Sh + r * dh;
                    __m256 vk = _mm256_set1_ps(kh[r]);
                    __m256 vq = _mm256_set1_ps(qh[r]);
                    for (int c = 0; c < dh; c += 8) {
                        __m256 sv = _mm256_fmadd_ps(vk, _mm256_load_ps(u + c), _mm256_load_ps(srow + c));
                        _mm256_store_ps(srow + c, sv);
                        __m256 yv = _mm256_loadu_ps(yh + c);
                        _mm256_storeu_ps(yh + c, _mm256_fmadd_ps(vq, sv, yv));
                    }
                }
#else
                for (int r = 0; r < dh; ++r) {
                    float* srow = Sh + r * dh;
                    float kr = kh[r], qr = qh[r];
                    for (int c = 0; c < dh; ++c) {
                        float sv = srow[c] + kr * u[c];
                        srow[c] = sv;
                        yh[c] += qr * sv;
                    }
                }
#endif
                // out_norm per head
                rms_norm(yh, L.out_norm.data(), yh, dh);
            }

            if (prof) {
                auto tb = Clock::now();
                prof->delta_state_us += std::chrono::duration<double, std::micro>(tb - ta).count();
                ta = tb;
            }

            // o_proj(y * g_out)
            for (int i = 0; i < D; ++i) mix_y[i] *= g_out[i];
            quantize_act_int8(mix_y, D, qact);
            if (need_fp32_x) dequantize_act_fp32(qact, x_fp32_tmp);
            bitlinear_gemv(L.o_proj, qact, x_fp32_tmp, mix_out, backend, num_threads);
            for (int i = 0; i < D; ++i) x[i] += mix_out[i];

            if (prof) {
                auto tb = Clock::now();
                prof->bitlinear_us += std::chrono::duration<double, std::micro>(tb - ta).count();
                ta = tb;
            }

            // Norm2 + FiLM2
            rms_norm(x, L.norm2.data(), h, D);
            apply_film(h, e_feat, L.film2, h, D, ent_dim);

            if (prof) {
                auto tb = Clock::now();
                prof->norms_film_head_us += std::chrono::duration<double, std::micro>(tb - ta).count();
                ta = tb;
            }

            // Fused GateUp BitLinear + Vectorized SwiGLU + down_proj (with down_proj.norm pre-norm!)
            quantize_act_int8(h, D, qact);
            if (need_fp32_x) dequantize_act_fp32(qact, x_fp32_tmp);
            bitlinear_gemv(L.gateup_fused, qact, x_fp32_tmp, gu, backend, num_threads);
            swiglu_vec(gu, gu + Hff, ffn_act, Hff);

            rms_norm(ffn_act, L.down_norm.data(), ffn_normed, Hff, 1e-5f);
            quantize_act_int8(ffn_normed, Hff, qact);
            if (need_fp32_x) dequantize_act_fp32(qact, x_fp32_tmp);
            bitlinear_gemv(L.down_proj, qact, x_fp32_tmp, ffn_out, backend, num_threads);
            for (int i = 0; i < D; ++i) x[i] += ffn_out[i];

            if (prof) {
                auto tb = Clock::now();
                prof->bitlinear_us += std::chrono::duration<double, std::micro>(tb - ta).count();
            }
        }

        // Final norm + lm_head + Tri-System OOD Adaptive Gate
        auto tf0 = prof ? Clock::now() : Clock::time_point{};
        rms_norm(x, final_norm.data(), h, D);
        alignas(64) float neural_logits[256];
        dense_lm_head(h, lm_head.data(), neural_logits, vocab_size, D);

        const bool ood_active = (use_ood_gate && use_episodic && ((ood_gate_source == 0 && use_static) || (ood_gate_source == 1)));
        if (ood_active) {
            // log_softmax(neural_logits)
            float mx = neural_logits[0];
            for (int v = 1; v < 256; ++v) if (neural_logits[v] > mx) mx = neural_logits[v];
            double se = 0.0;
            for (int v = 0; v < 256; ++v) se += std::exp(static_cast<double>(neural_logits[v] - mx));
            float lse = mx + static_cast<float>(std::log(se));

            float surp_ref = surp_stat;
            if (ood_gate_source == 1) {
                surp_ref = std::max(0.0f, std::min(20.0f, -st.prev_neural_lp[x_t] / LN2_F));
                for (int v = 0; v < 256; ++v) st.prev_neural_lp[v] = neural_logits[v] - lse;
            }

            st.ood_ema_d = ood_ema_rho * st.ood_ema_d + (1.0f - ood_ema_rho) * (surp_ref - surp_epi);
            float tau = sigmoid_f(ood_gate_slope * (st.ood_ema_d - ood_gate_threshold));
            if (out_tau) *out_tau = tau;

            float damp = 1.0f - ood_neural_damp * tau;
            float lam_stat = use_static ? (1.5f * sigmoid_f(prior_gate.forward(h, e_feat, D, ent_dim)) * (1.0f - tau)) : 0.0f;
            float lam_epi_raw = 1.5f * sigmoid_f(episodic_gate.forward(h, e_feat, D, ent_dim));
            float lam_epi_ood = lam_epi_raw + tau * std::max(1.0f - lam_epi_raw, 0.0f);

            for (int v = 0; v < 256; ++v) {
                float val = damp * (neural_logits[v] - lse) + lam_epi_ood * log_p_epi[v];
                if (use_static) val += lam_stat * log_p_stat[v];
                logits_out[v] = val;
            }
        } else {
            if (out_tau) *out_tau = 0.0f;
            float lam_stat = use_static ? (1.5f * sigmoid_f(prior_gate.forward(h, e_feat, D, ent_dim))) : 0.0f;
            float lam_epi  = use_episodic ? (1.5f * sigmoid_f(episodic_gate.forward(h, e_feat, D, ent_dim))) : 0.0f;
            for (int v = 0; v < 256; ++v) {
                float val = neural_logits[v];
                if (use_static) val += lam_stat * log_p_stat[v];
                if (use_episodic) val += lam_epi * log_p_epi[v];
                logits_out[v] = val;
            }
        }

        if (prof) {
            auto tf1 = Clock::now();
            prof->norms_film_head_us += std::chrono::duration<double, std::micro>(tf1 - tf0).count();
            prof->steps++;
        }
        st.step_idx++;
    }
};

inline void logits_to_probs(const float logits[256], double probs[256]) {
    float mx = logits[0];
    for (int i = 1; i < 256; ++i) if (logits[i] > mx) mx = logits[i];
    double s = 0.0;
    for (int i = 0; i < 256; ++i) {
        probs[i] = std::exp(static_cast<double>(logits[i] - mx));
        s += probs[i];
    }
    double inv = 1.0 / s;
    for (int i = 0; i < 256; ++i) probs[i] *= inv;
}

// ============================================================================
// Subcommand 1: bench-kernels (Apples-to-Apples Pure BitLinear Operator Audit)
// ============================================================================
int cmd_bench_kernels(const std::string& model_path, int threads) {
    EPZipModel m;
    if (!m.load(model_path, /*build_fp32=*/true)) {
        std::fprintf(stderr, "Failed to load %s\n", model_path.c_str());
        return 1;
    }

    struct MatCase { const char* label; const BitLinearMatrix* mat; };
    std::vector<MatCase> cases = {
        {"QKV_Fused",    &m.layers[0].qkv_fused},
        {"G_Proj",       &m.layers[0].g_proj},
        {"GateUp_Fused", &m.layers[0].gateup_fused},
        {"Down_Proj",    &m.layers[0].down_proj},
    };

    std::vector<GemvBackend> backends = {
        GemvBackend::SCALAR_TERNARY,
        GemvBackend::FP32_SIMD,
        GemvBackend::AVX2_VPSIGNB,
        GemvBackend::AVX2_TMAC_LUT,
#ifdef __AVX512VNNI__
        GemvBackend::AVX512_VNNI,
#endif
    };

    std::printf("=== EP-BitNet v5 CPU BitLinear Microbenchmark (threads=%d, d_model=%d, ffn=%d) ===\n",
                threads, m.d_model, m.ffn_hidden);
    std::printf("%-14s | %-11s | %-15s | %10s | %10s | %11s | %10s\n",
                "Matrix", "Shape(MxK)", "Backend", "Time (us)", "GOPS", "vs FP32_SIMD", "MaxErr");
    std::printf("-------------------------------------------------------------------------------------------------\n");

    for (const auto& mc : cases) {
        int M = mc.mat->M, K = mc.mat->K;
        alignas(64) float x[2048];
        for (int i = 0; i < K; ++i) x[i] = std::sin(0.137f * i + 0.5f) * 1.7f;
        QuantActInt8 qact;
        quantize_act_int8(x, K, qact);
        alignas(64) float x_fp32[2048];
        dequantize_act_fp32(qact, x_fp32);

        std::vector<float> y_ref(M), y_cur(M);
        gemv_scalar_ternary(*mc.mat, qact, y_ref.data(), 1);

        const int iters = (M * K >= 500000) ? 4000 : 10000;
        struct RowRes { GemvBackend b; double us; double gops; float max_err; };
        std::vector<RowRes> rows;
        double fp32_us = 1.0;

        for (auto b : backends) {
            for (int w = 0; w < 300; ++w) bitlinear_gemv(*mc.mat, qact, x_fp32, y_cur.data(), b, threads);
            auto t0 = Clock::now();
            for (int it = 0; it < iters; ++it) bitlinear_gemv(*mc.mat, qact, x_fp32, y_cur.data(), b, threads);
            auto t1 = Clock::now();
            double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;

            float max_err = 0.0f;
            for (int i = 0; i < M; ++i) {
                float e = std::fabs(y_cur[i] - y_ref[i]);
                if (e > max_err) max_err = e;
            }
            double gops = (2.0 * static_cast<double>(M) * K) / (us * 1e3);
            if (b == GemvBackend::FP32_SIMD) fp32_us = us;
            rows.push_back({b, us, gops, max_err});
        }
        for (const auto& rr : rows) {
            char shape_s[32];
            std::snprintf(shape_s, sizeof(shape_s), "%dx%d", M, K);
            std::printf("%-14s | %-11s | %-15s | %10.2f | %10.2f | %10.2fx | %10.2e\n",
                        mc.label, shape_s, backend_name(rr.b), rr.us, rr.gops, fp32_us / rr.us, rr.max_err);
        }
        std::printf("-------------------------------------------------------------------------------------------------\n");
    }
    return 0;
}

// ============================================================================
// Subcommand 2: verify-logits (Dump logits per byte for Python PyTorch parity check)
// ============================================================================
int cmd_verify_logits(const std::string& model_path, const std::string& in_path, const std::string& out_path,
                      GemvBackend backend, int threads) {
    EPZipModel m;
    if (!m.load(model_path, backend == GemvBackend::FP32_SIMD)) {
        std::fprintf(stderr, "Failed to load %s\n", model_path.c_str());
        return 1;
    }
    std::ifstream fin(in_path, std::ios::binary);
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(fin)), std::istreambuf_iterator<char>());
    auto st = m.init_state();

    std::vector<float> all_logits(raw.size() * 256);
    double nll = 0.0;
    double tau_sum = 0.0;
    for (size_t i = 0; i < raw.size(); ++i) {
        float* lp_row = all_logits.data() + i * 256;
        float tau = 0.0f;
        m.forward_step(raw[i], st, lp_row, backend, threads, nullptr, &tau);
        tau_sum += tau;
        if (i + 1 < raw.size()) {
            double probs[256];
            logits_to_probs(lp_row, probs);
            nll += -std::log(std::max(probs[raw[i + 1]], 1e-30));
        }
    }
    std::ofstream fout(out_path, std::ios::binary);
    fout.write(reinterpret_cast<const char*>(all_logits.data()), all_logits.size() * sizeof(float));
    double bpb = (nll / std::max<size_t>(raw.size() - 1, 1)) / std::log(2.0);
    std::printf("[verify-logits] backend=%s bytes=%zu bpb=%.6f mean_tau=%.4f\n",
                backend_name(backend), raw.size(), bpb, tau_sum / std::max<size_t>(raw.size(), 1));
    return 0;
}

// ============================================================================
// Subcommand 3 & 4: compress / decompress (File-level bit-exact .epz archive)
// Format: "EPZA" (4B) + uint64 raw_len (8B) + AC bitstream
// ============================================================================
int cmd_compress(const std::string& model_path, const std::string& in_path, const std::string& out_path,
                 GemvBackend backend, int threads) {
    EPZipModel m;
    if (!m.load(model_path, backend == GemvBackend::FP32_SIMD)) return 1;
    std::ifstream fin(in_path, std::ios::binary);
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(fin)), std::istreambuf_iterator<char>());
    uint64_t n = raw.size();

    auto st = m.init_state();
    ArithmeticEncoder enc;
    double probs[256];
    if (m.use_static) m.static_prior.initial_unigram_probs(probs);
    else for (int i = 0; i < 256; ++i) probs[i] = 1.0 / 256.0;

    uint32_t cdf[257];
    float logits[256];

    auto t0 = Clock::now();
    for (uint64_t i = 0; i < n; ++i) {
        probs_to_cdf(probs, cdf);
        enc.encode_symbol(cdf, raw[i]);
        m.forward_step(raw[i], st, logits, backend, threads);
        logits_to_probs(logits, probs);
    }
    auto bitstr = enc.finish();
    auto t1 = Clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();

    std::ofstream fout(out_path, std::ios::binary);
    fout.write("EPZA", 4);
    fout.write(reinterpret_cast<const char*>(&n), 8);
    fout.write(reinterpret_cast<const char*>(bitstr.data()), bitstr.size());

    double bpb = static_cast<double>(bitstr.size()) * 8.0 / std::max<double>(static_cast<double>(n), 1.0);
    std::printf("[compress] %llu B -> %zu B (%.4f BPB) | %.3fs (%.1f B/s, %.3f ms/B) | backend=%s threads=%d\n",
                static_cast<unsigned long long>(n), bitstr.size(), bpb, sec, n / std::max(sec, 1e-9),
                sec * 1000.0 / std::max<double>(static_cast<double>(n), 1.0), backend_name(backend), threads);
    return 0;
}

int cmd_decompress(const std::string& model_path, const std::string& in_path, const std::string& out_path,
                   GemvBackend backend, int threads) {
    EPZipModel m;
    if (!m.load(model_path, backend == GemvBackend::FP32_SIMD)) return 1;
    std::ifstream fin(in_path, std::ios::binary);
    char magic[4];
    uint64_t n = 0;
    fin.read(magic, 4);
    if (std::memcmp(magic, "EPZA", 4) != 0) {
        std::fprintf(stderr, "Invalid .epz archive magic\n");
        return 1;
    }
    fin.read(reinterpret_cast<char*>(&n), 8);
    std::vector<uint8_t> bitstr((std::istreambuf_iterator<char>(fin)), std::istreambuf_iterator<char>());

    auto st = m.init_state();
    ArithmeticDecoder dec(bitstr.data(), bitstr.size());
    double probs[256];
    if (m.use_static) m.static_prior.initial_unigram_probs(probs);
    else for (int i = 0; i < 256; ++i) probs[i] = 1.0 / 256.0;

    uint32_t cdf[257];
    float logits[256];
    std::vector<uint8_t> out(n);

    auto t0 = Clock::now();
    for (uint64_t i = 0; i < n; ++i) {
        probs_to_cdf(probs, cdf);
        int sym = dec.decode_symbol(cdf);
        out[i] = static_cast<uint8_t>(sym);
        m.forward_step(sym, st, logits, backend, threads);
        logits_to_probs(logits, probs);
    }
    auto t1 = Clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();

    std::ofstream fout(out_path, std::ios::binary);
    fout.write(reinterpret_cast<const char*>(out.data()), out.size());
    std::printf("[decompress] %zu B -> %llu B | %.3fs (%.1f B/s, %.3f ms/B) | backend=%s threads=%d\n",
                bitstr.size(), static_cast<unsigned long long>(n), sec, n / std::max(sec, 1e-9),
                sec * 1000.0 / std::max<double>(static_cast<double>(n), 1.0), backend_name(backend), threads);
    return 0;
}

// ============================================================================
// Subcommand 5: bench-e2e (Full encode + decode + bit-exact verify + breakdown)
// ============================================================================
int cmd_bench_e2e(const std::string& model_path, const std::string& in_path, size_t max_bytes,
                  GemvBackend backend, int threads) {
    EPZipModel m;
    auto tl0 = Clock::now();
    if (!m.load(model_path, backend == GemvBackend::FP32_SIMD)) return 1;
    double load_ms = std::chrono::duration<double, std::milli>(Clock::now() - tl0).count();

    std::ifstream fin(in_path, std::ios::binary | std::ios::ate);
    if (!fin) return 1;
    size_t fsz = static_cast<size_t>(fin.tellg());
    size_t n = (max_bytes > 0 && max_bytes < fsz) ? max_bytes : fsz;
    fin.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw(n);
    fin.read(reinterpret_cast<char*>(raw.data()), n);

    // Encode with per-component profiler
    auto st = m.init_state();
    ArithmeticEncoder enc;
    double probs[256];
    if (m.use_static) m.static_prior.initial_unigram_probs(probs);
    else for (int i = 0; i < 256; ++i) probs[i] = 1.0 / 256.0;
    uint32_t cdf[257];
    float logits[256];
    ProfileTimers prof;

    auto t0 = Clock::now();
    for (size_t i = 0; i < n; ++i) {
        auto ta = Clock::now();
        probs_to_cdf(probs, cdf);
        enc.encode_symbol(cdf, raw[i]);
        auto tb = Clock::now();
        prof.ac_us += std::chrono::duration<double, std::micro>(tb - ta).count();
        m.forward_step(raw[i], st, logits, backend, threads, &prof);
        logits_to_probs(logits, probs);
    }
    auto bitstr = enc.finish();
    double enc_s = std::chrono::duration<double>(Clock::now() - t0).count();

    // Decode & bit-exact verification
    auto st2 = m.init_state();
    ArithmeticDecoder dec(bitstr.data(), bitstr.size());
    if (m.use_static) m.static_prior.initial_unigram_probs(probs);
    else for (int i = 0; i < 256; ++i) probs[i] = 1.0 / 256.0;
    std::vector<uint8_t> rec(n);

    auto t1 = Clock::now();
    for (size_t i = 0; i < n; ++i) {
        probs_to_cdf(probs, cdf);
        int sym = dec.decode_symbol(cdf);
        rec[i] = static_cast<uint8_t>(sym);
        m.forward_step(sym, st2, logits, backend, threads);
        logits_to_probs(logits, probs);
    }
    double dec_s = std::chrono::duration<double>(Clock::now() - t1).count();

    bool exact = (rec == raw);
    double bpb = static_cast<double>(bitstr.size()) * 8.0 / std::max<double>(static_cast<double>(n), 1.0);
    double inv_n = 1.0 / std::max<double>(static_cast<double>(n), 1.0);

    std::printf(
        "E2E_RESULT backend=%s threads=%d load_ms=%.1f raw=%zu comp=%zu bpb=%.4f exact=%d "
        "enc_s=%.4f enc_Bps=%.1f dec_s=%.4f dec_Bps=%.1f "
        "prof_us(static=%.1f epi=%.1f bitlinear=%.1f delta=%.1f norms_head=%.1f ac=%.1f)\n",
        backend_name(backend), threads, load_ms, n, bitstr.size(), bpb, exact ? 1 : 0,
        enc_s, n / std::max(enc_s, 1e-9), dec_s, n / std::max(dec_s, 1e-9),
        prof.static_prior_us * inv_n, prof.episodic_prior_us * inv_n,
        prof.bitlinear_us * inv_n, prof.delta_state_us * inv_n,
        prof.norms_film_head_us * inv_n, prof.ac_us * inv_n
    );
    return exact ? 0 : 2;
}

// ============================================================================
// Subcommand 6: bench-batch (Multi-Core Parallel Multi-Stream Throughput on Zen 5!)
// Each thread runs an independent O(1) stream sharing the single read-only L3-cached model.
// ============================================================================
int cmd_bench_batch(const std::string& model_path, const std::string& in_path,
                    int n_streams, size_t chunk_bytes, GemvBackend backend) {
    EPZipModel m;
    if (!m.load(model_path, backend == GemvBackend::FP32_SIMD)) return 1;
    std::ifstream fin(in_path, std::ios::binary | std::ios::ate);
    if (!fin) return 1;
    size_t fsz = static_cast<size_t>(fin.tellg());
    size_t need = static_cast<size_t>(n_streams) * chunk_bytes;
    size_t to_read = std::min(fsz, need);
    fin.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw(to_read);
    fin.read(reinterpret_cast<char*>(raw.data()), to_read);
    if (raw.size() < need && !raw.empty()) {
        size_t orig = raw.size();
        while (raw.size() < need) {
            raw.insert(raw.end(), raw.begin(), raw.begin() + std::min(orig, need - raw.size()));
        }
    }

    std::vector<std::vector<uint8_t>> compressed(n_streams);
    std::vector<int> ok(n_streams, 0);

    // Parallel Encode
    auto t0 = Clock::now();
    #pragma omp parallel for schedule(static) num_threads(n_streams)
    for (int s = 0; s < n_streams; ++s) {
        const uint8_t* ptr = raw.data() + static_cast<size_t>(s) * chunk_bytes;
        auto st = m.init_state();
        ArithmeticEncoder enc;
        double probs[256];
        if (m.use_static) m.static_prior.initial_unigram_probs(probs);
        else for (int i = 0; i < 256; ++i) probs[i] = 1.0 / 256.0;
        uint32_t cdf[257];
        float logits[256];
        for (size_t i = 0; i < chunk_bytes; ++i) {
            probs_to_cdf(probs, cdf);
            enc.encode_symbol(cdf, ptr[i]);
            m.forward_step(ptr[i], st, logits, backend, 1);
            logits_to_probs(logits, probs);
        }
        compressed[s] = enc.finish();
    }
    double enc_s = std::chrono::duration<double>(Clock::now() - t0).count();

    // Parallel Decode + Bit-Exact Verify
    auto t1 = Clock::now();
    #pragma omp parallel for schedule(static) num_threads(n_streams)
    for (int s = 0; s < n_streams; ++s) {
        const uint8_t* orig_ptr = raw.data() + static_cast<size_t>(s) * chunk_bytes;
        auto st = m.init_state();
        ArithmeticDecoder dec(compressed[s].data(), compressed[s].size());
        double probs[256];
        if (m.use_static) m.static_prior.initial_unigram_probs(probs);
        else for (int i = 0; i < 256; ++i) probs[i] = 1.0 / 256.0;
        uint32_t cdf[257];
        float logits[256];
        bool match = true;
        for (size_t i = 0; i < chunk_bytes; ++i) {
            probs_to_cdf(probs, cdf);
            int sym = dec.decode_symbol(cdf);
            if (sym != orig_ptr[i]) match = false;
            m.forward_step(sym, st, logits, backend, 1);
            logits_to_probs(logits, probs);
        }
        ok[s] = match ? 1 : 0;
    }
    double dec_s = std::chrono::duration<double>(Clock::now() - t1).count();

    size_t total_raw = static_cast<size_t>(n_streams) * chunk_bytes;
    size_t total_comp = 0;
    int all_ok = 1;
    for (int s = 0; s < n_streams; ++s) {
        total_comp += compressed[s].size();
        all_ok &= ok[s];
    }
    double bpb = static_cast<double>(total_comp) * 8.0 / static_cast<double>(total_raw);
    std::printf(
        "BATCH_RESULT backend=%s streams=%d chunk=%zu total_raw=%zu total_comp=%zu bpb=%.4f exact=%d "
        "enc_s=%.4f enc_Bps=%.1f dec_s=%.4f dec_Bps=%.1f\n",
        backend_name(backend), n_streams, chunk_bytes, total_raw, total_comp, bpb, all_ok,
        enc_s, total_raw / std::max(enc_s, 1e-9), dec_s, total_raw / std::max(dec_s, 1e-9)
    );
    return all_ok ? 0 : 2;
}

// ============================================================================
// Subcommand 7: generate (Real-time autoregressive byte continuation / streaming!)
// Usage: epzip generate <model> <prompt> [max_new_bytes=512] [temp=0.8] [top_k=32] [backend=avx512] [seed=42]
// ============================================================================
int cmd_generate(const std::string& model_path, const std::string& prompt,
                 int max_new_bytes, float temperature, int top_k,
                 GemvBackend backend, uint32_t seed) {
    EPZipModel m;
    auto tl0 = Clock::now();
    if (!m.load(model_path, backend == GemvBackend::FP32_SIMD)) {
        std::fprintf(stderr, "Failed to load %s\n", model_path.c_str());
        return 1;
    }
    double load_ms = std::chrono::duration<double, std::milli>(Clock::now() - tl0).count();

    auto st = m.init_state();
    float logits[256];
    std::string p_use = prompt.empty() ? "<title>Artificial intelligence</title>\n<text>In computer science, " : prompt;

    // Prefill prompt
    auto tp0 = Clock::now();
    for (unsigned char ch : p_use) {
        m.forward_step(static_cast<int>(ch), st, logits, backend, 1);
    }
    double prefill_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();

    std::mt19937 rng(seed == 0 ? static_cast<uint32_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count()) : seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    std::string generated;
    generated.reserve(max_new_bytes);
    int idx_buf[256];
    double probs[256];

    // Pure autoregressive generation loop (measure true model speed without console I/O stall!)
    auto tg0 = Clock::now();
    for (int step = 0; step < max_new_bytes; ++step) {
        int next_b = 0;
        if (temperature <= 1e-4f || top_k == 1) {
            int best = 0;
            for (int v = 1; v < 256; ++v) if (logits[v] > logits[best]) best = v;
            next_b = best;
        } else {
            float inv_t = 1.0f / temperature;
            float scaled[256];
            for (int v = 0; v < 256; ++v) { scaled[v] = logits[v] * inv_t; idx_buf[v] = v; }
            int k_use = (top_k > 0 && top_k < 256) ? top_k : 256;
            if (k_use < 256) {
                std::nth_element(idx_buf, idx_buf + k_use, idx_buf + 256,
                                 [&](int a, int b) { return scaled[a] > scaled[b]; });
            }
            float mx = scaled[idx_buf[0]];
            for (int j = 1; j < k_use; ++j) if (scaled[idx_buf[j]] > mx) mx = scaled[idx_buf[j]];
            double s = 0.0;
            for (int j = 0; j < k_use; ++j) {
                probs[j] = std::exp(static_cast<double>(scaled[idx_buf[j]] - mx));
                s += probs[j];
            }
            double r = uni(rng) * s;
            double cdf = 0.0;
            next_b = idx_buf[k_use - 1];
            for (int j = 0; j < k_use; ++j) {
                cdf += probs[j];
                if (r <= cdf) { next_b = idx_buf[j]; break; }
            }
        }
        generated.push_back(static_cast<char>(next_b));
        m.forward_step(next_b, st, logits, backend, 1);
    }
    double gen_s = std::chrono::duration<double>(Clock::now() - tg0).count();
    double bps = static_cast<double>(max_new_bytes) / std::max(gen_s, 1e-9);

    std::printf("================ EP-BitNet v5 Native CPU Generation ================\n");
    std::printf("%s%s\n", p_use.c_str(), generated.c_str());
    std::printf("====================================================================\n");
    std::printf("[generate] backend=%s | load=%.1f ms | prefill=%zu B (%.2f ms) | "
                "gen=%d B in %.4fs => %.1f byte-tok/s (~%.1f BPE-tok/s, %.1f us/byte)\n",
                backend_name(backend), load_ms, p_use.size(), prefill_ms,
                max_new_bytes, gen_s, bps, bps / 4.0, gen_s * 1e6 / std::max(max_new_bytes, 1));
    return 0;
}

// ============================================================================
// Subcommand 8: repl (Interactive persistent-hippocampus continuation loop!)
// Type any text to continue; type /reset to clear hippocampus state, /quit to exit.
// ============================================================================
int cmd_repl(const std::string& model_path, int max_new_bytes, float temperature,
             int top_k, GemvBackend backend) {
    EPZipModel m;
    auto tl0 = Clock::now();
    if (!m.load(model_path, backend == GemvBackend::FP32_SIMD)) {
        std::fprintf(stderr, "Failed to load %s\n", model_path.c_str());
        return 1;
    }
    double load_ms = std::chrono::duration<double, std::milli>(Clock::now() - tl0).count();
    auto st = m.init_state();
    float logits[256];
    std::mt19937 rng(static_cast<uint32_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count()));
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    int idx_buf[256];
    double probs[256];

    std::printf("EP-BitNet v5 Interactive REPL (%s, loaded in %.1f ms)\n", backend_name(backend), load_ms);
    std::printf("Type any prompt and press Enter to continue (commands: /reset, /quit)\n");
    std::string line;
    while (true) {
        std::printf("\n>>> ");
        std::fflush(stdout);
        if (!std::getline(std::cin, line)) break;
        if (line == "/quit" || line == "/exit") break;
        if (line == "/reset") {
            st = m.init_state();
            std::printf("[Hippocampus state reset to 0]\n");
            continue;
        }
        if (line.empty()) continue;

        auto tp0 = Clock::now();
        for (unsigned char ch : line) {
            m.forward_step(static_cast<int>(ch), st, logits, backend, 1);
        }
        double pre_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();

        std::string gen;
        gen.reserve(max_new_bytes);
        auto tg0 = Clock::now();
        for (int step = 0; step < max_new_bytes; ++step) {
            float inv_t = 1.0f / std::max(temperature, 1e-4f);
            float scaled[256];
            for (int v = 0; v < 256; ++v) { scaled[v] = logits[v] * inv_t; idx_buf[v] = v; }
            int k_use = (top_k > 0 && top_k < 256) ? top_k : 256;
            if (k_use < 256) {
                std::nth_element(idx_buf, idx_buf + k_use, idx_buf + 256,
                                 [&](int a, int b) { return scaled[a] > scaled[b]; });
            }
            float mx = scaled[idx_buf[0]];
            for (int j = 1; j < k_use; ++j) if (scaled[idx_buf[j]] > mx) mx = scaled[idx_buf[j]];
            double s = 0.0;
            for (int j = 0; j < k_use; ++j) {
                probs[j] = std::exp(static_cast<double>(scaled[idx_buf[j]] - mx));
                s += probs[j];
            }
            double r = uni(rng) * s, cdf = 0.0;
            int next_b = idx_buf[k_use - 1];
            for (int j = 0; j < k_use; ++j) {
                cdf += probs[j];
                if (r <= cdf) { next_b = idx_buf[j]; break; }
            }
            gen.push_back(static_cast<char>(next_b));
            m.forward_step(next_b, st, logits, backend, 1);
        }
        double gen_s = std::chrono::duration<double>(Clock::now() - tg0).count();
        double bps = static_cast<double>(max_new_bytes) / std::max(gen_s, 1e-9);
        std::printf("%s%s\n", line.c_str(), gen.c_str());
        std::printf("[step_total=%d B | prefill=%.2f ms | gen=%d B in %.3fs => %.0f byte-tok/s (~%.0f BPE-tok/s)]\n",
                    st.step_idx, pre_ms, max_new_bytes, gen_s, bps, bps / 4.0);
    }
    return 0;
}

} // namespace epzip

int main(int argc, char** argv) {
    using namespace epzip;
    if (argc < 3) {
        std::fprintf(stderr,
            "Usage:\n"
            "  epzip bench-kernels <model.epzmodel> [threads]\n"
            "  epzip verify-logits <model.epzmodel> <in.bin> <out.f32> [backend] [threads]\n"
            "  epzip compress      <model.epzmodel> <in> <out.epz> [backend] [threads]\n"
            "  epzip decompress    <model.epzmodel> <in.epz> <out> [backend] [threads]\n"
            "  epzip bench-e2e     <model.epzmodel> <in> [max_bytes] [backend] [threads]\n"
            "  epzip bench-batch   <model.epzmodel> <in> <streams> <chunk_bytes> [backend]\n"
            "  epzip generate      <model.epzmodel> <prompt> [max_new_bytes] [temp] [top_k] [backend] [seed]\n"
            "  epzip repl          <model.epzmodel> [max_new_bytes=400] [temp=0.75] [top_k=32] [backend]\n");
        return 1;
    }
    std::string cmd = argv[1];
    if (cmd == "bench-kernels") {
        int thr = (argc >= 4) ? std::atoi(argv[3]) : 1;
        return cmd_bench_kernels(argv[2], thr);
    } else if (cmd == "verify-logits" && argc >= 5) {
        GemvBackend b = (argc >= 6) ? parse_backend(argv[5]) : parse_backend("auto");
        int thr = (argc >= 7) ? std::atoi(argv[6]) : 1;
        return cmd_verify_logits(argv[2], argv[3], argv[4], b, thr);
    } else if (cmd == "compress" && argc >= 5) {
        GemvBackend b = (argc >= 6) ? parse_backend(argv[5]) : parse_backend("auto");
        int thr = (argc >= 7) ? std::atoi(argv[6]) : 1;
        return cmd_compress(argv[2], argv[3], argv[4], b, thr);
    } else if (cmd == "decompress" && argc >= 5) {
        GemvBackend b = (argc >= 6) ? parse_backend(argv[5]) : parse_backend("auto");
        int thr = (argc >= 7) ? std::atoi(argv[6]) : 1;
        return cmd_decompress(argv[2], argv[3], argv[4], b, thr);
    } else if (cmd == "bench-e2e" && argc >= 4) {
        size_t max_b = (argc >= 5) ? static_cast<size_t>(std::atoll(argv[4])) : 2048;
        GemvBackend b = (argc >= 6) ? parse_backend(argv[5]) : parse_backend("auto");
        int thr = (argc >= 7) ? std::atoi(argv[6]) : 1;
        return cmd_bench_e2e(argv[2], argv[3], max_b, b, thr);
    } else if (cmd == "bench-batch" && argc >= 6) {
        int n_st = std::atoi(argv[4]);
        size_t ch_b = static_cast<size_t>(std::atoll(argv[5]));
        GemvBackend b = (argc >= 7) ? parse_backend(argv[6]) : parse_backend("auto");
        return cmd_bench_batch(argv[2], argv[3], n_st, ch_b, b);
    } else if (cmd == "generate" && argc >= 4) {
        std::string prompt = argv[3];
        int max_new = (argc >= 5) ? std::atoi(argv[4]) : 512;
        float temp = (argc >= 6) ? static_cast<float>(std::atof(argv[5])) : 0.8f;
        int top_k = (argc >= 7) ? std::atoi(argv[6]) : 32;
        GemvBackend b = (argc >= 8) ? parse_backend(argv[7]) : parse_backend("auto");
        uint32_t seed = (argc >= 9) ? static_cast<uint32_t>(std::strtoul(argv[8], nullptr, 10)) : 42u;
        return cmd_generate(argv[2], prompt, max_new, temp, top_k, b, seed);
    } else if (cmd == "repl" && argc >= 3) {
        int max_new = (argc >= 4) ? std::atoi(argv[3]) : 400;
        float temp = (argc >= 5) ? static_cast<float>(std::atof(argv[4])) : 0.75f;
        int top_k = (argc >= 6) ? std::atoi(argv[5]) : 32;
        GemvBackend b = (argc >= 7) ? parse_backend(argv[6]) : parse_backend("auto");
        return cmd_repl(argv[2], max_new, temp, top_k, b);
    }
    std::fprintf(stderr, "Unknown command or missing args: %s\n", cmd.c_str());
    return 1;
}
