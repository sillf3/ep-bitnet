#pragma once
/*
 * Exact C++20 implementations of:
 *   1. CompactStaticPrior   (V4 1.41 MB Order-1-backed sparse Top-12 Witten-Bell prior)
 *   2. OnlineEpisodicPrior  (V5 O(1) hash-chained ring-buffer online suffix hippocampus, ~160 KB)
 *   3. ArithmeticEncoder / ArithmeticDecoder (Exact 32-bit integer streaming AC matching src/compress.py)
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace epzip {

constexpr float LN2_F = 0.69314718055994530942f;
constexpr float LOGP_SCALE_F = 16.0f / 255.0f;

// Exact IEEE-754 binary16 (uint16) -> float32 conversion (zero external dependencies)
inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f_bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            f_bits = sign;
        } else {
            // Subnormal
            float v = std::ldexp(static_cast<float>(mant), -24);
            return (sign != 0) ? -v : v;
        }
    } else if (exp == 31) {
        f_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f_bits, sizeof(float));
    return out;
}

// ============================================================================
// 1. CompactStaticPrior (exact match to src/prior.py CompactByteNgramPrior)
// ============================================================================
struct CompactStaticPrior {
    int r_hi = 0;
    int top_k = 12;
    int k3_len = 0;
    int k4_len = 0;
    int row_off_3 = 0;
    int row_off_4 = 0;
    float surprise_threshold = 3.6f;
    float mean_surprise = 2.3885f;
    float std_surprise = 2.5793f;
    float mean_entropy = 2.2771f;
    float std_entropy = 1.3041f;

    std::vector<uint8_t> base_logp_q;   // 257 * 256
    std::vector<uint8_t> topk_ids;      // r_hi * top_k
    std::vector<uint8_t> topk_logp_q;   // r_hi * top_k
    std::vector<float>   tail_logp;     // r_hi
    std::vector<float>   all_entropy;   // 257 + r_hi
    std::vector<int16_t> map2;          // 65536
    std::vector<int32_t> keys3;         // k3_len
    std::vector<int32_t> keys4;         // k4_len

    // Precomputed log_softmax(base_logp_q) in float32 (257 * 256 = 257 KB)
    std::vector<float> base_logp_norm;

    void finalize() {
        base_logp_norm.resize(257 * 256);
        for (int r = 0; r < 257; ++r) {
            float mx = -1e30f;
            float* dst = base_logp_norm.data() + r * 256;
            const uint8_t* src = base_logp_q.data() + r * 256;
            for (int v = 0; v < 256; ++v) {
                float lp = -static_cast<float>(src[v]) * LOGP_SCALE_F;
                dst[v] = lp;
                if (lp > mx) mx = lp;
            }
            double sum = 0.0;
            for (int v = 0; v < 256; ++v) sum += std::exp(static_cast<double>(dst[v] - mx));
            float lse = mx + static_cast<float>(std::log(sum));
            for (int v = 0; v < 256; ++v) dst[v] -= lse;
        }
    }

    inline void initial_unigram_probs(double probs_out[256]) const {
        const float* lp = base_logp_norm.data(); // row 0
        double s = 0.0;
        for (int v = 0; v < 256; ++v) {
            probs_out[v] = std::exp(static_cast<double>(lp[v]));
            s += probs_out[v];
        }
        double inv = 1.0 / s;
        for (int v = 0; v < 256; ++v) probs_out[v] *= inv;
    }

    inline float gather_scalar_logp(int row, int target_byte, int last_byte) const {
        if (row < 257) {
            return base_logp_norm[row * 256 + target_byte];
        }
        int hi = row - 257;
        const uint8_t* ids = topk_ids.data() + hi * top_k;
        const uint8_t* lpq = topk_logp_q.data() + hi * top_k;
        for (int j = 0; j < top_k; ++j) {
            if (static_cast<int>(ids[j]) == target_byte) {
                return -static_cast<float>(lpq[j]) * LOGP_SCALE_F;
            }
        }
        return base_logp_norm[(last_byte + 1) * 256 + target_byte] + tail_logp[hi];
    }

    inline void gather_full_logp(int row, int last_byte, float out_lp[256]) const {
        if (row < 257) {
            std::memcpy(out_lp, base_logp_norm.data() + row * 256, 256 * sizeof(float));
            return;
        }
        int hi = row - 257;
        const float* base = base_logp_norm.data() + (last_byte + 1) * 256;
        float tl = tail_logp[hi];
        for (int v = 0; v < 256; ++v) out_lp[v] = base[v] + tl;
        const uint8_t* ids = topk_ids.data() + hi * top_k;
        const uint8_t* lpq = topk_logp_q.data() + hi * top_k;
        for (int j = 0; j < top_k; ++j) {
            out_lp[ids[j]] = -static_cast<float>(lpq[j]) * LOGP_SCALE_F;
        }
    }

    struct State {
        int hist[4] = {0, 0, 0, 0};
        int len = 0;
        int prev_row = 0;
        float prev_s_norm = 0.0f;
    };

    inline void step(
        int x_t,
        State& st,
        float log_p_next[256],
        float& entropy_next,
        float& surprise_curr,
        float e_feat[3]
    ) const {
        int prev_byte = st.hist[3];
        float lp_xt = gather_scalar_logp(st.prev_row, x_t, prev_byte);
        surprise_curr = std::max(0.0f, std::min(20.0f, -lp_xt / LN2_F));

        st.hist[0] = st.hist[1];
        st.hist[1] = st.hist[2];
        st.hist[2] = st.hist[3];
        st.hist[3] = x_t;
        st.len += 1;

        int row = x_t + 1;
        if (st.len >= 2) {
            int k2 = (st.hist[2] << 8) | st.hist[3];
            int r2 = static_cast<int>(map2[k2]);
            if (r2 > 0) row = r2;
        }
        if (st.len >= 3 && k3_len > 0) {
            int32_t k3 = (st.hist[1] << 16) | (st.hist[2] << 8) | st.hist[3];
            auto it = std::lower_bound(keys3.begin(), keys3.end(), k3);
            if (it != keys3.end() && *it == k3) {
                row = row_off_3 + static_cast<int>(it - keys3.begin());
            }
        }
        if (st.len >= 4 && k4_len > 0) {
            uint32_t k4_u = (static_cast<uint32_t>(st.hist[0]) << 24)
                          | (static_cast<uint32_t>(st.hist[1]) << 16)
                          | (static_cast<uint32_t>(st.hist[2]) << 8)
                          |  static_cast<uint32_t>(st.hist[3]);
            int32_t k4 = static_cast<int32_t>(static_cast<int64_t>(k4_u) - (1LL << 31));
            auto it = std::lower_bound(keys4.begin(), keys4.end(), k4);
            if (it != keys4.end() && *it == k4) {
                row = row_off_4 + static_cast<int>(it - keys4.begin());
            }
        }

        gather_full_logp(row, x_t, log_p_next);
        entropy_next = all_entropy[row];

        float s_norm = (surprise_curr - mean_surprise) / std_surprise;
        float h_norm = (entropy_next - mean_entropy) / std_entropy;
        float s_delta = s_norm - st.prev_s_norm;
        e_feat[0] = s_norm;
        e_feat[1] = h_norm;
        e_feat[2] = s_delta;

        st.prev_row = row;
        st.prev_s_norm = s_norm;
    }
};

// ============================================================================
// 2. OnlineEpisodicPrior (O(1) Hash-Chained Ring Buffer, exact match to src/hippocampus.py!)
//    Orders: 0, 1, 2, 3, 4, 6. Fixed O(1) memory (~160 KB), O(matches) per byte!
// ============================================================================
struct OnlineEpisodicPrior {
    static constexpr int N_ORD = 5;
    static constexpr int ORDERS[N_ORD] = {1, 2, 3, 4, 6};
    static constexpr float ALPHA0 = 8.0f;
    static constexpr float ALPHAS[N_ORD] = {1.5f, 0.8f, 0.4f, 0.25f, 0.15f};
    static constexpr int HASH_BITS = 13;
    static constexpr int HASH_SIZE = 1 << HASH_BITS; // 8192 buckets
    static constexpr int HASH_MASK = HASH_SIZE - 1;

    // Direction 2A / V6: Tier-2 Hierarchical Long-Range Hippocampus (optional 3L disjoint + 6L disjoint, 8L, 12L exact)
    static constexpr int N_LONG_ORD = 4;
    static constexpr int LONG_ORDERS[N_LONG_ORD] = {3, 6, 8, 12};
    static constexpr float LONG_ALPHAS[N_LONG_ORD] = {0.50f, 0.25f, 0.12f, 0.06f};
    static constexpr int LONG_HASH_BITS = 15;
    static constexpr int LONG_HASH_SIZE = 1 << LONG_HASH_BITS; // 32768 buckets
    static constexpr int LONG_HASH_MASK = LONG_HASH_SIZE - 1;

    int W = 2048;
    float decay = 0.998f;
    bool fix_entropy = false;
    int long_W = 0;
    float long_decay = 0.99998f;
    bool long_order3 = false;
    std::vector<float> pow_decay;      // pow_decay[dt] = decay^dt for dt in [0..W+1]
    std::vector<float> long_pow_decay; // long_pow_decay[dt] = long_decay^dt for dt in [0..long_W+1]

    // State
    int hist[6] = {0, 0, 0, 0, 0, 0};
    int step_idx = 0;
    float prev_log_p[256];
    uint64_t prev_keys[N_ORD] = {0, 0, 0, 0, 0};
    float prev_s_norm = 0.0f;

    // Incremental Order-0 decayed counts (refreshed periodically to eliminate drift)
    double c0_decayed[256];
    double n0_decayed = 0.0;

    // Fixed-size Tier-1 ring buffer + lazy singly-linked hash chains (strictly O(1) memory!)
    std::vector<uint8_t>  ring_next_byte;         // W
    std::vector<int32_t>  ring_ts;                // W (-1 = empty)
    std::vector<uint64_t> ring_keys[N_ORD];       // W each
    std::vector<int16_t>  prev_same[N_ORD];       // W each (-1 = end of chain)
    int16_t head[N_ORD][HASH_SIZE];               // -1 = empty bucket

    // Fixed-size Tier-2 long-range ring buffer + collision-free byte-verified hash chains
    int raw_cap = 0;
    int raw_mask = 0;
    std::vector<uint8_t>  ring_raw;                  // raw_cap (power of 2 >= long_W + 32)
    std::vector<uint8_t>  long_next_byte;            // long_W
    std::vector<int32_t>  long_ts;                   // long_W (-1 = empty)
    std::vector<uint16_t> long_bkt[N_LONG_ORD];      // long_W each
    std::vector<int32_t>  long_prev[N_LONG_ORD];     // long_W each (-1 = end of chain)
    std::vector<int32_t>  long_head[N_LONG_ORD];     // LONG_HASH_SIZE each (-1 = empty)
    uint16_t prev_long_bkt[N_LONG_ORD] = {0, 0, 0, 0};

    void init(int window = 2048, float dec = 0.998f, bool fix_ent = false, int lw = 0, float ldec = 0.99998f, bool l_ord3 = false) {
        W = window;
        decay = dec;
        fix_entropy = fix_ent;
        long_W = lw;
        long_decay = ldec;
        long_order3 = l_ord3;
        pow_decay.resize(W + 2);
        pow_decay[0] = 1.0f;
        for (int i = 1; i <= W + 1; ++i) {
            pow_decay[i] = static_cast<float>(std::pow(static_cast<double>(decay), static_cast<double>(i)));
        }
        if (long_W > 0) {
            long_pow_decay.resize(long_W + 2);
            long_pow_decay[0] = 1.0f;
            for (int i = 1; i <= long_W + 1; ++i) {
                long_pow_decay[i] = static_cast<float>(std::pow(static_cast<double>(long_decay), static_cast<double>(i)));
            }
            raw_cap = 1;
            while (raw_cap < long_W + 32) raw_cap <<= 1;
            raw_mask = raw_cap - 1;
        } else {
            long_pow_decay.clear();
            raw_cap = 0;
            raw_mask = 0;
        }
        reset();
    }

    void reset() {
        std::memset(hist, 0, sizeof(hist));
        step_idx = 0;
        float uni_lp = -std::log(256.0f);
        for (int v = 0; v < 256; ++v) {
            prev_log_p[v] = uni_lp;
            c0_decayed[v] = 0.0;
        }
        n0_decayed = 0.0;
        std::memset(prev_keys, 0, sizeof(prev_keys));
        prev_s_norm = 0.0f;

        ring_next_byte.assign(W, 0);
        ring_ts.assign(W, -1);
        for (int oi = 0; oi < N_ORD; ++oi) {
            ring_keys[oi].assign(W, 0);
            prev_same[oi].assign(W, -1);
            std::memset(head[oi], -1, sizeof(head[oi]));
        }
        if (long_W > 0) {
            ring_raw.assign(raw_cap, 0);
            long_next_byte.assign(long_W, 0);
            long_ts.assign(long_W, -1);
            for (int ti = 0; ti < N_LONG_ORD; ++ti) {
                long_bkt[ti].assign(long_W, 0);
                long_prev[ti].assign(long_W, -1);
                long_head[ti].assign(LONG_HASH_SIZE, -1);
                prev_long_bkt[ti] = 0;
            }
        }
    }

    static inline uint16_t hash_raw_suffix(const uint8_t* raw, int mask, int pos, int ord) {
        uint64_t h = 14695981039346656037ULL;
        for (int j = 0; j < ord; ++j) {
            h ^= static_cast<uint64_t>(raw[(pos - j) & mask]);
            h *= 1099511628211ULL;
        }
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        return static_cast<uint16_t>(h & LONG_HASH_MASK);
    }

    static inline int hash_key(uint64_t k) {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        return static_cast<int>(k & HASH_MASK);
    }

    inline void step(
        int x_t,
        float log_p_next[256],
        float& entropy_next,
        float& surprise_curr,
        float e_feat[3]
    ) {
        const int t = step_idx;

        // 1. Score x_t under strictly causal prev_log_p
        surprise_curr = std::max(0.0f, std::min(20.0f, -prev_log_p[x_t] / LN2_F));

        // 2. Push observed transition (prev_keys @ t-1 -> x_t) into ring slot (t-1) % W
        if (t >= 1) {
            int slot = (t - 1) % W;
            // Decay Order-0 table & remove evicted slot if ring wrapped
            double dec_d = static_cast<double>(decay);
            for (int v = 0; v < 256; ++v) c0_decayed[v] *= dec_d;
            n0_decayed *= dec_d;

            if (ring_ts[slot] >= 0) {
                // Slot held timestamp (t - 1 - W), which just reached age dt = W + 1 -> evict exact weight!
                double ev_w = std::pow(dec_d, static_cast<double>(W + 1));
                uint8_t ev_b = ring_next_byte[slot];
                c0_decayed[ev_b] = std::max(0.0, c0_decayed[ev_b] - ev_w);
                n0_decayed = std::max(0.0, n0_decayed - ev_w);
            }
            c0_decayed[x_t] += dec_d;
            n0_decayed += dec_d;

            ring_next_byte[slot] = static_cast<uint8_t>(x_t);
            ring_ts[slot] = t - 1;

            for (int oi = 0; oi < N_ORD; ++oi) {
                uint64_t key = prev_keys[oi];
                ring_keys[oi][slot] = key;
                int h = hash_key(key);
                int16_t old_head = head[oi][h];
                prev_same[oi][slot] = (old_head == slot) ? -1 : old_head;
                head[oi][h] = static_cast<int16_t>(slot);
            }

            // Tier-2 Long-Range ring insertion for (t - 1 -> x_t)
            if (long_W > 0) {
                int lslot = (t - 1) % long_W;
                long_next_byte[lslot] = static_cast<uint8_t>(x_t);
                long_ts[lslot] = t - 1;
                for (int ti = 0; ti < N_LONG_ORD; ++ti) {
                    if (ti == 0 && !long_order3) continue;
                    int ord = LONG_ORDERS[ti];
                    if ((t - 1) >= ord - 1) {
                        uint16_t bkt = prev_long_bkt[ti];
                        long_bkt[ti][lslot] = bkt;
                        int32_t old_h = long_head[ti][bkt];
                        long_prev[ti][lslot] = (old_h == lslot) ? -1 : old_h;
                        long_head[ti][bkt] = lslot;
                    } else {
                        long_bkt[ti][lslot] = 0xFFFFu;
                        long_prev[ti][lslot] = -1;
                    }
                }
            }

            // Periodic exact Order-0 recompute every W steps eliminates any float64 drift
            if ((t % W) == 0) {
                for (int v = 0; v < 256; ++v) c0_decayed[v] = 0.0;
                n0_decayed = 0.0;
                for (int s = 0; s < W; ++s) {
                    int ts = ring_ts[s];
                    if (ts >= 0) {
                        int dt = t - ts;
                        if (dt >= 1 && dt <= W) {
                            double w = static_cast<double>(pow_decay[dt]);
                            c0_decayed[ring_next_byte[s]] += w;
                            n0_decayed += w;
                        }
                    }
                }
            }
        }

        // 3. Update rolling 6-byte history & exact collision-free 48-bit keys
        for (int j = 0; j < 5; ++j) hist[j] = hist[j + 1];
        hist[5] = x_t;
        uint64_t k1 = static_cast<uint64_t>(hist[5]);
        uint64_t k2 = (static_cast<uint64_t>(hist[4]) << 8) | k1;
        uint64_t k3 = (static_cast<uint64_t>(hist[3]) << 16) | k2;
        uint64_t k4 = (static_cast<uint64_t>(hist[2]) << 24) | k3;
        uint64_t k6 = (static_cast<uint64_t>(hist[0]) << 40) | (static_cast<uint64_t>(hist[1]) << 32) | k4;
        uint64_t cur_keys[N_ORD] = {k1, k2, k3, k4, k6};

        // 4. Order 0 hierarchical interpolation from uniform 1/256
        float probs[256];
        const float inv_n0 = 1.0f / (static_cast<float>(n0_decayed) + ALPHA0);
        const float base_u = ALPHA0 * (1.0f / 256.0f);
        for (int v = 0; v < 256; ++v) {
            probs[v] = (static_cast<float>(c0_decayed[v]) + base_u) * inv_n0;
        }

        // 5. Orders 1, 2, 3, 4, 6 via O(matches) lazy hash-chain walk!
        uint8_t touched_bytes[256];
        float c_k[256];
        std::memset(c_k, 0, sizeof(c_k));

        for (int oi = 0; oi < N_ORD; ++oi) {
            int ord = ORDERS[oi];
            if (t < ord - 1) continue;

            uint64_t target_key = cur_keys[oi];
            int h = hash_key(target_key);
            int cur = head[oi][h];
            int last_ts = t;
            float n_k = 0.0f;
            int n_touched = 0;

            while (cur >= 0) {
                int ts = ring_ts[cur];
                if (ts < 0 || ts >= last_ts) break; // recycled slot -> everything older is outside window!
                if (hash_key(ring_keys[oi][cur]) != h) break; // recycled into another bucket -> stop immediately!
                int dt = t - ts;
                if (dt > W) break;                  // outside rolling window W!
                last_ts = ts;

                if (ts >= ord - 1 && ring_keys[oi][cur] == target_key) {
                    float w = pow_decay[dt];
                    uint8_t b = ring_next_byte[cur];
                    if (c_k[b] == 0.0f) touched_bytes[n_touched++] = b;
                    c_k[b] += w;
                    n_k += w;
                }
                int nxt = prev_same[oi][cur];
                if (nxt == cur) break;
                cur = nxt;
            }

            if (n_k > 0.0f) {
                float ak = ALPHAS[oi];
                float inv_d = 1.0f / (n_k + ak);
                float scale_p = ak * inv_d;
                for (int v = 0; v < 256; ++v) probs[v] *= scale_p;
                for (int ti = 0; ti < n_touched; ++ti) {
                    uint8_t b = touched_bytes[ti];
                    probs[b] += c_k[b] * inv_d;
                    c_k[b] = 0.0f;
                }
            }
        }

        // 6. Tier-2 Hierarchical Long-Range Hippocampus (optional 3L disjoint + 6L disjoint, 8L, 12L exact byte-verified)
        if (long_W > 0) {
            ring_raw[t & raw_mask] = static_cast<uint8_t>(x_t);
            uint16_t cur_lbkt[N_LONG_ORD] = {0, 0, 0, 0};
            for (int ti = 0; ti < N_LONG_ORD; ++ti) {
                if (ti == 0 && !long_order3) continue;
                int ord = LONG_ORDERS[ti];
                if (t < ord - 1) continue;
                uint16_t bkt = hash_raw_suffix(ring_raw.data(), raw_mask, t, ord);
                cur_lbkt[ti] = bkt;
                const bool disjoint_tier = (ti == 0 || ti == 1); // 3L & 6L strictly disjoint (dt > W)
                if (disjoint_tier && t <= W) continue;

                int cur = long_head[ti][bkt];
                int last_ts = t;
                float n_k = 0.0f;
                int n_touched = 0;
                while (cur >= 0) {
                    int ts = long_ts[cur];
                    if (ts < 0 || ts >= last_ts) break;
                    if (long_bkt[ti][cur] != bkt) break;
                    int dt = t - ts;
                    if (dt > long_W) break;
                    last_ts = ts;

                    if (ts >= ord - 1 && (!disjoint_tier || dt > W)) {
                        bool eq = true;
                        for (int j = 0; j < ord; ++j) {
                            if (ring_raw[(ts - j) & raw_mask] != ring_raw[(t - j) & raw_mask]) {
                                eq = false;
                                break;
                            }
                        }
                        if (eq) {
                            float w = long_pow_decay[dt];
                            uint8_t b = long_next_byte[cur];
                            if (c_k[b] == 0.0f) touched_bytes[n_touched++] = b;
                            c_k[b] += w;
                            n_k += w;
                        }
                    }
                    int nxt = long_prev[ti][cur];
                    if (nxt == cur) break;
                    cur = nxt;
                }
                if (n_k > 0.0f) {
                    float ak = LONG_ALPHAS[ti];
                    float inv_d = 1.0f / (n_k + ak);
                    float scale_p = ak * inv_d;
                    for (int v = 0; v < 256; ++v) probs[v] *= scale_p;
                    for (int kti = 0; kti < n_touched; ++kti) {
                        uint8_t b = touched_bytes[kti];
                        probs[b] += c_k[b] * inv_d;
                        c_k[b] = 0.0f;
                    }
                }
            }
            for (int ti = 0; ti < N_LONG_ORD; ++ti) prev_long_bkt[ti] = cur_lbkt[ti];
        }

        // Exact log_softmax(log(clamp(p, 1e-12))) + Shannon entropy
        float mx = -1e30f;
        for (int v = 0; v < 256; ++v) {
            float lp = std::log(std::max(probs[v], 1e-12f));
            log_p_next[v] = lp;
            if (lp > mx) mx = lp;
        }
        double sum_e = 0.0;
        for (int v = 0; v < 256; ++v) sum_e += std::exp(static_cast<double>(log_p_next[v] - mx));
        float lse = mx + static_cast<float>(std::log(sum_e));
        for (int v = 0; v < 256; ++v) {
            float lp = log_p_next[v] - lse;
            log_p_next[v] = lp;
            prev_log_p[v] = lp;
        }
        if (fix_entropy) {
            double ent = 0.0;
            for (int v = 0; v < 256; ++v) {
                double pv = std::exp(static_cast<double>(log_p_next[v]));
                ent -= pv * (static_cast<double>(log_p_next[v]) / static_cast<double>(LN2_F));
            }
            entropy_next = static_cast<float>(std::max(0.0, std::min(8.0, ent)));
        } else {
            // Legacy V5 checkpoint parity (unary minus outside clamp -> 0.0)
            entropy_next = 0.0f;
        }

        float s_norm = (surprise_curr - 4.0f) / 2.5f;
        float h_norm = (entropy_next - 4.0f) / 2.5f;
        float s_delta = s_norm - prev_s_norm;
        e_feat[0] = s_norm;
        e_feat[1] = h_norm;
        e_feat[2] = s_delta;

        for (int oi = 0; oi < N_ORD; ++oi) prev_keys[oi] = cur_keys[oi];
        prev_s_norm = s_norm;
        step_idx = t + 1;
    }
};

// ============================================================================
// 3. Exact 32-bit Integer Streaming Arithmetic Coder (bit-identical to src/compress.py!)
// ============================================================================
constexpr uint64_t AC_TOP   = 0xFFFFFFFFULL;
constexpr uint64_t AC_HALF  = 0x80000000ULL;
constexpr uint64_t AC_QTR   = 0x40000000ULL;
constexpr uint64_t AC_3QTR  = 0xC0000000ULL;
constexpr uint32_t AC_TOTAL = 65536u;

inline void probs_to_cdf(const double probs[256], uint32_t cdf[257]) {
    uint32_t freqs[256];
    const uint32_t rem = AC_TOTAL - 256u;
    double sum = 0.0;
    for (int i = 0; i < 256; ++i) sum += std::max(probs[i], 0.0);
    double inv_s = (sum > 0.0) ? (1.0 / sum) : (1.0 / 256.0);

    uint32_t f_sum = 0;
    int max_idx = 0;
    uint32_t max_f = 0;
    for (int i = 0; i < 256; ++i) {
        double p = (sum > 0.0) ? (std::max(probs[i], 0.0) * inv_s) : (1.0 / 256.0);
        uint32_t f = 1u + static_cast<uint32_t>(p * static_cast<double>(rem));
        freqs[i] = f;
        f_sum += f;
        if (f > max_f) { max_f = f; max_idx = i; }
    }
    int32_t diff = static_cast<int32_t>(AC_TOTAL) - static_cast<int32_t>(f_sum);
    if (diff > 0) {
        freqs[max_idx] += static_cast<uint32_t>(diff);
    } else if (diff < 0) {
        uint32_t excess = static_cast<uint32_t>(-diff);
        while (excess > 0) {
            int idx = 0;
            for (int i = 1; i < 256; ++i) if (freqs[i] > freqs[idx]) idx = i;
            uint32_t take = std::min(excess, freqs[idx] - 1u);
            freqs[idx] -= take;
            excess -= take;
        }
    }
    cdf[0] = 0;
    for (int i = 0; i < 256; ++i) cdf[i + 1] = cdf[i] + freqs[i];
}

struct ArithmeticEncoder {
    uint64_t low = 0;
    uint64_t high = AC_TOP;
    uint32_t pending = 0;
    std::vector<uint8_t> out;
    uint8_t cur_byte = 0;
    int cur_bits = 0;

    inline void emit_bit(int bit) {
        cur_byte = static_cast<uint8_t>((cur_byte << 1) | (bit & 1));
        cur_bits++;
        if (cur_bits == 8) {
            out.push_back(cur_byte);
            cur_byte = 0;
            cur_bits = 0;
        }
    }

    inline void emit_with_pending(int bit) {
        emit_bit(bit);
        int opp = bit ^ 1;
        while (pending > 0) {
            emit_bit(opp);
            pending--;
        }
    }

    inline void encode_symbol(const uint32_t cdf[257], int sym) {
        uint64_t rng = high - low + 1ULL;
        high = low + (rng * cdf[sym + 1]) / AC_TOTAL - 1ULL;
        low  = low + (rng * cdf[sym]) / AC_TOTAL;
        while (true) {
            if (high < AC_HALF) {
                emit_with_pending(0);
            } else if (low >= AC_HALF) {
                emit_with_pending(1);
                low  -= AC_HALF;
                high -= AC_HALF;
            } else if (low >= AC_QTR && high < AC_3QTR) {
                pending++;
                low  -= AC_QTR;
                high -= AC_QTR;
            } else {
                break;
            }
            low  = (low << 1) & AC_TOP;
            high = ((high << 1) | 1ULL) & AC_TOP;
        }
    }

    std::vector<uint8_t> finish() {
        pending++;
        if (low < AC_QTR) emit_with_pending(0);
        else emit_with_pending(1);
        if (cur_bits > 0) {
            cur_byte <<= (8 - cur_bits);
            out.push_back(cur_byte);
        }
        return out;
    }
};

struct ArithmeticDecoder {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t byte_pos = 0;
    int bit_pos = 0;
    uint64_t low = 0;
    uint64_t high = AC_TOP;
    uint64_t code = 0;

    ArithmeticDecoder(const uint8_t* buf, size_t n) : data(buf), size(n) {
        for (int i = 0; i < 32; ++i) {
            code = (code << 1) | read_bit();
        }
    }

    inline uint64_t read_bit() {
        if (byte_pos >= size) return 0;
        uint64_t b = (data[byte_pos] >> (7 - bit_pos)) & 1u;
        bit_pos++;
        if (bit_pos == 8) {
            bit_pos = 0;
            byte_pos++;
        }
        return b;
    }

    inline int decode_symbol(const uint32_t cdf[257]) {
        uint64_t rng = high - low + 1ULL;
        uint32_t target = static_cast<uint32_t>(((code - low + 1ULL) * AC_TOTAL - 1ULL) / rng);
        int lo = 0, hi = 256;
        while (lo + 1 < hi) {
            int mid = (lo + hi) >> 1;
            if (cdf[mid] <= target) lo = mid;
            else hi = mid;
        }
        int sym = lo;
        high = low + (rng * cdf[sym + 1]) / AC_TOTAL - 1ULL;
        low  = low + (rng * cdf[sym]) / AC_TOTAL;
        while (true) {
            if (high < AC_HALF) {
                // nothing
            } else if (low >= AC_HALF) {
                low  -= AC_HALF;
                high -= AC_HALF;
                code -= AC_HALF;
            } else if (low >= AC_QTR && high < AC_3QTR) {
                low  -= AC_QTR;
                high -= AC_QTR;
                code -= AC_QTR;
            } else {
                break;
            }
            low  = (low << 1) & AC_TOP;
            high = ((high << 1) | 1ULL) & AC_TOP;
            code = ((code << 1) | read_bit()) & AC_TOP;
        }
        return sym;
    }
};

} // namespace epzip
