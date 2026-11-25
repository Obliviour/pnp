/*
 * c_flipgraph.c — Standalone C99 Multi-Field Bilinear Tensor-Rank Flip-Graph Engine
 *
 * Implements Kauers-Moosbauer (2023) algebraic flip-graph search with exact
 * rank-preserving flips, fixed-point reductions, targeted plus-transitions,
 * degree-distribution sampling, and sparsity simulated annealing over:
 *   1. L1-cached bitmask GF(2) engine (fg2_*) using 512-entry uint64_t occurrence
 *      bitmasks for O(R) flip enumeration and O(1) 1-step reduction detection (d <= 9),
 *      with automatic fallback for 9 < d <= 31.
 *   2. General prime field GF(p) engine (fgp_*) for primes 2 <= p <= 251 and d <= 16,
 *      using projective normalization (first nonzero entry = 1) + scalar weight c
 *      and exact algebraic pre-filtering for 1-step reduction checks.
 *
 * Compiles cleanly with:
 *   gcc -O3 -std=c99 -Wall -Wextra -Werror -shared -fPIC c_flipgraph.c -o c_flipgraph.so -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define FG_MAX_R 64
#define FG_MAX_D 16
#define FG_MAX_FLIPS 6144
#define FG_POOL_CAP 64
#define FG_HASH_CAP 65536      /* power of 2 */
#define FG_HASH_LOAD_CAP 32768 /* max 50% load factor -> O(1) lookup always */
#define FG_MASK_TABLE 512      /* exact lookup table for d <= 9 */

/* ------------------------------------------------------------------------- */
/* Deterministic PRNG (SplitMix64) & 64-bit Mixing                           */
/* ------------------------------------------------------------------------- */

static inline uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline double rng_uniform01(uint64_t *state) {
    return (double)(splitmix64_next(state) >> 11) * (1.0 / 9007199254740992.0);
}

static inline int popcount32(uint32_t x) {
    return __builtin_popcount(x);
}

/* ------------------------------------------------------------------------- */
/* Hash Set for Distinct Canonical Scheme Tracking (Capped at 50% Load)      */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint64_t keys[FG_HASH_CAP];
    uint8_t used[FG_HASH_CAP];
    int count;
} HashSet64;

static void hashset_clear(HashSet64 *hs) {
    memset(hs->used, 0, sizeof(hs->used));
    hs->count = 0;
}

/* Returns 1 if newly inserted, 0 if already present or load cap reached */
static inline int hashset_insert(HashSet64 *hs, uint64_t key) {
    if (hs->count >= FG_HASH_LOAD_CAP) {
        return 0;
    }
    uint32_t mask = FG_HASH_CAP - 1;
    uint32_t idx = (uint32_t)(mix64(key) & mask);
    for (uint32_t probe = 0; probe < FG_HASH_CAP; ++probe) {
        uint32_t slot = (idx + probe) & mask;
        if (!hs->used[slot]) {
            hs->used[slot] = 1;
            hs->keys[slot] = key;
            hs->count++;
            return 1;
        }
        if (hs->keys[slot] == key) {
            return 0;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------------- */
/* PART 1: Specialized L1-Cached Bitmask GF(2) Engine                        */
/* ------------------------------------------------------------------------- */

typedef struct {
    int rank;
    uint32_t u[FG_MAX_R];
    uint32_t v[FG_MAX_R];
    uint32_t w[FG_MAX_R];
} Scheme2;

typedef struct {
    int fast_ok; /* 1 if all u, v, w < FG_MASK_TABLE */
    uint64_t mu[FG_MASK_TABLE];
    uint64_t mv[FG_MASK_TABLE];
    uint64_t mw[FG_MASK_TABLE];
    uint64_t state_h;
} GF2Index;

typedef struct {
    uint8_t mode;
    uint8_t i;
    uint8_t j;
} FlipPair;

typedef struct {
    int initial_rank;
    int initial_flip_degree;
    int best_rank;
    int best_rank_step;
    int best_flip_degree;
    int steps_executed;
    int flips_applied;
    int plus_transitions_applied;
    int reductions_found;
    int distinct_best_schemes;
    int best_nnz;
    uint64_t initial_hash;
    uint64_t best_hash;
} FG2Result;

static inline uint64_t hash_term2(uint32_t u, uint32_t v, uint32_t w) {
    uint64_t h = ((uint64_t)u << 42) ^ ((uint64_t)v << 21) ^ (uint64_t)w;
    return mix64(h);
}

static uint64_t scheme2_hash(const Scheme2 *s) {
    uint64_t h = 0;
    for (int i = 0; i < s->rank; ++i) {
        h ^= hash_term2(s->u[i], s->v[i], s->w[i]);
    }
    return h ^ mix64((uint64_t)s->rank);
}

static void gf2_index_rebuild(GF2Index *idx, const Scheme2 *s) {
    int ok = 1;
    uint64_t h = 0;
    for (int i = 0; i < s->rank; ++i) {
        if (s->u[i] >= FG_MASK_TABLE || s->v[i] >= FG_MASK_TABLE || s->w[i] >= FG_MASK_TABLE) {
            ok = 0;
        }
        h ^= hash_term2(s->u[i], s->v[i], s->w[i]);
    }
    idx->fast_ok = ok;
    idx->state_h = h ^ mix64((uint64_t)s->rank);
    if (ok) {
        memset(idx->mu, 0, sizeof(idx->mu));
        memset(idx->mv, 0, sizeof(idx->mv));
        memset(idx->mw, 0, sizeof(idx->mw));
        for (int i = 0; i < s->rank; ++i) {
            uint64_t bit = 1ULL << i;
            idx->mu[s->u[i]] |= bit;
            idx->mv[s->v[i]] |= bit;
            idx->mw[s->w[i]] |= bit;
        }
    }
}

static int scheme2_nnz(const Scheme2 *s) {
    int total = 0;
    for (int i = 0; i < s->rank; ++i) {
        total += popcount32(s->u[i]) + popcount32(s->v[i]) + popcount32(s->w[i]);
    }
    return total;
}

static void scheme2_reduce(Scheme2 *s) {
    int r = 0;
    for (int i = 0; i < s->rank; ++i) {
        if (s->u[i] && s->v[i] && s->w[i]) {
            s->u[r] = s->u[i];
            s->v[r] = s->v[i];
            s->w[r] = s->w[i];
            r++;
        }
    }
    s->rank = r;

    int merged = 1;
    while (merged) {
        merged = 0;
        for (int i = 0; i < s->rank && !merged; ++i) {
            uint32_t ui = s->u[i], vi = s->v[i], wi = s->w[i];
            for (int j = i + 1; j < s->rank; ++j) {
                uint32_t uj = s->u[j], vj = s->v[j], wj = s->w[j];
                if (ui == uj && vi == vj) {
                    uint32_t nw = wi ^ wj;
                    if (nw == 0) {
                        s->u[j] = s->u[s->rank - 1];
                        s->v[j] = s->v[s->rank - 1];
                        s->w[j] = s->w[s->rank - 1];
                        s->rank--;
                        s->u[i] = s->u[s->rank - 1];
                        s->v[i] = s->v[s->rank - 1];
                        s->w[i] = s->w[s->rank - 1];
                        s->rank--;
                    } else {
                        s->w[i] = nw;
                        s->u[j] = s->u[s->rank - 1];
                        s->v[j] = s->v[s->rank - 1];
                        s->w[j] = s->w[s->rank - 1];
                        s->rank--;
                    }
                    merged = 1;
                    break;
                } else if (ui == uj && wi == wj) {
                    uint32_t nv = vi ^ vj;
                    if (nv == 0) {
                        s->u[j] = s->u[s->rank - 1];
                        s->v[j] = s->v[s->rank - 1];
                        s->w[j] = s->w[s->rank - 1];
                        s->rank--;
                        s->u[i] = s->u[s->rank - 1];
                        s->v[i] = s->v[s->rank - 1];
                        s->w[i] = s->w[s->rank - 1];
                        s->rank--;
                    } else {
                        s->v[i] = nv;
                        s->u[j] = s->u[s->rank - 1];
                        s->v[j] = s->v[s->rank - 1];
                        s->w[j] = s->w[s->rank - 1];
                        s->rank--;
                    }
                    merged = 1;
                    break;
                } else if (vi == vj && wi == wj) {
                    uint32_t nu = ui ^ uj;
                    if (nu == 0) {
                        s->u[j] = s->u[s->rank - 1];
                        s->v[j] = s->v[s->rank - 1];
                        s->w[j] = s->w[s->rank - 1];
                        s->rank--;
                        s->u[i] = s->u[s->rank - 1];
                        s->v[i] = s->v[s->rank - 1];
                        s->w[i] = s->w[s->rank - 1];
                        s->rank--;
                    } else {
                        s->u[i] = nu;
                        s->u[j] = s->u[s->rank - 1];
                        s->v[j] = s->v[s->rank - 1];
                        s->w[j] = s->w[s->rank - 1];
                        s->rank--;
                    }
                    merged = 1;
                    break;
                }
            }
        }
    }
}

static inline int scheme2_collect_flips_fast(const Scheme2 *s, const GF2Index *idx, FlipPair *out) {
    int n_flips = 0;
    const int R = s->rank;
    if (idx->fast_ok) {
        for (int i = 0; i < R; ++i) {
            uint64_t hi_mask = ~((1ULL << (i + 1)) - 1ULL);
            uint64_t m = idx->mu[s->u[i]] & hi_mask;
            while (m) {
                int j = __builtin_ctzll(m);
                out[n_flips].mode = 0;
                out[n_flips].i = (uint8_t)i;
                out[n_flips].j = (uint8_t)j;
                n_flips++;
                m &= m - 1ULL;
            }
            m = idx->mv[s->v[i]] & hi_mask;
            while (m) {
                int j = __builtin_ctzll(m);
                out[n_flips].mode = 1;
                out[n_flips].i = (uint8_t)i;
                out[n_flips].j = (uint8_t)j;
                n_flips++;
                m &= m - 1ULL;
            }
            m = idx->mw[s->w[i]] & hi_mask;
            while (m) {
                int j = __builtin_ctzll(m);
                out[n_flips].mode = 2;
                out[n_flips].i = (uint8_t)i;
                out[n_flips].j = (uint8_t)j;
                n_flips++;
                m &= m - 1ULL;
            }
        }
        return n_flips;
    }

    for (int i = 0; i < R; ++i) {
        uint32_t ui = s->u[i], vi = s->v[i], wi = s->w[i];
        for (int j = i + 1; j < R; ++j) {
            if (ui == s->u[j] && n_flips < FG_MAX_FLIPS) {
                out[n_flips].mode = 0;
                out[n_flips].i = (uint8_t)i;
                out[n_flips].j = (uint8_t)j;
                n_flips++;
            }
            if (vi == s->v[j] && n_flips < FG_MAX_FLIPS) {
                out[n_flips].mode = 1;
                out[n_flips].i = (uint8_t)i;
                out[n_flips].j = (uint8_t)j;
                n_flips++;
            }
            if (wi == s->w[j] && n_flips < FG_MAX_FLIPS) {
                out[n_flips].mode = 2;
                out[n_flips].i = (uint8_t)i;
                out[n_flips].j = (uint8_t)j;
                n_flips++;
            }
        }
    }
    return n_flips;
}

int fg2_flip_degree(int rank, const uint32_t *u, const uint32_t *v, const uint32_t *w) {
    int deg = 0;
    for (int i = 0; i < rank; ++i) {
        for (int j = i + 1; j < rank; ++j) {
            if (u[i] == u[j]) deg++;
            if (v[i] == v[j]) deg++;
            if (w[i] == w[j]) deg++;
        }
    }
    return deg;
}

static inline int scheme2_flip_reduces_fast(
    const Scheme2 *s, const GF2Index *idx, int mode, int i, int j, int orient
) {
    if (orient) {
        int tmp = i;
        i = j;
        j = tmp;
    }
    uint32_t ui = s->u[i], vi = s->v[i], wi = s->w[i];
    uint32_t uj = s->u[j], vj = s->v[j], wj = s->w[j];

    if (idx->fast_ok) {
        uint64_t excl = ~((1ULL << i) | (1ULL << j));
        if (mode == 0) {
            uint32_t nv = vi ^ vj;
            uint32_t nw = wi ^ wj;
            if (!nv || !nw) return 1;
            uint64_t m_ui = idx->mu[ui] & excl;
            uint64_t m_nv = idx->mv[nv] & excl;
            uint64_t m_nw = idx->mw[nw] & excl;
            if ((m_ui & (m_nv | m_nw)) | (m_nv & idx->mw[wi]) | (m_nw & idx->mv[vj])) {
                return 1;
            }
            return 0;
        } else if (mode == 1) {
            uint32_t nu = ui ^ uj;
            uint32_t nw = wi ^ wj;
            if (!nu || !nw) return 1;
            uint64_t m_vi = idx->mv[vi] & excl;
            uint64_t m_nu = idx->mu[nu] & excl;
            uint64_t m_nw = idx->mw[nw] & excl;
            if ((m_vi & (m_nu | m_nw)) | (m_nu & idx->mw[wi]) | (m_nw & idx->mu[uj])) {
                return 1;
            }
            return 0;
        } else {
            uint32_t nu = ui ^ uj;
            uint32_t nv = vi ^ vj;
            if (!nu || !nv) return 1;
            uint64_t m_wi = idx->mw[wi] & excl;
            uint64_t m_nu = idx->mu[nu] & excl;
            uint64_t m_nv = idx->mv[nv] & excl;
            if ((m_wi & (m_nu | m_nv)) | (m_nu & idx->mv[vi]) | (m_nv & idx->mu[uj])) {
                return 1;
            }
            return 0;
        }
    }

    uint32_t ni_u = ui, ni_v = vi, ni_w = wi;
    uint32_t nj_u = uj, nj_v = vj, nj_w = wj;
    if (mode == 0) {
        ni_v = vi ^ vj;
        nj_w = wi ^ wj;
    } else if (mode == 1) {
        ni_u = ui ^ uj;
        nj_w = wi ^ wj;
    } else {
        ni_u = ui ^ uj;
        nj_v = vi ^ vj;
    }
    if (!ni_u || !ni_v || !ni_w || !nj_u || !nj_v || !nj_w) return 1;
    const int R = s->rank;
    for (int k = 0; k < R; ++k) {
        if (k == i || k == j) continue;
        uint32_t uk = s->u[k], vk = s->v[k], wk = s->w[k];
        if ((uk == ni_u && (vk == ni_v || wk == ni_w)) || (vk == ni_v && wk == ni_w)) return 1;
        if ((uk == nj_u && (vk == nj_v || wk == nj_w)) || (vk == nj_v && wk == nj_w)) return 1;
    }
    return 0;
}

static inline void scheme2_exec_flip_indexed(
    Scheme2 *s, GF2Index *idx, int mode, int i, int j, int orient
) {
    if (orient) {
        int tmp = i;
        i = j;
        j = tmp;
    }
    uint32_t ui = s->u[i], vi = s->v[i], wi = s->w[i];
    uint32_t uj = s->u[j], vj = s->v[j], wj = s->w[j];
    uint64_t old_h = hash_term2(ui, vi, wi) ^ hash_term2(uj, vj, wj);

    if (mode == 0) {
        uint32_t nv = vi ^ vj;
        uint32_t nw = wi ^ wj;
        s->v[i] = nv;
        s->w[j] = nw;
        if (idx->fast_ok) {
            uint64_t bi = 1ULL << i;
            uint64_t bj = 1ULL << j;
            idx->mv[vi] ^= bi;
            idx->mv[nv] ^= bi;
            idx->mw[wj] ^= bj;
            idx->mw[nw] ^= bj;
        }
    } else if (mode == 1) {
        uint32_t nu = ui ^ uj;
        uint32_t nw = wi ^ wj;
        s->u[i] = nu;
        s->w[j] = nw;
        if (idx->fast_ok) {
            uint64_t bi = 1ULL << i;
            uint64_t bj = 1ULL << j;
            idx->mu[ui] ^= bi;
            idx->mu[nu] ^= bi;
            idx->mw[wj] ^= bj;
            idx->mw[nw] ^= bj;
        }
    } else {
        uint32_t nu = ui ^ uj;
        uint32_t nv = vi ^ vj;
        s->u[i] = nu;
        s->v[j] = nv;
        if (idx->fast_ok) {
            uint64_t bi = 1ULL << i;
            uint64_t bj = 1ULL << j;
            idx->mu[ui] ^= bi;
            idx->mu[nu] ^= bi;
            idx->mv[vj] ^= bj;
            idx->mv[nv] ^= bj;
        }
    }

    uint64_t new_h = hash_term2(s->u[i], s->v[i], s->w[i]) ^
                     hash_term2(s->u[j], s->v[j], s->w[j]);
    idx->state_h ^= old_h ^ new_h;
}

static int scheme2_apply_plus(Scheme2 *s, uint64_t *rng, int targeted) {
    const int R = s->rank;
    if (R < 2 || R + 1 >= FG_MAX_R) return 0;

    if (targeted) {
        uint8_t prod_i[FG_MAX_R * FG_MAX_R];
        uint8_t prod_j[FG_MAX_R * FG_MAX_R];
        int n_prod = 0;
        for (int i = 0; i < R; ++i) {
            uint32_t ui = s->u[i], vi = s->v[i], wi = s->w[i];
            for (int j = i + 1; j < R; ++j) {
                uint32_t uj = s->u[j], vj = s->v[j], wj = s->w[j];
                if (ui == uj || vi == vj || wi == wj) continue;
                uint32_t ux = ui ^ uj, vx = vi ^ vj, wx = wi ^ wj;
                int hit = 0;
                for (int k = 0; k < R; ++k) {
                    if (s->u[k] == ux || s->v[k] == vx || s->w[k] == wx) {
                        hit = 1;
                        break;
                    }
                }
                if (hit) {
                    prod_i[n_prod] = (uint8_t)i;
                    prod_j[n_prod] = (uint8_t)j;
                    n_prod++;
                }
            }
        }
        if (n_prod > 0) {
            int pick = (int)(splitmix64_next(rng) % (uint64_t)n_prod);
            int i = prod_i[pick];
            int j = prod_j[pick];
            if (splitmix64_next(rng) & 1ULL) {
                int tmp = i;
                i = j;
                j = tmp;
            }
            uint32_t ui = s->u[i], vi = s->v[i], wi = s->w[i];
            uint32_t uj = s->u[j], vj = s->v[j], wj = s->w[j];
            s->u[i] = ui;
            s->v[i] = vi;
            s->w[i] = wi ^ wj;
            s->u[j] = ui ^ uj;
            s->v[j] = vj;
            s->w[j] = wj;
            s->u[R] = ui;
            s->v[R] = vi ^ vj;
            s->w[R] = wj;
            s->rank = R + 1;
            scheme2_reduce(s);
            return 1;
        }
    }

    for (int attempt = 0; attempt < 40; ++attempt) {
        int i = (int)(splitmix64_next(rng) % (uint64_t)R);
        int j = (int)(splitmix64_next(rng) % (uint64_t)(R - 1));
        if (j >= i) j++;
        uint32_t ui = s->u[i], vi = s->v[i], wi = s->w[i];
        uint32_t uj = s->u[j], vj = s->v[j], wj = s->w[j];
        if (ui != uj && vi != vj && wi != wj) {
            s->u[i] = ui;
            s->v[i] = vi;
            s->w[i] = wi ^ wj;
            s->u[j] = ui ^ uj;
            s->v[j] = vj;
            s->w[j] = wj;
            s->u[R] = ui;
            s->v[R] = vi ^ vj;
            s->w[R] = wj;
            s->rank = R + 1;
            scheme2_reduce(s);
            return 1;
        }
    }
    return 0;
}

/*
 * Main C99 GF(2) flip-graph search (L1-cached bitmask index).
 */
void fg2_search(
    int init_rank,
    const uint32_t *init_u,
    const uint32_t *init_v,
    const uint32_t *init_w,
    int max_steps,
    int target_rank,
    int allow_plus,
    int restart_patience,
    double plus_prob,
    int max_plus_overhead,
    int scan_interval,
    int plus_cooldown,
    int initial_plus_steps,
    int initial_cooldown,
    int prevent_reduce_in_cooldown,
    uint64_t seed,
    uint32_t *out_u,
    uint32_t *out_v,
    uint32_t *out_w,
    FG2Result *res
) {
    uint64_t rng = seed ? seed : 0x123456789abcdef0ULL;
    Scheme2 cur;
    cur.rank = init_rank;
    for (int i = 0; i < init_rank; ++i) {
        cur.u[i] = init_u[i];
        cur.v[i] = init_v[i];
        cur.w[i] = init_w[i];
    }
    scheme2_reduce(&cur);

    GF2Index idx;
    gf2_index_rebuild(&idx, &cur);

    FlipPair flips[FG_MAX_FLIPS];
    Scheme2 best_pool[FG_POOL_CAP];
    int pool_len = 1;
    best_pool[0] = cur;

    static HashSet64 seen_best;
    hashset_clear(&seen_best);

    uint64_t init_h = idx.state_h;
    hashset_insert(&seen_best, init_h);

    int initial_rank = cur.rank;
    int initial_deg = fg2_flip_degree(cur.rank, cur.u, cur.v, cur.w);
    int best_rank = cur.rank;
    int best_rank_step = 0;
    int steps_executed = 0;
    int flips_applied = 0;
    int plus_applied = 0;
    int reductions_found = 0;
    int steps_since_reset = 0;
    int cooldown_left = 0;

    if (scan_interval < 1) scan_interval = 1;

    for (int p_step = 0; p_step < initial_plus_steps; ++p_step) {
        if (scheme2_apply_plus(&cur, &rng, 1)) {
            plus_applied++;
        }
    }
    if (initial_plus_steps > 0) {
        gf2_index_rebuild(&idx, &cur);
        if (initial_cooldown > 0) cooldown_left = initial_cooldown;
    }

    for (int step = 1; step <= max_steps; ++step) {
        if (target_rank > 0 && best_rank <= target_rank) {
            break;
        }
        steps_executed = step;

        int in_cooldown = (cooldown_left > 0);
        if (in_cooldown) cooldown_left--;
        int check_red = (!in_cooldown) && ((step % scan_interval) == 0);

        int n_flips = scheme2_collect_flips_fast(&cur, &idx, flips);

        int chosen_mode = -1;
        int chosen_i = -1;
        int chosen_j = -1;
        int chosen_orient = 0;

        if (check_red && n_flips > 0) {
            for (int f = 0; f < n_flips; ++f) {
                int m = flips[f].mode;
                int ii = flips[f].i;
                int jj = flips[f].j;
                if (scheme2_flip_reduces_fast(&cur, &idx, m, ii, jj, 0)) {
                    chosen_mode = m;
                    chosen_i = ii;
                    chosen_j = jj;
                    chosen_orient = 0;
                    break;
                }
                if (scheme2_flip_reduces_fast(&cur, &idx, m, ii, jj, 1)) {
                    chosen_mode = m;
                    chosen_i = ii;
                    chosen_j = jj;
                    chosen_orient = 1;
                    break;
                }
            }
        }

        if (chosen_mode < 0) {
            steps_since_reset++;
            if (n_flips == 0) {
                if (!allow_plus) break;
                int pick = (int)(splitmix64_next(&rng) % (uint64_t)pool_len);
                cur = best_pool[pick];
                int n_p = (initial_plus_steps > 1) ? initial_plus_steps : 1;
                if (cur.rank <= best_rank + max_plus_overhead) {
                    int ok_any = 0;
                    for (int ps = 0; ps < n_p && cur.rank < best_rank + max_plus_overhead + 1; ++ps) {
                        if (scheme2_apply_plus(&cur, &rng, 1)) {
                            plus_applied++;
                            ok_any = 1;
                        }
                    }
                    if (!ok_any) break;
                    gf2_index_rebuild(&idx, &cur);
                    cooldown_left = plus_cooldown;
                    steps_since_reset = 0;
                    continue;
                }
                break;
            }

            if (steps_since_reset >= restart_patience) {
                int pick = (int)(splitmix64_next(&rng) % (uint64_t)pool_len);
                Scheme2 base = best_pool[pick];
                int base_deg = fg2_flip_degree(base.rank, base.u, base.v, base.w);
                if (allow_plus && plus_prob > 0.0 &&
                    (rng_uniform01(&rng) < plus_prob || base_deg == 0) &&
                    base.rank <= best_rank + max_plus_overhead) {
                    int n_p = (base_deg == 0 && initial_plus_steps > 1) ? initial_plus_steps : 1;
                    int ok_any = 0;
                    for (int ps = 0; ps < n_p && base.rank < best_rank + max_plus_overhead + 1; ++ps) {
                        if (scheme2_apply_plus(&base, &rng, 1)) {
                            plus_applied++;
                            ok_any = 1;
                        }
                    }
                    if (ok_any) cooldown_left = plus_cooldown;
                }
                cur = base;
                gf2_index_rebuild(&idx, &cur);
                steps_since_reset = 0;
                continue;
            }

            int picked = 0;
            if (in_cooldown && prevent_reduce_in_cooldown) {
                for (int tries = 0; tries < 16; ++tries) {
                    int fidx = (int)(splitmix64_next(&rng) % (uint64_t)n_flips);
                    int orient = (int)(splitmix64_next(&rng) & 1ULL);
                    if (!scheme2_flip_reduces_fast(&cur, &idx, flips[fidx].mode, flips[fidx].i, flips[fidx].j, orient)) {
                        chosen_mode = flips[fidx].mode;
                        chosen_i = flips[fidx].i;
                        chosen_j = flips[fidx].j;
                        chosen_orient = orient;
                        picked = 1;
                        break;
                    }
                }
            }
            if (!picked) {
                int fidx = (int)(splitmix64_next(&rng) % (uint64_t)n_flips);
                chosen_mode = flips[fidx].mode;
                chosen_i = flips[fidx].i;
                chosen_j = flips[fidx].j;
                chosen_orient = (int)(splitmix64_next(&rng) & 1ULL);
            }
        }

        int prev_rank = cur.rank;
        int will_reduce = scheme2_flip_reduces_fast(&cur, &idx, chosen_mode, chosen_i, chosen_j, chosen_orient);
        scheme2_exec_flip_indexed(&cur, &idx, chosen_mode, chosen_i, chosen_j, chosen_orient);
        flips_applied++;

        if (will_reduce) {
            scheme2_reduce(&cur);
            gf2_index_rebuild(&idx, &cur);
            if (cur.rank < prev_rank) {
                reductions_found++;
            }
            if (cur.rank < best_rank) {
                best_rank = cur.rank;
                best_rank_step = step;
                pool_len = 1;
                best_pool[0] = cur;
                hashset_clear(&seen_best);
                hashset_insert(&seen_best, idx.state_h);
                steps_since_reset = 0;
            } else if (cur.rank == best_rank) {
                if (hashset_insert(&seen_best, idx.state_h) && pool_len < FG_POOL_CAP) {
                    best_pool[pool_len++] = cur;
                }
            }
        } else if (cur.rank == best_rank && seen_best.count < FG_HASH_LOAD_CAP) {
            if (hashset_insert(&seen_best, idx.state_h) && pool_len < FG_POOL_CAP) {
                best_pool[pool_len++] = cur;
            }
        }
    }

    int best_idx = 0;
    int best_deg = -1;
    for (int k = 0; k < pool_len; ++k) {
        int d = fg2_flip_degree(best_pool[k].rank, best_pool[k].u, best_pool[k].v, best_pool[k].w);
        uint64_t hk = scheme2_hash(&best_pool[k]);
        int bonus = (hk != init_h) ? 1 : 0;
        int prev_bonus = (scheme2_hash(&best_pool[best_idx]) != init_h) ? 1 : 0;
        if (d > best_deg || (d == best_deg && bonus > prev_bonus)) {
            best_deg = d;
            best_idx = k;
        }
    }

    const Scheme2 *best = &best_pool[best_idx];
    for (int i = 0; i < best->rank; ++i) {
        out_u[i] = best->u[i];
        out_v[i] = best->v[i];
        out_w[i] = best->w[i];
    }

    res->initial_rank = initial_rank;
    res->initial_flip_degree = initial_deg;
    res->best_rank = best->rank;
    res->best_rank_step = best_rank_step;
    res->best_flip_degree = best_deg;
    res->steps_executed = steps_executed;
    res->flips_applied = flips_applied;
    res->plus_transitions_applied = plus_applied;
    res->reductions_found = reductions_found;
    res->distinct_best_schemes = seen_best.count;
    res->best_nnz = scheme2_nnz(best);
    res->initial_hash = init_h;
    res->best_hash = scheme2_hash(best);
}

int fg2_sample_degrees_at_rank(
    int init_rank,
    const uint32_t *init_u,
    const uint32_t *init_v,
    const uint32_t *init_w,
    int sample_rank,
    int max_samples,
    int max_steps,
    uint64_t seed,
    int *out_degrees,
    int *out_nnz,
    uint64_t *out_hashes
) {
    uint64_t rng = seed ? seed : 0xabcdef123456789ULL;
    Scheme2 cur;
    cur.rank = init_rank;
    for (int i = 0; i < init_rank; ++i) {
        cur.u[i] = init_u[i];
        cur.v[i] = init_v[i];
        cur.w[i] = init_w[i];
    }
    scheme2_reduce(&cur);
    GF2Index idx;
    gf2_index_rebuild(&idx, &cur);

    FlipPair flips[FG_MAX_FLIPS];
    static HashSet64 seen;
    hashset_clear(&seen);
    int n_collected = 0;

    Scheme2 anchor;
    int has_anchor = 0;
    if (cur.rank == sample_rank) {
        anchor = cur;
        has_anchor = 1;
        if (hashset_insert(&seen, idx.state_h) && n_collected < max_samples) {
            out_degrees[n_collected] = fg2_flip_degree(cur.rank, cur.u, cur.v, cur.w);
            out_nnz[n_collected] = scheme2_nnz(&cur);
            out_hashes[n_collected] = idx.state_h;
            n_collected++;
        }
    }

    for (int step = 1; step <= max_steps && n_collected < max_samples; ++step) {
        int n_flips = scheme2_collect_flips_fast(&cur, &idx, flips);
        if (n_flips == 0) {
            if (has_anchor) {
                cur = anchor;
                gf2_index_rebuild(&idx, &cur);
                continue;
            }
            break;
        }

        if (cur.rank > sample_rank) {
            int chosen_m = -1, chosen_i = -1, chosen_j = -1, chosen_o = 0;
            if ((step & 3) == 0) {
                for (int f = 0; f < n_flips; ++f) {
                    if (scheme2_flip_reduces_fast(&cur, &idx, flips[f].mode, flips[f].i, flips[f].j, 0)) {
                        chosen_m = flips[f].mode;
                        chosen_i = flips[f].i;
                        chosen_j = flips[f].j;
                        chosen_o = 0;
                        break;
                    }
                    if (scheme2_flip_reduces_fast(&cur, &idx, flips[f].mode, flips[f].i, flips[f].j, 1)) {
                        chosen_m = flips[f].mode;
                        chosen_i = flips[f].i;
                        chosen_j = flips[f].j;
                        chosen_o = 1;
                        break;
                    }
                }
            }
            if (chosen_m < 0) {
                int fidx = (int)(splitmix64_next(&rng) % (uint64_t)n_flips);
                chosen_m = flips[fidx].mode;
                chosen_i = flips[fidx].i;
                chosen_j = flips[fidx].j;
                chosen_o = (int)(splitmix64_next(&rng) & 1ULL);
            }
            int red = scheme2_flip_reduces_fast(&cur, &idx, chosen_m, chosen_i, chosen_j, chosen_o);
            scheme2_exec_flip_indexed(&cur, &idx, chosen_m, chosen_i, chosen_j, chosen_o);
            if (red) {
                scheme2_reduce(&cur);
                gf2_index_rebuild(&idx, &cur);
            }
            if (cur.rank == sample_rank) {
                if (!has_anchor) {
                    anchor = cur;
                    has_anchor = 1;
                }
                if (hashset_insert(&seen, idx.state_h) && n_collected < max_samples) {
                    out_degrees[n_collected] = fg2_flip_degree(cur.rank, cur.u, cur.v, cur.w);
                    out_nnz[n_collected] = scheme2_nnz(&cur);
                    out_hashes[n_collected] = idx.state_h;
                    n_collected++;
                }
            } else if (cur.rank < sample_rank) {
                if (has_anchor) {
                    cur = anchor;
                    gf2_index_rebuild(&idx, &cur);
                } else {
                    break;
                }
            }
        } else {
            int chosen_m = -1, chosen_i = -1, chosen_j = -1, chosen_o = 0;
            for (int tries = 0; tries < 24; ++tries) {
                int fidx = (int)(splitmix64_next(&rng) % (uint64_t)n_flips);
                int orient = (int)(splitmix64_next(&rng) & 1ULL);
                if (!scheme2_flip_reduces_fast(&cur, &idx, flips[fidx].mode, flips[fidx].i, flips[fidx].j, orient)) {
                    chosen_m = flips[fidx].mode;
                    chosen_i = flips[fidx].i;
                    chosen_j = flips[fidx].j;
                    chosen_o = orient;
                    break;
                }
            }
            if (chosen_m < 0) {
                if (has_anchor) {
                    cur = anchor;
                    gf2_index_rebuild(&idx, &cur);
                    continue;
                }
                break;
            }
            scheme2_exec_flip_indexed(&cur, &idx, chosen_m, chosen_i, chosen_j, chosen_o);
            if (hashset_insert(&seen, idx.state_h) && n_collected < max_samples) {
                out_degrees[n_collected] = fg2_flip_degree(cur.rank, cur.u, cur.v, cur.w);
                out_nnz[n_collected] = scheme2_nnz(&cur);
                out_hashes[n_collected] = idx.state_h;
                n_collected++;
            }
        }
    }
    return n_collected;
}

void fg2_sparsity_sa(
    int init_rank,
    const uint32_t *init_u,
    const uint32_t *init_v,
    const uint32_t *init_w,
    int max_steps,
    double temp_start,
    double temp_end,
    uint64_t seed,
    uint32_t *out_u,
    uint32_t *out_v,
    uint32_t *out_w,
    int *out_best_rank,
    int *out_init_nnz,
    int *out_best_nnz,
    int *out_accepted
) {
    uint64_t rng = seed ? seed : 0x55aa55aa12345678ULL;
    Scheme2 cur;
    cur.rank = init_rank;
    for (int i = 0; i < init_rank; ++i) {
        cur.u[i] = init_u[i];
        cur.v[i] = init_v[i];
        cur.w[i] = init_w[i];
    }
    scheme2_reduce(&cur);
    GF2Index idx;
    gf2_index_rebuild(&idx, &cur);

    int cur_nnz = scheme2_nnz(&cur);
    int init_nnz = cur_nnz;
    Scheme2 best = cur;
    int best_nnz = cur_nnz;
    int accepted = 0;

    FlipPair flips[FG_MAX_FLIPS];
    double log_ratio = (temp_start > 0.0 && temp_end > 0.0) ? log(temp_end / temp_start) : 0.0;

    for (int step = 0; step < max_steps; ++step) {
        int n_flips = scheme2_collect_flips_fast(&cur, &idx, flips);
        if (n_flips == 0) break;

        double frac = (max_steps > 1) ? ((double)step / (double)(max_steps - 1)) : 1.0;
        double temp = temp_start * exp(log_ratio * frac);

        int fidx = (int)(splitmix64_next(&rng) % (uint64_t)n_flips);
        int mode = flips[fidx].mode;
        int i = flips[fidx].i;
        int j = flips[fidx].j;
        int orient = (int)(splitmix64_next(&rng) & 1ULL);
        if (orient) {
            int tmp = i;
            i = j;
            j = tmp;
        }

        uint32_t ui = cur.u[i], vi = cur.v[i], wi = cur.w[i];
        uint32_t uj = cur.u[j], vj = cur.v[j], wj = cur.w[j];
        uint32_t ni_u = ui, ni_v = vi, ni_w = wi;
        uint32_t nj_u = uj, nj_v = vj, nj_w = wj;
        if (mode == 0) {
            ni_v = vi ^ vj;
            nj_w = wi ^ wj;
        } else if (mode == 1) {
            ni_u = ui ^ uj;
            nj_w = wi ^ wj;
        } else {
            ni_u = ui ^ uj;
            nj_v = vi ^ vj;
        }

        int old_local = popcount32(ui) + popcount32(vi) + popcount32(wi) +
                        popcount32(uj) + popcount32(vj) + popcount32(wj);
        int new_local = popcount32(ni_u) + popcount32(ni_v) + popcount32(ni_w) +
                        popcount32(nj_u) + popcount32(nj_v) + popcount32(nj_w);
        int delta = new_local - old_local;

        int accept = 0;
        if (delta <= 0) {
            accept = 1;
        } else if (temp > 1e-9) {
            if (rng_uniform01(&rng) < exp(-(double)delta / temp)) {
                accept = 1;
            }
        }

        if (accept) {
            int red = scheme2_flip_reduces_fast(&cur, &idx, mode, i, j, 0);
            scheme2_exec_flip_indexed(&cur, &idx, mode, i, j, 0);
            if (red) {
                scheme2_reduce(&cur);
                gf2_index_rebuild(&idx, &cur);
                cur_nnz = scheme2_nnz(&cur);
            } else {
                cur_nnz += delta;
            }
            accepted++;

            if (cur.rank < best.rank || (cur.rank == best.rank && cur_nnz < best_nnz)) {
                best = cur;
                best_nnz = cur_nnz;
            }
        }
    }

    /* Final greedy descent polish from best */
    cur = best;
    gf2_index_rebuild(&idx, &cur);
    cur_nnz = best_nnz;
    for (int pass = 0; pass < 200; ++pass) {
        int n_flips = scheme2_collect_flips_fast(&cur, &idx, flips);
        int best_delta = 0;
        int bm = -1, bi = -1, bj = -1;
        for (int f = 0; f < n_flips; ++f) {
            for (int o = 0; o < 2; ++o) {
                int ii = o ? flips[f].j : flips[f].i;
                int jj = o ? flips[f].i : flips[f].j;
                int m = flips[f].mode;
                uint32_t ui = cur.u[ii], vi = cur.v[ii], wi = cur.w[ii];
                uint32_t uj = cur.u[jj], vj = cur.v[jj], wj = cur.w[jj];
                uint32_t ni_u = ui, ni_v = vi, ni_w = wi;
                uint32_t nj_u = uj, nj_v = vj, nj_w = wj;
                if (m == 0) {
                    ni_v = vi ^ vj;
                    nj_w = wi ^ wj;
                } else if (m == 1) {
                    ni_u = ui ^ uj;
                    nj_w = wi ^ wj;
                } else {
                    ni_u = ui ^ uj;
                    nj_v = vi ^ vj;
                }
                int old_l = popcount32(ui) + popcount32(vi) + popcount32(wi) +
                            popcount32(uj) + popcount32(vj) + popcount32(wj);
                int new_l = popcount32(ni_u) + popcount32(ni_v) + popcount32(ni_w) +
                            popcount32(nj_u) + popcount32(nj_v) + popcount32(nj_w);
                int d = new_l - old_l;
                if (d < best_delta) {
                    best_delta = d;
                    bm = m;
                    bi = ii;
                    bj = jj;
                }
            }
        }
        if (bm < 0) break;
        int red = scheme2_flip_reduces_fast(&cur, &idx, bm, bi, bj, 0);
        scheme2_exec_flip_indexed(&cur, &idx, bm, bi, bj, 0);
        if (red) {
            scheme2_reduce(&cur);
            gf2_index_rebuild(&idx, &cur);
            cur_nnz = scheme2_nnz(&cur);
        } else {
            cur_nnz += best_delta;
        }
        if (cur.rank < best.rank || (cur.rank == best.rank && cur_nnz < best_nnz)) {
            best = cur;
            best_nnz = cur_nnz;
        }
    }

    for (int i = 0; i < best.rank; ++i) {
        out_u[i] = best.u[i];
        out_v[i] = best.v[i];
        out_w[i] = best.w[i];
    }
    *out_best_rank = best.rank;
    *out_init_nnz = init_nnz;
    *out_best_nnz = best_nnz;
    *out_accepted = accepted;
}

/* ------------------------------------------------------------------------- */
/* PART 2: General Prime Field GF(p) Engine (p in {2, 3, 5, ..., 251})       */
/* ------------------------------------------------------------------------- */

typedef struct {
    int p;
    int du;
    int dv;
    int dw;
    uint8_t inv[256];
} FieldCtx;

typedef struct {
    int rank;
    uint8_t u[FG_MAX_R][FG_MAX_D];
    uint8_t v[FG_MAX_R][FG_MAX_D];
    uint8_t w[FG_MAX_R][FG_MAX_D];
    uint8_t c[FG_MAX_R];
    uint64_t ku[FG_MAX_R];
    uint64_t kv[FG_MAX_R];
    uint64_t kw[FG_MAX_R];
} SchemeP;

typedef struct {
    int initial_rank;
    int initial_flip_degree;
    int best_rank;
    int best_rank_step;
    int best_flip_degree;
    int steps_executed;
    int flips_applied;
    int plus_transitions_applied;
    int reductions_found;
    int distinct_best_schemes;
    uint64_t initial_hash;
    uint64_t best_hash;
} FGPResult;

static void field_init(FieldCtx *ctx, int p, int du, int dv, int dw) {
    ctx->p = p;
    ctx->du = du;
    ctx->dv = dv;
    ctx->dw = dw;
    memset(ctx->inv, 0, sizeof(ctx->inv));
    for (int a = 1; a < p; ++a) {
        for (int b = 1; b < p; ++b) {
            if ((a * b) % p == 1) {
                ctx->inv[a] = (uint8_t)b;
                break;
            }
        }
    }
}

static inline uint8_t vec_normalize_p(
    uint8_t *vec, int d, const FieldCtx *ctx, uint64_t *out_key
) {
    const int p = ctx->p;
    uint8_t lead = 0;
    for (int idx = 0; idx < d; ++idx) {
        uint8_t val = (uint8_t)(vec[idx] % p);
        vec[idx] = val;
        if (lead == 0 && val != 0) lead = val;
    }
    if (lead == 0) {
        *out_key = 0;
        return 0;
    }
    uint8_t inv_lead = ctx->inv[lead];
    uint64_t key = 0;
    for (int idx = 0; idx < d; ++idx) {
        uint8_t val = (uint8_t)((vec[idx] * inv_lead) % p);
        vec[idx] = val;
        key = key * (uint64_t)p + (uint64_t)val;
    }
    *out_key = key;
    return lead;
}

static inline uint8_t vec_lincomb_norm_p(
    const uint8_t *x,
    int a,
    const uint8_t *y,
    int b,
    int d,
    const FieldCtx *ctx,
    uint8_t *out_vec,
    uint64_t *out_key
) {
    const int p = ctx->p;
    int am = ((a % p) + p) % p;
    int bm = ((b % p) + p) % p;
    for (int idx = 0; idx < d; ++idx) {
        out_vec[idx] = (uint8_t)((am * x[idx] + bm * y[idx]) % p);
    }
    return vec_normalize_p(out_vec, d, ctx, out_key);
}

static inline void schemep_copy_term(SchemeP *s, int dst, int src) {
    memcpy(s->u[dst], s->u[src], FG_MAX_D);
    memcpy(s->v[dst], s->v[src], FG_MAX_D);
    memcpy(s->w[dst], s->w[src], FG_MAX_D);
    s->c[dst] = s->c[src];
    s->ku[dst] = s->ku[src];
    s->kv[dst] = s->kv[src];
    s->kw[dst] = s->kw[src];
}

static inline uint64_t hash_termp(uint64_t ku, uint64_t kv, uint64_t kw, uint8_t c) {
    uint64_t h = mix64(ku ^ 0x1111111111111111ULL);
    h = mix64(h ^ mix64(kv ^ 0x2222222222222222ULL));
    h = mix64(h ^ mix64(kw ^ 0x3333333333333333ULL));
    return mix64(h ^ ((uint64_t)c * 0x9e3779b97f4a7c15ULL));
}

static uint64_t schemep_hash(const SchemeP *s) {
    uint64_t h = 0;
    for (int i = 0; i < s->rank; ++i) {
        h ^= hash_termp(s->ku[i], s->kv[i], s->kw[i], s->c[i]);
    }
    return h ^ mix64((uint64_t)s->rank);
}

static void schemep_reduce(SchemeP *s, const FieldCtx *ctx) {
    int r = 0;
    for (int i = 0; i < s->rank; ++i) {
        if (s->c[i] != 0 && s->ku[i] != 0 && s->kv[i] != 0 && s->kw[i] != 0) {
            if (r != i) schemep_copy_term(s, r, i);
            r++;
        }
    }
    s->rank = r;

    int merged = 1;
    while (merged) {
        merged = 0;
        for (int i = 0; i < s->rank && !merged; ++i) {
            uint64_t kui = s->ku[i], kvi = s->kv[i], kwi = s->kw[i];
            for (int j = i + 1; j < s->rank; ++j) {
                uint8_t tmp[FG_MAX_D];
                uint64_t nk = 0;
                if (kui == s->ku[j] && kvi == s->kv[j]) {
                    uint8_t lam = vec_lincomb_norm_p(
                        s->w[i], s->c[i], s->w[j], s->c[j], ctx->dw, ctx, tmp, &nk
                    );
                    if (lam == 0) {
                        schemep_copy_term(s, j, s->rank - 1);
                        s->rank--;
                        schemep_copy_term(s, i, s->rank - 1);
                        s->rank--;
                    } else {
                        memcpy(s->w[i], tmp, (size_t)ctx->dw);
                        s->kw[i] = nk;
                        s->c[i] = lam;
                        schemep_copy_term(s, j, s->rank - 1);
                        s->rank--;
                    }
                    merged = 1;
                    break;
                } else if (kui == s->ku[j] && kwi == s->kw[j]) {
                    uint8_t lam = vec_lincomb_norm_p(
                        s->v[i], s->c[i], s->v[j], s->c[j], ctx->dv, ctx, tmp, &nk
                    );
                    if (lam == 0) {
                        schemep_copy_term(s, j, s->rank - 1);
                        s->rank--;
                        schemep_copy_term(s, i, s->rank - 1);
                        s->rank--;
                    } else {
                        memcpy(s->v[i], tmp, (size_t)ctx->dv);
                        s->kv[i] = nk;
                        s->c[i] = lam;
                        schemep_copy_term(s, j, s->rank - 1);
                        s->rank--;
                    }
                    merged = 1;
                    break;
                } else if (kvi == s->kv[j] && kwi == s->kw[j]) {
                    uint8_t lam = vec_lincomb_norm_p(
                        s->u[i], s->c[i], s->u[j], s->c[j], ctx->du, ctx, tmp, &nk
                    );
                    if (lam == 0) {
                        schemep_copy_term(s, j, s->rank - 1);
                        s->rank--;
                        schemep_copy_term(s, i, s->rank - 1);
                        s->rank--;
                    } else {
                        memcpy(s->u[i], tmp, (size_t)ctx->du);
                        s->ku[i] = nk;
                        s->c[i] = lam;
                        schemep_copy_term(s, j, s->rank - 1);
                        s->rank--;
                    }
                    merged = 1;
                    break;
                }
            }
        }
    }
}

static int schemep_flip_degree(const SchemeP *s) {
    int deg = 0;
    for (int i = 0; i < s->rank; ++i) {
        for (int j = i + 1; j < s->rank; ++j) {
            if (s->ku[i] == s->ku[j]) deg++;
            if (s->kv[i] == s->kv[j]) deg++;
            if (s->kw[i] == s->kw[j]) deg++;
        }
    }
    return deg;
}

static int schemep_collect_flips(const SchemeP *s, FlipPair *out) {
    int n_flips = 0;
    const int R = s->rank;
    for (int i = 0; i < R; ++i) {
        uint64_t kui = s->ku[i], kvi = s->kv[i], kwi = s->kw[i];
        for (int j = i + 1; j < R; ++j) {
            if (kui == s->ku[j] && n_flips < FG_MAX_FLIPS) {
                out[n_flips].mode = 0;
                out[n_flips].i = (uint8_t)i;
                out[n_flips].j = (uint8_t)j;
                n_flips++;
            }
            if (kvi == s->kv[j] && n_flips < FG_MAX_FLIPS) {
                out[n_flips].mode = 1;
                out[n_flips].i = (uint8_t)i;
                out[n_flips].j = (uint8_t)j;
                n_flips++;
            }
            if (kwi == s->kw[j] && n_flips < FG_MAX_FLIPS) {
                out[n_flips].mode = 2;
                out[n_flips].i = (uint8_t)i;
                out[n_flips].j = (uint8_t)j;
                n_flips++;
            }
        }
    }
    return n_flips;
}

/* Exact algebraic pre-filter + 1-step reduction check over GF(p) */
static int schemep_flip_reduces_any_alpha(
    const SchemeP *s,
    const FieldCtx *ctx,
    int mode,
    int i,
    int j,
    int orient,
    int *out_alpha
) {
    if (orient) {
        int tmp = i;
        i = j;
        j = tmp;
    }
    /* Collect only candidate k != i, j that share a fixed factor with ni or nj */
    uint8_t cands[FG_MAX_R];
    int n_cands = 0;
    const int R = s->rank;
    if (mode == 0) {
        uint64_t kui = s->ku[i], kwi = s->kw[i], kvj = s->kv[j];
        for (int k = 0; k < R; ++k) {
            if (k == i || k == j) continue;
            if (s->ku[k] == kui || s->kw[k] == kwi || s->kv[k] == kvj) {
                cands[n_cands++] = (uint8_t)k;
            }
        }
    } else if (mode == 1) {
        uint64_t kvi = s->kv[i], kwi = s->kw[i], kuj = s->ku[j];
        for (int k = 0; k < R; ++k) {
            if (k == i || k == j) continue;
            if (s->kv[k] == kvi || s->kw[k] == kwi || s->ku[k] == kuj) {
                cands[n_cands++] = (uint8_t)k;
            }
        }
    } else {
        uint64_t kwi = s->kw[i], kvi = s->kv[i], kuj = s->ku[j];
        for (int k = 0; k < R; ++k) {
            if (k == i || k == j) continue;
            if (s->kw[k] == kwi || s->kv[k] == kvi || s->ku[k] == kuj) {
                cands[n_cands++] = (uint8_t)k;
            }
        }
    }
    if (n_cands == 0) return 0;

    uint8_t tmp1[FG_MAX_D], tmp2[FG_MAX_D];
    const int p = ctx->p;
    for (int alpha = 1; alpha < p; ++alpha) {
        uint64_t k1 = 0, k2 = 0;
        uint8_t l1 = 0, l2 = 0;
        uint64_t ni_ku, ni_kv, ni_kw, nj_ku, nj_kv, nj_kw;
        if (mode == 0) {
            l1 = vec_lincomb_norm_p(s->v[i], s->c[i], s->v[j], alpha, ctx->dv, ctx, tmp1, &k1);
            l2 = vec_lincomb_norm_p(s->w[j], s->c[j], s->w[i], p - alpha, ctx->dw, ctx, tmp2, &k2);
            ni_ku = s->ku[i];
            ni_kv = k1;
            ni_kw = s->kw[i];
            nj_ku = s->ku[i];
            nj_kv = s->kv[j];
            nj_kw = k2;
        } else if (mode == 1) {
            l1 = vec_lincomb_norm_p(s->u[i], s->c[i], s->u[j], alpha, ctx->du, ctx, tmp1, &k1);
            l2 = vec_lincomb_norm_p(s->w[j], s->c[j], s->w[i], p - alpha, ctx->dw, ctx, tmp2, &k2);
            ni_ku = k1;
            ni_kv = s->kv[i];
            ni_kw = s->kw[i];
            nj_ku = s->ku[j];
            nj_kv = s->kv[i];
            nj_kw = k2;
        } else {
            l1 = vec_lincomb_norm_p(s->u[i], s->c[i], s->u[j], alpha, ctx->du, ctx, tmp1, &k1);
            l2 = vec_lincomb_norm_p(s->v[j], s->c[j], s->v[i], p - alpha, ctx->dv, ctx, tmp2, &k2);
            ni_ku = k1;
            ni_kv = s->kv[i];
            ni_kw = s->kw[i];
            nj_ku = s->ku[j];
            nj_kv = k2;
            nj_kw = s->kw[i];
        }
        if (l1 == 0 || l2 == 0) {
            *out_alpha = alpha;
            return 1;
        }
        for (int c = 0; c < n_cands; ++c) {
            int k = cands[c];
            uint64_t uk = s->ku[k], vk = s->kv[k], wk = s->kw[k];
            if ((uk == ni_ku && (vk == ni_kv || wk == ni_kw)) || (vk == ni_kv && wk == ni_kw) ||
                (uk == nj_ku && (vk == nj_kv || wk == nj_kw)) || (vk == nj_kv && wk == nj_kw)) {
                *out_alpha = alpha;
                return 1;
            }
        }
    }
    return 0;
}

static int schemep_flip_reduces_one(
    const SchemeP *s, const FieldCtx *ctx, int mode, int i, int j, int orient, int alpha
) {
    if (orient) {
        int tmp = i;
        i = j;
        j = tmp;
    }
    uint8_t tmp1[FG_MAX_D], tmp2[FG_MAX_D];
    uint64_t k1 = 0, k2 = 0;
    uint8_t l1 = 0, l2 = 0;
    uint64_t ni_ku, ni_kv, ni_kw, nj_ku, nj_kv, nj_kw;
    const int p = ctx->p;

    if (mode == 0) {
        l1 = vec_lincomb_norm_p(s->v[i], s->c[i], s->v[j], alpha, ctx->dv, ctx, tmp1, &k1);
        l2 = vec_lincomb_norm_p(s->w[j], s->c[j], s->w[i], p - alpha, ctx->dw, ctx, tmp2, &k2);
        ni_ku = s->ku[i];
        ni_kv = k1;
        ni_kw = s->kw[i];
        nj_ku = s->ku[i];
        nj_kv = s->kv[j];
        nj_kw = k2;
    } else if (mode == 1) {
        l1 = vec_lincomb_norm_p(s->u[i], s->c[i], s->u[j], alpha, ctx->du, ctx, tmp1, &k1);
        l2 = vec_lincomb_norm_p(s->w[j], s->c[j], s->w[i], p - alpha, ctx->dw, ctx, tmp2, &k2);
        ni_ku = k1;
        ni_kv = s->kv[i];
        ni_kw = s->kw[i];
        nj_ku = s->ku[j];
        nj_kv = s->kv[i];
        nj_kw = k2;
    } else {
        l1 = vec_lincomb_norm_p(s->u[i], s->c[i], s->u[j], alpha, ctx->du, ctx, tmp1, &k1);
        l2 = vec_lincomb_norm_p(s->v[j], s->c[j], s->v[i], p - alpha, ctx->dv, ctx, tmp2, &k2);
        ni_ku = k1;
        ni_kv = s->kv[i];
        ni_kw = s->kw[i];
        nj_ku = s->ku[j];
        nj_kv = k2;
        nj_kw = s->kw[i];
    }
    if (l1 == 0 || l2 == 0) return 1;
    for (int k = 0; k < s->rank; ++k) {
        if (k == i || k == j) continue;
        uint64_t uk = s->ku[k], vk = s->kv[k], wk = s->kw[k];
        if ((uk == ni_ku && (vk == ni_kv || wk == ni_kw)) || (vk == ni_kv && wk == ni_kw) ||
            (uk == nj_ku && (vk == nj_kv || wk == nj_kw)) || (vk == nj_kv && wk == nj_kw)) {
            return 1;
        }
    }
    return 0;
}

static void schemep_exec_flip(
    SchemeP *s, const FieldCtx *ctx, int mode, int i, int j, int orient, int alpha, uint64_t *state_h
) {
    if (orient) {
        int tmp = i;
        i = j;
        j = tmp;
    }
    uint64_t old_h = hash_termp(s->ku[i], s->kv[i], s->kw[i], s->c[i]) ^
                     hash_termp(s->ku[j], s->kv[j], s->kw[j], s->c[j]);

    uint8_t tmp1[FG_MAX_D], tmp2[FG_MAX_D];
    uint64_t k1 = 0, k2 = 0;
    uint8_t l1 = 0, l2 = 0;

    if (mode == 0) {
        l1 = vec_lincomb_norm_p(s->v[i], s->c[i], s->v[j], alpha, ctx->dv, ctx, tmp1, &k1);
        l2 = vec_lincomb_norm_p(s->w[j], s->c[j], s->w[i], ctx->p - alpha, ctx->dw, ctx, tmp2, &k2);
        memcpy(s->v[i], tmp1, (size_t)ctx->dv);
        s->kv[i] = k1;
        s->c[i] = l1;
        memcpy(s->w[j], tmp2, (size_t)ctx->dw);
        s->kw[j] = k2;
        s->c[j] = l2;
    } else if (mode == 1) {
        l1 = vec_lincomb_norm_p(s->u[i], s->c[i], s->u[j], alpha, ctx->du, ctx, tmp1, &k1);
        l2 = vec_lincomb_norm_p(s->w[j], s->c[j], s->w[i], ctx->p - alpha, ctx->dw, ctx, tmp2, &k2);
        memcpy(s->u[i], tmp1, (size_t)ctx->du);
        s->ku[i] = k1;
        s->c[i] = l1;
        memcpy(s->w[j], tmp2, (size_t)ctx->dw);
        s->kw[j] = k2;
        s->c[j] = l2;
    } else {
        l1 = vec_lincomb_norm_p(s->u[i], s->c[i], s->u[j], alpha, ctx->du, ctx, tmp1, &k1);
        l2 = vec_lincomb_norm_p(s->v[j], s->c[j], s->v[i], ctx->p - alpha, ctx->dv, ctx, tmp2, &k2);
        memcpy(s->u[i], tmp1, (size_t)ctx->du);
        s->ku[i] = k1;
        s->c[i] = l1;
        memcpy(s->v[j], tmp2, (size_t)ctx->dv);
        s->kv[j] = k2;
        s->c[j] = l2;
    }

    uint64_t new_h = hash_termp(s->ku[i], s->kv[i], s->kw[i], s->c[i]) ^
                     hash_termp(s->ku[j], s->kv[j], s->kw[j], s->c[j]);
    *state_h ^= old_h ^ new_h;
}

static int schemep_apply_plus(
    SchemeP *s, const FieldCtx *ctx, uint64_t *rng, int targeted
) {
    const int R = s->rank;
    const int p = ctx->p;
    if (R < 2 || R + 1 >= FG_MAX_R) return 0;

    int chosen_i = -1, chosen_j = -1, chosen_a = 1, chosen_b = 1;

    if (targeted) {
        typedef struct {
            uint8_t i, j, a, b;
        } ProdCand;
        ProdCand cands[2048];
        int n_cands = 0;

        for (int i = 0; i < R && n_cands < 2048; ++i) {
            for (int j = i + 1; j < R && n_cands < 2048; ++j) {
                if (s->ku[i] == s->ku[j] || s->kv[i] == s->kv[j] || s->kw[i] == s->kw[j]) {
                    continue;
                }
                uint8_t tmp[FG_MAX_D];
                uint64_t tk = 0;
                int found_a = 0, found_b = 0;
                for (int a = 1; a < p && !found_a; ++a) {
                    if (vec_lincomb_norm_p(s->w[i], s->c[i], s->w[j], p - a, ctx->dw, ctx, tmp, &tk)) {
                        for (int k = 0; k < R; ++k) {
                            if (s->kw[k] == tk) {
                                found_a = a;
                                break;
                            }
                        }
                    }
                }
                for (int b = 1; b < p && !found_b; ++b) {
                    if (vec_lincomb_norm_p(s->u[j], s->c[j], s->u[i], p - b, ctx->du, ctx, tmp, &tk)) {
                        for (int k = 0; k < R; ++k) {
                            if (s->ku[k] == tk) {
                                found_b = b;
                                break;
                            }
                        }
                    }
                }
                if (found_a || found_b) {
                    int a_use = found_a ? found_a : (1 + (int)(splitmix64_next(rng) % (uint64_t)(p - 1)));
                    int b_use = found_b ? found_b : (1 + (int)(splitmix64_next(rng) % (uint64_t)(p - 1)));
                    cands[n_cands].i = (uint8_t)i;
                    cands[n_cands].j = (uint8_t)j;
                    cands[n_cands].a = (uint8_t)a_use;
                    cands[n_cands].b = (uint8_t)b_use;
                    n_cands++;
                } else {
                    for (int ratio = 1; ratio < p; ++ratio) {
                        if (vec_lincomb_norm_p(s->v[i], 1, s->v[j], ratio, ctx->dv, ctx, tmp, &tk)) {
                            int hit = 0;
                            for (int k = 0; k < R; ++k) {
                                if (s->kv[k] == tk) {
                                    hit = 1;
                                    break;
                                }
                            }
                            if (hit && n_cands < 2048) {
                                int a_use = 1 + (int)(splitmix64_next(rng) % (uint64_t)(p - 1));
                                int b_use = (a_use * ratio) % p;
                                cands[n_cands].i = (uint8_t)i;
                                cands[n_cands].j = (uint8_t)j;
                                cands[n_cands].a = (uint8_t)a_use;
                                cands[n_cands].b = (uint8_t)b_use;
                                n_cands++;
                                break;
                            }
                        }
                    }
                }
            }
        }
        if (n_cands > 0) {
            int pick = (int)(splitmix64_next(rng) % (uint64_t)n_cands);
            chosen_i = cands[pick].i;
            chosen_j = cands[pick].j;
            chosen_a = cands[pick].a;
            chosen_b = cands[pick].b;
        }
    }

    if (chosen_i < 0) {
        for (int attempt = 0; attempt < 40; ++attempt) {
            int i = (int)(splitmix64_next(rng) % (uint64_t)R);
            int j = (int)(splitmix64_next(rng) % (uint64_t)(R - 1));
            if (j >= i) j++;
            if (s->ku[i] != s->ku[j] && s->kv[i] != s->kv[j] && s->kw[i] != s->kw[j]) {
                chosen_i = i;
                chosen_j = j;
                chosen_a = 1 + (int)(splitmix64_next(rng) % (uint64_t)(p - 1));
                chosen_b = 1 + (int)(splitmix64_next(rng) % (uint64_t)(p - 1));
                break;
            }
        }
    }

    if (chosen_i < 0) return 0;

    uint8_t ui[FG_MAX_D], vi[FG_MAX_D], wi[FG_MAX_D];
    uint8_t uj[FG_MAX_D], vj[FG_MAX_D], wj[FG_MAX_D];
    memcpy(ui, s->u[chosen_i], (size_t)ctx->du);
    memcpy(vi, s->v[chosen_i], (size_t)ctx->dv);
    memcpy(wi, s->w[chosen_i], (size_t)ctx->dw);
    memcpy(uj, s->u[chosen_j], (size_t)ctx->du);
    memcpy(vj, s->v[chosen_j], (size_t)ctx->dv);
    memcpy(wj, s->w[chosen_j], (size_t)ctx->dw);
    uint8_t ci = s->c[chosen_i];
    uint8_t cj = s->c[chosen_j];
    uint64_t kui = s->ku[chosen_i];
    uint64_t kvi = s->kv[chosen_i];
    uint64_t kvj = s->kv[chosen_j];
    uint64_t kwj = s->kw[chosen_j];

    uint8_t nw1[FG_MAX_D], nu2[FG_MAX_D], nv3[FG_MAX_D];
    uint64_t knw1 = 0, knu2 = 0, knv3 = 0;
    uint8_t l1 = vec_lincomb_norm_p(wi, ci, wj, p - chosen_a, ctx->dw, ctx, nw1, &knw1);
    uint8_t l2 = vec_lincomb_norm_p(uj, cj, ui, p - chosen_b, ctx->du, ctx, nu2, &knu2);
    uint8_t l3 = vec_lincomb_norm_p(vi, chosen_a, vj, chosen_b, ctx->dv, ctx, nv3, &knv3);

    memcpy(s->u[chosen_i], ui, (size_t)ctx->du);
    memcpy(s->v[chosen_i], vi, (size_t)ctx->dv);
    memcpy(s->w[chosen_i], nw1, (size_t)ctx->dw);
    s->ku[chosen_i] = kui;
    s->kv[chosen_i] = kvi;
    s->kw[chosen_i] = knw1;
    s->c[chosen_i] = l1;

    memcpy(s->u[chosen_j], nu2, (size_t)ctx->du);
    memcpy(s->v[chosen_j], vj, (size_t)ctx->dv);
    memcpy(s->w[chosen_j], wj, (size_t)ctx->dw);
    s->ku[chosen_j] = knu2;
    s->kv[chosen_j] = kvj;
    s->kw[chosen_j] = kwj;
    s->c[chosen_j] = l2;

    memcpy(s->u[R], ui, (size_t)ctx->du);
    memcpy(s->v[R], nv3, (size_t)ctx->dv);
    memcpy(s->w[R], wj, (size_t)ctx->dw);
    s->ku[R] = kui;
    s->kv[R] = knv3;
    s->kw[R] = kwj;
    s->c[R] = l3;
    s->rank = R + 1;

    schemep_reduce(s, ctx);
    return 1;
}

static void schemep_from_raw(
    SchemeP *s,
    const FieldCtx *ctx,
    int rank,
    const int32_t *raw_u,
    const int32_t *raw_v,
    const int32_t *raw_w
) {
    const int p = ctx->p;
    s->rank = 0;
    for (int r = 0; r < rank && s->rank < FG_MAX_R; ++r) {
        int idx = s->rank;
        for (int a = 0; a < ctx->du; ++a) {
            int val = raw_u[r * ctx->du + a] % p;
            if (val < 0) val += p;
            s->u[idx][a] = (uint8_t)val;
        }
        for (int b = 0; b < ctx->dv; ++b) {
            int val = raw_v[r * ctx->dv + b] % p;
            if (val < 0) val += p;
            s->v[idx][b] = (uint8_t)val;
        }
        for (int c = 0; c < ctx->dw; ++c) {
            int val = raw_w[r * ctx->dw + c] % p;
            if (val < 0) val += p;
            s->w[idx][c] = (uint8_t)val;
        }
        uint8_t lu = vec_normalize_p(s->u[idx], ctx->du, ctx, &s->ku[idx]);
        uint8_t lv = vec_normalize_p(s->v[idx], ctx->dv, ctx, &s->kv[idx]);
        uint8_t lw = vec_normalize_p(s->w[idx], ctx->dw, ctx, &s->kw[idx]);
        if (lu && lv && lw) {
            s->c[idx] = (uint8_t)(((int)lu * (int)lv * (int)lw) % p);
            s->rank++;
        }
    }
    schemep_reduce(s, ctx);
}

int fgp_flip_degree(
    int p,
    int du,
    int dv,
    int dw,
    int rank,
    const int32_t *raw_u,
    const int32_t *raw_v,
    const int32_t *raw_w
) {
    FieldCtx ctx;
    field_init(&ctx, p, du, dv, dw);
    SchemeP s;
    schemep_from_raw(&s, &ctx, rank, raw_u, raw_v, raw_w);
    return schemep_flip_degree(&s);
}

void fgp_search(
    int p,
    int du,
    int dv,
    int dw,
    int init_rank,
    const int32_t *init_u,
    const int32_t *init_v,
    const int32_t *init_w,
    int max_steps,
    int target_rank,
    int allow_plus,
    int restart_patience,
    double plus_prob,
    int max_plus_overhead,
    int scan_interval,
    int plus_cooldown,
    int initial_plus_steps,
    int initial_cooldown,
    int prevent_reduce_in_cooldown,
    uint64_t seed,
    int32_t *out_u,
    int32_t *out_v,
    int32_t *out_w,
    FGPResult *res
) {
    FieldCtx ctx;
    field_init(&ctx, p, du, dv, dw);
    uint64_t rng = seed ? seed : 0x1020304050607080ULL;

    SchemeP cur;
    schemep_from_raw(&cur, &ctx, init_rank, init_u, init_v, init_w);
    uint64_t state_h = schemep_hash(&cur);

    FlipPair flips[FG_MAX_FLIPS];
    SchemeP best_pool[FG_POOL_CAP];
    int pool_len = 1;
    best_pool[0] = cur;

    static HashSet64 seen_best;
    hashset_clear(&seen_best);
    uint64_t init_h = state_h;
    hashset_insert(&seen_best, init_h);

    int initial_rank = cur.rank;
    int initial_deg = schemep_flip_degree(&cur);
    int best_rank = cur.rank;
    int best_rank_step = 0;
    int steps_executed = 0;
    int flips_applied = 0;
    int plus_applied = 0;
    int reductions_found = 0;
    int steps_since_reset = 0;
    int cooldown_left = 0;

    if (scan_interval < 1) scan_interval = 1;

    for (int p_step = 0; p_step < initial_plus_steps; ++p_step) {
        if (schemep_apply_plus(&cur, &ctx, &rng, 1)) {
            plus_applied++;
        }
    }
    if (initial_plus_steps > 0) {
        state_h = schemep_hash(&cur);
        if (initial_cooldown > 0) cooldown_left = initial_cooldown;
    }

    for (int step = 1; step <= max_steps; ++step) {
        if (target_rank > 0 && best_rank <= target_rank) {
            break;
        }
        steps_executed = step;

        int in_cooldown = (cooldown_left > 0);
        if (in_cooldown) cooldown_left--;
        int check_red = (!in_cooldown) && ((step % scan_interval) == 0);

        int n_flips = schemep_collect_flips(&cur, flips);

        int chosen_m = -1, chosen_i = -1, chosen_j = -1, chosen_o = 0, chosen_a = 1;

        if (check_red && n_flips > 0) {
            for (int f = 0; f < n_flips && chosen_m < 0; ++f) {
                int alpha_hit = 1;
                if (schemep_flip_reduces_any_alpha(&cur, &ctx, flips[f].mode, flips[f].i, flips[f].j, 0, &alpha_hit)) {
                    chosen_m = flips[f].mode;
                    chosen_i = flips[f].i;
                    chosen_j = flips[f].j;
                    chosen_o = 0;
                    chosen_a = alpha_hit;
                    break;
                }
                if (schemep_flip_reduces_any_alpha(&cur, &ctx, flips[f].mode, flips[f].i, flips[f].j, 1, &alpha_hit)) {
                    chosen_m = flips[f].mode;
                    chosen_i = flips[f].i;
                    chosen_j = flips[f].j;
                    chosen_o = 1;
                    chosen_a = alpha_hit;
                    break;
                }
            }
        }

        if (chosen_m < 0) {
            steps_since_reset++;
            if (n_flips == 0) {
                if (!allow_plus) break;
                int pick = (int)(splitmix64_next(&rng) % (uint64_t)pool_len);
                cur = best_pool[pick];
                int n_p = (initial_plus_steps > 1) ? initial_plus_steps : 1;
                if (cur.rank <= best_rank + max_plus_overhead) {
                    int ok_any = 0;
                    for (int ps = 0; ps < n_p && cur.rank < best_rank + max_plus_overhead + 1; ++ps) {
                        if (schemep_apply_plus(&cur, &ctx, &rng, 1)) {
                            plus_applied++;
                            ok_any = 1;
                        }
                    }
                    if (!ok_any) break;
                    state_h = schemep_hash(&cur);
                    cooldown_left = plus_cooldown;
                    steps_since_reset = 0;
                    continue;
                }
                break;
            }

            if (steps_since_reset >= restart_patience) {
                int pick = (int)(splitmix64_next(&rng) % (uint64_t)pool_len);
                SchemeP base = best_pool[pick];
                int base_deg = schemep_flip_degree(&base);
                if (allow_plus && plus_prob > 0.0 &&
                    (rng_uniform01(&rng) < plus_prob || base_deg == 0) &&
                    base.rank <= best_rank + max_plus_overhead) {
                    int n_p = (base_deg == 0 && initial_plus_steps > 1) ? initial_plus_steps : 1;
                    int ok_any = 0;
                    for (int ps = 0; ps < n_p && base.rank < best_rank + max_plus_overhead + 1; ++ps) {
                        if (schemep_apply_plus(&base, &ctx, &rng, 1)) {
                            plus_applied++;
                            ok_any = 1;
                        }
                    }
                    if (ok_any) cooldown_left = plus_cooldown;
                }
                cur = base;
                state_h = schemep_hash(&cur);
                steps_since_reset = 0;
                continue;
            }

            int picked = 0;
            if (in_cooldown && prevent_reduce_in_cooldown) {
                for (int tries = 0; tries < 16; ++tries) {
                    int fidx = (int)(splitmix64_next(&rng) % (uint64_t)n_flips);
                    int o = (int)(splitmix64_next(&rng) & 1ULL);
                    int a = 1 + (int)(splitmix64_next(&rng) % (uint64_t)(p - 1));
                    if (!schemep_flip_reduces_one(&cur, &ctx, flips[fidx].mode, flips[fidx].i, flips[fidx].j, o, a)) {
                        chosen_m = flips[fidx].mode;
                        chosen_i = flips[fidx].i;
                        chosen_j = flips[fidx].j;
                        chosen_o = o;
                        chosen_a = a;
                        picked = 1;
                        break;
                    }
                }
            }
            if (!picked) {
                int fidx = (int)(splitmix64_next(&rng) % (uint64_t)n_flips);
                chosen_m = flips[fidx].mode;
                chosen_i = flips[fidx].i;
                chosen_j = flips[fidx].j;
                chosen_o = (int)(splitmix64_next(&rng) & 1ULL);
                chosen_a = 1 + (int)(splitmix64_next(&rng) % (uint64_t)(p - 1));
            }
        }

        int prev_rank = cur.rank;
        int will_reduce = schemep_flip_reduces_one(&cur, &ctx, chosen_m, chosen_i, chosen_j, chosen_o, chosen_a);
        schemep_exec_flip(&cur, &ctx, chosen_m, chosen_i, chosen_j, chosen_o, chosen_a, &state_h);
        flips_applied++;

        if (will_reduce) {
            schemep_reduce(&cur, &ctx);
            state_h = schemep_hash(&cur);
            if (cur.rank < prev_rank) {
                reductions_found++;
            }
            if (cur.rank < best_rank) {
                best_rank = cur.rank;
                best_rank_step = step;
                pool_len = 1;
                best_pool[0] = cur;
                hashset_clear(&seen_best);
                hashset_insert(&seen_best, state_h);
                steps_since_reset = 0;
            } else if (cur.rank == best_rank) {
                if (hashset_insert(&seen_best, state_h) && pool_len < FG_POOL_CAP) {
                    best_pool[pool_len++] = cur;
                }
            }
        } else if (cur.rank == best_rank && seen_best.count < FG_HASH_LOAD_CAP) {
            if (hashset_insert(&seen_best, state_h) && pool_len < FG_POOL_CAP) {
                best_pool[pool_len++] = cur;
            }
        }
    }

    int best_idx = 0;
    int best_deg = -1;
    for (int k = 0; k < pool_len; ++k) {
        int d = schemep_flip_degree(&best_pool[k]);
        uint64_t hk = schemep_hash(&best_pool[k]);
        int bonus = (hk != init_h) ? 1 : 0;
        int prev_bonus = (schemep_hash(&best_pool[best_idx]) != init_h) ? 1 : 0;
        if (d > best_deg || (d == best_deg && bonus > prev_bonus)) {
            best_deg = d;
            best_idx = k;
        }
    }

    const SchemeP *best = &best_pool[best_idx];
    for (int r = 0; r < best->rank; ++r) {
        for (int a = 0; a < du; ++a) out_u[r * du + a] = (int32_t)best->u[r][a];
        for (int b = 0; b < dv; ++b) out_v[r * dv + b] = (int32_t)best->v[r][b];
        for (int c = 0; c < dw; ++c) {
            out_w[r * dw + c] = (int32_t)((best->w[r][c] * best->c[r]) % p);
        }
    }

    res->initial_rank = initial_rank;
    res->initial_flip_degree = initial_deg;
    res->best_rank = best->rank;
    res->best_rank_step = best_rank_step;
    res->best_flip_degree = best_deg;
    res->steps_executed = steps_executed;
    res->flips_applied = flips_applied;
    res->plus_transitions_applied = plus_applied;
    res->reductions_found = reductions_found;
    res->distinct_best_schemes = seen_best.count;
    res->initial_hash = init_h;
    res->best_hash = schemep_hash(best);
}
