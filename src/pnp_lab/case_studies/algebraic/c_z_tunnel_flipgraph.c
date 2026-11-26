/*
 * c_z_tunnel_flipgraph.c — Wave 31 Native C99 2-Plus Tunnel Flip-Graph Engine
 *
 * Implements four high-speed exact algebraic flip-graph engines:
 *   1. fg2t_*  : Bitmask GF(2) (d <= 31, R <= 96) with 6-permutation targeted
 *                1-plus / 2-plus tunneling, sparsity-guided tournament walks,
 *                full 1-step reduction scanning, and connectivity bridge probes.
 *   2. fgzt_*  : Bitmask Exact-Z {-1, 0, +1} (d <= 31, R <= 96) with 6-perm
 *                1-plus / 2-plus tunneling, elite-pool basin-jumping sparsity
 *                minimization, and sparsity-guided rank search.
 *   3. fgzk_*  : Bounded-Integer Exact-Z (|u| <= ku, |v| <= kv, |w| <= kw,
 *                d <= 24, R <= 96) with exact primitive collinearity hashing,
 *                exact Z-flips for arbitrary integer collinear ratios,
 *                targeted 1-plus / 2-plus tunneling, and exact Z-merges.
 *   4. fgpt_*  : Fast L1-hashed GF(p) (2 <= p <= 251, d <= 24, R <= 96) with
 *                6-permutation targeted 1-plus / 2-plus tunneling and sparsity
 *                bias.
 *
 * Compiles cleanly with:
 *   gcc -O3 -std=c99 -Wall -Wextra -Werror -fPIC -shared c_z_tunnel_flipgraph.c -o lib.so -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define FGT_MAX_R     96
#define FGT_MAX_D     24
#define FGT_MAX_FLIPS 8192
#define FGT_POOL_CAP  32
#define FGT_HT_CAP    256

/* ------------------------------------------------------------------------- */
/* Deterministic PRNG (SplitMix64) & Fast Hash / Math Helpers                */
/* ------------------------------------------------------------------------- */

static inline uint64_t sm64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double rng01(uint64_t *state) {
    return (double)(sm64_next(state) >> 11) * (1.0 / 9007199254740992.0);
}

static inline int popc32(uint32_t x) {
    return __builtin_popcount(x);
}

static inline uint32_t hash32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

static inline uint32_t hash64_32(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (uint32_t)x;
}

static inline int iabs32(int x) {
    return (x < 0) ? -x : x;
}

static inline int igcd(int a, int b) {
    a = iabs32(a);
    b = iabs32(b);
    while (b != 0) {
        int t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static const uint8_t FGT_PERMS[6][3] = {
    {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}
};

/* ========================================================================= */
/* PART 1: BITMASK GF(2) 2-PLUS TUNNEL ENGINE (d <= 31, R <= 96)             */
/* ========================================================================= */

typedef struct {
    int rank;
    uint32_t u[FGT_MAX_R];
    uint32_t v[FGT_MAX_R];
    uint32_t w[FGT_MAX_R];
} Scheme2T;

typedef struct {
    uint64_t lo;
    uint64_t hi;
} Mask96;

static inline Mask96 m96_zero(void) { Mask96 m = {0ULL, 0ULL}; return m; }

static inline Mask96 m96_bit(int i) {
    Mask96 m;
    if (i < 64) { m.lo = 1ULL << i; m.hi = 0ULL; }
    else        { m.lo = 0ULL;      m.hi = 1ULL << (i - 64); }
    return m;
}

static inline Mask96 m96_and(Mask96 a, Mask96 b) { Mask96 r = { a.lo & b.lo, a.hi & b.hi }; return r; }
static inline Mask96 m96_or(Mask96 a, Mask96 b)  { Mask96 r = { a.lo | b.lo, a.hi | b.hi }; return r; }
static inline int m96_any(Mask96 a) { return (a.lo | a.hi) != 0ULL; }

static inline Mask96 m96_excl2(int i, int j) {
    Mask96 bi = m96_bit(i), bj = m96_bit(j);
    Mask96 r = { ~(bi.lo | bj.lo), ~(bi.hi | bj.hi) };
    return r;
}

typedef struct {
    uint32_t keys[FGT_HT_CAP];
    Mask96 masks[FGT_HT_CAP];
} HT2T;

typedef struct {
    HT2T h[3];
} Index2T;

static void ht2t_clear(HT2T *ht) { memset(ht->keys, 0, sizeof(ht->keys)); }

static inline void ht2t_add(HT2T *ht, uint32_t key, int idx) {
    uint32_t slot = hash32(key) & (FGT_HT_CAP - 1U);
    Mask96 b = m96_bit(idx);
    while (1) {
        if (ht->keys[slot] == key) {
            ht->masks[slot].lo |= b.lo;
            ht->masks[slot].hi |= b.hi;
            return;
        }
        if (ht->keys[slot] == 0U) {
            ht->keys[slot] = key;
            ht->masks[slot] = b;
            return;
        }
        slot = (slot + 1U) & (FGT_HT_CAP - 1U);
    }
}

static inline Mask96 ht2t_get(const HT2T *ht, uint32_t key) {
    uint32_t slot = hash32(key) & (FGT_HT_CAP - 1U);
    while (1) {
        uint32_t k = ht->keys[slot];
        if (k == key) return ht->masks[slot];
        if (k == 0U) return m96_zero();
        slot = (slot + 1U) & (FGT_HT_CAP - 1U);
    }
}

static void idx2t_rebuild(Index2T *idx, const Scheme2T *s) {
    ht2t_clear(&idx->h[0]);
    ht2t_clear(&idx->h[1]);
    ht2t_clear(&idx->h[2]);
    for (int i = 0; i < s->rank; ++i) {
        ht2t_add(&idx->h[0], s->u[i], i);
        ht2t_add(&idx->h[1], s->v[i], i);
        ht2t_add(&idx->h[2], s->w[i], i);
    }
}

static inline uint32_t *s2t_mode(Scheme2T *s, int m) {
    return (m == 0) ? s->u : ((m == 1) ? s->v : s->w);
}

static inline const uint32_t *s2t_cmode(const Scheme2T *s, int m) {
    return (m == 0) ? s->u : ((m == 1) ? s->v : s->w);
}

typedef struct {
    uint8_t mode;
    uint8_t i;
    uint8_t j;
} Flip2T;

typedef struct {
    int initial_rank;
    int best_rank;
    int best_rank_step;
    int best_nnz;
    int steps_executed;
    int flips_applied;
    int plus_applied;
    int two_plus_bursts;
    int reductions_found;
    int final_deg_collinear;
} FGTResult;

static int s2t_nnz(const Scheme2T *s) {
    int tot = 0;
    for (int i = 0; i < s->rank; ++i) {
        tot += popc32(s->u[i]) + popc32(s->v[i]) + popc32(s->w[i]);
    }
    return tot;
}

static uint64_t s2t_hash(const Scheme2T *s) {
    /* Order-independent hash of scheme terms over GF(2) */
    uint64_t acc = (uint64_t)s->rank * 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < s->rank; ++i) {
        uint64_t h = ((uint64_t)s->u[i] * 0xbf58476d1ce4e5b9ULL)
                   ^ ((uint64_t)s->v[i] * 0x94d049bb133111ebULL)
                   ^ ((uint64_t)s->w[i] * 0xd6e8feb86659fd93ULL);
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ULL;
        acc ^= h + 0x517cc1b727220a95ULL;
    }
    return acc;
}

static void s2t_reduce(Scheme2T *s) {
    int r = 0;
    for (int i = 0; i < s->rank; ++i) {
        if (s->u[i] && s->v[i] && s->w[i]) {
            s->u[r] = s->u[i]; s->v[r] = s->v[i]; s->w[r] = s->w[i];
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
                    int last = s->rank - 1;
                    s->u[j] = s->u[last]; s->v[j] = s->v[last]; s->w[j] = s->w[last];
                    s->rank--;
                    if (nw == 0U) {
                        last = s->rank - 1;
                        s->u[i] = s->u[last]; s->v[i] = s->v[last]; s->w[i] = s->w[last];
                        s->rank--;
                    } else s->w[i] = nw;
                    merged = 1; break;
                } else if (ui == uj && wi == wj) {
                    uint32_t nv = vi ^ vj;
                    int last = s->rank - 1;
                    s->u[j] = s->u[last]; s->v[j] = s->v[last]; s->w[j] = s->w[last];
                    s->rank--;
                    if (nv == 0U) {
                        last = s->rank - 1;
                        s->u[i] = s->u[last]; s->v[i] = s->v[last]; s->w[i] = s->w[last];
                        s->rank--;
                    } else s->v[i] = nv;
                    merged = 1; break;
                } else if (vi == vj && wi == wj) {
                    uint32_t nu = ui ^ uj;
                    int last = s->rank - 1;
                    s->u[j] = s->u[last]; s->v[j] = s->v[last]; s->w[j] = s->w[last];
                    s->rank--;
                    if (nu == 0U) {
                        last = s->rank - 1;
                        s->u[i] = s->u[last]; s->v[i] = s->v[last]; s->w[i] = s->w[last];
                        s->rank--;
                    } else s->u[i] = nu;
                    merged = 1; break;
                }
            }
        }
    }
}

static int s2t_collect_flips(const Index2T *idx, Flip2T *out) {
    int nf = 0;
    for (int m = 0; m < 3; ++m) {
        const HT2T *ht = &idx->h[m];
        for (int slot = 0; slot < FGT_HT_CAP; ++slot) {
            if (ht->keys[slot] == 0U) continue;
            uint64_t lo = ht->masks[slot].lo, hi = ht->masks[slot].hi;
            int cnt = __builtin_popcountll(lo) + __builtin_popcountll(hi);
            if (cnt < 2) continue;
            uint8_t ids[FGT_MAX_R];
            int k = 0;
            while (lo) { ids[k++] = (uint8_t)__builtin_ctzll(lo); lo &= lo - 1ULL; }
            while (hi) { ids[k++] = (uint8_t)(64 + __builtin_ctzll(hi)); hi &= hi - 1ULL; }
            for (int a = 0; a < k; ++a) {
                for (int b = a + 1; b < k; ++b) {
                    if (nf < FGT_MAX_FLIPS) {
                        out[nf].mode = (uint8_t)m; out[nf].i = ids[a]; out[nf].j = ids[b];
                        nf++;
                    }
                }
            }
        }
    }
    return nf;
}

static inline int s2t_flip_delta_nnz(const Scheme2T *s, int mode, int i, int j, int orient) {
    int a = orient ? j : i;
    int b = orient ? i : j;
    if (mode == 0) {
        return popc32(s->v[a] ^ s->v[b]) - popc32(s->v[a])
             + popc32(s->w[b] ^ s->w[a]) - popc32(s->w[b]);
    } else if (mode == 1) {
        return popc32(s->u[a] ^ s->u[b]) - popc32(s->u[a])
             + popc32(s->w[b] ^ s->w[a]) - popc32(s->w[b]);
    } else {
        return popc32(s->u[a] ^ s->u[b]) - popc32(s->u[a])
             + popc32(s->v[b] ^ s->v[a]) - popc32(s->v[b]);
    }
}

static inline int s2t_flip_reduces(
    const Scheme2T *s, const Index2T *idx, int mode, int i, int j, int orient
) {
    if (orient) { int t = i; i = j; j = t; }
    uint32_t ui = s->u[i], vi = s->v[i], wi = s->w[i];
    uint32_t uj = s->u[j], vj = s->v[j], wj = s->w[j];
    Mask96 excl = m96_excl2(i, j);

    if (mode == 0) {
        uint32_t nv = vi ^ vj, nw = wi ^ wj;
        if (!nv || !nw) return 1;
        Mask96 mui = m96_and(ht2t_get(&idx->h[0], ui), excl);
        Mask96 mnv = m96_and(ht2t_get(&idx->h[1], nv), excl);
        Mask96 mnw = m96_and(ht2t_get(&idx->h[2], nw), excl);
        return m96_any(m96_or(
            m96_and(mui, m96_or(mnv, mnw)),
            m96_or(m96_and(mnv, ht2t_get(&idx->h[2], wi)), m96_and(mnw, ht2t_get(&idx->h[1], vj)))
        ));
    } else if (mode == 1) {
        uint32_t nu = ui ^ uj, nw = wi ^ wj;
        if (!nu || !nw) return 1;
        Mask96 mvi = m96_and(ht2t_get(&idx->h[1], vi), excl);
        Mask96 mnu = m96_and(ht2t_get(&idx->h[0], nu), excl);
        Mask96 mnw = m96_and(ht2t_get(&idx->h[2], nw), excl);
        return m96_any(m96_or(
            m96_and(mvi, m96_or(mnu, mnw)),
            m96_or(m96_and(mnu, ht2t_get(&idx->h[2], wi)), m96_and(mnw, ht2t_get(&idx->h[0], uj)))
        ));
    } else {
        uint32_t nu = ui ^ uj, nv = vi ^ vj;
        if (!nu || !nv) return 1;
        Mask96 mwi = m96_and(ht2t_get(&idx->h[2], wi), excl);
        Mask96 mnu = m96_and(ht2t_get(&idx->h[0], nu), excl);
        Mask96 mnv = m96_and(ht2t_get(&idx->h[1], nv), excl);
        return m96_any(m96_or(
            m96_and(mwi, m96_or(mnu, mnv)),
            m96_or(m96_and(mnu, ht2t_get(&idx->h[1], vi)), m96_and(mnv, ht2t_get(&idx->h[0], uj)))
        ));
    }
}

/* 6-permutation targeted GF(2) Kauers-Moosbauer plus move:
 * A_i B_i C_i + A_j B_j C_j
 *   = A_i (B_i + B_j) C_i + A_j B_j (C_j + C_i) + (A_i + A_j) B_j C_i (mod 2). */
static int s2t_apply_plus(Scheme2T *s, uint64_t *rng, int targeted) {
    const int R = s->rank;
    if (R < 2 || R + 1 >= FGT_MAX_R) return 0;

    Index2T idx;
    if (targeted) idx2t_rebuild(&idx, s);

    int fb_ok = 0, fb_i = 0, fb_j = 1, fb_p = 0;

    for (int att = 0; att < 120; ++att) {
        int i = (int)(sm64_next(rng) % (uint64_t)R);
        int j = (int)(sm64_next(rng) % (uint64_t)(R - 1));
        if (j >= i) j++;
        int p_idx = (int)(sm64_next(rng) % 6ULL);
        int mA = FGT_PERMS[p_idx][0], mB = FGT_PERMS[p_idx][1], mC = FGT_PERMS[p_idx][2];
        const uint32_t *A = s2t_cmode(s, mA), *B = s2t_cmode(s, mB), *C = s2t_cmode(s, mC);
        uint32_t nA = A[i] ^ A[j], nB = B[i] ^ B[j], nC = C[i] ^ C[j];
        if (!nA || !nB || !nC) continue;

        if (!targeted ||
            m96_any(ht2t_get(&idx.h[mA], nA)) ||
            m96_any(ht2t_get(&idx.h[mB], nB)) ||
            m96_any(ht2t_get(&idx.h[mC], nC))) {
            uint32_t *MA = s2t_mode(s, mA), *MB = s2t_mode(s, mB), *MC = s2t_mode(s, mC);
            uint32_t bj = MB[j], ci = MC[i];
            MB[i] = nB;
            MC[j] = nC;
            MA[R] = nA;
            MB[R] = bj;
            MC[R] = ci;
            s->rank = R + 1;
            s2t_reduce(s);
            return 1;
        }
        if (!fb_ok) { fb_ok = 1; fb_i = i; fb_j = j; fb_p = p_idx; }
    }

    if (fb_ok) {
        int mA = FGT_PERMS[fb_p][0], mB = FGT_PERMS[fb_p][1], mC = FGT_PERMS[fb_p][2];
        uint32_t *MA = s2t_mode(s, mA), *MB = s2t_mode(s, mB), *MC = s2t_mode(s, mC);
        uint32_t nA = MA[fb_i] ^ MA[fb_j], nB = MB[fb_i] ^ MB[fb_j], nC = MC[fb_i] ^ MC[fb_j];
        uint32_t bj = MB[fb_j], ci = MC[fb_i];
        MB[fb_i] = nB;
        MC[fb_j] = nC;
        MA[R] = nA;
        MB[R] = bj;
        MC[R] = ci;
        s->rank = R + 1;
        s2t_reduce(s);
        return 1;
    }
    return 0;
}

void fg2t_tunnel_search(
    int init_rank,
    const uint32_t *init_u,
    const uint32_t *init_v,
    const uint32_t *init_w,
    int max_steps,
    int target_rank,
    int allow_plus,
    int restart_patience,
    double plus_prob,
    double two_plus_prob,
    int max_plus_overhead,
    int scan_interval,
    int plus_cooldown,
    int sparsity_tournament,
    int initial_plus_steps,
    uint64_t seed,
    uint32_t *out_u,
    uint32_t *out_v,
    uint32_t *out_w,
    FGTResult *res
) {
    uint64_t rng = seed ? seed : 0x123456789abcdef0ULL;
    Scheme2T cur;
    cur.rank = init_rank;
    for (int i = 0; i < init_rank; ++i) {
        cur.u[i] = init_u[i]; cur.v[i] = init_v[i]; cur.w[i] = init_w[i];
    }
    s2t_reduce(&cur);

    Scheme2T best = cur;
    int best_rank = cur.rank;
    int best_nnz = s2t_nnz(&cur);
    int best_step = 0;

    Scheme2T pool[FGT_POOL_CAP];
    uint64_t pool_h[FGT_POOL_CAP];
    int pool_len = 1;
    pool[0] = cur;
    pool_h[0] = s2t_hash(&cur);

    Flip2T *flips = (Flip2T *)malloc(sizeof(Flip2T) * FGT_MAX_FLIPS);
    if (!flips) return;

    Index2T idx;
    idx2t_rebuild(&idx, &cur);

    int steps_done = 0, flips_applied = 0, plus_applied = 0;
    int two_plus_bursts = 0, reductions_found = 0;
    int since_improve = 0, cooldown = 0;

    if (scan_interval < 1) scan_interval = 1;
    if (restart_patience < 80) restart_patience = 1000;
    if (sparsity_tournament < 1) sparsity_tournament = 1;
    if (sparsity_tournament > 6) sparsity_tournament = 6;

    for (int pp = 0; pp < initial_plus_steps; ++pp) {
        if (s2t_apply_plus(&cur, &rng, 1)) {
            plus_applied++;
            cooldown = plus_cooldown;
            idx2t_rebuild(&idx, &cur);
        }
    }
    if (initial_plus_steps >= 2) two_plus_bursts++;

    for (int step = 0; step < max_steps; ++step) {
        if (best_rank <= target_rank) break;
        steps_done++;

        int nf = s2t_collect_flips(&idx, flips);
        if (nf == 0) {
            if (allow_plus && cur.rank < best_rank + max_plus_overhead) {
                int np = (max_plus_overhead >= 2 && rng01(&rng) < two_plus_prob) ? 2 : 1;
                int ok = 0;
                for (int pp = 0; pp < np; ++pp) {
                    if (cur.rank < best_rank + max_plus_overhead && s2t_apply_plus(&cur, &rng, 1)) {
                        plus_applied++; ok++;
                    }
                }
                if (ok > 0) {
                    if (ok >= 2) two_plus_bursts++;
                    cooldown = plus_cooldown;
                    since_improve = 0;
                    idx2t_rebuild(&idx, &cur);
                    continue;
                }
            }
            cur = pool[sm64_next(&rng) % (uint64_t)pool_len];
            idx2t_rebuild(&idx, &cur);
            since_improve = 0;
            cooldown = 0;
            continue;
        }

        int did_reduce = 0;
        if (cooldown <= 0 && (step % scan_interval) == 0) {
            int start_k = (int)(sm64_next(&rng) % (uint64_t)nf);
            int limit = (nf < 512) ? nf : 512;
            for (int off = 0; off < limit; ++off) {
                int k = (start_k + off) % nf;
                int mode = flips[k].mode, ii = flips[k].i, jj = flips[k].j;
                int o0 = (int)(sm64_next(&rng) & 1ULL);
                for (int oo = 0; oo < 2; ++oo) {
                    int orient = o0 ^ oo;
                    if (s2t_flip_reduces(&cur, &idx, mode, ii, jj, orient)) {
                        int a = orient ? jj : ii;
                        int b = orient ? ii : jj;
                        if (mode == 0) { cur.v[a] ^= cur.v[b]; cur.w[b] ^= cur.w[a]; }
                        else if (mode == 1) { cur.u[a] ^= cur.u[b]; cur.w[b] ^= cur.w[a]; }
                        else { cur.u[a] ^= cur.u[b]; cur.v[b] ^= cur.v[a]; }
                        int prev_r = cur.rank;
                        s2t_reduce(&cur);
                        idx2t_rebuild(&idx, &cur);
                        flips_applied++;
                        if (cur.rank < prev_r) {
                            reductions_found += (prev_r - cur.rank);
                            did_reduce = 1;
                        }
                        break;
                    }
                }
                if (did_reduce) break;
            }
        } else if (cooldown > 0) {
            cooldown--;
        }

        if (!did_reduce) {
            int chosen = -1, chosen_orient = 0, chosen_dn = 999999;
            for (int tries = 0; tries < sparsity_tournament; ++tries) {
                int k = (int)(sm64_next(&rng) % (uint64_t)nf);
                int orient = (int)(sm64_next(&rng) & 1ULL);
                if (cooldown > 0 && s2t_flip_reduces(&cur, &idx, flips[k].mode, flips[k].i, flips[k].j, orient)) {
                    continue;
                }
                int dn = s2t_flip_delta_nnz(&cur, flips[k].mode, flips[k].i, flips[k].j, orient);
                if (chosen < 0 || dn < chosen_dn) {
                    chosen = k; chosen_orient = orient; chosen_dn = dn;
                }
            }
            if (chosen < 0) {
                chosen = (int)(sm64_next(&rng) % (uint64_t)nf);
                chosen_orient = (int)(sm64_next(&rng) & 1ULL);
            }
            int mode = flips[chosen].mode;
            int red_now = (cooldown <= 0) &&
                          s2t_flip_reduces(&cur, &idx, mode, flips[chosen].i, flips[chosen].j, chosen_orient);
            int a = chosen_orient ? flips[chosen].j : flips[chosen].i;
            int b = chosen_orient ? flips[chosen].i : flips[chosen].j;
            if (mode == 0) { cur.v[a] ^= cur.v[b]; cur.w[b] ^= cur.w[a]; }
            else if (mode == 1) { cur.u[a] ^= cur.u[b]; cur.w[b] ^= cur.w[a]; }
            else { cur.u[a] ^= cur.u[b]; cur.v[b] ^= cur.v[a]; }
            int prev_r = cur.rank;
            if (red_now || !cur.u[a] || !cur.v[a] || !cur.w[a] || !cur.u[b] || !cur.v[b] || !cur.w[b]) {
                s2t_reduce(&cur);
                if (cur.rank < prev_r) reductions_found += (prev_r - cur.rank);
            }
            idx2t_rebuild(&idx, &cur);
            flips_applied++;
        }

        if (cur.rank < best_rank) {
            best = cur;
            best_rank = cur.rank;
            best_nnz = s2t_nnz(&cur);
            best_step = step + 1;
            pool_len = 1;
            pool[0] = cur;
            pool_h[0] = s2t_hash(&cur);
            since_improve = 0;
            cooldown = 0;
        } else if (cur.rank == best_rank) {
            int nn = s2t_nnz(&cur);
            if (nn < best_nnz) {
                best = cur;
                best_nnz = nn;
                best_step = step + 1;
            }
            if ((sm64_next(&rng) & 31ULL) == 0ULL) {
                uint64_t h = s2t_hash(&cur);
                int dup = 0;
                for (int p = 0; p < pool_len; ++p) {
                    if (pool_h[p] == h) { dup = 1; break; }
                }
                if (!dup) {
                    if (pool_len < FGT_POOL_CAP) {
                        pool[pool_len] = cur; pool_h[pool_len] = h; pool_len++;
                    } else {
                        int rep = (int)(sm64_next(&rng) % (uint64_t)FGT_POOL_CAP);
                        pool[rep] = cur; pool_h[rep] = h;
                    }
                }
            }
            since_improve++;
        } else {
            since_improve++;
        }

        if (since_improve >= restart_patience) {
            since_improve = 0;
            cur = pool[sm64_next(&rng) % (uint64_t)pool_len];
            cooldown = 0;
            if (allow_plus && rng01(&rng) < plus_prob) {
                int np = (max_plus_overhead >= 2 && rng01(&rng) < two_plus_prob) ? 2 : 1;
                int applied = 0;
                for (int pp = 0; pp < np; ++pp) {
                    if (cur.rank < best_rank + max_plus_overhead && s2t_apply_plus(&cur, &rng, 1)) {
                        plus_applied++; applied++;
                    }
                }
                if (applied >= 2) two_plus_bursts++;
                if (applied > 0) cooldown = plus_cooldown;
            }
            idx2t_rebuild(&idx, &cur);
        }
    }

    idx2t_rebuild(&idx, &best);
    int b_deg = s2t_collect_flips(&idx, flips);
    for (int i = 0; i < best.rank; ++i) {
        out_u[i] = best.u[i]; out_v[i] = best.v[i]; out_w[i] = best.w[i];
    }
    res->initial_rank = init_rank;
    res->best_rank = best.rank;
    res->best_rank_step = best_step;
    res->best_nnz = s2t_nnz(&best);
    res->steps_executed = steps_done;
    res->flips_applied = flips_applied;
    res->plus_applied = plus_applied;
    res->two_plus_bursts = two_plus_bursts;
    res->reductions_found = reductions_found;
    res->final_deg_collinear = b_deg;

    free(flips);
}

/* Dedicated GF(2) k-plus bridge escape probe (for H-328 Laderman deg=0 island test).
 * Performs `n_trials` independent `k_plus` tunnel jumps (`R -> R+k -> mix -> reduce`),
 * counting how many escape to a distinct rank-<=R scheme with positive collinear degree! */
typedef struct {
    int trials;
    int escaped_distinct_same_rank;
    int escaped_connected_pos_deg;
    int escaped_lower_rank;
    int best_rank;
    int best_escaped_deg;
    int best_escaped_nnz;
} FG2BridgeResult;

void fg2t_bridge_probe(
    int init_rank,
    const uint32_t *init_u,
    const uint32_t *init_v,
    const uint32_t *init_w,
    int k_plus,
    int n_trials,
    int mix_steps,
    int reduce_steps,
    uint64_t seed,
    uint32_t *out_u,
    uint32_t *out_v,
    uint32_t *out_w,
    FG2BridgeResult *res
) {
    uint64_t rng = seed ? seed : 0xa5a5a5a55a5a5a5aULL;
    Scheme2T orig;
    orig.rank = init_rank;
    for (int i = 0; i < init_rank; ++i) {
        orig.u[i] = init_u[i]; orig.v[i] = init_v[i]; orig.w[i] = init_w[i];
    }
    s2t_reduce(&orig);
    uint64_t orig_h = s2t_hash(&orig);

    Scheme2T best_esc = orig;
    int best_rank = orig.rank;
    int best_esc_deg = 0;
    int best_esc_nnz = s2t_nnz(&orig);
    int esc_distinct = 0, esc_conn = 0, esc_lower = 0;

    Flip2T *flips = (Flip2T *)malloc(sizeof(Flip2T) * FGT_MAX_FLIPS);
    if (!flips) return;
    Index2T idx;

    for (int tr = 0; tr < n_trials; ++tr) {
        Scheme2T cur = orig;
        for (int pp = 0; pp < k_plus; ++pp) {
            s2t_apply_plus(&cur, &rng, 1);
        }
        idx2t_rebuild(&idx, &cur);

        /* Phase 1: Mix without reducing back immediately */
        for (int st = 0; st < mix_steps; ++st) {
            int nf = s2t_collect_flips(&idx, flips);
            if (nf == 0) break;
            int chosen = -1, chosen_o = 0;
            for (int t = 0; t < 4; ++t) {
                int k = (int)(sm64_next(&rng) % (uint64_t)nf);
                int o = (int)(sm64_next(&rng) & 1ULL);
                if (!s2t_flip_reduces(&cur, &idx, flips[k].mode, flips[k].i, flips[k].j, o)) {
                    chosen = k; chosen_o = o; break;
                }
            }
            if (chosen < 0) {
                chosen = (int)(sm64_next(&rng) % (uint64_t)nf);
                chosen_o = (int)(sm64_next(&rng) & 1ULL);
            }
            int mode = flips[chosen].mode;
            int a = chosen_o ? flips[chosen].j : flips[chosen].i;
            int b = chosen_o ? flips[chosen].i : flips[chosen].j;
            if (mode == 0) { cur.v[a] ^= cur.v[b]; cur.w[b] ^= cur.w[a]; }
            else if (mode == 1) { cur.u[a] ^= cur.u[b]; cur.w[b] ^= cur.w[a]; }
            else { cur.u[a] ^= cur.u[b]; cur.v[b] ^= cur.v[a]; }
            if (!cur.u[a] || !cur.v[a] || !cur.w[a] || !cur.u[b] || !cur.v[b] || !cur.w[b]) {
                s2t_reduce(&cur);
            }
            idx2t_rebuild(&idx, &cur);
        }

        /* Phase 2: Aggressively reduce back to <= orig.rank */
        for (int st = 0; st < reduce_steps && cur.rank > orig.rank; ++st) {
            int nf = s2t_collect_flips(&idx, flips);
            if (nf == 0) break;
            int did_red = 0;
            int start_k = (int)(sm64_next(&rng) % (uint64_t)nf);
            int lim = (nf < 256) ? nf : 256;
            for (int off = 0; off < lim && !did_red; ++off) {
                int k = (start_k + off) % nf;
                for (int o = 0; o < 2; ++o) {
                    if (s2t_flip_reduces(&cur, &idx, flips[k].mode, flips[k].i, flips[k].j, o)) {
                        int a = o ? flips[k].j : flips[k].i;
                        int b = o ? flips[k].i : flips[k].j;
                        int mode = flips[k].mode;
                        if (mode == 0) { cur.v[a] ^= cur.v[b]; cur.w[b] ^= cur.w[a]; }
                        else if (mode == 1) { cur.u[a] ^= cur.u[b]; cur.w[b] ^= cur.w[a]; }
                        else { cur.u[a] ^= cur.u[b]; cur.v[b] ^= cur.v[a]; }
                        s2t_reduce(&cur);
                        idx2t_rebuild(&idx, &cur);
                        did_red = 1;
                        break;
                    }
                }
            }
            if (!did_red) {
                int k = (int)(sm64_next(&rng) % (uint64_t)nf);
                int o = (int)(sm64_next(&rng) & 1ULL);
                int a = o ? flips[k].j : flips[k].i;
                int b = o ? flips[k].i : flips[k].j;
                int mode = flips[k].mode;
                if (mode == 0) { cur.v[a] ^= cur.v[b]; cur.w[b] ^= cur.w[a]; }
                else if (mode == 1) { cur.u[a] ^= cur.u[b]; cur.w[b] ^= cur.w[a]; }
                else { cur.u[a] ^= cur.u[b]; cur.v[b] ^= cur.v[a]; }
                idx2t_rebuild(&idx, &cur);
            }
        }

        if (cur.rank <= orig.rank) {
            uint64_t h = s2t_hash(&cur);
            if (cur.rank < orig.rank) {
                esc_lower++;
            }
            if (cur.rank < orig.rank || h != orig_h) {
                esc_distinct++;
                idx2t_rebuild(&idx, &cur);
                int deg = s2t_collect_flips(&idx, flips);
                int nnz = s2t_nnz(&cur);
                if (deg > 0) esc_conn++;
                if (cur.rank < best_rank ||
                    (cur.rank == best_rank && (deg > best_esc_deg || (deg == best_esc_deg && nnz < best_esc_nnz)))) {
                    best_rank = cur.rank;
                    best_esc_deg = deg;
                    best_esc_nnz = nnz;
                    best_esc = cur;
                }
            }
        }
    }

    for (int i = 0; i < best_esc.rank; ++i) {
        out_u[i] = best_esc.u[i]; out_v[i] = best_esc.v[i]; out_w[i] = best_esc.w[i];
    }
    res->trials = n_trials;
    res->escaped_distinct_same_rank = esc_distinct;
    res->escaped_connected_pos_deg = esc_conn;
    res->escaped_lower_rank = esc_lower;
    res->best_rank = best_rank;
    res->best_escaped_deg = best_esc_deg;
    res->best_escaped_nnz = best_esc_nnz;

    free(flips);
}

/* ========================================================================= */
/* PART 2: BITMASK EXACT-Z {-1,0,+1} 2-PLUS TUNNEL ENGINE (d <= 31, R <= 96) */
/* ========================================================================= */

typedef struct {
    int rank;
    uint32_t pu[FGT_MAX_R], nu[FGT_MAX_R];
    uint32_t pv[FGT_MAX_R], nv[FGT_MAX_R];
    uint32_t pw[FGT_MAX_R], nw[FGT_MAX_R];
} SchemeZT;

typedef struct {
    uint8_t m1, idx1, m2, idx2;
    uint32_t np1, nn1, np2, nn2;
    int16_t delta_nnz;
    uint8_t causes_zero;
} ZTFlip;

static inline int vz_canon(uint32_t p, uint32_t n, uint64_t *out_key) {
    uint32_t m = p | n;
    if (m == 0U) { *out_key = 0ULL; return 0; }
    uint32_t lsb = m & (0U - m);
    if (n & lsb) { *out_key = ((uint64_t)n << 32) | (uint64_t)p; return -1; }
    *out_key = ((uint64_t)p << 32) | (uint64_t)n;
    return 1;
}

static inline int vz_add(uint32_t pa, uint32_t na, uint32_t pb, uint32_t nb, int c, uint32_t *rp, uint32_t *rn) {
    uint32_t bp = (c > 0) ? pb : nb;
    uint32_t bn = (c > 0) ? nb : pb;
    if ((pa & bp) | (na & bn)) return 0;
    uint32_t cancel = (pa & bn) | (na & bp);
    *rp = (pa | bp) ^ cancel;
    *rn = (na | bn) ^ cancel;
    return 1;
}

static inline uint32_t *szt_p(SchemeZT *s, int m) { return (m == 0) ? s->pu : ((m == 1) ? s->pv : s->pw); }
static inline uint32_t *szt_n(SchemeZT *s, int m) { return (m == 0) ? s->nu : ((m == 1) ? s->nv : s->nw); }
static inline const uint32_t *szt_cp(const SchemeZT *s, int m) { return (m == 0) ? s->pu : ((m == 1) ? s->pv : s->pw); }
static inline const uint32_t *szt_cn(const SchemeZT *s, int m) { return (m == 0) ? s->nu : ((m == 1) ? s->nv : s->nw); }

static inline int szt_nnz(const SchemeZT *s) {
    int tot = 0;
    for (int i = 0; i < s->rank; ++i) {
        tot += popc32(s->pu[i] | s->nu[i])
             + popc32(s->pv[i] | s->nv[i])
             + popc32(s->pw[i] | s->nw[i]);
    }
    return tot;
}

static uint64_t szt_hash(const SchemeZT *s) {
    uint64_t acc = (uint64_t)s->rank * 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < s->rank; ++i) {
        uint64_t ku, kv, kw;
        int sg = vz_canon(s->pu[i], s->nu[i], &ku)
               * vz_canon(s->pv[i], s->nv[i], &kv)
               * vz_canon(s->pw[i], s->nw[i], &kw);
        uint64_t h = (ku * 0xbf58476d1ce4e5b9ULL)
                   ^ (kv * 0x94d049bb133111ebULL)
                   ^ (kw * 0xd6e8feb86659fd93ULL)
                   ^ ((sg < 0) ? 0x5555555555555555ULL : 0ULL);
        h ^= h >> 31;
        acc ^= h * 0x9e3779b97f4a7c15ULL;
    }
    return acc;
}

static void szt_drop(SchemeZT *s, int idx) {
    int last = s->rank - 1;
    if (idx != last) {
        s->pu[idx] = s->pu[last]; s->nu[idx] = s->nu[last];
        s->pv[idx] = s->pv[last]; s->nv[idx] = s->nv[last];
        s->pw[idx] = s->pw[last]; s->nw[idx] = s->nw[last];
    }
    s->rank = last;
}

static int szt_reduce(SchemeZT *s) {
    int init_r = s->rank;
    int w = 0;
    for (int i = 0; i < s->rank; ++i) {
        if ((s->pu[i] | s->nu[i]) && (s->pv[i] | s->nv[i]) && (s->pw[i] | s->nw[i])) {
            if (w != i) {
                s->pu[w] = s->pu[i]; s->nu[w] = s->nu[i];
                s->pv[w] = s->pv[i]; s->nv[w] = s->nv[i];
                s->pw[w] = s->pw[i]; s->nw[w] = s->nw[i];
            }
            w++;
        }
    }
    s->rank = w;

    int merged = 1;
    while (merged) {
        merged = 0;
        const int R = s->rank;
        uint64_t ku[FGT_MAX_R], kv[FGT_MAX_R], kw[FGT_MAX_R];
        int8_t su[FGT_MAX_R], sv[FGT_MAX_R], sw[FGT_MAX_R];
        for (int i = 0; i < R; ++i) {
            su[i] = (int8_t)vz_canon(s->pu[i], s->nu[i], &ku[i]);
            sv[i] = (int8_t)vz_canon(s->pv[i], s->nv[i], &kv[i]);
            sw[i] = (int8_t)vz_canon(s->pw[i], s->nw[i], &kw[i]);
        }
        for (int i = 0; i < R && !merged; ++i) {
            for (int j = i + 1; j < R; ++j) {
                int eu = (ku[i] == ku[j]), ev = (kv[i] == kv[j]), ew = (kw[i] == kw[j]);
                uint32_t rp, rn;
                if (eu && ev) {
                    int rel = (int)su[i] * (int)su[j] * (int)sv[i] * (int)sv[j];
                    if (vz_add(s->pw[i], s->nw[i], s->pw[j], s->nw[j], rel, &rp, &rn)) {
                        szt_drop(s, j);
                        if ((rp | rn) == 0U) szt_drop(s, i);
                        else { s->pw[i] = rp; s->nw[i] = rn; }
                        merged = 1; break;
                    }
                } else if (eu && ew) {
                    int rel = (int)su[i] * (int)su[j] * (int)sw[i] * (int)sw[j];
                    if (vz_add(s->pv[i], s->nv[i], s->pv[j], s->nv[j], rel, &rp, &rn)) {
                        szt_drop(s, j);
                        if ((rp | rn) == 0U) szt_drop(s, i);
                        else { s->pv[i] = rp; s->nv[i] = rn; }
                        merged = 1; break;
                    }
                } else if (ev && ew) {
                    int rel = (int)sv[i] * (int)sv[j] * (int)sw[i] * (int)sw[j];
                    if (vz_add(s->pu[i], s->nu[i], s->pu[j], s->nu[j], rel, &rp, &rn)) {
                        szt_drop(s, j);
                        if ((rp | rn) == 0U) szt_drop(s, i);
                        else { s->pu[i] = rp; s->nu[i] = rn; }
                        merged = 1; break;
                    }
                }
            }
        }
    }
    return init_r - s->rank;
}

static int szt_collect_flips(const SchemeZT *s, ZTFlip *out, int allow_zero) {
    const int R = s->rank;
    uint8_t nnz_v[3][FGT_MAX_R];
    for (int m = 0; m < 3; ++m) {
        const uint32_t *Pm = szt_cp(s, m), *Nm = szt_cn(s, m);
        for (int r = 0; r < R; ++r) nnz_v[m][r] = (uint8_t)popc32(Pm[r] | Nm[r]);
    }
    int n_flips = 0;
    uint64_t ht_keys[FGT_HT_CAP];
    int8_t ht_head[FGT_HT_CAP];
    int8_t next_in[FGT_MAX_R];
    int8_t row_sign[FGT_MAX_R];
    uint8_t multi_slots[FGT_MAX_R];

    for (int m = 0; m < 3; ++m) {
        const uint32_t *Pm = szt_cp(s, m), *Nm = szt_cn(s, m);
        memset(ht_keys, 0, sizeof(ht_keys));
        int n_multi = 0;

        for (int r = 0; r < R; ++r) {
            uint64_t key;
            int sg = vz_canon(Pm[r], Nm[r], &key);
            row_sign[r] = (int8_t)sg;
            if (sg == 0) continue;
            uint32_t slot = hash64_32(key) & (FGT_HT_CAP - 1U);
            while (1) {
                uint64_t k = ht_keys[slot];
                if (k == 0ULL) {
                    ht_keys[slot] = key; ht_head[slot] = (int8_t)r; next_in[r] = -1; break;
                }
                if (k == key) {
                    int prev = ht_head[slot];
                    if (next_in[prev] == -1) multi_slots[n_multi++] = (uint8_t)slot;
                    next_in[r] = (int8_t)prev; ht_head[slot] = (int8_t)r; break;
                }
                slot = (slot + 1U) & (FGT_HT_CAP - 1U);
            }
        }
        if (n_multi == 0) continue;

        int m1 = (m + 1) % 3, m2 = (m + 2) % 3;
        const uint32_t *P1 = szt_cp(s, m1), *N1 = szt_cn(s, m1);
        const uint32_t *P2 = szt_cp(s, m2), *N2 = szt_cn(s, m2);
        const uint8_t *W1 = nnz_v[m1], *W2 = nnz_v[m2];

        for (int ms = 0; ms < n_multi; ++ms) {
            uint8_t grp[FGT_MAX_R];
            int glen = 0;
            for (int cur = ht_head[multi_slots[ms]]; cur >= 0; cur = next_in[cur]) grp[glen++] = (uint8_t)cur;
            for (int a = 0; a < glen; ++a) {
                int i = grp[a], si = row_sign[i];
                uint32_t p1i = P1[i], n1i = N1[i], p2i = P2[i], n2i = N2[i];
                int w1i = W1[i], w2i = W2[i];
                for (int b = a + 1; b < glen; ++b) {
                    int j = grp[b], rel = si * (int)row_sign[j];
                    uint32_t p1j = P1[j], n1j = N1[j], p2j = P2[j], n2j = N2[j];
                    int w1j = W1[j], w2j = W2[j];
                    uint32_t rp1, rn1, rp2, rn2;
                    for (int c = -1; c <= 1; c += 2) {
                        if (vz_add(p1i, n1i, p1j, n1j, c, &rp1, &rn1)) {
                            uint32_t nz1 = rp1 | rn1;
                            if ((nz1 || allow_zero) && vz_add(p2j, n2j, p2i, n2i, -c * rel, &rp2, &rn2)) {
                                uint32_t nz2 = rp2 | rn2;
                                if ((nz2 || allow_zero) && n_flips < FGT_MAX_FLIPS) {
                                    ZTFlip *f = &out[n_flips++];
                                    f->m1 = (uint8_t)m1; f->idx1 = (uint8_t)i;
                                    f->m2 = (uint8_t)m2; f->idx2 = (uint8_t)j;
                                    f->np1 = rp1; f->nn1 = rn1; f->np2 = rp2; f->nn2 = rn2;
                                    f->delta_nnz = (int16_t)(popc32(nz1) - w1i + popc32(nz2) - w2j);
                                    f->causes_zero = (uint8_t)(!nz1 || !nz2);
                                }
                            }
                        }
                        if (vz_add(p2i, n2i, p2j, n2j, c, &rp2, &rn2)) {
                            uint32_t nz2 = rp2 | rn2;
                            if ((nz2 || allow_zero) && vz_add(p1j, n1j, p1i, n1i, -c * rel, &rp1, &rn1)) {
                                uint32_t nz1 = rp1 | rn1;
                                if ((nz1 || allow_zero) && n_flips < FGT_MAX_FLIPS) {
                                    ZTFlip *f = &out[n_flips++];
                                    f->m1 = (uint8_t)m2; f->idx1 = (uint8_t)i;
                                    f->m2 = (uint8_t)m1; f->idx2 = (uint8_t)j;
                                    f->np1 = rp2; f->nn1 = rn2; f->np2 = rp1; f->nn2 = rn1;
                                    f->delta_nnz = (int16_t)(popc32(nz2) - w2i + popc32(nz1) - w1j);
                                    f->causes_zero = (uint8_t)(!nz1 || !nz2);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return n_flips;
}

static inline void szt_apply_flip(SchemeZT *s, const ZTFlip *f) {
    szt_p(s, f->m1)[f->idx1] = f->np1; szt_n(s, f->m1)[f->idx1] = f->nn1;
    szt_p(s, f->m2)[f->idx2] = f->np2; szt_n(s, f->m2)[f->idx2] = f->nn2;
}

static int szt_flip_reduces(const SchemeZT *s, const ZTFlip *f) {
    if (f->causes_zero) return 1;
    const int R = s->rank;
    int idx[2] = { f->idx1, f->idx2 };
    uint32_t up[2], un[2], vp[2], vn[2], wp[2], wn[2];
    for (int t = 0; t < 2; ++t) {
        int id = idx[t];
        up[t] = s->pu[id]; un[t] = s->nu[id];
        vp[t] = s->pv[id]; vn[t] = s->nv[id];
        wp[t] = s->pw[id]; wn[t] = s->nw[id];
    }
    if (f->m1 == 0) { up[0] = f->np1; un[0] = f->nn1; }
    else if (f->m1 == 1) { vp[0] = f->np1; vn[0] = f->nn1; }
    else { wp[0] = f->np1; wn[0] = f->nn1; }
    if (f->m2 == 0) { up[1] = f->np2; un[1] = f->nn2; }
    else if (f->m2 == 1) { vp[1] = f->np2; vn[1] = f->nn2; }
    else { wp[1] = f->np2; wn[1] = f->nn2; }

    uint64_t ku[2], kv[2], kw[2];
    int su[2], sv[2], sw[2];
    for (int t = 0; t < 2; ++t) {
        su[t] = vz_canon(up[t], un[t], &ku[t]);
        sv[t] = vz_canon(vp[t], vn[t], &kv[t]);
        sw[t] = vz_canon(wp[t], wn[t], &kw[t]);
    }
    uint32_t tp, tn;
    for (int k = 0; k < R; ++k) {
        if (k == idx[0] || k == idx[1]) continue;
        uint64_t kku, kkv, kkw;
        int ksu = vz_canon(s->pu[k], s->nu[k], &kku);
        int ksv = vz_canon(s->pv[k], s->nv[k], &kkv);
        int ksw = vz_canon(s->pw[k], s->nw[k], &kkw);
        for (int t = 0; t < 2; ++t) {
            int eu = (ku[t] == kku), ev = (kv[t] == kkv), ew = (kw[t] == kkw);
            if (eu && ev && vz_add(wp[t], wn[t], s->pw[k], s->nw[k], su[t] * ksu * sv[t] * ksv, &tp, &tn)) return 1;
            if (eu && ew && vz_add(vp[t], vn[t], s->pv[k], s->nv[k], su[t] * ksu * sw[t] * ksw, &tp, &tn)) return 1;
            if (ev && ew && vz_add(up[t], un[t], s->pu[k], s->nu[k], sv[t] * ksv * sw[t] * ksw, &tp, &tn)) return 1;
        }
    }
    return 0;
}

static int szt_apply_plus(SchemeZT *s, uint64_t *rng) {
    const int R = s->rank;
    if (R < 2 || R + 1 >= FGT_MAX_R) return 0;

    uint64_t keys[3][FGT_MAX_R];
    for (int m = 0; m < 3; ++m) {
        const uint32_t *Pm = szt_cp(s, m), *Nm = szt_cn(s, m);
        for (int r = 0; r < R; ++r) vz_canon(Pm[r], Nm[r], &keys[m][r]);
    }

    int fb_ok = 0, fb_i = 0, fb_j = 1, fb_mA = 0, fb_mB = 1, fb_mC = 2;
    uint32_t fb_bp = 0, fb_bn = 0, fb_cp = 0, fb_cn = 0, fb_ap = 0, fb_an = 0;

    for (int att = 0; att < 180; ++att) {
        int i = (int)(sm64_next(rng) % (uint64_t)R);
        int j = (int)(sm64_next(rng) % (uint64_t)(R - 1));
        if (j >= i) j++;
        int p_idx = (int)(sm64_next(rng) % 6ULL);
        int mA = FGT_PERMS[p_idx][0], mB = FGT_PERMS[p_idx][1], mC = FGT_PERMS[p_idx][2];
        int sgn_s = (sm64_next(rng) & 1ULL) ? 1 : -1;
        int sgn_t = (sm64_next(rng) & 1ULL) ? 1 : -1;

        uint32_t *PA = szt_p(s, mA), *NA = szt_n(s, mA);
        uint32_t *PB = szt_p(s, mB), *NB = szt_n(s, mB);
        uint32_t *PC = szt_p(s, mC), *NC = szt_n(s, mC);

        uint32_t bp, bn, cp, cn, ap, an;
        if (!vz_add(PB[i], NB[i], PB[j], NB[j], sgn_s, &bp, &bn) || !(bp | bn)) continue;
        if (!vz_add(PC[j], NC[j], PC[i], NC[i], sgn_t, &cp, &cn) || !(cp | cn)) continue;
        uint32_t mp = (sgn_s < 0) ? PA[i] : NA[i];
        uint32_t mn = (sgn_s < 0) ? NA[i] : PA[i];
        if (!vz_add(mp, mn, PA[j], NA[j], -sgn_t, &ap, &an) || !(ap | an)) continue;

        uint64_t kb, kc, ka;
        vz_canon(bp, bn, &kb); vz_canon(cp, cn, &kc); vz_canon(ap, an, &ka);
        int hit = 0;
        for (int k = 0; k < R; ++k) {
            if (k == i || k == j) continue;
            if (keys[mB][k] == kb || keys[mC][k] == kc || keys[mA][k] == ka) { hit = 1; break; }
        }
        if (hit) {
            uint32_t bjp = PB[j], bjn = NB[j], cip = PC[i], cin = NC[i];
            PB[i] = bp; NB[i] = bn; PC[j] = cp; NC[j] = cn;
            PA[R] = ap; NA[R] = an; PB[R] = bjp; NB[R] = bjn; PC[R] = cip; NC[R] = cin;
            s->rank = R + 1;
            return 1;
        }
        if (!fb_ok) {
            fb_ok = 1; fb_i = i; fb_j = j; fb_mA = mA; fb_mB = mB; fb_mC = mC;
            fb_bp = bp; fb_bn = bn; fb_cp = cp; fb_cn = cn; fb_ap = ap; fb_an = an;
        }
    }
    if (fb_ok) {
        uint32_t *PA = szt_p(s, fb_mA), *NA = szt_n(s, fb_mA);
        uint32_t *PB = szt_p(s, fb_mB), *NB = szt_n(s, fb_mB);
        uint32_t *PC = szt_p(s, fb_mC), *NC = szt_n(s, fb_mC);
        uint32_t bjp = PB[fb_j], bjn = NB[fb_j], cip = PC[fb_i], cin = NC[fb_i];
        PB[fb_i] = fb_bp; NB[fb_i] = fb_bn; PC[fb_j] = fb_cp; NC[fb_j] = fb_cn;
        PA[R] = fb_ap; NA[R] = fb_an; PB[R] = bjp; NB[R] = bjn; PC[R] = cip; NC[R] = cin;
        s->rank = R + 1;
        return 1;
    }
    return 0;
}

static void szt_greedy_polish(SchemeZT *s, ZTFlip *buf) {
    for (int it = 0; it < 300; ++it) {
        int nf = szt_collect_flips(s, buf, 0);
        if (nf == 0) break;
        int best_k = 0;
        for (int k = 1; k < nf; ++k) {
            if (buf[k].delta_nnz < buf[best_k].delta_nnz) best_k = k;
        }
        if (buf[best_k].delta_nnz >= 0) break;
        szt_apply_flip(s, &buf[best_k]);
    }
}

void fgzt_tunnel_rank_search(
    int init_rank,
    const uint32_t *init_pu, const uint32_t *init_nu,
    const uint32_t *init_pv, const uint32_t *init_nv,
    const uint32_t *init_pw, const uint32_t *init_nw,
    int max_steps,
    int target_rank,
    int allow_plus,
    int restart_patience,
    double plus_prob,
    double two_plus_prob,
    int max_plus_overhead,
    int scan_interval,
    int plus_cooldown,
    int sparsity_tournament,
    uint64_t seed,
    uint32_t *out_pu, uint32_t *out_nu,
    uint32_t *out_pv, uint32_t *out_nv,
    uint32_t *out_pw, uint32_t *out_nw,
    FGTResult *res
) {
    uint64_t rng = seed ? seed : 0x94d049bb133111ebULL;
    SchemeZT cur;
    cur.rank = init_rank;
    for (int i = 0; i < init_rank; ++i) {
        cur.pu[i] = init_pu[i]; cur.nu[i] = init_nu[i];
        cur.pv[i] = init_pv[i]; cur.nv[i] = init_nv[i];
        cur.pw[i] = init_pw[i]; cur.nw[i] = init_nw[i];
    }
    szt_reduce(&cur);

    SchemeZT best = cur;
    int best_rank = cur.rank, best_nnz = szt_nnz(&cur), best_step = 0;

    SchemeZT pool[FGT_POOL_CAP];
    uint64_t pool_h[FGT_POOL_CAP];
    int pool_len = 1;
    pool[0] = cur; pool_h[0] = szt_hash(&cur);

    ZTFlip *flips = (ZTFlip *)malloc(sizeof(ZTFlip) * FGT_MAX_FLIPS);
    if (!flips) return;

    int steps_done = 0, flips_applied = 0, plus_applied = 0;
    int two_plus_bursts = 0, reductions_found = 0;
    int since_improve = 0, cooldown = 0;

    if (scan_interval < 1) scan_interval = 2;
    if (restart_patience < 100) restart_patience = 1200;
    if (sparsity_tournament < 1) sparsity_tournament = 1;
    if (sparsity_tournament > 6) sparsity_tournament = 6;

    for (int step = 0; step < max_steps; ++step) {
        if (best_rank <= target_rank) break;
        steps_done++;

        int nf = szt_collect_flips(&cur, flips, 1);
        if (nf == 0) {
            if (allow_plus && cur.rank < best_rank + max_plus_overhead) {
                int np = (max_plus_overhead >= 2 && rng01(&rng) < two_plus_prob) ? 2 : 1;
                int ok = 0;
                for (int pp = 0; pp < np; ++pp) {
                    if (cur.rank < best_rank + max_plus_overhead && szt_apply_plus(&cur, &rng)) {
                        plus_applied++; ok++;
                    }
                }
                if (ok > 0) {
                    if (ok >= 2) two_plus_bursts++;
                    cooldown = plus_cooldown;
                    since_improve = 0;
                    continue;
                }
            }
            cur = pool[sm64_next(&rng) % (uint64_t)pool_len];
            since_improve = 0;
            cooldown = 0;
            continue;
        }

        int did_reduce = 0;
        if (cooldown <= 0 && (step % scan_interval) == 0) {
            int start_k = (int)(sm64_next(&rng) % (uint64_t)nf);
            int limit = (nf < 200) ? nf : 200;
            for (int off = 0; off < limit; ++off) {
                int k = (start_k + off) % nf;
                if (szt_flip_reduces(&cur, &flips[k])) {
                    szt_apply_flip(&cur, &flips[k]);
                    int drop = szt_reduce(&cur);
                    flips_applied++;
                    if (drop > 0) { reductions_found += drop; did_reduce = 1; break; }
                }
            }
        } else if (cooldown > 0) {
            cooldown--;
        }

        if (!did_reduce) {
            int pick = -1, pick_dn = 999999;
            for (int t = 0; t < sparsity_tournament; ++t) {
                int k = (int)(sm64_next(&rng) % (uint64_t)nf);
                if (cooldown > 0 && flips[k].causes_zero) continue;
                if (pick < 0 || flips[k].delta_nnz < pick_dn) {
                    pick = k; pick_dn = flips[k].delta_nnz;
                }
            }
            if (pick < 0) pick = (int)(sm64_next(&rng) % (uint64_t)nf);
            szt_apply_flip(&cur, &flips[pick]);
            flips_applied++;
            if (flips[pick].causes_zero) {
                int drop = szt_reduce(&cur);
                if (drop > 0) reductions_found += drop;
            }
        }

        if (cur.rank < best_rank) {
            best = cur; best_rank = cur.rank; best_nnz = szt_nnz(&cur); best_step = step + 1;
            pool_len = 1; pool[0] = cur; pool_h[0] = szt_hash(&cur);
            since_improve = 0; cooldown = 0;
        } else if (cur.rank == best_rank) {
            int nn = szt_nnz(&cur);
            if (nn < best_nnz) { best = cur; best_nnz = nn; best_step = step + 1; }
            if ((sm64_next(&rng) & 31ULL) == 0ULL) {
                uint64_t h = szt_hash(&cur);
                int dup = 0;
                for (int p = 0; p < pool_len; ++p) if (pool_h[p] == h) { dup = 1; break; }
                if (!dup) {
                    if (pool_len < FGT_POOL_CAP) { pool[pool_len] = cur; pool_h[pool_len] = h; pool_len++; }
                    else { int rep = (int)(sm64_next(&rng) % (uint64_t)FGT_POOL_CAP); pool[rep] = cur; pool_h[rep] = h; }
                }
            }
            since_improve++;
        } else {
            since_improve++;
        }

        if (since_improve >= restart_patience) {
            since_improve = 0;
            cur = pool[sm64_next(&rng) % (uint64_t)pool_len];
            cooldown = 0;
            if (allow_plus && rng01(&rng) < plus_prob) {
                int np = (max_plus_overhead >= 2 && rng01(&rng) < two_plus_prob) ? 2 : 1;
                int applied = 0;
                for (int pp = 0; pp < np; ++pp) {
                    if (cur.rank < best_rank + max_plus_overhead && szt_apply_plus(&cur, &rng)) {
                        plus_applied++; applied++;
                    }
                }
                if (applied >= 2) two_plus_bursts++;
                if (applied > 0) cooldown = plus_cooldown;
            }
        }
    }

    int final_deg = szt_collect_flips(&best, flips, 0);
    for (int i = 0; i < best.rank; ++i) {
        out_pu[i] = best.pu[i]; out_nu[i] = best.nu[i];
        out_pv[i] = best.pv[i]; out_nv[i] = best.nv[i];
        out_pw[i] = best.pw[i]; out_nw[i] = best.nw[i];
    }
    res->initial_rank = init_rank;
    res->best_rank = best.rank;
    res->best_rank_step = best_step;
    res->best_nnz = szt_nnz(&best);
    res->steps_executed = steps_done;
    res->flips_applied = flips_applied;
    res->plus_applied = plus_applied;
    res->two_plus_bursts = two_plus_bursts;
    res->reductions_found = reductions_found;
    res->final_deg_collinear = final_deg;

    free(flips);
}

/* Dedicated 2-Plus Basin-Jumping Sparsity Tunnel Engine for Exact-Z {-1,0,+1} (H-327).
 * Repeatedly launches (1-plus or 2-plus) -> cooldown mix -> aggressive reduce back to <= target_rank
 * -> SA + greedy polish, tracking an elite diverse pool of connected rank-R witnesses! */
void fgzt_tunnel_sparsity(
    int init_rank,
    const uint32_t *init_pu, const uint32_t *init_nu,
    const uint32_t *init_pv, const uint32_t *init_nv,
    const uint32_t *init_pw, const uint32_t *init_nw,
    int n_tunnels,
    int mix_steps,
    int reduce_budget,
    int sa_polish_steps,
    double two_plus_prob,
    uint64_t seed,
    uint32_t *out_pu, uint32_t *out_nu,
    uint32_t *out_pv, uint32_t *out_nv,
    uint32_t *out_pw, uint32_t *out_nw,
    FGTResult *res
) {
    uint64_t rng = seed ? seed : 0x517cc1b727220a95ULL;
    SchemeZT cur;
    cur.rank = init_rank;
    for (int i = 0; i < init_rank; ++i) {
        cur.pu[i] = init_pu[i]; cur.nu[i] = init_nu[i];
        cur.pv[i] = init_pv[i]; cur.nv[i] = init_nv[i];
        cur.pw[i] = init_pw[i]; cur.nw[i] = init_nw[i];
    }
    szt_reduce(&cur);

    ZTFlip *flips = (ZTFlip *)malloc(sizeof(ZTFlip) * FGT_MAX_FLIPS);
    if (!flips) return;

    szt_greedy_polish(&cur, flips);
    SchemeZT best = cur;
    int best_rank = cur.rank;
    int best_nnz = szt_nnz(&cur);
    int best_step = 0;

    SchemeZT pool[FGT_POOL_CAP];
    uint64_t pool_h[FGT_POOL_CAP];
    int pool_nnz[FGT_POOL_CAP];
    int pool_len = 1;
    pool[0] = cur; pool_h[0] = szt_hash(&cur); pool_nnz[0] = best_nnz;

    int steps_done = 0, flips_applied = 0, plus_applied = 0;
    int two_plus_bursts = 0, reductions_found = 0;

    for (int tun = 0; tun < n_tunnels; ++tun) {
        /* Pick an elite scheme (biased toward lowest nnz) */
        int pidx = (int)(sm64_next(&rng) % (uint64_t)pool_len);
        if (pool_len >= 2 && (sm64_next(&rng) & 1ULL)) {
            int alt = (int)(sm64_next(&rng) % (uint64_t)pool_len);
            if (pool_nnz[alt] < pool_nnz[pidx]) pidx = alt;
        }
        cur = pool[pidx];
        int target_r = best_rank;

        /* Apply 1-plus or 2-plus tunnel burst */
        int np = (rng01(&rng) < two_plus_prob) ? 2 : 1;
        int ok = 0;
        for (int pp = 0; pp < np; ++pp) {
            if (szt_apply_plus(&cur, &rng)) { plus_applied++; ok++; }
        }
        if (ok >= 2) two_plus_bursts++;
        if (ok == 0) continue;

        /* Phase 1: Cooldown mixing (avoid immediate trivial zeroing) */
        for (int ms = 0; ms < mix_steps; ++ms) {
            steps_done++;
            int nf = szt_collect_flips(&cur, flips, 0);
            if (nf == 0) break;
            int pick = (int)(sm64_next(&rng) % (uint64_t)nf);
            if (nf >= 2 && (sm64_next(&rng) & 1ULL)) {
                int alt = (int)(sm64_next(&rng) % (uint64_t)nf);
                if (flips[alt].delta_nnz < flips[pick].delta_nnz) pick = alt;
            }
            szt_apply_flip(&cur, &flips[pick]);
            flips_applied++;
        }

        /* Phase 2: Reduce back to <= target_r */
        for (int rs = 0; rs < reduce_budget && cur.rank > target_r; ++rs) {
            steps_done++;
            int nf = szt_collect_flips(&cur, flips, 1);
            if (nf == 0) break;
            int reduced = 0;
            int start_k = (int)(sm64_next(&rng) % (uint64_t)nf);
            int lim = (nf < 200) ? nf : 200;
            for (int off = 0; off < lim; ++off) {
                int k = (start_k + off) % nf;
                if (szt_flip_reduces(&cur, &flips[k])) {
                    szt_apply_flip(&cur, &flips[k]);
                    int drop = szt_reduce(&cur);
                    flips_applied++;
                    if (drop > 0) { reductions_found += drop; reduced = 1; break; }
                }
            }
            if (!reduced) {
                int pick = (int)(sm64_next(&rng) % (uint64_t)nf);
                if (nf >= 2) {
                    int alt = (int)(sm64_next(&rng) % (uint64_t)nf);
                    if (flips[alt].delta_nnz < flips[pick].delta_nnz) pick = alt;
                }
                szt_apply_flip(&cur, &flips[pick]);
                flips_applied++;
                if (flips[pick].causes_zero) {
                    int drop = szt_reduce(&cur);
                    if (drop > 0) reductions_found += drop;
                }
            }
        }

        if (cur.rank <= target_r) {
            /* Phase 3: Short simulated annealing + greedy polish inside new basin */
            int c_nnz = szt_nnz(&cur);
            SchemeZT local_best = cur;
            int local_best_nnz = c_nnz;
            for (int sa = 0; sa < sa_polish_steps; ++sa) {
                steps_done++;
                int nf = szt_collect_flips(&cur, flips, 1);
                if (nf == 0) break;
                int red_idx = -1;
                for (int k = 0; k < nf; ++k) if (flips[k].causes_zero) { red_idx = k; break; }
                if (red_idx >= 0) {
                    szt_apply_flip(&cur, &flips[red_idx]);
                    int drop = szt_reduce(&cur);
                    flips_applied++;
                    if (drop > 0) { reductions_found += drop; c_nnz = szt_nnz(&cur); break; }
                }
                double frac = (double)sa / (double)(sa_polish_steps > 0 ? sa_polish_steps : 1);
                double temp = 2.0 * exp(-4.0 * frac);
                int pick;
                if (rng01(&rng) < 0.35) {
                    pick = 0;
                    for (int k = 1; k < nf; ++k) if (flips[k].delta_nnz < flips[pick].delta_nnz) pick = k;
                } else {
                    pick = (int)(sm64_next(&rng) % (uint64_t)nf);
                }
                int dn = (int)flips[pick].delta_nnz;
                if (dn <= 0 || rng01(&rng) < exp(-(double)dn / temp)) {
                    szt_apply_flip(&cur, &flips[pick]);
                    c_nnz += dn;
                    flips_applied++;
                    if (c_nnz < local_best_nnz) {
                        local_best = cur; local_best_nnz = c_nnz;
                    }
                }
            }
            cur = local_best;
            szt_greedy_polish(&cur, flips);
            int final_nnz = szt_nnz(&cur);
            int deg = szt_collect_flips(&cur, flips, 0);

            if (cur.rank < best_rank || (cur.rank == best_rank && final_nnz < best_nnz)) {
                best = cur; best_rank = cur.rank; best_nnz = final_nnz; best_step = tun + 1;
            }
            if (cur.rank == best_rank && deg > 0) {
                uint64_t h = szt_hash(&cur);
                int dup = 0;
                for (int p = 0; p < pool_len; ++p) if (pool_h[p] == h) { dup = 1; break; }
                if (!dup) {
                    if (pool_len < FGT_POOL_CAP) {
                        pool[pool_len] = cur; pool_h[pool_len] = h; pool_nnz[pool_len] = final_nnz; pool_len++;
                    } else {
                        /* Replace worst-nnz slot in pool if better or with small probability */
                        int worst = 0;
                        for (int p = 1; p < pool_len; ++p) if (pool_nnz[p] > pool_nnz[worst]) worst = p;
                        if (final_nnz <= pool_nnz[worst] || (sm64_next(&rng) & 7ULL) == 0ULL) {
                            pool[worst] = cur; pool_h[worst] = h; pool_nnz[worst] = final_nnz;
                        }
                    }
                }
            }
        }
    }

    int b_deg = szt_collect_flips(&best, flips, 0);
    for (int i = 0; i < best.rank; ++i) {
        out_pu[i] = best.pu[i]; out_nu[i] = best.nu[i];
        out_pv[i] = best.pv[i]; out_nv[i] = best.nv[i];
        out_pw[i] = best.pw[i]; out_nw[i] = best.nw[i];
    }
    res->initial_rank = init_rank;
    res->best_rank = best.rank;
    res->best_rank_step = best_step;
    res->best_nnz = szt_nnz(&best);
    res->steps_executed = steps_done;
    res->flips_applied = flips_applied;
    res->plus_applied = plus_applied;
    res->two_plus_bursts = two_plus_bursts;
    res->reductions_found = reductions_found;
    res->final_deg_collinear = b_deg;

    free(flips);
}

/* ========================================================================= */
/* PART 3: BOUNDED-INTEGER EXACT-Z (|x| <= K, d <= 24, R <= 96) ENGINE       */
/* ========================================================================= */

typedef struct {
    int rank;
    int du, dv, dw;
    int ku, kv, kw;
    int16_t u[FGT_MAX_R][FGT_MAX_D];
    int16_t v[FGT_MAX_R][FGT_MAX_D];
    int16_t w[FGT_MAX_R][FGT_MAX_D];
} SchemeZK;

static int vzk_prim(const int16_t *v, int d, int16_t *prim, int *out_scale, uint64_t *out_hash) {
    int g = 0, lead_sign = 0;
    for (int k = 0; k < d; ++k) {
        if (v[k] != 0) {
            if (lead_sign == 0) lead_sign = (v[k] > 0) ? 1 : -1;
            g = (g == 0) ? iabs32(v[k]) : igcd(g, v[k]);
        }
    }
    if (g == 0) {
        *out_scale = 0;
        *out_hash = 0ULL;
        return 0;
    }
    int sc = lead_sign * g;
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int k = 0; k < d; ++k) {
        int16_t pv = (int16_t)(v[k] / sc);
        prim[k] = pv;
        h ^= (uint64_t)(uint16_t)pv + 0x9e3779b97f4a7c15ULL;
        h *= 0x100000001b3ULL;
    }
    if (h == 0ULL) h = 1ULL;
    *out_scale = sc;
    *out_hash = h;
    return 1;
}

static inline int vzk_eq(const int16_t *a, const int16_t *b, int d) {
    return memcmp(a, b, (size_t)d * sizeof(int16_t)) == 0;
}

static int vzk_lincomb(const int16_t *a, int ca, const int16_t *b, int cb, int d, int maxk, int16_t *out, int *out_nz) {
    int nz = 0;
    for (int k = 0; k < d; ++k) {
        int val = ca * (int)a[k] + cb * (int)b[k];
        if (val > maxk || val < -maxk) return 0;
        out[k] = (int16_t)val;
        if (val != 0) nz++;
    }
    *out_nz = nz;
    return 1;
}

static int vzk_nnz(const int16_t *a, int d) {
    int nz = 0;
    for (int k = 0; k < d; ++k) if (a[k] != 0) nz++;
    return nz;
}

static int szk_nnz(const SchemeZK *s) {
    int tot = 0;
    for (int i = 0; i < s->rank; ++i) {
        tot += vzk_nnz(s->u[i], s->du) + vzk_nnz(s->v[i], s->dv) + vzk_nnz(s->w[i], s->dw);
    }
    return tot;
}

static void szk_drop(SchemeZK *s, int idx) {
    int last = s->rank - 1;
    if (idx != last) {
        memcpy(s->u[idx], s->u[last], (size_t)s->du * sizeof(int16_t));
        memcpy(s->v[idx], s->v[last], (size_t)s->dv * sizeof(int16_t));
        memcpy(s->w[idx], s->w[last], (size_t)s->dw * sizeof(int16_t));
    }
    s->rank = last;
}

/* Try to merge two terms sharing collinear vectors in two modes while respecting bounds (ku, kv, kw). */
static int szk_try_merge_pair(
    const int16_t *pa, int da, int ka,
    const int16_t *pb, int db, int kb,
    const int16_t *ci, int scale_i,
    const int16_t *cj, int scale_j, int dc, int kc,
    int16_t *out_a, int16_t *out_b, int16_t *out_c, int *is_zero
) {
    int sum[FGT_MAX_D];
    int g = 0, nz = 0;
    for (int k = 0; k < dc; ++k) {
        int val = scale_i * (int)ci[k] + scale_j * (int)cj[k];
        sum[k] = val;
        if (val != 0) {
            nz++;
            g = (g == 0) ? iabs32(val) : igcd(g, val);
        }
    }
    if (nz == 0) { *is_zero = 1; return 1; }
    *is_zero = 0;

    int max_a = 0, max_b = 0, max_s = 0;
    for (int k = 0; k < da; ++k) if (iabs32(pa[k]) > max_a) max_a = iabs32(pa[k]);
    for (int k = 0; k < db; ++k) if (iabs32(pb[k]) > max_b) max_b = iabs32(pb[k]);
    for (int k = 0; k < dc; ++k) if (iabs32(sum[k]) > max_s) max_s = iabs32(sum[k]);

    /* Try factoring g = fa * fb * fc so fa*max_a <= ka, fb*max_b <= kb, max_s / (fa*fb) <= kc */
    for (int fa = 1; fa <= g; ++fa) {
        if (g % fa != 0) continue;
        if (fa * max_a > ka) break;
        int g2 = g / fa;
        for (int fb = 1; fb <= g2; ++fb) {
            if (g2 % fb != 0) continue;
            if (fb * max_b > kb) break;
            int div_c = fa * fb;
            if (max_s / div_c <= kc) {
                for (int k = 0; k < da; ++k) out_a[k] = (int16_t)(pa[k] * fa);
                for (int k = 0; k < db; ++k) out_b[k] = (int16_t)(pb[k] * fb);
                for (int k = 0; k < dc; ++k) out_c[k] = (int16_t)(sum[k] / div_c);
                return 1;
            }
        }
    }
    return 0;
}

static int szk_reduce(SchemeZK *s) {
    int init_r = s->rank;
    int w = 0;
    for (int i = 0; i < s->rank; ++i) {
        if (vzk_nnz(s->u[i], s->du) && vzk_nnz(s->v[i], s->dv) && vzk_nnz(s->w[i], s->dw)) {
            if (w != i) {
                memcpy(s->u[w], s->u[i], (size_t)s->du * sizeof(int16_t));
                memcpy(s->v[w], s->v[i], (size_t)s->dv * sizeof(int16_t));
                memcpy(s->w[w], s->w[i], (size_t)s->dw * sizeof(int16_t));
            }
            w++;
        }
    }
    s->rank = w;

    int merged = 1;
    while (merged) {
        merged = 0;
        const int R = s->rank;
        int16_t pu[FGT_MAX_R][FGT_MAX_D], pv[FGT_MAX_R][FGT_MAX_D], pw[FGT_MAX_R][FGT_MAX_D];
        int su[FGT_MAX_R], sv[FGT_MAX_R], sw[FGT_MAX_R];
        uint64_t hu[FGT_MAX_R], hv[FGT_MAX_R], hw[FGT_MAX_R];
        for (int i = 0; i < R; ++i) {
            vzk_prim(s->u[i], s->du, pu[i], &su[i], &hu[i]);
            vzk_prim(s->v[i], s->dv, pv[i], &sv[i], &hv[i]);
            vzk_prim(s->w[i], s->dw, pw[i], &sw[i], &hw[i]);
        }
        int16_t oa[FGT_MAX_D], ob[FGT_MAX_D], oc[FGT_MAX_D];
        int is_z = 0;
        for (int i = 0; i < R && !merged; ++i) {
            for (int j = i + 1; j < R; ++j) {
                int eu = (hu[i] == hu[j]) && vzk_eq(pu[i], pu[j], s->du);
                int ev = (hv[i] == hv[j]) && vzk_eq(pv[i], pv[j], s->dv);
                int ew = (hw[i] == hw[j]) && vzk_eq(pw[i], pw[j], s->dw);
                if (eu && ev) {
                    if (szk_try_merge_pair(pu[i], s->du, s->ku, pv[i], s->dv, s->kv,
                                           s->w[i], su[i] * sv[i], s->w[j], su[j] * sv[j], s->dw, s->kw,
                                           oa, ob, oc, &is_z)) {
                        szk_drop(s, j);
                        if (is_z) szk_drop(s, i);
                        else {
                            memcpy(s->u[i], oa, (size_t)s->du * sizeof(int16_t));
                            memcpy(s->v[i], ob, (size_t)s->dv * sizeof(int16_t));
                            memcpy(s->w[i], oc, (size_t)s->dw * sizeof(int16_t));
                        }
                        merged = 1; break;
                    }
                } else if (eu && ew) {
                    if (szk_try_merge_pair(pu[i], s->du, s->ku, pw[i], s->dw, s->kw,
                                           s->v[i], su[i] * sw[i], s->v[j], su[j] * sw[j], s->dv, s->kv,
                                           oa, oc, ob, &is_z)) {
                        szk_drop(s, j);
                        if (is_z) szk_drop(s, i);
                        else {
                            memcpy(s->u[i], oa, (size_t)s->du * sizeof(int16_t));
                            memcpy(s->v[i], ob, (size_t)s->dv * sizeof(int16_t));
                            memcpy(s->w[i], oc, (size_t)s->dw * sizeof(int16_t));
                        }
                        merged = 1; break;
                    }
                } else if (ev && ew) {
                    if (szk_try_merge_pair(pv[i], s->dv, s->kv, pw[i], s->dw, s->kw,
                                           s->u[i], sv[i] * sw[i], s->u[j], sv[j] * sw[j], s->du, s->ku,
                                           ob, oc, oa, &is_z)) {
                        szk_drop(s, j);
                        if (is_z) szk_drop(s, i);
                        else {
                            memcpy(s->u[i], oa, (size_t)s->du * sizeof(int16_t));
                            memcpy(s->v[i], ob, (size_t)s->dv * sizeof(int16_t));
                            memcpy(s->w[i], oc, (size_t)s->dw * sizeof(int16_t));
                        }
                        merged = 1; break;
                    }
                }
            }
        }
    }
    return init_r - s->rank;
}

typedef struct {
    uint8_t mode;
    uint8_t i;
    uint8_t j;
    uint8_t orient; /* 0: update (m1[i], m2[j]), 1: update (m2[i], m1[j]) */
    int8_t c;       /* scalar shift in {-2, -1, +1, +2} */
    int8_t si;      /* reduced collinear scale s_i */
    int8_t sj;      /* reduced collinear scale s_j */
    int16_t delta_nnz;
    uint8_t causes_zero;
} ZKFlip;

static inline int16_t *szk_row(SchemeZK *s, int m, int idx) {
    return (m == 0) ? s->u[idx] : ((m == 1) ? s->v[idx] : s->w[idx]);
}
static inline const int16_t *szk_crow(const SchemeZK *s, int m, int idx) {
    return (m == 0) ? s->u[idx] : ((m == 1) ? s->v[idx] : s->w[idx]);
}
static inline int szk_dim(const SchemeZK *s, int m) {
    return (m == 0) ? s->du : ((m == 1) ? s->dv : s->dw);
}
static inline int szk_k(const SchemeZK *s, int m) {
    return (m == 0) ? s->ku : ((m == 1) ? s->kv : s->kw);
}

static int szk_collect_flips(const SchemeZK *s, ZKFlip *out, int allow_zero) {
    const int R = s->rank;
    int16_t prim[3][FGT_MAX_R][FGT_MAX_D];
    int sc[3][FGT_MAX_R];
    uint64_t hh[3][FGT_MAX_R];
    int nnz_v[3][FGT_MAX_R];

    for (int m = 0; m < 3; ++m) {
        int d = szk_dim(s, m);
        for (int r = 0; r < R; ++r) {
            const int16_t *row = szk_crow(s, m, r);
            vzk_prim(row, d, prim[m][r], &sc[m][r], &hh[m][r]);
            nnz_v[m][r] = vzk_nnz(row, d);
        }
    }

    int nf = 0;
    int16_t tmp1[FGT_MAX_D], tmp2[FGT_MAX_D];
    static const int c_vals[4] = { -1, 1, -2, 2 };

    for (int m = 0; m < 3; ++m) {
        int dm = szk_dim(s, m);
        int m1 = (m + 1) % 3, m2 = (m + 2) % 3;
        int d1 = szk_dim(s, m1), d2 = szk_dim(s, m2);
        int k1 = szk_k(s, m1), k2 = szk_k(s, m2);
        int max_c_idx = (k1 >= 2 || k2 >= 2) ? 4 : 2;

        for (int i = 0; i < R; ++i) {
            if (sc[m][i] == 0) continue;
            for (int j = i + 1; j < R; ++j) {
                if (hh[m][i] != hh[m][j]) continue;
                if (!vzk_eq(prim[m][i], prim[m][j], dm)) continue;

                int g = igcd(sc[m][i], sc[m][j]);
                int si = sc[m][i] / g;
                int sj = sc[m][j] / g;
                if (iabs32(si) > 16 || iabs32(sj) > 16) continue;

                const int16_t *r1i = szk_crow(s, m1, i), *r1j = szk_crow(s, m1, j);
                const int16_t *r2i = szk_crow(s, m2, i), *r2j = szk_crow(s, m2, j);

                for (int ci = 0; ci < max_c_idx; ++ci) {
                    int c = c_vals[ci];
                    int nz1 = 0, nz2 = 0;
                    if (vzk_lincomb(r1i, 1, r1j, c * sj, d1, k1, tmp1, &nz1) && (nz1 || allow_zero) &&
                        vzk_lincomb(r2j, 1, r2i, -c * si, d2, k2, tmp2, &nz2) && (nz2 || allow_zero)) {
                        if (nf < FGT_MAX_FLIPS) {
                            ZKFlip *f = &out[nf++];
                            f->mode = (uint8_t)m; f->i = (uint8_t)i; f->j = (uint8_t)j;
                            f->orient = 0; f->c = (int8_t)c; f->si = (int8_t)si; f->sj = (int8_t)sj;
                            f->delta_nnz = (int16_t)(nz1 - nnz_v[m1][i] + nz2 - nnz_v[m2][j]);
                            f->causes_zero = (uint8_t)(!nz1 || !nz2);
                        }
                    }
                    if (vzk_lincomb(r2i, 1, r2j, c * sj, d2, k2, tmp2, &nz2) && (nz2 || allow_zero) &&
                        vzk_lincomb(r1j, 1, r1i, -c * si, d1, k1, tmp1, &nz1) && (nz1 || allow_zero)) {
                        if (nf < FGT_MAX_FLIPS) {
                            ZKFlip *f = &out[nf++];
                            f->mode = (uint8_t)m; f->i = (uint8_t)i; f->j = (uint8_t)j;
                            f->orient = 1; f->c = (int8_t)c; f->si = (int8_t)si; f->sj = (int8_t)sj;
                            f->delta_nnz = (int16_t)(nz2 - nnz_v[m2][i] + nz1 - nnz_v[m1][j]);
                            f->causes_zero = (uint8_t)(!nz1 || !nz2);
                        }
                    }
                }
            }
        }
    }
    return nf;
}

static void szk_apply_flip(SchemeZK *s, const ZKFlip *f) {
    int m1 = (f->mode + 1) % 3, m2 = (f->mode + 2) % 3;
    int d1 = szk_dim(s, m1), d2 = szk_dim(s, m2);
    int16_t *r1i = szk_row(s, m1, f->i), *r1j = szk_row(s, m1, f->j);
    int16_t *r2i = szk_row(s, m2, f->i), *r2j = szk_row(s, m2, f->j);
    int c = f->c, si = f->si, sj = f->sj;
    if (f->orient == 0) {
        for (int k = 0; k < d1; ++k) r1i[k] = (int16_t)(r1i[k] + c * sj * r1j[k]);
        for (int k = 0; k < d2; ++k) r2j[k] = (int16_t)(r2j[k] - c * si * r2i[k]);
    } else {
        for (int k = 0; k < d2; ++k) r2i[k] = (int16_t)(r2i[k] + c * sj * r2j[k]);
        for (int k = 0; k < d1; ++k) r1j[k] = (int16_t)(r1j[k] - c * si * r1i[k]);
    }
}

/* Check whether applying flip f creates a mergeable pair or zero row! */
static int szk_flip_reduces(const SchemeZK *s, const ZKFlip *f) {
    if (f->causes_zero) return 1;
    SchemeZK tmp = *s;
    szk_apply_flip(&tmp, f);
    return szk_reduce(&tmp) > 0;
}

static int szk_apply_plus(SchemeZK *s, uint64_t *rng) {
    const int R = s->rank;
    if (R < 2 || R + 1 >= FGT_MAX_R) return 0;

    int16_t bn[FGT_MAX_D], cn[FGT_MAX_D], an[FGT_MAX_D];
    int nz_a = 0, nz_b = 0, nz_c = 0;

    for (int att = 0; att < 140; ++att) {
        int i = (int)(sm64_next(rng) % (uint64_t)R);
        int j = (int)(sm64_next(rng) % (uint64_t)(R - 1));
        if (j >= i) j++;
        int p_idx = (int)(sm64_next(rng) % 6ULL);
        int mA = FGT_PERMS[p_idx][0], mB = FGT_PERMS[p_idx][1], mC = FGT_PERMS[p_idx][2];
        int sgn_s = (sm64_next(rng) & 1ULL) ? 1 : -1;
        int sgn_t = (sm64_next(rng) & 1ULL) ? 1 : -1;

        int dA = szk_dim(s, mA), dB = szk_dim(s, mB), dC = szk_dim(s, mC);
        int kA = szk_k(s, mA), kB = szk_k(s, mB), kC = szk_k(s, mC);
        const int16_t *Ai = szk_crow(s, mA, i), *Aj = szk_crow(s, mA, j);
        const int16_t *Bi = szk_crow(s, mB, i), *Bj = szk_crow(s, mB, j);
        const int16_t *Ci = szk_crow(s, mC, i), *Cj = szk_crow(s, mC, j);

        if (!vzk_lincomb(Bi, 1, Bj, sgn_s, dB, kB, bn, &nz_b) || !nz_b) continue;
        if (!vzk_lincomb(Cj, 1, Ci, sgn_t, dC, kC, cn, &nz_c) || !nz_c) continue;
        if (!vzk_lincomb(Ai, -sgn_s, Aj, -sgn_t, dA, kA, an, &nz_a) || !nz_a) continue;

        int16_t bj_copy[FGT_MAX_D], ci_copy[FGT_MAX_D];
        memcpy(bj_copy, Bj, (size_t)dB * sizeof(int16_t));
        memcpy(ci_copy, Ci, (size_t)dC * sizeof(int16_t));

        memcpy(szk_row(s, mB, i), bn, (size_t)dB * sizeof(int16_t));
        memcpy(szk_row(s, mC, j), cn, (size_t)dC * sizeof(int16_t));
        memcpy(szk_row(s, mA, R), an, (size_t)dA * sizeof(int16_t));
        memcpy(szk_row(s, mB, R), bj_copy, (size_t)dB * sizeof(int16_t));
        memcpy(szk_row(s, mC, R), ci_copy, (size_t)dC * sizeof(int16_t));
        s->rank = R + 1;
        return 1;
    }
    return 0;
}

void fgzk_tunnel_search(
    int du, int dv, int dw, int init_rank,
    int max_ku, int max_kv, int max_kw,
    const int32_t *init_u, const int32_t *init_v, const int32_t *init_w,
    int max_steps,
    int target_rank,
    int allow_plus,
    int restart_patience,
    double plus_prob,
    double two_plus_prob,
    int max_plus_overhead,
    int scan_interval,
    int plus_cooldown,
    int sparsity_tournament,
    uint64_t seed,
    int32_t *out_u, int32_t *out_v, int32_t *out_w,
    FGTResult *res
) {
    uint64_t rng = seed ? seed : 0x7777777712345678ULL;
    SchemeZK cur;
    memset(&cur, 0, sizeof(cur));
    cur.rank = init_rank;
    cur.du = du; cur.dv = dv; cur.dw = dw;
    cur.ku = max_ku; cur.kv = max_kv; cur.kw = max_kw;
    for (int i = 0; i < init_rank; ++i) {
        for (int k = 0; k < du; ++k) cur.u[i][k] = (int16_t)init_u[i * du + k];
        for (int k = 0; k < dv; ++k) cur.v[i][k] = (int16_t)init_v[i * dv + k];
        for (int k = 0; k < dw; ++k) cur.w[i][k] = (int16_t)init_w[i * dw + k];
    }
    szk_reduce(&cur);

    SchemeZK best = cur;
    int best_rank = cur.rank, best_nnz = szk_nnz(&cur), best_step = 0;

    SchemeZK pool[16];
    int pool_len = 1;
    pool[0] = cur;

    ZKFlip *flips = (ZKFlip *)malloc(sizeof(ZKFlip) * FGT_MAX_FLIPS);
    if (!flips) return;

    int steps_done = 0, flips_applied = 0, plus_applied = 0;
    int two_plus_bursts = 0, reductions_found = 0;
    int since_improve = 0, cooldown = 0;

    if (scan_interval < 1) scan_interval = 3;
    if (restart_patience < 80) restart_patience = 800;
    if (sparsity_tournament < 1) sparsity_tournament = 1;
    if (sparsity_tournament > 5) sparsity_tournament = 5;

    for (int step = 0; step < max_steps; ++step) {
        if (best_rank <= target_rank) break;
        steps_done++;

        int nf = szk_collect_flips(&cur, flips, 1);
        if (nf == 0) {
            if (allow_plus && cur.rank < best_rank + max_plus_overhead) {
                int np = (max_plus_overhead >= 2 && rng01(&rng) < two_plus_prob) ? 2 : 1;
                int ok = 0;
                for (int pp = 0; pp < np; ++pp) {
                    if (cur.rank < best_rank + max_plus_overhead && szk_apply_plus(&cur, &rng)) {
                        plus_applied++; ok++;
                    }
                }
                if (ok > 0) {
                    if (ok >= 2) two_plus_bursts++;
                    cooldown = plus_cooldown;
                    since_improve = 0;
                    continue;
                }
            }
            cur = pool[sm64_next(&rng) % (uint64_t)pool_len];
            since_improve = 0; cooldown = 0;
            continue;
        }

        int did_reduce = 0;
        if (cooldown <= 0 && (step % scan_interval) == 0) {
            /* First check any zero-causing flips instantly */
            for (int k = 0; k < nf; ++k) {
                if (flips[k].causes_zero) {
                    szk_apply_flip(&cur, &flips[k]);
                    int drop = szk_reduce(&cur);
                    flips_applied++;
                    if (drop > 0) { reductions_found += drop; did_reduce = 1; break; }
                }
            }
            if (!did_reduce) {
                int start_k = (int)(sm64_next(&rng) % (uint64_t)nf);
                int lim = (nf < 48) ? nf : 48;
                for (int off = 0; off < lim; ++off) {
                    int k = (start_k + off) % nf;
                    if (szk_flip_reduces(&cur, &flips[k])) {
                        szk_apply_flip(&cur, &flips[k]);
                        int drop = szk_reduce(&cur);
                        flips_applied++;
                        if (drop > 0) { reductions_found += drop; did_reduce = 1; break; }
                    }
                }
            }
        } else if (cooldown > 0) {
            cooldown--;
        }

        if (!did_reduce) {
            int pick = -1, pick_dn = 999999;
            for (int t = 0; t < sparsity_tournament; ++t) {
                int k = (int)(sm64_next(&rng) % (uint64_t)nf);
                if (cooldown > 0 && flips[k].causes_zero) continue;
                if (pick < 0 || flips[k].delta_nnz < pick_dn) {
                    pick = k; pick_dn = flips[k].delta_nnz;
                }
            }
            if (pick < 0) pick = (int)(sm64_next(&rng) % (uint64_t)nf);
            szk_apply_flip(&cur, &flips[pick]);
            flips_applied++;
            if (flips[pick].causes_zero || (step & 7) == 0) {
                int drop = szk_reduce(&cur);
                if (drop > 0) reductions_found += drop;
            }
        }

        if (cur.rank < best_rank) {
            best = cur; best_rank = cur.rank; best_nnz = szk_nnz(&cur); best_step = step + 1;
            pool_len = 1; pool[0] = cur;
            since_improve = 0; cooldown = 0;
        } else if (cur.rank == best_rank) {
            int nn = szk_nnz(&cur);
            if (nn < best_nnz) { best = cur; best_nnz = nn; best_step = step + 1; }
            if (pool_len < 16 && (sm64_next(&rng) & 31ULL) == 0ULL) pool[pool_len++] = cur;
            else if ((sm64_next(&rng) & 63ULL) == 0ULL) pool[sm64_next(&rng) % (uint64_t)pool_len] = cur;
            since_improve++;
        } else {
            since_improve++;
        }

        if (since_improve >= restart_patience) {
            since_improve = 0;
            cur = pool[sm64_next(&rng) % (uint64_t)pool_len];
            cooldown = 0;
            if (allow_plus && rng01(&rng) < plus_prob) {
                int np = (max_plus_overhead >= 2 && rng01(&rng) < two_plus_prob) ? 2 : 1;
                int applied = 0;
                for (int pp = 0; pp < np; ++pp) {
                    if (cur.rank < best_rank + max_plus_overhead && szk_apply_plus(&cur, &rng)) {
                        plus_applied++; applied++;
                    }
                }
                if (applied >= 2) two_plus_bursts++;
                if (applied > 0) cooldown = plus_cooldown;
            }
        }
    }

    int final_deg = szk_collect_flips(&best, flips, 0);
    for (int i = 0; i < best.rank; ++i) {
        for (int k = 0; k < du; ++k) out_u[i * du + k] = best.u[i][k];
        for (int k = 0; k < dv; ++k) out_v[i * dv + k] = best.v[i][k];
        for (int k = 0; k < dw; ++k) out_w[i * dw + k] = best.w[i][k];
    }
    res->initial_rank = init_rank;
    res->best_rank = best.rank;
    res->best_rank_step = best_step;
    res->best_nnz = szk_nnz(&best);
    res->steps_executed = steps_done;
    res->flips_applied = flips_applied;
    res->plus_applied = plus_applied;
    res->two_plus_bursts = two_plus_bursts;
    res->reductions_found = reductions_found;
    res->final_deg_collinear = final_deg;

    free(flips);
}

/* ========================================================================= */
/* PART 4: FAST GF(p) 2-PLUS TUNNEL ENGINE (2 <= p <= 251, d <= 24, R <= 96) */
/* ========================================================================= */

typedef struct {
    int rank;
    int p;
    int du, dv, dw;
    uint8_t u[FGT_MAX_R][FGT_MAX_D];
    uint8_t v[FGT_MAX_R][FGT_MAX_D];
    uint8_t w[FGT_MAX_R][FGT_MAX_D];
    uint8_t c[FGT_MAX_R];
} SchemePT;

static uint8_t pt_mod_inv(int a, int p) {
    a %= p;
    if (a < 0) a += p;
    int res = 1, base = a, exp = p - 2;
    while (exp > 0) {
        if (exp & 1) res = (res * base) % p;
        base = (base * base) % p;
        exp >>= 1;
    }
    return (uint8_t)res;
}

static int vp_norm(uint8_t *vec, int d, int p, const uint8_t *inv_tbl) {
    for (int k = 0; k < d; ++k) {
        if (vec[k] != 0) {
            int lead = vec[k];
            if (lead != 1) {
                int inv = inv_tbl[lead];
                for (int q = k; q < d; ++q) vec[q] = (uint8_t)((vec[q] * inv) % p);
            }
            return lead;
        }
    }
    return 0;
}

static inline uint64_t vp_hash(const uint8_t *vec, int d) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int k = 0; k < d; ++k) {
        h ^= (uint64_t)vec[k];
        h *= 0x100000001b3ULL;
    }
    return h ? h : 1ULL;
}

static inline int vp_eq(const uint8_t *a, const uint8_t *b, int d) {
    return memcmp(a, b, (size_t)d) == 0;
}

static int spt_norm_term(SchemePT *s, int i, const uint8_t *inv_tbl) {
    if (s->c[i] == 0) return 0;
    int lu = vp_norm(s->u[i], s->du, s->p, inv_tbl);
    if (!lu) return 0;
    int lv = vp_norm(s->v[i], s->dv, s->p, inv_tbl);
    if (!lv) return 0;
    int lw = vp_norm(s->w[i], s->dw, s->p, inv_tbl);
    if (!lw) return 0;
    s->c[i] = (uint8_t)((((int)s->c[i] * lu) % s->p * lv) % s->p * lw % s->p);
    return s->c[i] != 0;
}

static void spt_drop(SchemePT *s, int idx) {
    int last = s->rank - 1;
    if (idx != last) {
        memcpy(s->u[idx], s->u[last], (size_t)s->du);
        memcpy(s->v[idx], s->v[last], (size_t)s->dv);
        memcpy(s->w[idx], s->w[last], (size_t)s->dw);
        s->c[idx] = s->c[last];
    }
    s->rank = last;
}

static void spt_reduce(SchemePT *s, const uint8_t *inv_tbl) {
    int p = s->p, w = 0;
    for (int i = 0; i < s->rank; ++i) {
        if (spt_norm_term(s, i, inv_tbl)) {
            if (w != i) {
                memcpy(s->u[w], s->u[i], (size_t)s->du);
                memcpy(s->v[w], s->v[i], (size_t)s->dv);
                memcpy(s->w[w], s->w[i], (size_t)s->dw);
                s->c[w] = s->c[i];
            }
            w++;
        }
    }
    s->rank = w;

    int merged = 1;
    while (merged) {
        merged = 0;
        for (int i = 0; i < s->rank && !merged; ++i) {
            for (int j = i + 1; j < s->rank; ++j) {
                int eu = vp_eq(s->u[i], s->u[j], s->du);
                int ev = vp_eq(s->v[i], s->v[j], s->dv);
                int ew = vp_eq(s->w[i], s->w[j], s->dw);
                if (eu && ev) {
                    int ci = s->c[i], cj = s->c[j];
                    for (int k = 0; k < s->dw; ++k) s->w[i][k] = (uint8_t)((ci * s->w[i][k] + cj * s->w[j][k]) % p);
                    s->c[i] = 1; spt_drop(s, j);
                    if (!spt_norm_term(s, i, inv_tbl)) spt_drop(s, i);
                    merged = 1; break;
                } else if (eu && ew) {
                    int ci = s->c[i], cj = s->c[j];
                    for (int k = 0; k < s->dv; ++k) s->v[i][k] = (uint8_t)((ci * s->v[i][k] + cj * s->v[j][k]) % p);
                    s->c[i] = 1; spt_drop(s, j);
                    if (!spt_norm_term(s, i, inv_tbl)) spt_drop(s, i);
                    merged = 1; break;
                } else if (ev && ew) {
                    int ci = s->c[i], cj = s->c[j];
                    for (int k = 0; k < s->du; ++k) s->u[i][k] = (uint8_t)((ci * s->u[i][k] + cj * s->u[j][k]) % p);
                    s->c[i] = 1; spt_drop(s, j);
                    if (!spt_norm_term(s, i, inv_tbl)) spt_drop(s, i);
                    merged = 1; break;
                }
            }
        }
    }
}

static int spt_flip_reduces(const SchemePT *s, int mode, int a, int b, int alpha, const uint8_t *inv_tbl) {
    const int p = s->p, R = s->rank;
    const int du = s->du, dv = s->dv, dw = s->dw;
    int beta = (p - (alpha * (int)s->c[a] % p * (int)inv_tbl[s->c[b]]) % p) % p;
    uint8_t na[FGT_MAX_D], nb[FGT_MAX_D];
    if (mode == 0) {
        for (int t = 0; t < dv; ++t) na[t] = (uint8_t)((s->v[a][t] + alpha * s->v[b][t]) % p);
        if (!vp_norm(na, dv, p, inv_tbl)) return 1;
        for (int t = 0; t < dw; ++t) nb[t] = (uint8_t)((s->w[b][t] + beta * s->w[a][t]) % p);
        if (!vp_norm(nb, dw, p, inv_tbl)) return 1;
        for (int k = 0; k < R; ++k) {
            if (k == a || k == b) continue;
            int eq_ua = vp_eq(s->u[k], s->u[a], du);
            int eq_na = vp_eq(s->v[k], na, dv);
            if ((eq_ua && eq_na) || (eq_na && vp_eq(s->w[k], s->w[a], dw))) return 1;
            int eq_nb = vp_eq(s->w[k], nb, dw);
            if ((eq_ua && eq_nb) || (eq_nb && vp_eq(s->v[k], s->v[b], dv))) return 1;
        }
    } else if (mode == 1) {
        for (int t = 0; t < du; ++t) na[t] = (uint8_t)((s->u[a][t] + alpha * s->u[b][t]) % p);
        if (!vp_norm(na, du, p, inv_tbl)) return 1;
        for (int t = 0; t < dw; ++t) nb[t] = (uint8_t)((s->w[b][t] + beta * s->w[a][t]) % p);
        if (!vp_norm(nb, dw, p, inv_tbl)) return 1;
        for (int k = 0; k < R; ++k) {
            if (k == a || k == b) continue;
            int eq_va = vp_eq(s->v[k], s->v[a], dv);
            int eq_na = vp_eq(s->u[k], na, du);
            if ((eq_va && eq_na) || (eq_na && vp_eq(s->w[k], s->w[a], dw))) return 1;
            int eq_nb = vp_eq(s->w[k], nb, dw);
            if ((eq_va && eq_nb) || (eq_nb && vp_eq(s->u[k], s->u[b], du))) return 1;
        }
    } else {
        for (int t = 0; t < du; ++t) na[t] = (uint8_t)((s->u[a][t] + alpha * s->u[b][t]) % p);
        if (!vp_norm(na, du, p, inv_tbl)) return 1;
        for (int t = 0; t < dv; ++t) nb[t] = (uint8_t)((s->v[b][t] + beta * s->v[a][t]) % p);
        if (!vp_norm(nb, dv, p, inv_tbl)) return 1;
        for (int k = 0; k < R; ++k) {
            if (k == a || k == b) continue;
            int eq_wa = vp_eq(s->w[k], s->w[a], dw);
            int eq_na = vp_eq(s->u[k], na, du);
            if ((eq_wa && eq_na) || (eq_na && vp_eq(s->v[k], s->v[a], dv))) return 1;
            int eq_nb = vp_eq(s->v[k], nb, dv);
            if ((eq_wa && eq_nb) || (eq_nb && vp_eq(s->u[k], s->u[b], du))) return 1;
        }
    }
    return 0;
}

static void spt_exec_flip(SchemePT *s, int mode, int a, int b, int alpha, const uint8_t *inv_tbl) {
    const int p = s->p;
    int beta = (p - (alpha * (int)s->c[a] % p * (int)inv_tbl[s->c[b]]) % p) % p;
    if (mode == 0) {
        for (int t = 0; t < s->dv; ++t) s->v[a][t] = (uint8_t)((s->v[a][t] + alpha * s->v[b][t]) % p);
        for (int t = 0; t < s->dw; ++t) s->w[b][t] = (uint8_t)((s->w[b][t] + beta * s->w[a][t]) % p);
    } else if (mode == 1) {
        for (int t = 0; t < s->du; ++t) s->u[a][t] = (uint8_t)((s->u[a][t] + alpha * s->u[b][t]) % p);
        for (int t = 0; t < s->dw; ++t) s->w[b][t] = (uint8_t)((s->w[b][t] + beta * s->w[a][t]) % p);
    } else {
        for (int t = 0; t < s->du; ++t) s->u[a][t] = (uint8_t)((s->u[a][t] + alpha * s->u[b][t]) % p);
        for (int t = 0; t < s->dv; ++t) s->v[b][t] = (uint8_t)((s->v[b][t] + beta * s->v[a][t]) % p);
    }
}

static inline uint8_t *spt_row(SchemePT *s, int m, int idx) {
    return (m == 0) ? s->u[idx] : ((m == 1) ? s->v[idx] : s->w[idx]);
}
static inline int spt_dim(const SchemePT *s, int m) {
    return (m == 0) ? s->du : ((m == 1) ? s->dv : s->dw);
}

/* 6-permutation GF(p) Kauers-Moosbauer plus move */
static int spt_apply_plus(SchemePT *s, uint64_t *rng, const uint8_t *inv_tbl) {
    const int R = s->rank, p = s->p;
    if (R < 2 || R + 1 >= FGT_MAX_R) return 0;

    for (int att = 0; att < 60; ++att) {
        int i = (int)(sm64_next(rng) % (uint64_t)R);
        int j = (int)(sm64_next(rng) % (uint64_t)(R - 1));
        if (j >= i) j++;
        if (vp_eq(s->u[i], s->u[j], s->du) ||
            vp_eq(s->v[i], s->v[j], s->dv) ||
            vp_eq(s->w[i], s->w[j], s->dw)) continue;

        int p_idx = (int)(sm64_next(rng) % 6ULL);
        int mA = FGT_PERMS[p_idx][0], mB = FGT_PERMS[p_idx][1], mC = FGT_PERMS[p_idx][2];
        int dA = spt_dim(s, mA), dB = spt_dim(s, mB), dC = spt_dim(s, mC);
        int alpha = 1 + (int)(sm64_next(rng) % (uint64_t)(p - 1));
        int beta  = 1 + (int)(sm64_next(rng) % (uint64_t)(p - 1));

        int ci = s->c[i], cj = s->c[j];
        uint8_t Ai[FGT_MAX_D], Aj[FGT_MAX_D], Bi[FGT_MAX_D], Bj[FGT_MAX_D], Ci[FGT_MAX_D], Cj[FGT_MAX_D];
        memcpy(Ai, spt_row(s, mA, i), (size_t)dA); memcpy(Aj, spt_row(s, mA, j), (size_t)dA);
        memcpy(Bi, spt_row(s, mB, i), (size_t)dB); memcpy(Bj, spt_row(s, mB, j), (size_t)dB);
        memcpy(Ci, spt_row(s, mC, i), (size_t)dC); memcpy(Cj, spt_row(s, mC, j), (size_t)dC);

        uint8_t *rBi = spt_row(s, mB, i), *rCj = spt_row(s, mC, j);
        uint8_t *rAR = spt_row(s, mA, R), *rBR = spt_row(s, mB, R), *rCR = spt_row(s, mC, R);
        for (int k = 0; k < dB; ++k) rBi[k] = (uint8_t)((Bi[k] + alpha * Bj[k]) % p);
        for (int k = 0; k < dC; ++k) rCj[k] = (uint8_t)((Cj[k] + beta * Ci[k]) % p);
        for (int k = 0; k < dA; ++k) {
            int v1 = (alpha * ci % p) * Ai[k] % p;
            int v2 = (beta * cj % p) * Aj[k] % p;
            rAR[k] = (uint8_t)((2 * p - v1 - v2) % p);
        }
        memcpy(rBR, Bj, (size_t)dB);
        memcpy(rCR, Ci, (size_t)dC);
        s->c[R] = 1;
        s->rank = R + 1;
        spt_reduce(s, inv_tbl);
        return 1;
    }
    return 0;
}

static int spt_collect_flips(const SchemePT *s, Flip2T *out) {
    const int R = s->rank;
    uint64_t hu[FGT_MAX_R], hv[FGT_MAX_R], hw[FGT_MAX_R];
    for (int i = 0; i < R; ++i) {
        hu[i] = vp_hash(s->u[i], s->du);
        hv[i] = vp_hash(s->v[i], s->dv);
        hw[i] = vp_hash(s->w[i], s->dw);
    }
    int nf = 0;
    for (int i = 0; i < R; ++i) {
        for (int j = i + 1; j < R; ++j) {
            if (hu[i] == hu[j] && nf < FGT_MAX_FLIPS && vp_eq(s->u[i], s->u[j], s->du)) {
                out[nf].mode = 0; out[nf].i = (uint8_t)i; out[nf].j = (uint8_t)j; nf++;
            }
            if (hv[i] == hv[j] && nf < FGT_MAX_FLIPS && vp_eq(s->v[i], s->v[j], s->dv)) {
                out[nf].mode = 1; out[nf].i = (uint8_t)i; out[nf].j = (uint8_t)j; nf++;
            }
            if (hw[i] == hw[j] && nf < FGT_MAX_FLIPS && vp_eq(s->w[i], s->w[j], s->dw)) {
                out[nf].mode = 2; out[nf].i = (uint8_t)i; out[nf].j = (uint8_t)j; nf++;
            }
        }
    }
    return nf;
}

void fgpt_tunnel_search(
    int p, int du, int dv, int dw, int init_rank,
    const int32_t *init_u, const int32_t *init_v, const int32_t *init_w,
    int max_steps,
    int target_rank,
    int allow_plus,
    int restart_patience,
    double plus_prob,
    double two_plus_prob,
    int max_plus_overhead,
    int scan_interval,
    int plus_cooldown,
    uint64_t seed,
    int32_t *out_u, int32_t *out_v, int32_t *out_w,
    FGTResult *res
) {
    uint64_t rng = seed ? seed : 0xdeadbeefcafebabeULL;
    uint8_t inv_tbl[256];
    memset(inv_tbl, 0, sizeof(inv_tbl));
    for (int a = 1; a < p; ++a) inv_tbl[a] = pt_mod_inv(a, p);

    SchemePT cur;
    cur.rank = init_rank; cur.p = p; cur.du = du; cur.dv = dv; cur.dw = dw;
    for (int i = 0; i < init_rank; ++i) {
        cur.c[i] = 1;
        for (int k = 0; k < du; ++k) { int v = init_u[i * du + k] % p; cur.u[i][k] = (uint8_t)(v < 0 ? v + p : v); }
        for (int k = 0; k < dv; ++k) { int v = init_v[i * dv + k] % p; cur.v[i][k] = (uint8_t)(v < 0 ? v + p : v); }
        for (int k = 0; k < dw; ++k) { int v = init_w[i * dw + k] % p; cur.w[i][k] = (uint8_t)(v < 0 ? v + p : v); }
    }
    spt_reduce(&cur, inv_tbl);

    SchemePT best = cur;
    int best_rank = cur.rank, best_step = 0;
    SchemePT pool[16];
    int pool_len = 1;
    pool[0] = cur;

    Flip2T *flips = (Flip2T *)malloc(sizeof(Flip2T) * FGT_MAX_FLIPS);
    if (!flips) return;

    int steps_done = 0, flips_applied = 0, plus_applied = 0;
    int two_plus_bursts = 0, reductions_found = 0;
    int since_improve = 0, cooldown = 0;
    if (scan_interval < 1) scan_interval = 2;
    if (restart_patience < 100) restart_patience = 1200;

    for (int step = 0; step < max_steps; ++step) {
        if (best_rank <= target_rank) break;
        steps_done++;

        int nf = spt_collect_flips(&cur, flips);
        if (nf == 0) {
            if (allow_plus && cur.rank < best_rank + max_plus_overhead) {
                int np = (max_plus_overhead >= 2 && rng01(&rng) < two_plus_prob) ? 2 : 1;
                int ok = 0;
                for (int pp = 0; pp < np; ++pp) {
                    if (cur.rank < best_rank + max_plus_overhead && spt_apply_plus(&cur, &rng, inv_tbl)) {
                        plus_applied++; ok++;
                    }
                }
                if (ok > 0) {
                    if (ok >= 2) two_plus_bursts++;
                    cooldown = plus_cooldown;
                    since_improve = 0;
                    continue;
                }
            }
            cur = pool[sm64_next(&rng) % (uint64_t)pool_len];
            since_improve = 0; cooldown = 0;
            continue;
        }

        int did_reduce = 0;
        if (cooldown <= 0 && (step % scan_interval) == 0) {
            int start_k = (int)(sm64_next(&rng) % (uint64_t)nf);
            int lim = (nf < 128) ? nf : 128;
            for (int off = 0; off < lim && !did_reduce; ++off) {
                int k = (start_k + off) % nf;
                int mode = flips[k].mode, ii = flips[k].i, jj = flips[k].j;
                for (int orient = 0; orient < 2 && !did_reduce; ++orient) {
                    int a = orient ? jj : ii, b = orient ? ii : jj;
                    for (int alpha = 1; alpha < p; ++alpha) {
                        if (spt_flip_reduces(&cur, mode, a, b, alpha, inv_tbl)) {
                            int prev_r = cur.rank;
                            spt_exec_flip(&cur, mode, a, b, alpha, inv_tbl);
                            spt_reduce(&cur, inv_tbl);
                            flips_applied++;
                            if (cur.rank < prev_r) {
                                reductions_found += (prev_r - cur.rank);
                                did_reduce = 1;
                            }
                            break;
                        }
                    }
                }
            }
        } else if (cooldown > 0) {
            cooldown--;
        }

        if (!did_reduce) {
            int k = (int)(sm64_next(&rng) % (uint64_t)nf);
            int mode = flips[k].mode;
            int orient = (int)(sm64_next(&rng) & 1ULL);
            int a = orient ? flips[k].j : flips[k].i;
            int b = orient ? flips[k].i : flips[k].j;
            int alpha = 1 + (int)(sm64_next(&rng) % (uint64_t)(p - 1));
            int prev_r = cur.rank;
            int may_red = spt_flip_reduces(&cur, mode, a, b, alpha, inv_tbl);
            spt_exec_flip(&cur, mode, a, b, alpha, inv_tbl);
            if (may_red) {
                spt_reduce(&cur, inv_tbl);
                if (cur.rank < prev_r) reductions_found += (prev_r - cur.rank);
            } else {
                spt_norm_term(&cur, a, inv_tbl);
                spt_norm_term(&cur, b, inv_tbl);
            }
            flips_applied++;
        }

        if (cur.rank < best_rank) {
            best = cur; best_rank = cur.rank; best_step = step + 1;
            pool_len = 1; pool[0] = cur;
            since_improve = 0; cooldown = 0;
        } else if (cur.rank == best_rank) {
            if (pool_len < 16 && (sm64_next(&rng) & 31ULL) == 0ULL) pool[pool_len++] = cur;
            else if ((sm64_next(&rng) & 63ULL) == 0ULL) pool[sm64_next(&rng) % (uint64_t)pool_len] = cur;
            since_improve++;
        } else {
            since_improve++;
        }

        if (since_improve >= restart_patience) {
            since_improve = 0;
            cur = pool[sm64_next(&rng) % (uint64_t)pool_len];
            cooldown = 0;
            if (allow_plus && rng01(&rng) < plus_prob) {
                int np = (max_plus_overhead >= 2 && rng01(&rng) < two_plus_prob) ? 2 : 1;
                int applied = 0;
                for (int pp = 0; pp < np; ++pp) {
                    if (cur.rank < best_rank + max_plus_overhead && spt_apply_plus(&cur, &rng, inv_tbl)) {
                        plus_applied++; applied++;
                    }
                }
                if (applied >= 2) two_plus_bursts++;
                if (applied > 0) cooldown = plus_cooldown;
            }
        }
    }

    int b_nnz = 0;
    for (int i = 0; i < best.rank; ++i) {
        int ci = best.c[i];
        for (int k = 0; k < du; ++k) { out_u[i * du + k] = best.u[i][k]; if (best.u[i][k]) b_nnz++; }
        for (int k = 0; k < dv; ++k) { out_v[i * dv + k] = best.v[i][k]; if (best.v[i][k]) b_nnz++; }
        for (int k = 0; k < dw; ++k) {
            int wk = (best.w[i][k] * ci) % p;
            out_w[i * dw + k] = wk;
            if (wk) b_nnz++;
        }
    }
    int final_deg = spt_collect_flips(&best, flips);

    res->initial_rank = init_rank;
    res->best_rank = best.rank;
    res->best_rank_step = best_step;
    res->best_nnz = b_nnz;
    res->steps_executed = steps_done;
    res->flips_applied = flips_applied;
    res->plus_applied = plus_applied;
    res->two_plus_bursts = two_plus_bursts;
    res->reductions_found = reductions_found;
    res->final_deg_collinear = final_deg;

    free(flips);
}
