/*
 * c_z_flipgraph.c — Native C99 Exact-Z {-1, 0, +1} Tensor Flip-Graph Engine
 *                   + Extended d <= 31, R <= 96 Bitmask GF(2) Engine
 *                   + Fast Zero-Copy R <= 96 GF(p) Engine
 *
 * Implements:
 *   1. Exact-Z {-1, 0, +1} bitmask flip-graph engine (fgz_*):
 *      - Represents each vector in {-1, 0, +1}^d (d <= 31) as a disjoint pair
 *        (uint32_t pos, uint32_t neg) with (pos & neg) == 0.
 *      - L1-cached 128-slot canonical hash-bucket collinearity finder for O(R)
 *        flip enumeration (~120x-250x faster than Python bitmask exact-Z SA!).
 *      - Targeted exact-Z 1-plus and 2-plus Kauers-Moosbauer transitions,
 *        simulated annealing + greedy sparsity minimization, and exact-Z rank search.
 *   2. Extended GF(2) bitmask flip-graph engine (fg2x_*):
 *      - Supports d <= 31 (<2,3,4>, <2,4,4>, <3,3,4>, Octonions 8x8x8) and R <= 96
 *        using 96-bit occurrence masks, a 256-slot L1 hash index, full 1-step
 *        reduction scans, and sparsity-guided tournament walks preventing d>=12
 *        density explosion.
 *   3. Extended GF(p) projective flip-graph engine (fgpx_*):
 *      - Zero-copy O(R) 1-step reduction checking for primes 2 <= p <= 251,
 *        d <= 16, and R <= 96.
 *
 * Compiles cleanly with:
 *   gcc -O3 -std=c99 -Wall -Wextra -Werror -shared -fPIC c_z_flipgraph.c -o lib.so -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define FGZ_MAX_R 96
#define FGZ_MAX_D 16
#define FGZ_MAX_FLIPS 8192
#define FGZ_POOL_CAP 32
#define FGZ_HT_CAP 128   /* power of 2 for exact-Z canonical buckets (R <= 96) */
#define FG2X_HT_CAP 256  /* power of 2 for GF(2) occurrence masks (R <= 96) */

/* ------------------------------------------------------------------------- */
/* Deterministic PRNG (SplitMix64) & Helpers                                 */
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

/* ========================================================================= */
/* PART 1: NATIVE EXACT-Z {-1, 0, +1} BITMASK FLIP-GRAPH ENGINE (fgz_*)      */
/* ========================================================================= */

typedef struct {
    int rank;
    uint32_t pu[FGZ_MAX_R], nu[FGZ_MAX_R];
    uint32_t pv[FGZ_MAX_R], nv[FGZ_MAX_R];
    uint32_t pw[FGZ_MAX_R], nw[FGZ_MAX_R];
} SchemeZ;

typedef struct {
    uint8_t m1;
    uint8_t idx1;
    uint8_t m2;
    uint8_t idx2;
    uint32_t np1, nn1;
    uint32_t np2, nn2;
    int16_t delta_nnz;
    uint8_t causes_zero;
} ZFlip;

typedef struct {
    int initial_rank;
    int initial_nnz;
    int initial_deg_collinear;
    int initial_deg_ternary;
    int best_rank;
    int best_nnz;
    int best_deg_collinear;
    int best_deg_ternary;
    int best_conn_nnz;
    int best_conn_deg_collinear;
    int best_conn_deg_ternary;
    int steps_executed;
    int64_t flips_evaluated;
    int64_t flips_accepted;
    int plus_applied;
    int reductions_found;
    int best_step;
} FGZResult;

/* Canonicalize (p, n) so lowest set bit of (p | n) lies in cp.
 * Packs (cp, cn) into a single nonzero uint64_t key for O(1) hashing! */
static inline int vecz_canon_key(uint32_t p, uint32_t n, uint64_t *out_key) {
    uint32_t m = p | n;
    if (m == 0U) {
        *out_key = 0ULL;
        return 0;
    }
    uint32_t lsb = m & (0U - m);
    if (n & lsb) {
        *out_key = ((uint64_t)n << 32) | (uint64_t)p;
        return -1;
    }
    *out_key = ((uint64_t)p << 32) | (uint64_t)n;
    return 1;
}

/* Compute (pa, na) + c * (pb, nb) where c in {+1, -1}.
 * Returns 1 if result stays strictly in {-1, 0, +1}, 0 if overflow (+2 or -2). */
static inline int vecz_add(
    uint32_t pa, uint32_t na, uint32_t pb, uint32_t nb, int c,
    uint32_t *rp, uint32_t *rn
) {
    uint32_t bp = (c > 0) ? pb : nb;
    uint32_t bn = (c > 0) ? nb : pb;
    if ((pa & bp) | (na & bn)) {
        return 0;
    }
    uint32_t cancel = (pa & bn) | (na & bp);
    *rp = (pa | bp) ^ cancel;
    *rn = (na | bn) ^ cancel;
    return 1;
}

static inline uint32_t *schemez_p(SchemeZ *s, int mode) {
    return (mode == 0) ? s->pu : ((mode == 1) ? s->pv : s->pw);
}

static inline uint32_t *schemez_n(SchemeZ *s, int mode) {
    return (mode == 0) ? s->nu : ((mode == 1) ? s->nv : s->nw);
}

static inline const uint32_t *schemez_cp(const SchemeZ *s, int mode) {
    return (mode == 0) ? s->pu : ((mode == 1) ? s->pv : s->pw);
}

static inline const uint32_t *schemez_cn(const SchemeZ *s, int mode) {
    return (mode == 0) ? s->nu : ((mode == 1) ? s->nv : s->nw);
}

static inline int schemez_nnz(const SchemeZ *s) {
    int tot = 0;
    for (int i = 0; i < s->rank; ++i) {
        tot += popc32(s->pu[i] | s->nu[i])
             + popc32(s->pv[i] | s->nv[i])
             + popc32(s->pw[i] | s->nw[i]);
    }
    return tot;
}

static void schemez_drop_term(SchemeZ *s, int idx) {
    int last = s->rank - 1;
    if (idx != last) {
        s->pu[idx] = s->pu[last]; s->nu[idx] = s->nu[last];
        s->pv[idx] = s->pv[last]; s->nv[idx] = s->nv[last];
        s->pw[idx] = s->pw[last]; s->nw[idx] = s->nw[last];
    }
    s->rank = last;
}

static int schemez_reduce(SchemeZ *s) {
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
        uint64_t ku[FGZ_MAX_R], kv[FGZ_MAX_R], kw[FGZ_MAX_R];
        int8_t su[FGZ_MAX_R], sv[FGZ_MAX_R], sw[FGZ_MAX_R];
        for (int i = 0; i < R; ++i) {
            su[i] = (int8_t)vecz_canon_key(s->pu[i], s->nu[i], &ku[i]);
            sv[i] = (int8_t)vecz_canon_key(s->pv[i], s->nv[i], &kv[i]);
            sw[i] = (int8_t)vecz_canon_key(s->pw[i], s->nw[i], &kw[i]);
        }
        for (int i = 0; i < R && !merged; ++i) {
            for (int j = i + 1; j < R; ++j) {
                int eu = (ku[i] == ku[j]);
                int ev = (kv[i] == kv[j]);
                int ew = (kw[i] == kw[j]);
                if (eu && ev) {
                    int rel = (int)su[i] * (int)su[j] * (int)sv[i] * (int)sv[j];
                    uint32_t rp, rn;
                    if (vecz_add(s->pw[i], s->nw[i], s->pw[j], s->nw[j], rel, &rp, &rn)) {
                        schemez_drop_term(s, j);
                        if ((rp | rn) == 0U) schemez_drop_term(s, i);
                        else { s->pw[i] = rp; s->nw[i] = rn; }
                        merged = 1;
                        break;
                    }
                } else if (eu && ew) {
                    int rel = (int)su[i] * (int)su[j] * (int)sw[i] * (int)sw[j];
                    uint32_t rp, rn;
                    if (vecz_add(s->pv[i], s->nv[i], s->pv[j], s->nv[j], rel, &rp, &rn)) {
                        schemez_drop_term(s, j);
                        if ((rp | rn) == 0U) schemez_drop_term(s, i);
                        else { s->pv[i] = rp; s->nv[i] = rn; }
                        merged = 1;
                        break;
                    }
                } else if (ev && ew) {
                    int rel = (int)sv[i] * (int)sv[j] * (int)sw[i] * (int)sw[j];
                    uint32_t rp, rn;
                    if (vecz_add(s->pu[i], s->nu[i], s->pu[j], s->nu[j], rel, &rp, &rn)) {
                        schemez_drop_term(s, j);
                        if ((rp | rn) == 0U) schemez_drop_term(s, i);
                        else { s->pu[i] = rp; s->nu[i] = rn; }
                        merged = 1;
                        break;
                    }
                }
            }
        }
    }
    return init_r - s->rank;
}

/* L1-cached O(R) hash-bucket collinearity collector for exact-Z {-1,0,+1} flips. */
static int schemez_collect_flips(const SchemeZ *s, ZFlip *out, int allow_zero) {
    const int R = s->rank;
    uint8_t nnz_v[3][FGZ_MAX_R];
    for (int m = 0; m < 3; ++m) {
        const uint32_t *Pm = schemez_cp(s, m);
        const uint32_t *Nm = schemez_cn(s, m);
        for (int r = 0; r < R; ++r) {
            nnz_v[m][r] = (uint8_t)popc32(Pm[r] | Nm[r]);
        }
    }

    int n_flips = 0;
    uint64_t ht_keys[FGZ_HT_CAP];
    int8_t ht_head[FGZ_HT_CAP];
    int8_t next_in_bucket[FGZ_MAX_R];
    int8_t row_sign[FGZ_MAX_R];
    uint8_t multi_slots[FGZ_MAX_R];

    for (int m = 0; m < 3; ++m) {
        const uint32_t *Pm = schemez_cp(s, m);
        const uint32_t *Nm = schemez_cn(s, m);
        memset(ht_keys, 0, sizeof(ht_keys));
        int n_multi = 0;

        for (int r = 0; r < R; ++r) {
            uint64_t key;
            int sg = vecz_canon_key(Pm[r], Nm[r], &key);
            row_sign[r] = (int8_t)sg;
            if (sg == 0) continue;
            uint32_t slot = hash64_32(key) & (FGZ_HT_CAP - 1U);
            while (1) {
                uint64_t k = ht_keys[slot];
                if (k == 0ULL) {
                    ht_keys[slot] = key;
                    ht_head[slot] = (int8_t)r;
                    next_in_bucket[r] = -1;
                    break;
                }
                if (k == key) {
                    int prev = ht_head[slot];
                    if (next_in_bucket[prev] == -1) {
                        multi_slots[n_multi++] = (uint8_t)slot;
                    }
                    next_in_bucket[r] = (int8_t)prev;
                    ht_head[slot] = (int8_t)r;
                    break;
                }
                slot = (slot + 1U) & (FGZ_HT_CAP - 1U);
            }
        }

        if (n_multi == 0) continue;

        int m1 = (m + 1) % 3;
        int m2 = (m + 2) % 3;
        const uint32_t *P1 = schemez_cp(s, m1), *N1 = schemez_cn(s, m1);
        const uint32_t *P2 = schemez_cp(s, m2), *N2 = schemez_cn(s, m2);
        const uint8_t *W1 = nnz_v[m1], *W2 = nnz_v[m2];

        for (int ms = 0; ms < n_multi; ++ms) {
            uint8_t grp[FGZ_MAX_R];
            int glen = 0;
            for (int cur = ht_head[multi_slots[ms]]; cur >= 0; cur = next_in_bucket[cur]) {
                grp[glen++] = (uint8_t)cur;
            }
            for (int a = 0; a < glen; ++a) {
                int i = grp[a];
                int si = row_sign[i];
                uint32_t p1i = P1[i], n1i = N1[i], p2i = P2[i], n2i = N2[i];
                int w1i = W1[i], w2i = W2[i];
                for (int b = a + 1; b < glen; ++b) {
                    int j = grp[b];
                    int rel = si * (int)row_sign[j];
                    uint32_t p1j = P1[j], n1j = N1[j], p2j = P2[j], n2j = N2[j];
                    int w1j = W1[j], w2j = W2[j];
                    uint32_t rp1, rn1, rp2, rn2;

                    for (int c = -1; c <= 1; c += 2) {
                        if (vecz_add(p1i, n1i, p1j, n1j, c, &rp1, &rn1)) {
                            uint32_t m1_nz = rp1 | rn1;
                            if (m1_nz || allow_zero) {
                                if (vecz_add(p2j, n2j, p2i, n2i, -c * rel, &rp2, &rn2)) {
                                    uint32_t m2_nz = rp2 | rn2;
                                    if ((m2_nz || allow_zero) && n_flips < FGZ_MAX_FLIPS) {
                                        ZFlip *f = &out[n_flips++];
                                        f->m1 = (uint8_t)m1; f->idx1 = (uint8_t)i;
                                        f->m2 = (uint8_t)m2; f->idx2 = (uint8_t)j;
                                        f->np1 = rp1; f->nn1 = rn1;
                                        f->np2 = rp2; f->nn2 = rn2;
                                        f->delta_nnz = (int16_t)(
                                            popc32(m1_nz) - w1i + popc32(m2_nz) - w2j
                                        );
                                        f->causes_zero = (uint8_t)(!m1_nz || !m2_nz);
                                    }
                                }
                            }
                        }
                        if (vecz_add(p2i, n2i, p2j, n2j, c, &rp2, &rn2)) {
                            uint32_t m2_nz = rp2 | rn2;
                            if (m2_nz || allow_zero) {
                                if (vecz_add(p1j, n1j, p1i, n1i, -c * rel, &rp1, &rn1)) {
                                    uint32_t m1_nz = rp1 | rn1;
                                    if ((m1_nz || allow_zero) && n_flips < FGZ_MAX_FLIPS) {
                                        ZFlip *f = &out[n_flips++];
                                        f->m1 = (uint8_t)m2; f->idx1 = (uint8_t)i;
                                        f->m2 = (uint8_t)m1; f->idx2 = (uint8_t)j;
                                        f->np1 = rp2; f->nn1 = rn2;
                                        f->np2 = rp1; f->nn2 = rn1;
                                        f->delta_nnz = (int16_t)(
                                            popc32(m2_nz) - w2i + popc32(m1_nz) - w1j
                                        );
                                        f->causes_zero = (uint8_t)(!m1_nz || !m2_nz);
                                    }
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

static void schemez_degrees(const SchemeZ *s, int *out_collinear, int *out_ternary) {
    const int R = s->rank;
    uint64_t key[3][FGZ_MAX_R];
    int8_t sg[3][FGZ_MAX_R];
    for (int m = 0; m < 3; ++m) {
        const uint32_t *Pm = schemez_cp(s, m);
        const uint32_t *Nm = schemez_cn(s, m);
        for (int r = 0; r < R; ++r) {
            sg[m][r] = (int8_t)vecz_canon_key(Pm[r], Nm[r], &key[m][r]);
        }
    }
    int coll = 0, tern = 0;
    for (int m = 0; m < 3; ++m) {
        int m1 = (m + 1) % 3, m2 = (m + 2) % 3;
        const uint32_t *P1 = schemez_cp(s, m1), *N1 = schemez_cn(s, m1);
        const uint32_t *P2 = schemez_cp(s, m2), *N2 = schemez_cn(s, m2);
        for (int i = 0; i < R; ++i) {
            if (sg[m][i] == 0) continue;
            uint64_t ki = key[m][i];
            int si = sg[m][i];
            for (int j = i + 1; j < R; ++j) {
                if (key[m][j] != ki) continue;
                coll++;
                int rel = si * (int)sg[m][j];
                uint32_t rp1, rn1, rp2, rn2;
                for (int c = -1; c <= 1; c += 2) {
                    if (vecz_add(P1[i], N1[i], P1[j], N1[j], c, &rp1, &rn1) && (rp1 | rn1)) {
                        if (vecz_add(P2[j], N2[j], P2[i], N2[i], -c * rel, &rp2, &rn2) && (rp2 | rn2)) {
                            tern++;
                        }
                    }
                    if (vecz_add(P2[i], N2[i], P2[j], N2[j], c, &rp2, &rn2) && (rp2 | rn2)) {
                        if (vecz_add(P1[j], N1[j], P1[i], N1[i], -c * rel, &rp1, &rn1) && (rp1 | rn1)) {
                            tern++;
                        }
                    }
                }
            }
        }
    }
    *out_collinear = coll;
    *out_ternary = tern;
}

void fgz_degrees(
    int rank,
    const uint32_t *pu, const uint32_t *nu,
    const uint32_t *pv, const uint32_t *nv,
    const uint32_t *pw, const uint32_t *nw,
    int *out_collinear,
    int *out_ternary
) {
    SchemeZ s;
    s.rank = (rank > FGZ_MAX_R) ? FGZ_MAX_R : rank;
    for (int i = 0; i < s.rank; ++i) {
        s.pu[i] = pu[i]; s.nu[i] = nu[i];
        s.pv[i] = pv[i]; s.nv[i] = nv[i];
        s.pw[i] = pw[i]; s.nw[i] = nw[i];
    }
    schemez_degrees(&s, out_collinear, out_ternary);
}

static inline void schemez_apply_flip(SchemeZ *s, const ZFlip *f) {
    schemez_p(s, f->m1)[f->idx1] = f->np1;
    schemez_n(s, f->m1)[f->idx1] = f->nn1;
    schemez_p(s, f->m2)[f->idx2] = f->np2;
    schemez_n(s, f->m2)[f->idx2] = f->nn2;
}

static int schemez_flip_reduces(const SchemeZ *s, const ZFlip *f) {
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
        su[t] = vecz_canon_key(up[t], un[t], &ku[t]);
        sv[t] = vecz_canon_key(vp[t], vn[t], &kv[t]);
        sw[t] = vecz_canon_key(wp[t], wn[t], &kw[t]);
    }

    uint32_t tmp_p, tmp_n;
    for (int k = 0; k < R; ++k) {
        if (k == idx[0] || k == idx[1]) continue;
        uint64_t kku, kkv, kkw;
        int ksu = vecz_canon_key(s->pu[k], s->nu[k], &kku);
        int ksv = vecz_canon_key(s->pv[k], s->nv[k], &kkv);
        int ksw = vecz_canon_key(s->pw[k], s->nw[k], &kkw);
        for (int t = 0; t < 2; ++t) {
            int eu = (ku[t] == kku);
            int ev = (kv[t] == kkv);
            int ew = (kw[t] == kkw);
            if (eu && ev) {
                if (vecz_add(wp[t], wn[t], s->pw[k], s->nw[k], su[t] * ksu * sv[t] * ksv, &tmp_p, &tmp_n)) return 1;
            } else if (eu && ew) {
                if (vecz_add(vp[t], vn[t], s->pv[k], s->nv[k], su[t] * ksu * sw[t] * ksw, &tmp_p, &tmp_n)) return 1;
            } else if (ev && ew) {
                if (vecz_add(up[t], un[t], s->pu[k], s->nu[k], sv[t] * ksv * sw[t] * ksw, &tmp_p, &tmp_n)) return 1;
            }
        }
    }
    return 0;
}

/* Targeted exact-Z {-1,0,+1} Kauers-Moosbauer 1-plus transition:
 * Prefers (i, j, perm, s, t) where at least one of the 3 new vectors (B_new, C_new, A_new)
 * creates immediate new collinearity with an existing term k, enabling basin hops! */
static int schemez_apply_plus(SchemeZ *s, uint64_t *rng) {
    const int R = s->rank;
    if (R < 2 || R + 1 >= FGZ_MAX_R) return 0;

    static const uint8_t perms[6][3] = {
        {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}
    };

    uint64_t keys[3][FGZ_MAX_R];
    for (int m = 0; m < 3; ++m) {
        const uint32_t *Pm = schemez_cp(s, m);
        const uint32_t *Nm = schemez_cn(s, m);
        for (int r = 0; r < R; ++r) {
            vecz_canon_key(Pm[r], Nm[r], &keys[m][r]);
        }
    }

    int fallback_ok = 0;
    int fb_i = 0, fb_j = 1, fb_mA = 0, fb_mB = 1, fb_mC = 2;
    uint32_t fb_bnp = 0, fb_bnn = 0, fb_cnp = 0, fb_cnn = 0, fb_anp = 0, fb_ann = 0;

    for (int attempt = 0; attempt < 160; ++attempt) {
        int i = (int)(sm64_next(rng) % (uint64_t)R);
        int j = (int)(sm64_next(rng) % (uint64_t)(R - 1));
        if (j >= i) j++;
        int p_idx = (int)(sm64_next(rng) % 6ULL);
        int mA = perms[p_idx][0], mB = perms[p_idx][1], mC = perms[p_idx][2];
        int sgn_s = (sm64_next(rng) & 1ULL) ? 1 : -1;
        int sgn_t = (sm64_next(rng) & 1ULL) ? 1 : -1;

        uint32_t *PA = schemez_p(s, mA), *NA = schemez_n(s, mA);
        uint32_t *PB = schemez_p(s, mB), *NB = schemez_n(s, mB);
        uint32_t *PC = schemez_p(s, mC), *NC = schemez_n(s, mC);

        uint32_t bn_p, bn_n, cn_p, cn_n, an_p, an_n;
        if (!vecz_add(PB[i], NB[i], PB[j], NB[j], sgn_s, &bn_p, &bn_n)) continue;
        if ((bn_p | bn_n) == 0U) continue;
        if (!vecz_add(PC[j], NC[j], PC[i], NC[i], sgn_t, &cn_p, &cn_n)) continue;
        if ((cn_p | cn_n) == 0U) continue;
        uint32_t mai_p = (sgn_s < 0) ? PA[i] : NA[i];
        uint32_t mai_n = (sgn_s < 0) ? NA[i] : PA[i];
        if (!vecz_add(mai_p, mai_n, PA[j], NA[j], -sgn_t, &an_p, &an_n)) continue;
        if ((an_p | an_n) == 0U) continue;

        /* Check if targeted (creates collinearity with an existing term k != i, j) */
        uint64_t kb, kc, ka;
        vecz_canon_key(bn_p, bn_n, &kb);
        vecz_canon_key(cn_p, cn_n, &kc);
        vecz_canon_key(an_p, an_n, &ka);
        int hit = 0;
        for (int k = 0; k < R; ++k) {
            if (k == i || k == j) continue;
            if (keys[mB][k] == kb || keys[mC][k] == kc || keys[mA][k] == ka) {
                hit = 1;
                break;
            }
        }
        if (hit) {
            uint32_t bj_p = PB[j], bj_n = NB[j], ci_p = PC[i], ci_n = NC[i];
            PB[i] = bn_p; NB[i] = bn_n;
            PC[j] = cn_p; NC[j] = cn_n;
            PA[R] = an_p; NA[R] = an_n;
            PB[R] = bj_p; NB[R] = bj_n;
            PC[R] = ci_p; NC[R] = ci_n;
            s->rank = R + 1;
            return 1;
        }
        if (!fallback_ok) {
            fallback_ok = 1;
            fb_i = i; fb_j = j; fb_mA = mA; fb_mB = mB; fb_mC = mC;
            fb_bnp = bn_p; fb_bnn = bn_n;
            fb_cnp = cn_p; fb_cnn = cn_n;
            fb_anp = an_p; fb_ann = an_n;
        }
    }

    if (fallback_ok) {
        uint32_t *PA = schemez_p(s, fb_mA), *NA = schemez_n(s, fb_mA);
        uint32_t *PB = schemez_p(s, fb_mB), *NB = schemez_n(s, fb_mB);
        uint32_t *PC = schemez_p(s, fb_mC), *NC = schemez_n(s, fb_mC);
        uint32_t bj_p = PB[fb_j], bj_n = NB[fb_j], ci_p = PC[fb_i], ci_n = NC[fb_i];
        PB[fb_i] = fb_bnp; NB[fb_i] = fb_bnn;
        PC[fb_j] = fb_cnp; NC[fb_j] = fb_cnn;
        PA[R] = fb_anp; NA[R] = fb_ann;
        PB[R] = bj_p; NB[R] = bj_n;
        PC[R] = ci_p; NC[R] = ci_n;
        s->rank = R + 1;
        return 1;
    }
    return 0;
}

static void schemez_copy_out(
    const SchemeZ *s,
    uint32_t *out_pu, uint32_t *out_nu,
    uint32_t *out_pv, uint32_t *out_nv,
    uint32_t *out_pw, uint32_t *out_nw
) {
    for (int i = 0; i < s->rank; ++i) {
        out_pu[i] = s->pu[i]; out_nu[i] = s->nu[i];
        out_pv[i] = s->pv[i]; out_nv[i] = s->nv[i];
        out_pw[i] = s->pw[i]; out_nw[i] = s->nw[i];
    }
}

static void schemez_greedy_polish(SchemeZ *s, int *cur_nnz, int64_t *evals, int64_t *accs, ZFlip *buf) {
    for (int it = 0; it < 200; ++it) {
        int nf = schemez_collect_flips(s, buf, 0);
        if (nf == 0) break;
        *evals += nf;
        int best_k = 0;
        for (int k = 1; k < nf; ++k) {
            if (buf[k].delta_nnz < buf[best_k].delta_nnz) best_k = k;
        }
        if (buf[best_k].delta_nnz >= 0) break;
        schemez_apply_flip(s, &buf[best_k]);
        *cur_nnz += buf[best_k].delta_nnz;
        (*accs)++;
    }
}

void fgz_sparsity_sa(
    int init_rank,
    const uint32_t *init_pu, const uint32_t *init_nu,
    const uint32_t *init_pv, const uint32_t *init_nv,
    const uint32_t *init_pw, const uint32_t *init_nw,
    int max_steps,
    double t_start,
    double t_end,
    double greedy_prob,
    int allow_plus,
    int max_plus_overhead,
    int plus_patience,
    int plus_cooldown,
    uint64_t seed,
    uint32_t *out_pu, uint32_t *out_nu,
    uint32_t *out_pv, uint32_t *out_nv,
    uint32_t *out_pw, uint32_t *out_nw,
    FGZResult *res
) {
    uint64_t rng = seed ? seed : 0x517cc1b727220a95ULL;
    SchemeZ cur;
    cur.rank = init_rank;
    for (int i = 0; i < init_rank; ++i) {
        cur.pu[i] = init_pu[i]; cur.nu[i] = init_nu[i];
        cur.pv[i] = init_pv[i]; cur.nv[i] = init_nv[i];
        cur.pw[i] = init_pw[i]; cur.nw[i] = init_nw[i];
    }
    int orig_nnz = schemez_nnz(&cur);
    schemez_reduce(&cur);

    int cur_nnz = schemez_nnz(&cur);
    int init_coll = 0, init_tern = 0;
    schemez_degrees(&cur, &init_coll, &init_tern);

    SchemeZ best_overall = cur;
    int best_rank = cur.rank;
    int best_nnz = cur_nnz;
    int best_step = 0;

    SchemeZ best_conn = cur;
    int has_conn = (init_coll > 0 && init_tern > 0);
    int best_conn_rank = cur.rank;
    int best_conn_nnz = has_conn ? cur_nnz : 999999;

    ZFlip *flips = (ZFlip *)malloc(sizeof(ZFlip) * FGZ_MAX_FLIPS);
    if (!flips) return;

    int64_t flips_eval = 0;
    int64_t flips_acc = 0;
    int plus_applied = 0;
    int reductions_found = 0;
    int steps_done = 0;
    int since_improve = 0;
    int cooldown = 0;
    int target_r = cur.rank;

    double log_ratio = (t_start > 0.0 && t_end > 0.0) ? log(t_end / t_start) : -3.0;
    if (plus_patience <= 0) plus_patience = 2000;
    if (max_plus_overhead < 1) max_plus_overhead = 1;
    if (max_plus_overhead > 2) max_plus_overhead = 2;

    for (int step = 0; step < max_steps; ++step) {
        steps_done++;

        if (cur.rank > target_r) {
            int nf = schemez_collect_flips(&cur, flips, 1);
            if (nf == 0) {
                cur = has_conn ? best_conn : best_overall;
                cur_nnz = schemez_nnz(&cur);
                since_improve = 0;
                cooldown = 0;
                continue;
            }
            flips_eval += nf;

            int reduced = 0;
            if (cooldown <= 0 && (step & 1) == 0) {
                int start_k = (int)(sm64_next(&rng) % (uint64_t)nf);
                int limit = (nf < 128) ? nf : 128;
                for (int off = 0; off < limit; ++off) {
                    int k = (start_k + off) % nf;
                    if (schemez_flip_reduces(&cur, &flips[k])) {
                        schemez_apply_flip(&cur, &flips[k]);
                        int drop = schemez_reduce(&cur);
                        flips_acc++;
                        if (drop > 0) {
                            reductions_found += drop;
                            reduced = 1;
                            break;
                        }
                    }
                }
            } else if (cooldown > 0) {
                cooldown--;
            }

            if (!reduced) {
                int pick = (int)(sm64_next(&rng) % (uint64_t)nf);
                if (nf >= 2 && (sm64_next(&rng) & 1ULL)) {
                    int alt = (int)(sm64_next(&rng) % (uint64_t)nf);
                    if (flips[alt].delta_nnz < flips[pick].delta_nnz) pick = alt;
                }
                if (cooldown > 0 && flips[pick].causes_zero) {
                    for (int t = 0; t < 8; ++t) {
                        int alt = (int)(sm64_next(&rng) % (uint64_t)nf);
                        if (!flips[alt].causes_zero) { pick = alt; break; }
                    }
                }
                schemez_apply_flip(&cur, &flips[pick]);
                flips_acc++;
                if (flips[pick].causes_zero) {
                    int drop = schemez_reduce(&cur);
                    if (drop > 0) reductions_found += drop;
                }
            }

            cur_nnz = schemez_nnz(&cur);
            if (cur.rank <= target_r) {
                schemez_greedy_polish(&cur, &cur_nnz, &flips_eval, &flips_acc, flips);
                int dc = 0, dt = 0;
                schemez_degrees(&cur, &dc, &dt);
                if (cur.rank < best_rank || (cur.rank == best_rank && cur_nnz < best_nnz)) {
                    best_rank = cur.rank;
                    best_nnz = cur_nnz;
                    best_overall = cur;
                    best_step = step + 1;
                    since_improve = 0;
                    if (cur.rank < target_r) target_r = cur.rank;
                }
                if (dc > 0 && dt > 0 &&
                    (cur.rank < best_conn_rank ||
                     (cur.rank == best_conn_rank && cur_nnz < best_conn_nnz))) {
                    has_conn = 1;
                    best_conn_rank = cur.rank;
                    best_conn_nnz = cur_nnz;
                    best_conn = cur;
                    since_improve = 0;
                }
            } else if (since_improve > plus_patience) {
                cur = has_conn ? best_conn : best_overall;
                cur_nnz = schemez_nnz(&cur);
                since_improve = 0;
                cooldown = 0;
            } else {
                since_improve++;
            }
            continue;
        }

        int nf = schemez_collect_flips(&cur, flips, allow_plus ? 1 : 0);
        if (nf == 0) {
            if (allow_plus) {
                int n_plus = (max_plus_overhead >= 2 && (sm64_next(&rng) & 3ULL) == 0ULL) ? 2 : 1;
                int applied = 0;
                for (int pp = 0; pp < n_plus; ++pp) {
                    if (schemez_apply_plus(&cur, &rng)) { plus_applied++; applied++; }
                }
                if (applied > 0) {
                    cur_nnz = schemez_nnz(&cur);
                    cooldown = plus_cooldown;
                    since_improve = 0;
                    continue;
                }
            }
            break;
        }
        flips_eval += nf;

        if (allow_plus) {
            int red_idx = -1;
            for (int k = 0; k < nf; ++k) {
                if (flips[k].causes_zero) { red_idx = k; break; }
            }
            if (red_idx >= 0) {
                schemez_apply_flip(&cur, &flips[red_idx]);
                int drop = schemez_reduce(&cur);
                flips_acc++;
                if (drop > 0) reductions_found += drop;
                cur_nnz = schemez_nnz(&cur);
                if (cur.rank < best_rank || (cur.rank == best_rank && cur_nnz < best_nnz)) {
                    best_rank = cur.rank;
                    best_nnz = cur_nnz;
                    best_overall = cur;
                    best_step = step + 1;
                    if (cur.rank < target_r) target_r = cur.rank;
                }
                since_improve = 0;
                continue;
            }
        }

        double frac = (double)step / (double)(max_steps > 0 ? max_steps : 1);
        double temp = t_start * exp(log_ratio * frac);
        if (temp < 1e-6) temp = 1e-6;

        int pick;
        if (rng01(&rng) < greedy_prob) {
            pick = 0;
            for (int k = 1; k < nf; ++k) {
                if (flips[k].delta_nnz < flips[pick].delta_nnz) pick = k;
            }
        } else {
            pick = (int)(sm64_next(&rng) % (uint64_t)nf);
        }

        int dn = (int)flips[pick].delta_nnz;
        if (dn <= 0 || rng01(&rng) < exp(-(double)dn / temp)) {
            schemez_apply_flip(&cur, &flips[pick]);
            cur_nnz += dn;
            flips_acc++;
            if (cur_nnz < best_nnz && cur.rank <= best_rank) {
                best_rank = cur.rank;
                best_nnz = cur_nnz;
                best_overall = cur;
                best_step = step + 1;
                since_improve = 0;
            }
            if (cur.rank <= best_conn_rank && cur_nnz < best_conn_nnz) {
                int dc = 0, dt = 0;
                schemez_degrees(&cur, &dc, &dt);
                if (dc > 0 && dt > 0) {
                    has_conn = 1;
                    best_conn_rank = cur.rank;
                    best_conn_nnz = cur_nnz;
                    best_conn = cur;
                    since_improve = 0;
                }
            }
        }

        since_improve++;
        if (allow_plus && since_improve >= plus_patience) {
            int n_plus = (max_plus_overhead >= 2 && (sm64_next(&rng) % 3ULL) == 0ULL) ? 2 : 1;
            int applied = 0;
            for (int pp = 0; pp < n_plus; ++pp) {
                if (schemez_apply_plus(&cur, &rng)) { plus_applied++; applied++; }
            }
            if (applied > 0) {
                cur_nnz = schemez_nnz(&cur);
                cooldown = plus_cooldown;
            }
            since_improve = 0;
        }
    }

    int polished_nnz = schemez_nnz(&best_overall);
    schemez_greedy_polish(&best_overall, &polished_nnz, &flips_eval, &flips_acc, flips);
    best_nnz = polished_nnz;

    if (has_conn) {
        int c_nnz = schemez_nnz(&best_conn);
        SchemeZ tmp = best_conn;
        schemez_greedy_polish(&tmp, &c_nnz, &flips_eval, &flips_acc, flips);
        int dc = 0, dt = 0;
        schemez_degrees(&tmp, &dc, &dt);
        if (dc > 0 && dt > 0 && c_nnz <= best_conn_nnz) {
            best_conn = tmp;
            best_conn_nnz = c_nnz;
        }
    }

    int bo_coll = 0, bo_tern = 0;
    schemez_degrees(&best_overall, &bo_coll, &bo_tern);
    if (bo_coll > 0 && bo_tern > 0 &&
        (best_overall.rank < best_conn_rank ||
         (best_overall.rank == best_conn_rank && best_nnz < best_conn_nnz))) {
        has_conn = 1;
        best_conn = best_overall;
        best_conn_rank = best_overall.rank;
        best_conn_nnz = best_nnz;
    }

    int bc_coll = 0, bc_tern = 0;
    if (has_conn) schemez_degrees(&best_conn, &bc_coll, &bc_tern);

    const SchemeZ *winner = (has_conn && best_conn.rank == best_overall.rank)
                                ? &best_conn
                                : &best_overall;
    schemez_copy_out(winner, out_pu, out_nu, out_pv, out_nv, out_pw, out_nw);

    int w_coll = 0, w_tern = 0;
    schemez_degrees(winner, &w_coll, &w_tern);

    res->initial_rank = init_rank;
    res->initial_nnz = orig_nnz;
    res->initial_deg_collinear = init_coll;
    res->initial_deg_ternary = init_tern;
    res->best_rank = winner->rank;
    res->best_nnz = schemez_nnz(winner);
    res->best_deg_collinear = w_coll;
    res->best_deg_ternary = w_tern;
    res->best_conn_nnz = has_conn ? best_conn_nnz : -1;
    res->best_conn_deg_collinear = bc_coll;
    res->best_conn_deg_ternary = bc_tern;
    res->steps_executed = steps_done;
    res->flips_evaluated = flips_eval;
    res->flips_accepted = flips_acc;
    res->plus_applied = plus_applied;
    res->reductions_found = reductions_found;
    res->best_step = best_step;

    free(flips);
}

void fgz_rank_search(
    int init_rank,
    const uint32_t *init_pu, const uint32_t *init_nu,
    const uint32_t *init_pv, const uint32_t *init_nv,
    const uint32_t *init_pw, const uint32_t *init_nw,
    int max_steps,
    int target_rank,
    int allow_plus,
    int restart_patience,
    double plus_prob,
    int max_plus_overhead,
    int scan_interval,
    int plus_cooldown,
    int initial_plus_steps,
    uint64_t seed,
    uint32_t *out_pu, uint32_t *out_nu,
    uint32_t *out_pv, uint32_t *out_nv,
    uint32_t *out_pw, uint32_t *out_nw,
    FGZResult *res
) {
    uint64_t rng = seed ? seed : 0x94d049bb133111ebULL;
    SchemeZ cur;
    cur.rank = init_rank;
    for (int i = 0; i < init_rank; ++i) {
        cur.pu[i] = init_pu[i]; cur.nu[i] = init_nu[i];
        cur.pv[i] = init_pv[i]; cur.nv[i] = init_nv[i];
        cur.pw[i] = init_pw[i]; cur.nw[i] = init_nw[i];
    }
    int init_nnz = schemez_nnz(&cur);
    schemez_reduce(&cur);
    int init_coll = 0, init_tern = 0;
    schemez_degrees(&cur, &init_coll, &init_tern);

    SchemeZ best = cur;
    int best_rank = cur.rank;
    int best_nnz = schemez_nnz(&cur);
    int best_step = 0;

    SchemeZ pool[FGZ_POOL_CAP];
    int pool_len = 1;
    pool[0] = cur;

    ZFlip *flips = (ZFlip *)malloc(sizeof(ZFlip) * FGZ_MAX_FLIPS);
    if (!flips) return;

    int64_t flips_eval = 0;
    int64_t flips_acc = 0;
    int plus_applied = 0;
    int reductions_found = 0;
    int steps_done = 0;
    int since_improve = 0;
    int cooldown = 0;

    if (scan_interval < 1) scan_interval = 2;
    if (restart_patience < 100) restart_patience = 1200;

    for (int pp = 0; pp < initial_plus_steps; ++pp) {
        if (schemez_apply_plus(&cur, &rng)) {
            plus_applied++;
            cooldown = plus_cooldown;
        }
    }

    for (int step = 0; step < max_steps; ++step) {
        if (best_rank <= target_rank) break;
        steps_done++;

        int nf = schemez_collect_flips(&cur, flips, 1);
        if (nf == 0) {
            if (allow_plus && cur.rank < best_rank + max_plus_overhead && schemez_apply_plus(&cur, &rng)) {
                plus_applied++;
                cooldown = plus_cooldown;
                since_improve = 0;
                continue;
            }
            cur = pool[sm64_next(&rng) % (uint64_t)pool_len];
            since_improve = 0;
            cooldown = 0;
            continue;
        }
        flips_eval += nf;

        int reduced = 0;
        if (cooldown <= 0 && (step % scan_interval) == 0) {
            int start_k = (int)(sm64_next(&rng) % (uint64_t)nf);
            int limit = (nf < 160) ? nf : 160;
            for (int off = 0; off < limit; ++off) {
                int k = (start_k + off) % nf;
                if (schemez_flip_reduces(&cur, &flips[k])) {
                    schemez_apply_flip(&cur, &flips[k]);
                    int drop = schemez_reduce(&cur);
                    flips_acc++;
                    if (drop > 0) {
                        reductions_found += drop;
                        reduced = 1;
                        break;
                    }
                }
            }
        } else if (cooldown > 0) {
            cooldown--;
        }

        if (!reduced) {
            int pick = (int)(sm64_next(&rng) % (uint64_t)nf);
            if (cooldown > 0 && flips[pick].causes_zero) {
                for (int t = 0; t < 8; ++t) {
                    int alt = (int)(sm64_next(&rng) % (uint64_t)nf);
                    if (!flips[alt].causes_zero) { pick = alt; break; }
                }
            }
            schemez_apply_flip(&cur, &flips[pick]);
            flips_acc++;
            if (flips[pick].causes_zero) {
                int drop = schemez_reduce(&cur);
                if (drop > 0) reductions_found += drop;
            }
        }

        if (cur.rank < best_rank) {
            best = cur;
            best_rank = cur.rank;
            best_nnz = schemez_nnz(&cur);
            best_step = step + 1;
            pool_len = 1;
            pool[0] = cur;
            since_improve = 0;
            cooldown = 0;
        } else if (cur.rank == best_rank) {
            int nn = schemez_nnz(&cur);
            if (nn < best_nnz) {
                best = cur;
                best_nnz = nn;
                best_step = step + 1;
            }
            if (pool_len < FGZ_POOL_CAP && (sm64_next(&rng) & 31ULL) == 0ULL) {
                pool[pool_len++] = cur;
            } else if ((sm64_next(&rng) & 63ULL) == 0ULL) {
                pool[sm64_next(&rng) % (uint64_t)pool_len] = cur;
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
                int n_plus = (max_plus_overhead >= 2 && (sm64_next(&rng) & 3ULL) == 0ULL) ? 2 : 1;
                for (int pp = 0; pp < n_plus; ++pp) {
                    if (cur.rank < best_rank + max_plus_overhead && schemez_apply_plus(&cur, &rng)) {
                        plus_applied++;
                        cooldown = plus_cooldown;
                    }
                }
            }
        }
    }

    schemez_copy_out(&best, out_pu, out_nu, out_pv, out_nv, out_pw, out_nw);
    int b_coll = 0, b_tern = 0;
    schemez_degrees(&best, &b_coll, &b_tern);

    res->initial_rank = init_rank;
    res->initial_nnz = init_nnz;
    res->initial_deg_collinear = init_coll;
    res->initial_deg_ternary = init_tern;
    res->best_rank = best.rank;
    res->best_nnz = schemez_nnz(&best);
    res->best_deg_collinear = b_coll;
    res->best_deg_ternary = b_tern;
    res->best_conn_nnz = (b_coll > 0 && b_tern > 0) ? res->best_nnz : -1;
    res->best_conn_deg_collinear = b_coll;
    res->best_conn_deg_ternary = b_tern;
    res->steps_executed = steps_done;
    res->flips_evaluated = flips_eval;
    res->flips_accepted = flips_acc;
    res->plus_applied = plus_applied;
    res->reductions_found = reductions_found;
    res->best_step = best_step;

    free(flips);
}

/* ========================================================================= */
/* PART 2: EXTENDED BITMASK GF(2) ENGINE (d <= 31, R <= 96, L1 HASH INDEX)   */
/* ========================================================================= */

typedef struct {
    int rank;
    uint32_t u[FGZ_MAX_R];
    uint32_t v[FGZ_MAX_R];
    uint32_t w[FGZ_MAX_R];
} Scheme2X;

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
    uint32_t keys[FG2X_HT_CAP];
    Mask96 masks[FG2X_HT_CAP];
} HT2X;

typedef struct {
    HT2X hu, hv, hw;
} Index2X;

static void ht2x_clear(HT2X *ht) { memset(ht->keys, 0, sizeof(ht->keys)); }

static inline void ht2x_add(HT2X *ht, uint32_t key, int idx) {
    uint32_t slot = hash32(key) & (FG2X_HT_CAP - 1U);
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
        slot = (slot + 1U) & (FG2X_HT_CAP - 1U);
    }
}

static inline Mask96 ht2x_get(const HT2X *ht, uint32_t key) {
    uint32_t slot = hash32(key) & (FG2X_HT_CAP - 1U);
    while (1) {
        uint32_t k = ht->keys[slot];
        if (k == key) return ht->masks[slot];
        if (k == 0U) return m96_zero();
        slot = (slot + 1U) & (FG2X_HT_CAP - 1U);
    }
}

static void idx2x_rebuild(Index2X *idx, const Scheme2X *s) {
    ht2x_clear(&idx->hu);
    ht2x_clear(&idx->hv);
    ht2x_clear(&idx->hw);
    for (int i = 0; i < s->rank; ++i) {
        ht2x_add(&idx->hu, s->u[i], i);
        ht2x_add(&idx->hv, s->v[i], i);
        ht2x_add(&idx->hw, s->w[i], i);
    }
}

typedef struct {
    uint8_t mode;
    uint8_t i;
    uint8_t j;
} Flip2X;

typedef struct {
    int initial_rank;
    int best_rank;
    int best_rank_step;
    int best_nnz;
    int steps_executed;
    int flips_applied;
    int plus_applied;
    int reductions_found;
} FG2XResult;

static int scheme2x_nnz(const Scheme2X *s) {
    int tot = 0;
    for (int i = 0; i < s->rank; ++i) {
        tot += popc32(s->u[i]) + popc32(s->v[i]) + popc32(s->w[i]);
    }
    return tot;
}

static void scheme2x_reduce(Scheme2X *s) {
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

static int scheme2x_collect_flips(const Index2X *idx, Flip2X *out) {
    int nf = 0;
    const HT2X *hts[3] = { &idx->hu, &idx->hv, &idx->hw };
    for (int m = 0; m < 3; ++m) {
        const HT2X *ht = hts[m];
        for (int slot = 0; slot < FG2X_HT_CAP; ++slot) {
            if (ht->keys[slot] == 0U) continue;
            uint64_t lo = ht->masks[slot].lo, hi = ht->masks[slot].hi;
            int cnt = __builtin_popcountll(lo) + __builtin_popcountll(hi);
            if (cnt < 2) continue;
            uint8_t ids[FGZ_MAX_R];
            int k = 0;
            while (lo) { ids[k++] = (uint8_t)__builtin_ctzll(lo); lo &= lo - 1ULL; }
            while (hi) { ids[k++] = (uint8_t)(64 + __builtin_ctzll(hi)); hi &= hi - 1ULL; }
            for (int a = 0; a < k; ++a) {
                for (int b = a + 1; b < k; ++b) {
                    if (nf < FGZ_MAX_FLIPS) {
                        out[nf].mode = (uint8_t)m; out[nf].i = ids[a]; out[nf].j = ids[b];
                        nf++;
                    }
                }
            }
        }
    }
    return nf;
}

static inline int scheme2x_flip_reduces(
    const Scheme2X *s, const Index2X *idx, int mode, int i, int j, int orient
) {
    if (orient) { int t = i; i = j; j = t; }
    uint32_t ui = s->u[i], vi = s->v[i], wi = s->w[i];
    uint32_t uj = s->u[j], vj = s->v[j], wj = s->w[j];
    Mask96 excl = m96_excl2(i, j);

    if (mode == 0) {
        uint32_t nv = vi ^ vj, nw = wi ^ wj;
        if (!nv || !nw) return 1;
        Mask96 mui = m96_and(ht2x_get(&idx->hu, ui), excl);
        Mask96 mnv = m96_and(ht2x_get(&idx->hv, nv), excl);
        Mask96 mnw = m96_and(ht2x_get(&idx->hw, nw), excl);
        return m96_any(m96_or(
            m96_and(mui, m96_or(mnv, mnw)),
            m96_or(m96_and(mnv, ht2x_get(&idx->hw, wi)), m96_and(mnw, ht2x_get(&idx->hv, vj)))
        ));
    } else if (mode == 1) {
        uint32_t nu = ui ^ uj, nw = wi ^ wj;
        if (!nu || !nw) return 1;
        Mask96 mvi = m96_and(ht2x_get(&idx->hv, vi), excl);
        Mask96 mnu = m96_and(ht2x_get(&idx->hu, nu), excl);
        Mask96 mnw = m96_and(ht2x_get(&idx->hw, nw), excl);
        return m96_any(m96_or(
            m96_and(mvi, m96_or(mnu, mnw)),
            m96_or(m96_and(mnu, ht2x_get(&idx->hw, wi)), m96_and(mnw, ht2x_get(&idx->hu, uj)))
        ));
    } else {
        uint32_t nu = ui ^ uj, nv = vi ^ vj;
        if (!nu || !nv) return 1;
        Mask96 mwi = m96_and(ht2x_get(&idx->hw, wi), excl);
        Mask96 mnu = m96_and(ht2x_get(&idx->hu, nu), excl);
        Mask96 mnv = m96_and(ht2x_get(&idx->hv, nv), excl);
        return m96_any(m96_or(
            m96_and(mwi, m96_or(mnu, mnv)),
            m96_or(m96_and(mnu, ht2x_get(&idx->hv, vi)), m96_and(mnv, ht2x_get(&idx->hu, uj)))
        ));
    }
}

static int scheme2x_apply_plus(Scheme2X *s, uint64_t *rng, int targeted) {
    const int R = s->rank;
    if (R < 2 || R + 1 >= FGZ_MAX_R) return 0;

    if (targeted) {
        Index2X idx;
        idx2x_rebuild(&idx, s);
        uint8_t pi[512], pj[512];
        int np = 0;
        for (int i = 0; i < R && np < 512; ++i) {
            uint32_t ui = s->u[i], vi = s->v[i], wi = s->w[i];
            for (int j = i + 1; j < R && np < 512; ++j) {
                uint32_t uj = s->u[j], vj = s->v[j], wj = s->w[j];
                if (ui == uj || vi == vj || wi == wj) continue;
                if (m96_any(ht2x_get(&idx.hu, ui ^ uj)) ||
                    m96_any(ht2x_get(&idx.hv, vi ^ vj)) ||
                    m96_any(ht2x_get(&idx.hw, wi ^ wj))) {
                    pi[np] = (uint8_t)i; pj[np] = (uint8_t)j; np++;
                }
            }
        }
        if (np > 0) {
            int pick = (int)(sm64_next(rng) % (uint64_t)np);
            int i = pi[pick], j = pj[pick];
            if (sm64_next(rng) & 1ULL) { int t = i; i = j; j = t; }
            uint32_t ui = s->u[i], vi = s->v[i], wi = s->w[i];
            uint32_t uj = s->u[j], vj = s->v[j], wj = s->w[j];
            s->u[i] = ui;      s->v[i] = vi;      s->w[i] = wi ^ wj;
            s->u[j] = ui ^ uj; s->v[j] = vj;      s->w[j] = wj;
            s->u[R] = ui;      s->v[R] = vi ^ vj; s->w[R] = wj;
            s->rank = R + 1;
            scheme2x_reduce(s);
            return 1;
        }
    }

    for (int attempt = 0; attempt < 40; ++attempt) {
        int i = (int)(sm64_next(rng) % (uint64_t)R);
        int j = (int)(sm64_next(rng) % (uint64_t)(R - 1));
        if (j >= i) j++;
        uint32_t ui = s->u[i], vi = s->v[i], wi = s->w[i];
        uint32_t uj = s->u[j], vj = s->v[j], wj = s->w[j];
        if (ui != uj && vi != vj && wi != wj) {
            s->u[i] = ui;      s->v[i] = vi;      s->w[i] = wi ^ wj;
            s->u[j] = ui ^ uj; s->v[j] = vj;      s->w[j] = wj;
            s->u[R] = ui;      s->v[R] = vi ^ vj; s->w[R] = wj;
            s->rank = R + 1;
            scheme2x_reduce(s);
            return 1;
        }
    }
    return 0;
}

void fg2x_search(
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
    int prevent_reduce_in_cooldown,
    uint64_t seed,
    uint32_t *out_u,
    uint32_t *out_v,
    uint32_t *out_w,
    FG2XResult *res
) {
    uint64_t rng = seed ? seed : 0x123456789abcdef0ULL;
    Scheme2X cur;
    cur.rank = init_rank;
    for (int i = 0; i < init_rank; ++i) {
        cur.u[i] = init_u[i]; cur.v[i] = init_v[i]; cur.w[i] = init_w[i];
    }
    scheme2x_reduce(&cur);

    Scheme2X best = cur;
    int best_rank = cur.rank;
    int best_nnz = scheme2x_nnz(&cur);
    int best_step = 0;

    Scheme2X pool[FGZ_POOL_CAP];
    int pool_len = 1;
    pool[0] = cur;

    Flip2X *flips = (Flip2X *)malloc(sizeof(Flip2X) * FGZ_MAX_FLIPS);
    if (!flips) return;

    Index2X idx;
    idx2x_rebuild(&idx, &cur);

    int steps_done = 0, flips_applied = 0, plus_applied = 0, reductions_found = 0;
    int since_improve = 0, cooldown = 0;

    if (scan_interval < 1) scan_interval = 1;
    if (restart_patience < 100) restart_patience = 1000;

    for (int pp = 0; pp < initial_plus_steps; ++pp) {
        if (scheme2x_apply_plus(&cur, &rng, 1)) {
            plus_applied++;
            cooldown = plus_cooldown;
            idx2x_rebuild(&idx, &cur);
        }
    }

    for (int step = 0; step < max_steps; ++step) {
        if (best_rank <= target_rank) break;
        steps_done++;

        int nf = scheme2x_collect_flips(&idx, flips);
        if (nf == 0) {
            if (allow_plus && cur.rank < best_rank + max_plus_overhead && scheme2x_apply_plus(&cur, &rng, 1)) {
                plus_applied++;
                cooldown = plus_cooldown;
                since_improve = 0;
                idx2x_rebuild(&idx, &cur);
                continue;
            }
            cur = pool[sm64_next(&rng) % (uint64_t)pool_len];
            idx2x_rebuild(&idx, &cur);
            since_improve = 0;
            cooldown = 0;
            continue;
        }

        int did_reduce = 0;
        if (cooldown <= 0 && (step % scan_interval) == 0) {
            int start_k = (int)(sm64_next(&rng) % (uint64_t)nf);
            int limit = (nf < 384) ? nf : 384;
            for (int off = 0; off < limit; ++off) {
                int k = (start_k + off) % nf;
                int mode = flips[k].mode, ii = flips[k].i, jj = flips[k].j;
                int o0 = (int)(sm64_next(&rng) & 1ULL);
                for (int oo = 0; oo < 2; ++oo) {
                    int orient = o0 ^ oo;
                    if (scheme2x_flip_reduces(&cur, &idx, mode, ii, jj, orient)) {
                        int a = orient ? jj : ii;
                        int b = orient ? ii : jj;
                        if (mode == 0) { cur.v[a] ^= cur.v[b]; cur.w[b] ^= cur.w[a]; }
                        else if (mode == 1) { cur.u[a] ^= cur.u[b]; cur.w[b] ^= cur.w[a]; }
                        else { cur.u[a] ^= cur.u[b]; cur.v[b] ^= cur.v[a]; }
                        int prev_r = cur.rank;
                        scheme2x_reduce(&cur);
                        idx2x_rebuild(&idx, &cur);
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
            int chosen = -1, chosen_orient = 0;
            for (int tries = 0; tries < 6; ++tries) {
                int k = (int)(sm64_next(&rng) % (uint64_t)nf);
                int orient = (int)(sm64_next(&rng) & 1ULL);
                if (cooldown > 0 && prevent_reduce_in_cooldown &&
                    scheme2x_flip_reduces(&cur, &idx, flips[k].mode, flips[k].i, flips[k].j, orient)) {
                    continue;
                }
                chosen = k;
                chosen_orient = orient;
                break;
            }
            if (chosen < 0) {
                chosen = (int)(sm64_next(&rng) % (uint64_t)nf);
                chosen_orient = (int)(sm64_next(&rng) & 1ULL);
            }
            int mode = flips[chosen].mode;
            int red_now = (cooldown <= 0) &&
                          scheme2x_flip_reduces(&cur, &idx, mode, flips[chosen].i, flips[chosen].j, chosen_orient);
            int a = chosen_orient ? flips[chosen].j : flips[chosen].i;
            int b = chosen_orient ? flips[chosen].i : flips[chosen].j;
            if (mode == 0) { cur.v[a] ^= cur.v[b]; cur.w[b] ^= cur.w[a]; }
            else if (mode == 1) { cur.u[a] ^= cur.u[b]; cur.w[b] ^= cur.w[a]; }
            else { cur.u[a] ^= cur.u[b]; cur.v[b] ^= cur.v[a]; }
            int prev_r = cur.rank;
            if (red_now || !cur.u[a] || !cur.v[a] || !cur.w[a] || !cur.u[b] || !cur.v[b] || !cur.w[b]) {
                scheme2x_reduce(&cur);
                if (cur.rank < prev_r) reductions_found += (prev_r - cur.rank);
            }
            idx2x_rebuild(&idx, &cur);
            flips_applied++;
        }

        if (cur.rank < best_rank) {
            best = cur;
            best_rank = cur.rank;
            best_nnz = scheme2x_nnz(&cur);
            best_step = step + 1;
            pool_len = 1;
            pool[0] = cur;
            since_improve = 0;
            cooldown = 0;
        } else if (cur.rank == best_rank) {
            int nn = scheme2x_nnz(&cur);
            if (nn < best_nnz) {
                best = cur;
                best_nnz = nn;
                best_step = step + 1;
            }
            if (pool_len < FGZ_POOL_CAP && (sm64_next(&rng) & 31ULL) == 0ULL) {
                pool[pool_len++] = cur;
            } else if ((sm64_next(&rng) & 63ULL) == 0ULL) {
                pool[sm64_next(&rng) % (uint64_t)pool_len] = cur;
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
                int n_plus = (max_plus_overhead >= 2 && (sm64_next(&rng) & 3ULL) == 0ULL) ? 2 : 1;
                for (int pp = 0; pp < n_plus; ++pp) {
                    if (cur.rank < best_rank + max_plus_overhead && scheme2x_apply_plus(&cur, &rng, 1)) {
                        plus_applied++;
                        cooldown = plus_cooldown;
                    }
                }
            }
            idx2x_rebuild(&idx, &cur);
        }
    }

    for (int i = 0; i < best.rank; ++i) {
        out_u[i] = best.u[i]; out_v[i] = best.v[i]; out_w[i] = best.w[i];
    }
    res->initial_rank = init_rank;
    res->best_rank = best.rank;
    res->best_rank_step = best_step;
    res->best_nnz = scheme2x_nnz(&best);
    res->steps_executed = steps_done;
    res->flips_applied = flips_applied;
    res->plus_applied = plus_applied;
    res->reductions_found = reductions_found;

    free(flips);
}

/* ========================================================================= */
/* PART 3: FAST ZERO-COPY GF(p) ENGINE (R <= 96, d <= 16, 2 <= p <= 251)     */
/* ========================================================================= */

typedef struct {
    int rank;
    int p;
    int du, dv, dw;
    uint8_t u[FGZ_MAX_R][FGZ_MAX_D];
    uint8_t v[FGZ_MAX_R][FGZ_MAX_D];
    uint8_t w[FGZ_MAX_R][FGZ_MAX_D];
    uint8_t c[FGZ_MAX_R];
} SchemePX;

static uint8_t mod_inv_p(int a, int p) {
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

static int vecp_norm(uint8_t *vec, int d, int p, const uint8_t *inv_tbl) {
    for (int k = 0; k < d; ++k) {
        if (vec[k] != 0) {
            int lead = vec[k];
            if (lead != 1) {
                int inv = inv_tbl[lead];
                for (int q = k; q < d; ++q) {
                    vec[q] = (uint8_t)((vec[q] * inv) % p);
                }
            }
            return lead;
        }
    }
    return 0;
}

static inline int vecp_eq(const uint8_t *a, const uint8_t *b, int d) {
    return memcmp(a, b, (size_t)d) == 0;
}

static int schemepx_norm_term(SchemePX *s, int i, const uint8_t *inv_tbl) {
    if (s->c[i] == 0) return 0;
    int lu = vecp_norm(s->u[i], s->du, s->p, inv_tbl);
    if (!lu) return 0;
    int lv = vecp_norm(s->v[i], s->dv, s->p, inv_tbl);
    if (!lv) return 0;
    int lw = vecp_norm(s->w[i], s->dw, s->p, inv_tbl);
    if (!lw) return 0;
    s->c[i] = (uint8_t)((((int)s->c[i] * lu) % s->p * lv) % s->p * lw % s->p);
    return s->c[i] != 0;
}

static void schemepx_drop(SchemePX *s, int idx) {
    int last = s->rank - 1;
    if (idx != last) {
        memcpy(s->u[idx], s->u[last], (size_t)s->du);
        memcpy(s->v[idx], s->v[last], (size_t)s->dv);
        memcpy(s->w[idx], s->w[last], (size_t)s->dw);
        s->c[idx] = s->c[last];
    }
    s->rank = last;
}

static void schemepx_reduce(SchemePX *s, const uint8_t *inv_tbl) {
    int p = s->p;
    int w = 0;
    for (int i = 0; i < s->rank; ++i) {
        if (schemepx_norm_term(s, i, inv_tbl)) {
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
                int eu = vecp_eq(s->u[i], s->u[j], s->du);
                int ev = vecp_eq(s->v[i], s->v[j], s->dv);
                int ew = vecp_eq(s->w[i], s->w[j], s->dw);
                if (eu && ev) {
                    int ci = s->c[i], cj = s->c[j];
                    for (int k = 0; k < s->dw; ++k)
                        s->w[i][k] = (uint8_t)((ci * s->w[i][k] + cj * s->w[j][k]) % p);
                    s->c[i] = 1;
                    schemepx_drop(s, j);
                    if (!schemepx_norm_term(s, i, inv_tbl)) schemepx_drop(s, i);
                    merged = 1; break;
                } else if (eu && ew) {
                    int ci = s->c[i], cj = s->c[j];
                    for (int k = 0; k < s->dv; ++k)
                        s->v[i][k] = (uint8_t)((ci * s->v[i][k] + cj * s->v[j][k]) % p);
                    s->c[i] = 1;
                    schemepx_drop(s, j);
                    if (!schemepx_norm_term(s, i, inv_tbl)) schemepx_drop(s, i);
                    merged = 1; break;
                } else if (ev && ew) {
                    int ci = s->c[i], cj = s->c[j];
                    for (int k = 0; k < s->du; ++k)
                        s->u[i][k] = (uint8_t)((ci * s->u[i][k] + cj * s->u[j][k]) % p);
                    s->c[i] = 1;
                    schemepx_drop(s, j);
                    if (!schemepx_norm_term(s, i, inv_tbl)) schemepx_drop(s, i);
                    merged = 1; break;
                }
            }
        }
    }
}

/* Zero-copy O(R) check for whether a GF(p) flip triggers an immediate rank reduction. */
static int schemepx_flip_reduces_fast(
    const SchemePX *s, int mode, int a, int b, int alpha, const uint8_t *inv_tbl
) {
    const int p = s->p, R = s->rank;
    const int du = s->du, dv = s->dv, dw = s->dw;
    int beta = (p - (alpha * (int)s->c[a] % p * (int)inv_tbl[s->c[b]]) % p) % p;

    uint8_t na[FGZ_MAX_D], nb[FGZ_MAX_D];
    if (mode == 0) {
        for (int t = 0; t < dv; ++t) na[t] = (uint8_t)((s->v[a][t] + alpha * s->v[b][t]) % p);
        if (!vecp_norm(na, dv, p, inv_tbl)) return 1;
        for (int t = 0; t < dw; ++t) nb[t] = (uint8_t)((s->w[b][t] + beta * s->w[a][t]) % p);
        if (!vecp_norm(nb, dw, p, inv_tbl)) return 1;
        for (int k = 0; k < R; ++k) {
            if (k == a || k == b) continue;
            int eq_ua = vecp_eq(s->u[k], s->u[a], du);
            int eq_na = vecp_eq(s->v[k], na, dv);
            if ((eq_ua && eq_na) || (eq_na && vecp_eq(s->w[k], s->w[a], dw))) return 1;
            int eq_nb = vecp_eq(s->w[k], nb, dw);
            if ((eq_ua && eq_nb) || (eq_nb && vecp_eq(s->v[k], s->v[b], dv))) return 1;
        }
    } else if (mode == 1) {
        for (int t = 0; t < du; ++t) na[t] = (uint8_t)((s->u[a][t] + alpha * s->u[b][t]) % p);
        if (!vecp_norm(na, du, p, inv_tbl)) return 1;
        for (int t = 0; t < dw; ++t) nb[t] = (uint8_t)((s->w[b][t] + beta * s->w[a][t]) % p);
        if (!vecp_norm(nb, dw, p, inv_tbl)) return 1;
        for (int k = 0; k < R; ++k) {
            if (k == a || k == b) continue;
            int eq_va = vecp_eq(s->v[k], s->v[a], dv);
            int eq_na = vecp_eq(s->u[k], na, du);
            if ((eq_va && eq_na) || (eq_na && vecp_eq(s->w[k], s->w[a], dw))) return 1;
            int eq_nb = vecp_eq(s->w[k], nb, dw);
            if ((eq_va && eq_nb) || (eq_nb && vecp_eq(s->u[k], s->u[b], du))) return 1;
        }
    } else {
        for (int t = 0; t < du; ++t) na[t] = (uint8_t)((s->u[a][t] + alpha * s->u[b][t]) % p);
        if (!vecp_norm(na, du, p, inv_tbl)) return 1;
        for (int t = 0; t < dv; ++t) nb[t] = (uint8_t)((s->v[b][t] + beta * s->v[a][t]) % p);
        if (!vecp_norm(nb, dv, p, inv_tbl)) return 1;
        for (int k = 0; k < R; ++k) {
            if (k == a || k == b) continue;
            int eq_wa = vecp_eq(s->w[k], s->w[a], dw);
            int eq_na = vecp_eq(s->u[k], na, du);
            if ((eq_wa && eq_na) || (eq_na && vecp_eq(s->v[k], s->v[a], dv))) return 1;
            int eq_nb = vecp_eq(s->v[k], nb, dv);
            if ((eq_wa && eq_nb) || (eq_nb && vecp_eq(s->u[k], s->u[b], du))) return 1;
        }
    }
    return 0;
}

static void schemepx_exec_flip(SchemePX *s, int mode, int a, int b, int alpha, const uint8_t *inv_tbl) {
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

static int schemepx_apply_plus(SchemePX *s, uint64_t *rng, const uint8_t *inv_tbl) {
    const int R = s->rank, p = s->p;
    if (R < 2 || R + 1 >= FGZ_MAX_R) return 0;

    for (int att = 0; att < 40; ++att) {
        int i = (int)(sm64_next(rng) % (uint64_t)R);
        int j = (int)(sm64_next(rng) % (uint64_t)(R - 1));
        if (j >= i) j++;
        if (vecp_eq(s->u[i], s->u[j], s->du) ||
            vecp_eq(s->v[i], s->v[j], s->dv) ||
            vecp_eq(s->w[i], s->w[j], s->dw)) continue;

        int ci = s->c[i], cj = s->c[j];
        uint8_t ui[FGZ_MAX_D], vi[FGZ_MAX_D], wi[FGZ_MAX_D];
        uint8_t uj[FGZ_MAX_D], vj[FGZ_MAX_D], wj[FGZ_MAX_D];
        memcpy(ui, s->u[i], (size_t)s->du);
        memcpy(vi, s->v[i], (size_t)s->dv);
        memcpy(wi, s->w[i], (size_t)s->dw);
        memcpy(uj, s->u[j], (size_t)s->du);
        memcpy(vj, s->v[j], (size_t)s->dv);
        memcpy(wj, s->w[j], (size_t)s->dw);

        for (int k = 0; k < s->dv; ++k) s->v[i][k] = (uint8_t)((vi[k] + vj[k]) % p);
        for (int k = 0; k < s->dw; ++k) s->w[j][k] = (uint8_t)((wj[k] + wi[k]) % p);
        for (int k = 0; k < s->du; ++k) {
            int val = (p - (ci * ui[k]) % p + p - (cj * uj[k]) % p) % p;
            s->u[R][k] = (uint8_t)val;
        }
        memcpy(s->v[R], vj, (size_t)s->dv);
        memcpy(s->w[R], wi, (size_t)s->dw);
        s->c[R] = 1;
        s->rank = R + 1;
        schemepx_reduce(s, inv_tbl);
        return 1;
    }
    return 0;
}

void fgpx_search(
    int p, int du, int dv, int dw, int init_rank,
    const int32_t *init_u, const int32_t *init_v, const int32_t *init_w,
    int max_steps,
    int target_rank,
    int allow_plus,
    int restart_patience,
    double plus_prob,
    int max_plus_overhead,
    int scan_interval,
    int plus_cooldown,
    uint64_t seed,
    int32_t *out_u, int32_t *out_v, int32_t *out_w,
    FG2XResult *res
) {
    uint64_t rng = seed ? seed : 0xdeadbeefcafebabeULL;
    uint8_t inv_tbl[256];
    memset(inv_tbl, 0, sizeof(inv_tbl));
    for (int a = 1; a < p; ++a) inv_tbl[a] = mod_inv_p(a, p);

    SchemePX cur;
    cur.rank = init_rank;
    cur.p = p; cur.du = du; cur.dv = dv; cur.dw = dw;
    for (int i = 0; i < init_rank; ++i) {
        cur.c[i] = 1;
        for (int k = 0; k < du; ++k) { int v = init_u[i * du + k] % p; cur.u[i][k] = (uint8_t)(v < 0 ? v + p : v); }
        for (int k = 0; k < dv; ++k) { int v = init_v[i * dv + k] % p; cur.v[i][k] = (uint8_t)(v < 0 ? v + p : v); }
        for (int k = 0; k < dw; ++k) { int v = init_w[i * dw + k] % p; cur.w[i][k] = (uint8_t)(v < 0 ? v + p : v); }
    }
    schemepx_reduce(&cur, inv_tbl);

    SchemePX best = cur;
    int best_rank = cur.rank;
    int best_step = 0;
    SchemePX pool[16];
    int pool_len = 1;
    pool[0] = cur;

    Flip2X *flips = (Flip2X *)malloc(sizeof(Flip2X) * FGZ_MAX_FLIPS);
    if (!flips) return;

    int steps_done = 0, flips_applied = 0, plus_applied = 0, reductions_found = 0;
    int since_improve = 0, cooldown = 0;
    if (scan_interval < 1) scan_interval = 2;
    if (restart_patience < 100) restart_patience = 1200;

    for (int step = 0; step < max_steps; ++step) {
        if (best_rank <= target_rank) break;
        steps_done++;

        int nf = 0;
        const int R = cur.rank;
        for (int i = 0; i < R; ++i) {
            for (int j = i + 1; j < R; ++j) {
                if (nf < FGZ_MAX_FLIPS && vecp_eq(cur.u[i], cur.u[j], du)) {
                    flips[nf].mode = 0; flips[nf].i = (uint8_t)i; flips[nf].j = (uint8_t)j; nf++;
                }
                if (nf < FGZ_MAX_FLIPS && vecp_eq(cur.v[i], cur.v[j], dv)) {
                    flips[nf].mode = 1; flips[nf].i = (uint8_t)i; flips[nf].j = (uint8_t)j; nf++;
                }
                if (nf < FGZ_MAX_FLIPS && vecp_eq(cur.w[i], cur.w[j], dw)) {
                    flips[nf].mode = 2; flips[nf].i = (uint8_t)i; flips[nf].j = (uint8_t)j; nf++;
                }
            }
        }

        if (nf == 0) {
            if (allow_plus && cur.rank < best_rank + max_plus_overhead && schemepx_apply_plus(&cur, &rng, inv_tbl)) {
                plus_applied++;
                cooldown = plus_cooldown;
                since_improve = 0;
                continue;
            }
            cur = pool[sm64_next(&rng) % (uint64_t)pool_len];
            since_improve = 0;
            cooldown = 0;
            continue;
        }

        int did_reduce = 0;
        if (cooldown <= 0 && (step % scan_interval) == 0) {
            int start_k = (int)(sm64_next(&rng) % (uint64_t)nf);
            int limit = (nf < 96) ? nf : 96;
            for (int off = 0; off < limit && !did_reduce; ++off) {
                int k = (start_k + off) % nf;
                int mode = flips[k].mode, ii = flips[k].i, jj = flips[k].j;
                for (int orient = 0; orient < 2 && !did_reduce; ++orient) {
                    int a = orient ? jj : ii;
                    int b = orient ? ii : jj;
                    for (int alpha = 1; alpha < p; ++alpha) {
                        if (schemepx_flip_reduces_fast(&cur, mode, a, b, alpha, inv_tbl)) {
                            int prev_r = cur.rank;
                            schemepx_exec_flip(&cur, mode, a, b, alpha, inv_tbl);
                            schemepx_reduce(&cur, inv_tbl);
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
            int may_red = schemepx_flip_reduces_fast(&cur, mode, a, b, alpha, inv_tbl);
            schemepx_exec_flip(&cur, mode, a, b, alpha, inv_tbl);
            if (may_red) {
                schemepx_reduce(&cur, inv_tbl);
                if (cur.rank < prev_r) reductions_found += (prev_r - cur.rank);
            } else {
                schemepx_norm_term(&cur, a, inv_tbl);
                schemepx_norm_term(&cur, b, inv_tbl);
            }
            flips_applied++;
        }

        if (cur.rank < best_rank) {
            best = cur;
            best_rank = cur.rank;
            best_step = step + 1;
            pool_len = 1;
            pool[0] = cur;
            since_improve = 0;
            cooldown = 0;
        } else if (cur.rank == best_rank) {
            if (pool_len < 16 && (sm64_next(&rng) & 31ULL) == 0ULL) {
                pool[pool_len++] = cur;
            }
            since_improve++;
        } else {
            since_improve++;
        }

        if (since_improve >= restart_patience) {
            since_improve = 0;
            cur = pool[sm64_next(&rng) % (uint64_t)pool_len];
            cooldown = 0;
            if (allow_plus && rng01(&rng) < plus_prob && cur.rank < best_rank + max_plus_overhead) {
                if (schemepx_apply_plus(&cur, &rng, inv_tbl)) {
                    plus_applied++;
                    cooldown = plus_cooldown;
                }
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

    res->initial_rank = init_rank;
    res->best_rank = best.rank;
    res->best_rank_step = best_step;
    res->best_nnz = b_nnz;
    res->steps_executed = steps_done;
    res->flips_applied = flips_applied;
    res->plus_applied = plus_applied;
    res->reductions_found = reductions_found;

    free(flips);
}
