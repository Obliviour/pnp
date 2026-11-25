/*
 * c_cdcl_xor.c — Standalone C99 (-O3 -std=c99 -Wall -Wextra -Werror) In-Search
 * CDCL(+) Solver combining 2-Watched-Literal 1-UIP CNF CDCL (VSIDS Binary Max-Heap,
 * Phase-Saving, Luby Restarts, LBD Clause DB Reduction, Zero-Overhead LBD Histogram
 * & Depth Telemetry) with Dynamic Multi-Word Bitset GF(2) Gaussian Elimination:
 *   - Automatic XOR extraction (2-var, 3-var, 4-var unguarded & 1/2-guarded 3-XORs)
 *   - Explicit arbitrary-width (guarded or unguarded) XOR constraint ingestion
 *   - Forward elimination with bitset row-provenance & GF(2) conflict detection
 *   - Minimal GF(2)-witness reason-clause learning for 1-UIP non-chronological backjumping
 *   - Exact RREF back-substitution for GF(2) unit propagation with minimal reasons
 *
 * Designed for pnp-lab Wave 17 (H-183 .. H-192).
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* -------------------------------------------------------------------------
 * Public C ABI Output Struct
 * ------------------------------------------------------------------------- */

typedef struct {
    int32_t status;           /* 1 = SAT, 0 = UNSAT, -1 = LIMIT, -2 = ERROR */
    int64_t decisions;
    int64_t propagations;
    int64_t conflicts;
    int64_t learned_clauses;
    int64_t backjumps;
    int64_t restarts;

    /* GF(2) / XOR telemetry */
    int64_t xor_extracted;
    int64_t xor_total;
    int64_t xor_conflicts;
    int64_t xor_propagations;
    int64_t gf2_checks;
    int64_t total_xor_reason_len;

    /* Zero-overhead LBD histogram & depth telemetry (H-192) */
    int64_t lbd_hist[5];      /* [0]=LBD 0, [1]=LBD 1, [2]=LBD 2, [3]=LBD 3, [4]=LBD >= 4 */
    int64_t sum_decision_depth;
    int64_t max_decision_depth;
    int64_t sum_conflict_depth;

    int32_t n_vars;
    int8_t *model;            /* length n_vars if status == 1, else NULL */
} CdclXorOutput;

/* -------------------------------------------------------------------------
 * Dynamic Vector Helpers
 * ------------------------------------------------------------------------- */

typedef struct {
    int32_t *data;
    int32_t len;
    int32_t cap;
} IntVec;

static void iv_init(IntVec *v) {
    v->data = NULL;
    v->len = 0;
    v->cap = 0;
}

static void iv_free(IntVec *v) {
    free(v->data);
    v->data = NULL;
    v->len = 0;
    v->cap = 0;
}

static int iv_reserve(IntVec *v, int32_t need) {
    if (need <= v->cap) return 1;
    int32_t ncap = v->cap ? v->cap : 16;
    while (ncap < need) {
        if (ncap > (1 << 29)) return 0;
        ncap <<= 1;
    }
    int32_t *nd = (int32_t *)realloc(v->data, (size_t)ncap * sizeof(int32_t));
    if (!nd) return 0;
    v->data = nd;
    v->cap = ncap;
    return 1;
}

static int iv_push(IntVec *v, int32_t x) {
    if (v->len == v->cap) {
        if (!iv_reserve(v, v->cap ? v->cap * 2 : 16)) return 0;
    }
    v->data[v->len++] = x;
    return 1;
}

typedef struct {
    int32_t cid;
    int32_t blocker;
} Watch;

typedef struct {
    Watch *data;
    int32_t len;
    int32_t cap;
} WatchVec;

static void wv_init(WatchVec *v) {
    v->data = NULL;
    v->len = 0;
    v->cap = 0;
}

static void wv_free(WatchVec *v) {
    free(v->data);
    v->data = NULL;
    v->len = 0;
    v->cap = 0;
}

static int wv_push(WatchVec *v, int32_t cid, int32_t blocker) {
    if (v->len == v->cap) {
        int32_t ncap = v->cap ? v->cap * 2 : 8;
        Watch *nd = (Watch *)realloc(v->data, (size_t)ncap * sizeof(Watch));
        if (!nd) return 0;
        v->data = nd;
        v->cap = ncap;
    }
    v->data[v->len].cid = cid;
    v->data[v->len].blocker = blocker;
    v->len++;
    return 1;
}

/* -------------------------------------------------------------------------
 * Clause & XOR Equation Structures
 * ------------------------------------------------------------------------- */

typedef struct {
    int32_t start;
    int32_t len;
    int32_t lbd;
    uint8_t learned;
    uint8_t deleted;
} ClauseHdr;

typedef struct {
    int32_t guard_start;
    int32_t guard_len;
    int32_t mask_offset; /* index into xor_masks (in units of n_words) */
    uint8_t rhs;
} XorEq;

typedef struct {
    int32_t g0;
    int32_t g1;
    int32_t v0;
    int32_t v1;
    int32_t v2;
    int32_t v3;
    uint8_t pol;
} XorCand;

/* -------------------------------------------------------------------------
 * Solver State
 * ------------------------------------------------------------------------- */

typedef struct {
    int32_t n_vars;
    int32_t n_words;
    int32_t n_orig_clauses;
    int32_t enable_lbd_reduce;
    int32_t reason_learning;
    int32_t oom;

    /* Watched clause store */
    ClauseHdr *clauses;
    int32_t n_clauses;
    int32_t cap_clauses;
    IntVec lit_pool;
    WatchVec *watches; /* length 2 * n_vars */

    /* Assignment & implication graph */
    int8_t *value;       /* -1 unassigned, 0 False, 1 True */
    int8_t *saved_phase; /* 0 or 1 */
    int32_t *level;      /* decision level or -1 */
    int32_t *reason;     /* watched cid or -1 */
    int32_t *trail;
    int32_t trail_len;
    int32_t *trail_lim;
    int32_t dlevel;
    int32_t qhead;

    /* VSIDS binary max-heap */
    double *activity;
    double var_inc;
    double var_decay;
    int32_t *heap;
    int32_t *heap_pos;
    int32_t heap_sz;

    /* Scratch arrays for conflict analysis & LBD */
    uint8_t *seen;
    int32_t *seen_list;
    int32_t *lbd_mark;
    int32_t lbd_stamp;
    IntVec tmp_learned;
    IntVec tmp_xor_reason;

    /* LBD reduction accounting */
    int32_t active_learned;
    int32_t reduce_limit;

    /* XOR constraint store */
    XorEq *xors;
    int32_t n_xors;
    int32_t cap_xors;
    IntVec xor_guard_pool;
    uint64_t *xor_masks; /* length cap_xors * n_words */
    int32_t n_eq_words;

    /* Preallocated GF(2) workspace (zero malloc in hot loop) */
    uint64_t *gf2_rem;
    uint64_t *gf2_prov;
    uint8_t *gf2_rhs;
    int32_t *gf2_active_idx;
    int32_t *gf2_pivot_row;
    int32_t *gf2_pivot_vars;
    uint64_t *gf2_assigned;
    uint64_t *gf2_true;
    uint64_t *gf2_comb;
    uint64_t *gf2_tmp_rem;
    uint64_t *gf2_tmp_prov;
    int32_t *gf2_lit_mark;
    int32_t gf2_lit_stamp;

    /* Init conflict flags */
    int32_t unsat_at_init;

    /* Stats */
    int64_t decisions;
    int64_t propagations;
    int64_t conflicts;
    int64_t learned_clauses;
    int64_t backjumps;
    int64_t restarts;

    int64_t xor_extracted;
    int64_t xor_conflicts;
    int64_t xor_propagations;
    int64_t gf2_checks;
    int64_t total_xor_reason_len;

    int64_t lbd_hist[5];
    int64_t sum_decision_depth;
    int64_t max_decision_depth;
    int64_t sum_conflict_depth;
} Solver;

static inline int32_t encode_lit(int32_t lit) {
    if (lit > 0) {
        return (lit - 1) << 1;
    } else {
        return (((-lit) - 1) << 1) | 1;
    }
}

static inline int8_t lit_val(const Solver *S, int32_t enc) {
    int8_t v = S->value[enc >> 1];
    if (v < 0) return -1;
    return (int8_t)(v ^ (enc & 1));
}

static int64_t luby(int64_t i) {
    int64_t k = 1;
    while (((int64_t)1 << k) - 1 < i) {
        k++;
    }
    if (i == ((int64_t)1 << k) - 1) {
        return (int64_t)1 << (k - 1);
    }
    return luby(i - ((int64_t)1 << (k - 1)) + 1);
}

static void sort_int32(int32_t *a, int32_t n) {
    if (n <= 1) return;
    if (n <= 32) {
        for (int32_t i = 1; i < n; i++) {
            int32_t key = a[i];
            int32_t j = i - 1;
            while (j >= 0 && a[j] > key) {
                a[j + 1] = a[j];
                j--;
            }
            a[j + 1] = key;
        }
        return;
    }
    int32_t gap = 1;
    while (gap < n / 3) gap = 3 * gap + 1;
    while (gap >= 1) {
        for (int32_t i = gap; i < n; i++) {
            int32_t key = a[i];
            int32_t j = i;
            while (j >= gap && a[j - gap] > key) {
                a[j] = a[j - gap];
                j -= gap;
            }
            a[j] = key;
        }
        gap /= 3;
    }
}

/* -------------------------------------------------------------------------
 * VSIDS Binary Max-Heap
 * ------------------------------------------------------------------------- */

static inline int heap_higher(const Solver *S, int32_t v1, int32_t v2) {
    double a1 = S->activity[v1];
    double a2 = S->activity[v2];
    if (a1 != a2) return a1 > a2;
    return v1 < v2;
}

static void heap_sift_up(Solver *S, int32_t i) {
    int32_t v = S->heap[i];
    while (i > 0) {
        int32_t p = (i - 1) >> 1;
        int32_t pv = S->heap[p];
        if (!heap_higher(S, v, pv)) break;
        S->heap[i] = pv;
        S->heap_pos[pv] = i;
        i = p;
    }
    S->heap[i] = v;
    S->heap_pos[v] = i;
}

static void heap_sift_down(Solver *S, int32_t i) {
    int32_t v = S->heap[i];
    int32_t sz = S->heap_sz;
    while (1) {
        int32_t l = (i << 1) + 1;
        if (l >= sz) break;
        int32_t r = l + 1;
        int32_t best = l;
        if (r < sz && heap_higher(S, S->heap[r], S->heap[l])) {
            best = r;
        }
        int32_t bv = S->heap[best];
        if (!heap_higher(S, bv, v)) break;
        S->heap[i] = bv;
        S->heap_pos[bv] = i;
        i = best;
    }
    S->heap[i] = v;
    S->heap_pos[v] = i;
}

static void heap_insert(Solver *S, int32_t v) {
    if (S->heap_pos[v] != -1) return;
    int32_t i = S->heap_sz++;
    S->heap[i] = v;
    S->heap_pos[v] = i;
    heap_sift_up(S, i);
}

static int32_t heap_pop(Solver *S) {
    int32_t top = S->heap[0];
    S->heap_pos[top] = -1;
    S->heap_sz--;
    if (S->heap_sz > 0) {
        S->heap[0] = S->heap[S->heap_sz];
        S->heap_pos[S->heap[0]] = 0;
        heap_sift_down(S, 0);
    }
    return top;
}

static void bump_var(Solver *S, int32_t v) {
    S->activity[v] += S->var_inc;
    if (S->activity[v] > 1e100) {
        for (int32_t i = 0; i < S->n_vars; i++) {
            S->activity[i] *= 1e-100;
        }
        S->var_inc *= 1e-100;
    }
    if (S->heap_pos[v] != -1) {
        heap_sift_up(S, S->heap_pos[v]);
    }
}

static inline void decay_activities(Solver *S) {
    S->var_inc /= S->var_decay;
}

/* -------------------------------------------------------------------------
 * Watched Clause Addition, Enqueue, Backjump
 * ------------------------------------------------------------------------- */

static int32_t add_watched_clause(
    Solver *S,
    const int32_t *lits,
    int32_t len,
    int32_t lbd,
    uint8_t learned
) {
    if (S->n_clauses == S->cap_clauses) {
        int32_t ncap = S->cap_clauses ? (S->cap_clauses << 1) : 256;
        ClauseHdr *nc = (ClauseHdr *)realloc(S->clauses, (size_t)ncap * sizeof(ClauseHdr));
        if (!nc) {
            S->oom = 1;
            return -1;
        }
        S->clauses = nc;
        S->cap_clauses = ncap;
    }
    int32_t start = S->lit_pool.len;
    if (!iv_reserve(&S->lit_pool, start + len)) {
        S->oom = 1;
        return -1;
    }
    memcpy(S->lit_pool.data + start, lits, (size_t)len * sizeof(int32_t));
    S->lit_pool.len += len;

    int32_t cid = S->n_clauses++;
    S->clauses[cid].start = start;
    S->clauses[cid].len = len;
    S->clauses[cid].lbd = lbd;
    S->clauses[cid].learned = learned;
    S->clauses[cid].deleted = 0;

    if (!wv_push(&S->watches[lits[0] ^ 1], cid, lits[1]) ||
        !wv_push(&S->watches[lits[1] ^ 1], cid, lits[0])) {
        S->oom = 1;
        return -1;
    }
    if (learned) {
        S->active_learned++;
    }
    return cid;
}

static int enqueue(Solver *S, int32_t lit, int32_t reason_cid) {
    int8_t cur = lit_val(S, lit);
    if (cur != -1) {
        return cur == 1;
    }
    int32_t v = lit >> 1;
    int8_t pol = (int8_t)((lit & 1) == 0 ? 1 : 0);
    S->value[v] = pol;
    S->saved_phase[v] = pol;
    S->level[v] = S->dlevel;
    S->reason[v] = reason_cid;
    S->trail[S->trail_len++] = lit;
    return 1;
}

static void backjump(Solver *S, int32_t target_level) {
    if (S->dlevel <= target_level) return;
    int32_t cut = S->trail_lim[target_level];
    while (S->trail_len > cut) {
        int32_t lit = S->trail[--S->trail_len];
        int32_t v = lit >> 1;
        S->value[v] = -1;
        S->level[v] = -1;
        S->reason[v] = -1;
        heap_insert(S, v);
    }
    S->dlevel = target_level;
    S->qhead = S->trail_len;
}

/* -------------------------------------------------------------------------
 * XOR Storage & Automatic Extraction from CNF
 * ------------------------------------------------------------------------- */

static int add_xor_eq(
    Solver *S,
    const int32_t *guard_encs,
    int32_t guard_len,
    const int32_t *var_ids_0based,
    int32_t n_eq_vars,
    uint8_t rhs
) {
    if (S->n_xors == S->cap_xors) {
        int32_t ncap = S->cap_xors ? (S->cap_xors << 1) : 64;
        XorEq *nx = (XorEq *)realloc(S->xors, (size_t)ncap * sizeof(XorEq));
        if (!nx) {
            S->oom = 1;
            return 0;
        }
        S->xors = nx;
        uint64_t *nm = (uint64_t *)realloc(
            S->xor_masks, (size_t)ncap * (size_t)S->n_words * sizeof(uint64_t)
        );
        if (!nm) {
            S->oom = 1;
            return 0;
        }
        S->xor_masks = nm;
        S->cap_xors = ncap;
    }

    int32_t gstart = S->xor_guard_pool.len;
    for (int32_t i = 0; i < guard_len; i++) {
        if (!iv_push(&S->xor_guard_pool, guard_encs[i])) {
            S->oom = 1;
            return 0;
        }
    }

    int32_t xid = S->n_xors++;
    int32_t moff = xid * S->n_words;
    uint64_t *mask = S->xor_masks + moff;
    memset(mask, 0, (size_t)S->n_words * sizeof(uint64_t));
    for (int32_t i = 0; i < n_eq_vars; i++) {
        int32_t v = var_ids_0based[i];
        if (v < 0 || v >= S->n_vars) {
            S->oom = 1;
            return 0;
        }
        mask[v >> 6] ^= ((uint64_t)1 << (v & 63));
    }

    S->xors[xid].guard_start = gstart;
    S->xors[xid].guard_len = guard_len;
    S->xors[xid].mask_offset = moff;
    S->xors[xid].rhs = (uint8_t)(rhs & 1);
    return 1;
}

static int cmp_xor_cand(const void *a, const void *b) {
    const XorCand *xa = (const XorCand *)a;
    const XorCand *xb = (const XorCand *)b;
    if (xa->g0 != xb->g0) return (xa->g0 < xb->g0) ? -1 : 1;
    if (xa->g1 != xb->g1) return (xa->g1 < xb->g1) ? -1 : 1;
    if (xa->v0 != xb->v0) return (xa->v0 < xb->v0) ? -1 : 1;
    if (xa->v1 != xb->v1) return (xa->v1 < xb->v1) ? -1 : 1;
    if (xa->v2 != xb->v2) return (xa->v2 < xb->v2) ? -1 : 1;
    if (xa->v3 != xb->v3) return (xa->v3 < xb->v3) ? -1 : 1;
    return (int)xa->pol - (int)xb->pol;
}

static int cand_push(XorCand **arr, int32_t *len, int32_t *cap, XorCand c) {
    if (*len == *cap) {
        int32_t ncap = (*cap) ? (*cap << 1) : 256;
        XorCand *na = (XorCand *)realloc(*arr, (size_t)ncap * sizeof(XorCand));
        if (!na) return 0;
        *arr = na;
        *cap = ncap;
    }
    (*arr)[(*len)++] = c;
    return 1;
}

static int extract_xors_from_cands(Solver *S, XorCand *cands, int32_t n_cands) {
    if (n_cands <= 0) return 1;
    qsort(cands, (size_t)n_cands, sizeof(XorCand), cmp_xor_cand);

    /* Bitmasks for even/odd negative-literal parity:
     * 2-var: even = {00, 11} = 0x09 (rhs=1), odd = {01, 10} = 0x06 (rhs=0)
     * 3-var: even = {000,011,101,110} = 0x69 (rhs=1), odd = {001,010,100,111} = 0x96 (rhs=0)
     * 4-var: even = 0x6996 (rhs=1), odd = 0x9669 (rhs=0)
     */
    const uint32_t EVEN2 = 0x09u, ODD2 = 0x06u;
    const uint32_t EVEN3 = 0x69u, ODD3 = 0x96u;
    const uint32_t EVEN4 = 0x6996u, ODD4 = 0x9669u;

    int32_t i = 0;
    while (i < n_cands) {
        XorCand base = cands[i];
        uint32_t pmask = 0;
        while (i < n_cands &&
               cands[i].g0 == base.g0 && cands[i].g1 == base.g1 &&
               cands[i].v0 == base.v0 && cands[i].v1 == base.v1 &&
               cands[i].v2 == base.v2 && cands[i].v3 == base.v3) {
            pmask |= (1u << cands[i].pol);
            i++;
        }

        int32_t guards[2];
        int32_t glen = 0;
        if (base.g0 >= 0) guards[glen++] = base.g0;
        if (base.g1 >= 0) guards[glen++] = base.g1;

        int32_t vars[4];
        int32_t vlen = 0;
        uint32_t ev_m = 0, od_m = 0;
        if (base.v2 < 0) {
            vars[0] = base.v0;
            vars[1] = base.v1;
            vlen = 2;
            ev_m = EVEN2;
            od_m = ODD2;
        } else if (base.v3 < 0) {
            vars[0] = base.v0;
            vars[1] = base.v1;
            vars[2] = base.v2;
            vlen = 3;
            ev_m = EVEN3;
            od_m = ODD3;
        } else {
            vars[0] = base.v0;
            vars[1] = base.v1;
            vars[2] = base.v2;
            vars[3] = base.v3;
            vlen = 4;
            ev_m = EVEN4;
            od_m = ODD4;
        }

        if ((pmask & ev_m) == ev_m) {
            if (!add_xor_eq(S, guards, glen, vars, vlen, 1)) return 0;
            S->xor_extracted++;
        }
        if ((pmask & od_m) == od_m) {
            if (!add_xor_eq(S, guards, glen, vars, vlen, 0)) return 0;
            S->xor_extracted++;
        }
    }
    return 1;
}

/* -------------------------------------------------------------------------
 * 2-Watched-Literal BCP
 * ------------------------------------------------------------------------- */

static int32_t propagate_bcp(Solver *S) {
    while (S->qhead < S->trail_len) {
        int32_t p = S->trail[S->qhead++];
        S->propagations++;
        int32_t false_lit = p ^ 1;

        WatchVec *ws = &S->watches[p];
        int32_t i = 0;
        int32_t j = 0;
        int32_t wlen = ws->len;
        Watch *wdata = ws->data;

        while (i < wlen) {
            Watch w = wdata[i];
            if (lit_val(S, w.blocker) == 1) {
                wdata[j++] = w;
                i++;
                continue;
            }
            int32_t cid = w.cid;
            ClauseHdr *ch = &S->clauses[cid];
            if (ch->deleted) {
                i++;
                continue;
            }
            int32_t *cl = S->lit_pool.data + ch->start;
            int32_t clen = ch->len;

            if (cl[0] == false_lit) {
                cl[0] = cl[1];
                cl[1] = false_lit;
            }
            int32_t first = cl[0];
            Watch new_w = {cid, first};
            if (lit_val(S, first) == 1) {
                wdata[j++] = new_w;
                i++;
                continue;
            }

            int found = 0;
            for (int32_t k = 2; k < clen; k++) {
                if (lit_val(S, cl[k]) != 0) {
                    cl[1] = cl[k];
                    cl[k] = false_lit;
                    if (!wv_push(&S->watches[cl[1] ^ 1], cid, first)) {
                        S->oom = 1;
                        return -2;
                    }
                    found = 1;
                    break;
                }
            }
            if (found) {
                i++;
                continue;
            }

            wdata[j++] = new_w;
            i++;

            if (lit_val(S, first) == 0) {
                while (i < wlen) {
                    wdata[j++] = wdata[i++];
                }
                ws->len = j;
                return cid;
            }
            enqueue(S, first, cid);
        }
        ws->len = j;
    }
    return -1;
}

/* -------------------------------------------------------------------------
 * LBD Computation & Learned Clause DB Reduction
 * ------------------------------------------------------------------------- */

static int32_t compute_lbd(Solver *S, const int32_t *lits, int32_t len) {
    S->lbd_stamp++;
    int32_t stamp = S->lbd_stamp;
    int32_t lbd = 0;
    for (int32_t i = 0; i < len; i++) {
        int32_t lv = S->level[lits[i] >> 1];
        if (lv >= 0 && S->lbd_mark[lv] != stamp) {
            S->lbd_mark[lv] = stamp;
            lbd++;
        }
    }
    return lbd;
}

typedef struct {
    int32_t cid;
    int32_t lbd;
    int32_t len;
} RedCand;

static int cmp_red_cand(const void *a, const void *b) {
    const RedCand *ra = (const RedCand *)a;
    const RedCand *rb = (const RedCand *)b;
    if (ra->lbd != rb->lbd) return rb->lbd - ra->lbd;
    if (ra->len != rb->len) return rb->len - ra->len;
    return ra->cid - rb->cid;
}

static void reduce_db(Solver *S) {
    int32_t count = 0;
    for (int32_t cid = S->n_orig_clauses; cid < S->n_clauses; cid++) {
        ClauseHdr *ch = &S->clauses[cid];
        if (!ch->learned || ch->deleted) continue;
        if (ch->len <= 2 || ch->lbd <= 2) continue;
        int32_t first_v = S->lit_pool.data[ch->start] >> 1;
        if (S->reason[first_v] == cid) continue;
        count++;
    }
    if (count < 64) {
        S->reduce_limit += 500;
        return;
    }

    RedCand *cands = (RedCand *)malloc((size_t)count * sizeof(RedCand));
    if (!cands) return;
    int32_t idx = 0;
    for (int32_t cid = S->n_orig_clauses; cid < S->n_clauses; cid++) {
        ClauseHdr *ch = &S->clauses[cid];
        if (!ch->learned || ch->deleted) continue;
        if (ch->len <= 2 || ch->lbd <= 2) continue;
        int32_t first_v = S->lit_pool.data[ch->start] >> 1;
        if (S->reason[first_v] == cid) continue;
        cands[idx].cid = cid;
        cands[idx].lbd = ch->lbd;
        cands[idx].len = ch->len;
        idx++;
    }
    qsort(cands, (size_t)idx, sizeof(RedCand), cmp_red_cand);

    int32_t to_del = idx / 2;
    for (int32_t k = 0; k < to_del; k++) {
        S->clauses[cands[k].cid].deleted = 1;
        S->active_learned--;
    }
    free(cands);

    int32_t n_lits = 2 * S->n_vars;
    for (int32_t l = 0; l < n_lits; l++) {
        WatchVec *ws = &S->watches[l];
        int32_t j = 0;
        for (int32_t i = 0; i < ws->len; i++) {
            if (!S->clauses[ws->data[i].cid].deleted) {
                ws->data[j++] = ws->data[i];
            }
        }
        ws->len = j;
    }
    S->reduce_limit += 500;
}

/* -------------------------------------------------------------------------
 * Dynamic Bitset GF(2) Gaussian Elimination (Conflict + RREF Unit Prop)
 * ------------------------------------------------------------------------- */

static inline int32_t first_set_bit(const uint64_t *words, int32_t n_words) {
    for (int32_t w = 0; w < n_words; w++) {
        uint64_t x = words[w];
        if (x != 0ULL) {
            return (w << 6) + __builtin_ctzll(x);
        }
    }
    return -1;
}

static inline int is_singleton_bit(const uint64_t *words, int32_t n_words, int32_t bit_idx) {
    int32_t target_w = bit_idx >> 6;
    uint64_t target_m = (uint64_t)1 << (bit_idx & 63);
    for (int32_t w = 0; w < n_words; w++) {
        uint64_t expect = (w == target_w) ? target_m : 0ULL;
        if (words[w] != expect) return 0;
    }
    return 1;
}

/* Build exact minimal GF(2)-witness reason clause into S->tmp_xor_reason.
 * If implied_lit >= 0, places implied_lit at index 0 followed by all falsified
 * witness literals (guards + odd-parity assigned variables).
 */
static int build_minimal_xor_reason(
    Solver *S,
    const uint64_t *prov,
    int32_t n_active_words,
    int32_t implied_lit
) {
    S->tmp_xor_reason.len = 0;
    if (implied_lit >= 0) {
        if (!iv_push(&S->tmp_xor_reason, implied_lit)) {
            S->oom = 1;
            return 0;
        }
    }

    int32_t nw = S->n_words;
    memset(S->gf2_comb, 0, (size_t)nw * sizeof(uint64_t));

    S->gf2_lit_stamp++;
    int32_t stamp = S->gf2_lit_stamp;

    for (int32_t ew = 0; ew < n_active_words; ew++) {
        uint64_t pm = prov[ew];
        while (pm != 0ULL) {
            int32_t b = __builtin_ctzll(pm);
            pm &= pm - 1ULL;
            int32_t aidx = (ew << 6) + b;
            int32_t xid = S->gf2_active_idx[aidx];
            const XorEq *eq = &S->xors[xid];

            /* All guard literals of active equations in provenance are FALSE on trail */
            const int32_t *gs = S->xor_guard_pool.data + eq->guard_start;
            for (int32_t k = 0; k < eq->guard_len; k++) {
                int32_t gl = gs[k];
                if (S->gf2_lit_mark[gl] != stamp) {
                    S->gf2_lit_mark[gl] = stamp;
                    if (!iv_push(&S->tmp_xor_reason, gl)) {
                        S->oom = 1;
                        return 0;
                    }
                }
            }

            /* Symmetric difference over GF(2) of assigned variables */
            const uint64_t *om = S->xor_masks + eq->mask_offset;
            for (int32_t w = 0; w < nw; w++) {
                S->gf2_comb[w] ^= (om[w] & S->gf2_assigned[w]);
            }
        }
    }

    for (int32_t w = 0; w < nw; w++) {
        uint64_t cm = S->gf2_comb[w];
        while (cm != 0ULL) {
            int32_t b = __builtin_ctzll(cm);
            cm &= cm - 1ULL;
            int32_t v = (w << 6) + b;
            int32_t false_lit = (S->value[v] == 1) ? ((v << 1) | 1) : (v << 1);
            if (S->gf2_lit_mark[false_lit] != stamp) {
                S->gf2_lit_mark[false_lit] = stamp;
                if (!iv_push(&S->tmp_xor_reason, false_lit)) {
                    S->oom = 1;
                    return 0;
                }
            }
        }
    }

    return 1;
}

/* Return values:
 *   0  : no conflict, no propagation
 *   1  : no conflict, at least one GF(2) unit propagation enqueued
 *  -1  : GF(2) conflict with minimal reason clause stored in S->tmp_xor_reason
 *  -2  : level-0 / unconditional UNSAT detected
 *  -3  : chronological XOR conflict (when reason_learning == 0)
 *  -4  : OOM / error
 */
static int propagate_gf2(Solver *S) {
    if (S->n_xors == 0) return 0;

    int32_t n_active = 0;
    for (int32_t xid = 0; xid < S->n_xors; xid++) {
        const XorEq *eq = &S->xors[xid];
        int active = 1;
        if (eq->guard_len > 0) {
            const int32_t *gs = S->xor_guard_pool.data + eq->guard_start;
            for (int32_t k = 0; k < eq->guard_len; k++) {
                if (lit_val(S, gs[k]) != 0) {
                    active = 0;
                    break;
                }
            }
        }
        if (active) {
            S->gf2_active_idx[n_active++] = xid;
        }
    }
    if (n_active == 0) return 0;

    S->gf2_checks++;

    int32_t nw = S->n_words;
    int32_t n_active_words = (n_active + 63) >> 6;
    if (n_active_words < 1) n_active_words = 1;

    /* Build assigned and true variable bitsets from trail */
    memset(S->gf2_assigned, 0, (size_t)nw * sizeof(uint64_t));
    memset(S->gf2_true, 0, (size_t)nw * sizeof(uint64_t));
    for (int32_t t = 0; t < S->trail_len; t++) {
        int32_t lit = S->trail[t];
        int32_t v = lit >> 1;
        uint64_t bit = (uint64_t)1 << (v & 63);
        S->gf2_assigned[v >> 6] |= bit;
        if ((lit & 1) == 0) {
            S->gf2_true[v >> 6] |= bit;
        }
    }

    int32_t n_pivots = 0;

    /* Forward elimination into Row Echelon Form */
    for (int32_t aidx = 0; aidx < n_active; aidx++) {
        int32_t xid = S->gf2_active_idx[aidx];
        const XorEq *eq = &S->xors[xid];
        const uint64_t *om = S->xor_masks + eq->mask_offset;

        uint8_t rhs = eq->rhs;
        int parity_acc = 0;
        for (int32_t w = 0; w < nw; w++) {
            S->gf2_tmp_rem[w] = om[w] & ~S->gf2_assigned[w];
            parity_acc ^= __builtin_popcountll(om[w] & S->gf2_true[w]);
        }
        rhs ^= (uint8_t)(parity_acc & 1);

        memset(S->gf2_tmp_prov, 0, (size_t)n_active_words * sizeof(uint64_t));
        S->gf2_tmp_prov[aidx >> 6] = (uint64_t)1 << (aidx & 63);

        while (1) {
            int32_t pv = first_set_bit(S->gf2_tmp_rem, nw);
            if (pv < 0) {
                /* All unassigned variables canceled out */
                if (rhs == 1) {
                    /* Cleanup pivot_row table before returning */
                    for (int32_t k = 0; k < n_pivots; k++) {
                        S->gf2_pivot_row[S->gf2_pivot_vars[k]] = -1;
                    }
                    S->xor_conflicts++;
                    if (!S->reason_learning) {
                        return (S->dlevel == 0) ? -2 : -3;
                    }
                    if (!build_minimal_xor_reason(S, S->gf2_tmp_prov, n_active_words, -1)) {
                        return -4;
                    }
                    S->total_xor_reason_len += S->tmp_xor_reason.len;
                    if (S->tmp_xor_reason.len == 0 || S->dlevel == 0) {
                        return -2;
                    }
                    return -1;
                }
                break;
            }
            int32_t prow = S->gf2_pivot_row[pv];
            if (prow == -1) {
                int32_t r = n_pivots++;
                S->gf2_pivot_row[pv] = r;
                S->gf2_pivot_vars[r] = pv;
                memcpy(S->gf2_rem + (size_t)r * (size_t)nw, S->gf2_tmp_rem,
                       (size_t)nw * sizeof(uint64_t));
                memcpy(S->gf2_prov + (size_t)r * (size_t)n_active_words, S->gf2_tmp_prov,
                       (size_t)n_active_words * sizeof(uint64_t));
                S->gf2_rhs[r] = rhs;
                break;
            }
            const uint64_t *prem = S->gf2_rem + (size_t)prow * (size_t)nw;
            const uint64_t *pprov = S->gf2_prov + (size_t)prow * (size_t)n_active_words;
            for (int32_t w = 0; w < nw; w++) {
                S->gf2_tmp_rem[w] ^= prem[w];
            }
            for (int32_t ew = 0; ew < n_active_words; ew++) {
                S->gf2_tmp_prov[ew] ^= pprov[ew];
            }
            rhs ^= S->gf2_rhs[prow];
        }
    }

    if (!S->reason_learning || n_pivots == 0) {
        for (int32_t k = 0; k < n_pivots; k++) {
            S->gf2_pivot_row[S->gf2_pivot_vars[k]] = -1;
        }
        return 0;
    }

    /* Back-substitution to exact RREF for GF(2) unit propagation */
    sort_int32(S->gf2_pivot_vars, n_pivots);

    for (int32_t idx = n_pivots - 1; idx >= 0; idx--) {
        int32_t pv = S->gf2_pivot_vars[idx];
        int32_t prow = S->gf2_pivot_row[pv];
        int32_t pw = pv >> 6;
        uint64_t pbit = (uint64_t)1 << (pv & 63);
        const uint64_t *prem = S->gf2_rem + (size_t)prow * (size_t)nw;
        const uint64_t *pprov = S->gf2_prov + (size_t)prow * (size_t)n_active_words;
        uint8_t prhs = S->gf2_rhs[prow];

        for (int32_t j = 0; j < idx; j++) {
            int32_t qv = S->gf2_pivot_vars[j];
            int32_t qrow = S->gf2_pivot_row[qv];
            uint64_t *qrem = S->gf2_rem + (size_t)qrow * (size_t)nw;
            if (qrem[pw] & pbit) {
                uint64_t *qprov = S->gf2_prov + (size_t)qrow * (size_t)n_active_words;
                for (int32_t w = pw; w < nw; w++) {
                    qrem[w] ^= prem[w];
                }
                for (int32_t ew = 0; ew < n_active_words; ew++) {
                    qprov[ew] ^= pprov[ew];
                }
                S->gf2_rhs[qrow] ^= prhs;
            }
        }
    }

    int did_prop = 0;
    for (int32_t j = 0; j < n_pivots; j++) {
        int32_t pv = S->gf2_pivot_vars[j];
        int32_t row = S->gf2_pivot_row[pv];
        const uint64_t *rrem = S->gf2_rem + (size_t)row * (size_t)nw;
        if (S->value[pv] == -1 && is_singleton_bit(rrem, nw, pv)) {
            int32_t implied_lit = (pv << 1) | (S->gf2_rhs[row] ? 0 : 1);
            const uint64_t *rprov = S->gf2_prov + (size_t)row * (size_t)n_active_words;
            if (!build_minimal_xor_reason(S, rprov, n_active_words, implied_lit)) {
                for (int32_t k = 0; k < n_pivots; k++) {
                    S->gf2_pivot_row[S->gf2_pivot_vars[k]] = -1;
                }
                return -4;
            }
            int32_t rlen = S->tmp_xor_reason.len;
            if (rlen == 1) {
                enqueue(S, implied_lit, -1);
                S->level[pv] = 0;
            } else {
                /* Put highest-level falsified literal at index 1 for 2-WL */
                int32_t *rl = S->tmp_xor_reason.data;
                int32_t best_k = 1;
                int32_t best_lv = S->level[rl[1] >> 1];
                for (int32_t k = 2; k < rlen; k++) {
                    int32_t lv = S->level[rl[k] >> 1];
                    if (lv > best_lv) {
                        best_lv = lv;
                        best_k = k;
                    }
                }
                int32_t tmp = rl[1];
                rl[1] = rl[best_k];
                rl[best_k] = tmp;

                int32_t lbd = compute_lbd(S, rl + 1, rlen - 1) + 1;
                int32_t cid = add_watched_clause(S, rl, rlen, lbd, 1);
                if (cid < 0) {
                    for (int32_t k = 0; k < n_pivots; k++) {
                        S->gf2_pivot_row[S->gf2_pivot_vars[k]] = -1;
                    }
                    return -4;
                }
                enqueue(S, implied_lit, cid);
            }
            S->xor_propagations++;
            did_prop = 1;
        }
    }

    for (int32_t k = 0; k < n_pivots; k++) {
        S->gf2_pivot_row[S->gf2_pivot_vars[k]] = -1;
    }
    return did_prop;
}

/* Return values:
 *  >= 0 : CNF conflict clause ID
 *  -1   : no conflict (fixpoint reached)
 *  -2   : level-0 / unconditional UNSAT
 *  -3   : GF(2) conflict with minimal reason in S->tmp_xor_reason
 *  -4   : chronological XOR conflict (reason_learning == 0)
 *  -5   : OOM / error
 */
static int32_t propagate_all(Solver *S) {
    while (1) {
        int32_t confl = propagate_bcp(S);
        if (S->oom || confl == -2) return -5;
        if (confl >= 0) return confl;

        int gf2_rc = propagate_gf2(S);
        if (gf2_rc == 0) return -1;
        if (gf2_rc == 1) continue;
        if (gf2_rc == -1) return -3;
        if (gf2_rc == -2) return -2;
        if (gf2_rc == -3) return -4;
        return -5;
    }
}

/* -------------------------------------------------------------------------
 * 1-UIP Conflict Analysis (supports both CNF cid and GF(2) reason buffer)
 * ------------------------------------------------------------------------- */

static int analyze_conflict(
    Solver *S,
    const int32_t *init_lits,
    int32_t init_len,
    int32_t *out_bj_level,
    int32_t *out_lbd
) {
    int32_t max_lvl = 0;
    for (int32_t k = 0; k < init_len; k++) {
        int32_t lv = S->level[init_lits[k] >> 1];
        if (lv > max_lvl) max_lvl = lv;
    }
    if (max_lvl == 0) {
        S->tmp_learned.len = 0;
        *out_bj_level = 0;
        *out_lbd = 0;
        return 1;
    }
    if (max_lvl < S->dlevel) {
        backjump(S, max_lvl);
    }

    int32_t curr_level = S->dlevel;
    int32_t seen_cnt = 0;
    int32_t counter = 0;
    int32_t trail_idx = S->trail_len - 1;
    int32_t p = -1;
    int32_t cid = -1;

    S->tmp_learned.len = 0;
    if (!iv_push(&S->tmp_learned, 0)) {
        S->oom = 1;
        return 0;
    }

    while (1) {
        const int32_t *cl;
        int32_t clen;
        int32_t start_k;
        if (p == -1) {
            cl = init_lits;
            clen = init_len;
            start_k = 0;
        } else {
            ClauseHdr *ch = &S->clauses[cid];
            cl = S->lit_pool.data + ch->start;
            clen = ch->len;
            start_k = 1;
        }

        for (int32_t k = start_k; k < clen; k++) {
            int32_t q = cl[k];
            int32_t v = q >> 1;
            if (!S->seen[v] && S->level[v] > 0) {
                S->seen[v] = 1;
                S->seen_list[seen_cnt++] = v;
                bump_var(S, v);
                if (S->level[v] == curr_level) {
                    counter++;
                } else {
                    if (!iv_push(&S->tmp_learned, q)) {
                        S->oom = 1;
                        return 0;
                    }
                }
            }
        }

        while (trail_idx >= 0 && !S->seen[S->trail[trail_idx] >> 1]) {
            trail_idx--;
        }
        if (trail_idx < 0) {
            for (int32_t i = 0; i < seen_cnt; i++) S->seen[S->seen_list[i]] = 0;
            S->oom = 1;
            return 0;
        }
        p = S->trail[trail_idx--];
        int32_t pv = p >> 1;
        S->seen[pv] = 0;
        counter--;
        if (counter == 0) break;
        cid = S->reason[pv];
        if (cid < 0) {
            for (int32_t i = 0; i < seen_cnt; i++) S->seen[S->seen_list[i]] = 0;
            S->oom = 1;
            return 0;
        }
    }

    S->tmp_learned.data[0] = p ^ 1;
    for (int32_t i = 0; i < seen_cnt; i++) {
        S->seen[S->seen_list[i]] = 0;
    }

    int32_t llen = S->tmp_learned.len;
    int32_t *lits = S->tmp_learned.data;
    *out_lbd = compute_lbd(S, lits, llen);

    if (llen == 1) {
        *out_bj_level = 0;
    } else {
        int32_t best_idx = 1;
        int32_t bj = S->level[lits[1] >> 1];
        for (int32_t i = 2; i < llen; i++) {
            int32_t lv = S->level[lits[i] >> 1];
            if (lv > bj) {
                bj = lv;
                best_idx = i;
            }
        }
        int32_t tmp = lits[1];
        lits[1] = lits[best_idx];
        lits[best_idx] = tmp;
        *out_bj_level = bj;
    }
    return 1;
}

static int32_t pick_branch_literal(Solver *S) {
    while (S->heap_sz > 0) {
        int32_t v = heap_pop(S);
        if (S->value[v] == -1) {
            return (v << 1) | (S->saved_phase[v] ? 0 : 1);
        }
    }
    return -1;
}

/* -------------------------------------------------------------------------
 * Solver Lifecycle
 * ------------------------------------------------------------------------- */

static int solver_init(
    Solver *S,
    int32_t n_vars,
    int32_t n_clauses,
    const int32_t *clause_offsets,
    const int32_t *clause_lits,
    int32_t n_explicit_xors,
    const int32_t *xor_guard_offsets,
    const int32_t *xor_guard_lits,
    const int32_t *xor_var_offsets,
    const int32_t *xor_vars,
    const int8_t *xor_rhs,
    int32_t auto_extract_xors,
    int32_t reason_learning,
    int32_t enable_lbd_reduce
) {
    memset(S, 0, sizeof(Solver));
    S->n_vars = n_vars;
    S->n_words = (n_vars > 0) ? ((n_vars + 63) >> 6) : 1;
    S->enable_lbd_reduce = enable_lbd_reduce;
    S->reason_learning = reason_learning;
    S->var_inc = 1.0;
    S->var_decay = 0.95;
    S->reduce_limit = 2000;

    iv_init(&S->lit_pool);
    iv_init(&S->tmp_learned);
    iv_init(&S->tmp_xor_reason);
    iv_init(&S->xor_guard_pool);

    int32_t nv = (n_vars > 0) ? n_vars : 1;
    S->watches = (WatchVec *)calloc((size_t)(2 * nv), sizeof(WatchVec));
    S->value = (int8_t *)malloc((size_t)nv * sizeof(int8_t));
    S->saved_phase = (int8_t *)malloc((size_t)nv * sizeof(int8_t));
    S->level = (int32_t *)malloc((size_t)nv * sizeof(int32_t));
    S->reason = (int32_t *)malloc((size_t)nv * sizeof(int32_t));
    S->trail = (int32_t *)malloc((size_t)nv * sizeof(int32_t));
    S->trail_lim = (int32_t *)malloc((size_t)(nv + 1) * sizeof(int32_t));
    S->activity = (double *)calloc((size_t)nv, sizeof(double));
    S->heap = (int32_t *)malloc((size_t)nv * sizeof(int32_t));
    S->heap_pos = (int32_t *)malloc((size_t)nv * sizeof(int32_t));
    S->seen = (uint8_t *)calloc((size_t)nv, sizeof(uint8_t));
    S->seen_list = (int32_t *)malloc((size_t)nv * sizeof(int32_t));
    S->lbd_mark = (int32_t *)calloc((size_t)(nv + 2), sizeof(int32_t));

    if (!S->watches || !S->value || !S->saved_phase || !S->level || !S->reason ||
        !S->trail || !S->trail_lim || !S->activity || !S->heap || !S->heap_pos ||
        !S->seen || !S->seen_list || !S->lbd_mark) {
        return 0;
    }

    for (int32_t i = 0; i < 2 * n_vars; i++) wv_init(&S->watches[i]);
    for (int32_t v = 0; v < n_vars; v++) {
        S->value[v] = -1;
        S->saved_phase[v] = 1;
        S->level[v] = -1;
        S->reason[v] = -1;
        S->heap_pos[v] = -1;
    }

    /* Candidate buffer for automatic XOR extraction */
    XorCand *cands = NULL;
    int32_t cand_len = 0;
    int32_t cand_cap = 0;

    IntVec scratch;
    iv_init(&scratch);
    for (int32_t ci = 0; ci < n_clauses; ci++) {
        int32_t s0 = clause_offsets[ci];
        int32_t s1 = clause_offsets[ci + 1];
        int32_t rlen = s1 - s0;
        scratch.len = 0;
        if (rlen > 0 && !iv_reserve(&scratch, rlen)) {
            iv_free(&scratch);
            free(cands);
            return 0;
        }
        for (int32_t k = 0; k < rlen; k++) {
            int32_t dl = clause_lits[s0 + k];
            int32_t av = (dl > 0) ? dl : -dl;
            if (av < 1 || av > n_vars) {
                iv_free(&scratch);
                free(cands);
                return 0;
            }
            scratch.data[scratch.len++] = encode_lit(dl);
        }
        sort_int32(scratch.data, scratch.len);

        int32_t ulen = 0;
        int taut = 0;
        for (int32_t k = 0; k < scratch.len; k++) {
            int32_t el = scratch.data[k];
            if (ulen > 0 && scratch.data[ulen - 1] == el) continue;
            if (ulen > 0 && scratch.data[ulen - 1] == (el ^ 1)) {
                taut = 1;
            }
            scratch.data[ulen++] = el;
        }
        scratch.len = ulen;
        if (taut) continue;
        if (ulen == 0) {
            S->unsat_at_init = 1;
            continue;
        }
        if (S->unsat_at_init) continue;

        for (int32_t k = 0; k < ulen; k++) {
            S->activity[scratch.data[k] >> 1] += 1.0;
        }
        if (ulen == 1) {
            if (!enqueue(S, scratch.data[0], -1)) {
                S->unsat_at_init = 1;
            }
        } else {
            if (add_watched_clause(S, scratch.data, ulen, 0, 0) < 0) {
                iv_free(&scratch);
                free(cands);
                return 0;
            }
        }

        /* Collect XOR extraction candidates (lits are already sorted by variable id!) */
        if (auto_extract_xors && ulen >= 2 && ulen <= 5) {
            const int32_t *d = scratch.data;
            if (ulen == 2) {
                XorCand c = {-1, -1, d[0] >> 1, d[1] >> 1, -1, -1,
                             (uint8_t)(((d[0] & 1) << 1) | (d[1] & 1))};
                if (!cand_push(&cands, &cand_len, &cand_cap, c)) {
                    iv_free(&scratch);
                    free(cands);
                    return 0;
                }
            } else if (ulen == 3) {
                XorCand c = {-1, -1, d[0] >> 1, d[1] >> 1, d[2] >> 1, -1,
                             (uint8_t)(((d[0] & 1) << 2) | ((d[1] & 1) << 1) | (d[2] & 1))};
                if (!cand_push(&cands, &cand_len, &cand_cap, c)) {
                    iv_free(&scratch);
                    free(cands);
                    return 0;
                }
            } else if (ulen == 4) {
                /* 1) Unguarded 4-XOR candidate */
                XorCand c4 = {
                    -1, -1, d[0] >> 1, d[1] >> 1, d[2] >> 1, d[3] >> 1,
                    (uint8_t)(((d[0] & 1) << 3) | ((d[1] & 1) << 2) |
                              ((d[2] & 1) << 1) | (d[3] & 1))
                };
                if (!cand_push(&cands, &cand_len, &cand_cap, c4)) {
                    iv_free(&scratch);
                    free(cands);
                    return 0;
                }
                /* 2) 1-guarded 3-XOR candidates */
                for (int32_t g = 0; g < 4; g++) {
                    int32_t b[3];
                    int32_t bi = 0;
                    for (int32_t k = 0; k < 4; k++) {
                        if (k != g) b[bi++] = d[k];
                    }
                    XorCand cg = {
                        d[g], -1, b[0] >> 1, b[1] >> 1, b[2] >> 1, -1,
                        (uint8_t)(((b[0] & 1) << 2) | ((b[1] & 1) << 1) | (b[2] & 1))
                    };
                    if (!cand_push(&cands, &cand_len, &cand_cap, cg)) {
                        iv_free(&scratch);
                        free(cands);
                        return 0;
                    }
                }
            } else if (ulen == 5) {
                /* 2-guarded 3-XOR candidates */
                for (int32_t g1 = 0; g1 < 5; g1++) {
                    for (int32_t g2 = g1 + 1; g2 < 5; g2++) {
                        int32_t b[3];
                        int32_t bi = 0;
                        for (int32_t k = 0; k < 5; k++) {
                            if (k != g1 && k != g2) b[bi++] = d[k];
                        }
                        int32_t gl0 = d[g1];
                        int32_t gl1 = d[g2];
                        if (gl0 > gl1) {
                            int32_t t = gl0;
                            gl0 = gl1;
                            gl1 = t;
                        }
                        XorCand cg = {
                            gl0, gl1, b[0] >> 1, b[1] >> 1, b[2] >> 1, -1,
                            (uint8_t)(((b[0] & 1) << 2) | ((b[1] & 1) << 1) | (b[2] & 1))
                        };
                        if (!cand_push(&cands, &cand_len, &cand_cap, cg)) {
                            iv_free(&scratch);
                            free(cands);
                            return 0;
                        }
                    }
                }
            }
        }
    }

    if (auto_extract_xors && !S->unsat_at_init && cand_len > 0) {
        if (!extract_xors_from_cands(S, cands, cand_len)) {
            iv_free(&scratch);
            free(cands);
            return 0;
        }
    }
    free(cands);

    /* Load explicit XOR equations (if any) */
    if (!S->unsat_at_init && n_explicit_xors > 0) {
        IntVec gtmp;
        iv_init(&gtmp);
        for (int32_t xi = 0; xi < n_explicit_xors; xi++) {
            int32_t g0 = xor_guard_offsets[xi];
            int32_t g1 = xor_guard_offsets[xi + 1];
            int32_t v0 = xor_var_offsets[xi];
            int32_t v1 = xor_var_offsets[xi + 1];
            gtmp.len = 0;
            for (int32_t k = g0; k < g1; k++) {
                int32_t dl = xor_guard_lits[k];
                int32_t av = (dl > 0) ? dl : -dl;
                if (av < 1 || av > n_vars) {
                    iv_free(&gtmp);
                    iv_free(&scratch);
                    return 0;
                }
                if (!iv_push(&gtmp, encode_lit(dl))) {
                    iv_free(&gtmp);
                    iv_free(&scratch);
                    return 0;
                }
            }
            scratch.len = 0;
            for (int32_t k = v0; k < v1; k++) {
                int32_t v = xor_vars[k];
                if (v < 1 || v > n_vars) {
                    iv_free(&gtmp);
                    iv_free(&scratch);
                    return 0;
                }
                S->activity[v - 1] += 1.0;
                if (!iv_push(&scratch, v - 1)) {
                    iv_free(&gtmp);
                    iv_free(&scratch);
                    return 0;
                }
            }
            if (!add_xor_eq(S, gtmp.data, gtmp.len, scratch.data, scratch.len,
                            (uint8_t)(xor_rhs[xi] & 1))) {
                iv_free(&gtmp);
                iv_free(&scratch);
                return 0;
            }
        }
        iv_free(&gtmp);
    }

    iv_free(&scratch);
    S->n_orig_clauses = S->n_clauses;

    /* Preallocate GF(2) workspace if any XOR equations exist */
    if (S->n_xors > 0) {
        int32_t nx = S->n_xors;
        int32_t nw = S->n_words;
        S->n_eq_words = (nx + 63) >> 6;
        if (S->n_eq_words < 1) S->n_eq_words = 1;

        int32_t max_piv = (nx < nv) ? nx : nv;
        if (max_piv < 1) max_piv = 1;

        S->gf2_rem = (uint64_t *)malloc((size_t)max_piv * (size_t)nw * sizeof(uint64_t));
        S->gf2_prov = (uint64_t *)malloc(
            (size_t)max_piv * (size_t)S->n_eq_words * sizeof(uint64_t)
        );
        S->gf2_rhs = (uint8_t *)malloc((size_t)max_piv * sizeof(uint8_t));
        S->gf2_active_idx = (int32_t *)malloc((size_t)nx * sizeof(int32_t));
        S->gf2_pivot_row = (int32_t *)malloc((size_t)nv * sizeof(int32_t));
        S->gf2_pivot_vars = (int32_t *)malloc((size_t)max_piv * sizeof(int32_t));
        S->gf2_assigned = (uint64_t *)malloc((size_t)nw * sizeof(uint64_t));
        S->gf2_true = (uint64_t *)malloc((size_t)nw * sizeof(uint64_t));
        S->gf2_comb = (uint64_t *)malloc((size_t)nw * sizeof(uint64_t));
        S->gf2_tmp_rem = (uint64_t *)malloc((size_t)nw * sizeof(uint64_t));
        S->gf2_tmp_prov = (uint64_t *)malloc((size_t)S->n_eq_words * sizeof(uint64_t));
        S->gf2_lit_mark = (int32_t *)calloc((size_t)(2 * nv), sizeof(int32_t));

        if (!S->gf2_rem || !S->gf2_prov || !S->gf2_rhs || !S->gf2_active_idx ||
            !S->gf2_pivot_row || !S->gf2_pivot_vars || !S->gf2_assigned ||
            !S->gf2_true || !S->gf2_comb || !S->gf2_tmp_rem || !S->gf2_tmp_prov ||
            !S->gf2_lit_mark) {
            return 0;
        }
        for (int32_t v = 0; v < nv; v++) {
            S->gf2_pivot_row[v] = -1;
        }
    }

    for (int32_t v = 0; v < n_vars; v++) {
        if (S->value[v] == -1) {
            heap_insert(S, v);
        }
    }
    return 1;
}

static void solver_free(Solver *S) {
    if (S->watches) {
        for (int32_t i = 0; i < 2 * S->n_vars; i++) wv_free(&S->watches[i]);
        free(S->watches);
    }
    free(S->clauses);
    iv_free(&S->lit_pool);
    free(S->value);
    free(S->saved_phase);
    free(S->level);
    free(S->reason);
    free(S->trail);
    free(S->trail_lim);
    free(S->activity);
    free(S->heap);
    free(S->heap_pos);
    free(S->seen);
    free(S->seen_list);
    free(S->lbd_mark);
    iv_free(&S->tmp_learned);
    iv_free(&S->tmp_xor_reason);
    free(S->xors);
    iv_free(&S->xor_guard_pool);
    free(S->xor_masks);
    free(S->gf2_rem);
    free(S->gf2_prov);
    free(S->gf2_rhs);
    free(S->gf2_active_idx);
    free(S->gf2_pivot_row);
    free(S->gf2_pivot_vars);
    free(S->gf2_assigned);
    free(S->gf2_true);
    free(S->gf2_comb);
    free(S->gf2_tmp_rem);
    free(S->gf2_tmp_prov);
    free(S->gf2_lit_mark);
}

/* -------------------------------------------------------------------------
 * Public Entry Points
 * ------------------------------------------------------------------------- */

int32_t cdcl_xor_solve(
    int32_t n_vars,
    int32_t n_clauses,
    const int32_t *clause_offsets,
    const int32_t *clause_lits,
    int32_t n_explicit_xors,
    const int32_t *xor_guard_offsets,
    const int32_t *xor_guard_lits,
    const int32_t *xor_var_offsets,
    const int32_t *xor_vars,
    const int8_t *xor_rhs,
    int32_t max_conflicts,
    int32_t auto_extract_xors,
    int32_t reason_learning,
    int32_t enable_lbd_reduce,
    CdclXorOutput *out
) {
    memset(out, 0, sizeof(CdclXorOutput));
    out->status = -2;
    out->n_vars = n_vars;

    Solver S;
    if (!solver_init(
            &S, n_vars, n_clauses, clause_offsets, clause_lits,
            n_explicit_xors, xor_guard_offsets, xor_guard_lits,
            xor_var_offsets, xor_vars, xor_rhs,
            auto_extract_xors, reason_learning, enable_lbd_reduce)) {
        solver_free(&S);
        return -2;
    }

    int32_t status = -2;

    if (S.unsat_at_init) {
        status = 0;
    } else if (n_vars == 0) {
        /* Check any active 0-var XOR with rhs=1 */
        int bad = 0;
        for (int32_t i = 0; i < S.n_xors; i++) {
            if (S.xors[i].guard_len == 0 && S.xors[i].rhs == 1) {
                bad = 1;
                break;
            }
        }
        status = bad ? 0 : 1;
    } else {
        int64_t restart_idx = 1;
        int64_t restart_base = 64;
        int64_t conflicts_since_restart = 0;
        int64_t conflict_limit = restart_base * luby(restart_idx);

        while (1) {
            int32_t confl = propagate_all(&S);
            if (confl == -5 || S.oom) {
                status = -2;
                break;
            }
            if (confl == -2) {
                /* Unconditional / level-0 GF(2) UNSAT (0 search conflicts!) */
                status = 0;
                break;
            }
            if (confl != -1) {
                if (S.dlevel == 0) {
                    status = 0;
                    break;
                }
                S.conflicts++;
                conflicts_since_restart++;
                S.sum_conflict_depth += S.dlevel;

                if (max_conflicts > 0 && S.conflicts > max_conflicts) {
                    status = -1;
                    break;
                }

                int32_t bj_level = 0;
                int32_t lbd = 0;

                if (confl == -4) {
                    /* Chronological XOR backtracking mode */
                    S.tmp_learned.len = 0;
                    for (int32_t lv = S.dlevel - 1; lv >= 0; lv--) {
                        int32_t dl = S.trail[S.trail_lim[lv]] ^ 1;
                        if (!iv_push(&S.tmp_learned, dl)) {
                            S.oom = 1;
                            break;
                        }
                    }
                    if (S.oom) {
                        status = -2;
                        break;
                    }
                    S.total_xor_reason_len += S.tmp_learned.len;
                    bj_level = S.dlevel - 1;
                    lbd = S.tmp_learned.len;
                } else {
                    const int32_t *init_lits;
                    int32_t init_len;
                    if (confl == -3) {
                        init_lits = S.tmp_xor_reason.data;
                        init_len = S.tmp_xor_reason.len;
                    } else {
                        ClauseHdr *ch = &S.clauses[confl];
                        init_lits = S.lit_pool.data + ch->start;
                        init_len = ch->len;
                    }
                    if (!analyze_conflict(&S, init_lits, init_len, &bj_level, &lbd) || S.oom) {
                        status = -2;
                        break;
                    }
                }

                int32_t llen = S.tmp_learned.len;
                if (llen == 0) {
                    status = 0;
                    break;
                }

                /* Record zero-overhead LBD histogram */
                if (lbd <= 0) S.lbd_hist[0]++;
                else if (lbd <= 3) S.lbd_hist[lbd]++;
                else S.lbd_hist[4]++;

                if (bj_level < S.dlevel - 1) {
                    S.backjumps++;
                }
                backjump(&S, bj_level);

                if (llen == 1) {
                    if (!enqueue(&S, S.tmp_learned.data[0], -1)) {
                        status = 0;
                        break;
                    }
                } else {
                    int32_t new_cid = add_watched_clause(
                        &S, S.tmp_learned.data, llen, lbd, 1
                    );
                    if (new_cid < 0 || S.oom) {
                        status = -2;
                        break;
                    }
                    if (!enqueue(&S, S.tmp_learned.data[0], new_cid)) {
                        status = 0;
                        break;
                    }
                }

                S.learned_clauses++;
                decay_activities(&S);

                if (conflicts_since_restart >= conflict_limit) {
                    backjump(&S, 0);
                    S.restarts++;
                    restart_idx++;
                    conflicts_since_restart = 0;
                    conflict_limit = restart_base * luby(restart_idx);
                    if (S.enable_lbd_reduce && S.active_learned >= S.reduce_limit) {
                        reduce_db(&S);
                    }
                }
            } else {
                int32_t next_lit = pick_branch_literal(&S);
                if (next_lit == -1) {
                    status = 1;
                    break;
                }
                S.trail_lim[S.dlevel++] = S.trail_len;
                S.decisions++;
                S.sum_decision_depth += S.dlevel;
                if (S.dlevel > S.max_decision_depth) {
                    S.max_decision_depth = S.dlevel;
                }
                enqueue(&S, next_lit, -1);
            }
        }
    }

    out->status = status;
    out->decisions = S.decisions;
    out->propagations = S.propagations;
    out->conflicts = S.conflicts;
    out->learned_clauses = S.learned_clauses;
    out->backjumps = S.backjumps;
    out->restarts = S.restarts;

    out->xor_extracted = S.xor_extracted;
    out->xor_total = S.n_xors;
    out->xor_conflicts = S.xor_conflicts;
    out->xor_propagations = S.xor_propagations;
    out->gf2_checks = S.gf2_checks;
    out->total_xor_reason_len = S.total_xor_reason_len;

    for (int i = 0; i < 5; i++) {
        out->lbd_hist[i] = S.lbd_hist[i];
    }
    out->sum_decision_depth = S.sum_decision_depth;
    out->max_decision_depth = S.max_decision_depth;
    out->sum_conflict_depth = S.sum_conflict_depth;

    if (status == 1 && n_vars > 0) {
        out->model = (int8_t *)malloc((size_t)n_vars * sizeof(int8_t));
        if (out->model) {
            for (int32_t v = 0; v < n_vars; v++) {
                out->model[v] = (S.value[v] == 1) ? 1 : 0;
            }
        } else {
            out->status = -2;
        }
    }

    solver_free(&S);
    return out->status;
}

void cdcl_xor_free_output(CdclXorOutput *out) {
    if (!out) return;
    free(out->model);
    memset(out, 0, sizeof(CdclXorOutput));
}
