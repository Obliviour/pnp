/*
 * c_cdcl.c — Standalone C99 (-O3 -std=c99 -Wall -Wextra -Werror) 2-Watched-Literal
 * 1-UIP CDCL SAT Solver with VSIDS Binary Max-Heap, Phase-Saving, Luby Restarts,
 * LBD Clause Database Reduction, Learned-Clause Capture, and Exact Binary Resolution
 * Proof Trace Logging.
 *
 * Designed for pnp-lab Wave 12 (H-133 .. H-142).
 * Every SAT assignment can be checked in O(m) by Python `verify_solution`, and every
 * UNSAT Resolution trace produced with `log_proof = 1` is 100% compatible with
 * `pnp_lab.case_studies.sat3.proof_bridge.verify_resolution_trace`.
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
    int64_t resolution_steps;

    int32_t n_vars;
    int8_t *model;            /* length n_vars if status == 1, else NULL */

    /* Exact binary Resolution proof trace (populated if log_proof && status == 0) */
    int32_t n_steps;
    int32_t *step_pivot;      /* length n_steps (1-indexed signed literal) */
    int32_t *step_idx1;       /* length n_steps */
    int32_t *step_idx2;       /* length n_steps */
    int32_t *res_offsets;     /* length n_steps + 1 */
    int32_t *res_lits;        /* length res_offsets[n_steps] (1-indexed signed) */

    /* Captured learned clauses (populated if log_learned) */
    int32_t n_logged_learned;
    int32_t *learned_offsets; /* length n_logged_learned + 1 */
    int32_t *learned_lits;    /* length learned_offsets[n_logged_learned] */
} CdclOutput;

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
 * Clause & Proof Database Structures
 * ------------------------------------------------------------------------- */

typedef struct {
    int32_t start;
    int32_t len;
    int32_t pidx;
    int32_t lbd;
    uint8_t learned;
    uint8_t deleted;
} ClauseHdr;

typedef struct {
    int32_t start;
    int32_t len;
    uint64_t hash;
} ProofClauseHdr;

/* -------------------------------------------------------------------------
 * Solver State
 * ------------------------------------------------------------------------- */

typedef struct {
    int32_t n_vars;
    int32_t n_orig_clauses;
    int32_t log_proof;
    int32_t log_learned;
    int32_t max_learned_cap;
    int32_t enable_lbd_reduce;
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
    int32_t *reason_pidx;/* proof_db index or -1 */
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

    /* Scratch arrays for proof-logging analysis */
    int32_t *curr_mark;  /* length 2 * n_vars */
    int32_t curr_stamp;
    IntVec tmp_res;

    /* Proof database (only populated if log_proof == 1) */
    ProofClauseHdr *pdb;
    int32_t pdb_len;
    int32_t pdb_cap;
    IntVec pdb_lits;
    int32_t *pdb_ht;     /* open-addressing hash table storing pidx + 1 (0 = empty) */
    int32_t pdb_ht_cap;  /* power of two */

    /* Logged resolution steps */
    IntVec step_pivot;
    IntVec step_idx1;
    IntVec step_idx2;
    IntVec res_offsets;
    IntVec res_lits;

    /* Logged learned clauses (for H-139 cube mining) */
    IntVec learned_offsets;
    IntVec learned_lits;
    int32_t n_logged_learned;

    /* LBD reduction accounting */
    int32_t active_learned;
    int32_t reduce_limit;

    /* Init conflict flags */
    int32_t has_empty_input;
    int32_t init_conflict;
    int32_t init_conflict_pidx;

    /* Stats */
    int64_t decisions;
    int64_t propagations;
    int64_t conflicts;
    int64_t learned_clauses;
    int64_t backjumps;
    int64_t restarts;
    int64_t resolution_steps;
} Solver;

static inline int32_t encode_lit(int32_t lit) {
    if (lit > 0) {
        return (lit - 1) << 1;
    } else {
        return (((-lit) - 1) << 1) | 1;
    }
}

static inline int32_t decode_lit(int32_t enc) {
    int32_t v = (enc >> 1) + 1;
    return (enc & 1) ? -v : v;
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
 * Proof Database & Canonical Sorting
 * ------------------------------------------------------------------------- */

static uint64_t hash_enc_clause(const int32_t *lits, int32_t len) {
    uint64_t h = 1469598103934665603ULL;
    for (int32_t i = 0; i < len; i++) {
        h ^= (uint64_t)(uint32_t)(lits[i] + 1);
        h *= 1099511628211ULL;
    }
    return h;
}

static void sort_int32(int32_t *a, int32_t n) {
    /* Insertion sort for small clauses, iterative shell sort for larger ones */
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

static int pdb_ht_grow(Solver *S) {
    int32_t ncap = S->pdb_ht_cap ? (S->pdb_ht_cap << 1) : 1024;
    int32_t *nht = (int32_t *)calloc((size_t)ncap, sizeof(int32_t));
    if (!nht) return 0;
    int32_t mask = ncap - 1;
    for (int32_t i = 0; i < S->pdb_len; i++) {
        uint64_t h = S->pdb[i].hash;
        int32_t slot = (int32_t)(h & (uint64_t)mask);
        while (nht[slot] != 0) {
            slot = (slot + 1) & mask;
        }
        nht[slot] = i + 1;
    }
    free(S->pdb_ht);
    S->pdb_ht = nht;
    S->pdb_ht_cap = ncap;
    return 1;
}

static int32_t pdb_find(const Solver *S, const int32_t *lits, int32_t len, uint64_t h) {
    if (S->pdb_ht_cap == 0) return -1;
    int32_t mask = S->pdb_ht_cap - 1;
    int32_t slot = (int32_t)(h & (uint64_t)mask);
    while (S->pdb_ht[slot] != 0) {
        int32_t pidx = S->pdb_ht[slot] - 1;
        if (S->pdb[pidx].hash == h && S->pdb[pidx].len == len) {
            const int32_t *pl = S->pdb_lits.data + S->pdb[pidx].start;
            if (len == 0 || memcmp(pl, lits, (size_t)len * sizeof(int32_t)) == 0) {
                return pidx;
            }
        }
        slot = (slot + 1) & mask;
    }
    return -1;
}

static int32_t pdb_append_raw(Solver *S, const int32_t *sorted_lits, int32_t len, int insert_ht) {
    if (S->pdb_len == S->pdb_cap) {
        int32_t ncap = S->pdb_cap ? (S->pdb_cap << 1) : 256;
        ProofClauseHdr *np = (ProofClauseHdr *)realloc(S->pdb, (size_t)ncap * sizeof(ProofClauseHdr));
        if (!np) {
            S->oom = 1;
            return -1;
        }
        S->pdb = np;
        S->pdb_cap = ncap;
    }
    int32_t start = S->pdb_lits.len;
    if (len > 0) {
        if (!iv_reserve(&S->pdb_lits, start + len)) {
            S->oom = 1;
            return -1;
        }
        memcpy(S->pdb_lits.data + start, sorted_lits, (size_t)len * sizeof(int32_t));
        S->pdb_lits.len += len;
    }
    uint64_t h = hash_enc_clause(sorted_lits, len);
    int32_t pidx = S->pdb_len++;
    S->pdb[pidx].start = start;
    S->pdb[pidx].len = len;
    S->pdb[pidx].hash = h;

    if (insert_ht) {
        if ((S->pdb_len + 1) * 2 >= S->pdb_ht_cap) {
            if (!pdb_ht_grow(S)) {
                S->oom = 1;
                return -1;
            }
        } else {
            int32_t mask = S->pdb_ht_cap - 1;
            int32_t slot = (int32_t)(h & (uint64_t)mask);
            while (S->pdb_ht[slot] != 0) {
                slot = (slot + 1) & mask;
            }
            S->pdb_ht[slot] = pidx + 1;
        }
    }
    return pidx;
}

static int32_t add_resolvent(Solver *S, int32_t pivot_enc, int32_t idx1, int32_t idx2) {
    const int32_t *c1 = S->pdb_lits.data + S->pdb[idx1].start;
    int32_t n1 = S->pdb[idx1].len;
    const int32_t *c2 = S->pdb_lits.data + S->pdb[idx2].start;
    int32_t n2 = S->pdb[idx2].len;
    int32_t neg_pivot = pivot_enc ^ 1;

    S->tmp_res.len = 0;
    if (!iv_reserve(&S->tmp_res, n1 + n2)) {
        S->oom = 1;
        return -1;
    }

    int32_t i = 0, j = 0;
    while (i < n1 || j < n2) {
        if (i < n1 && c1[i] == pivot_enc) {
            i++;
            continue;
        }
        if (j < n2 && c2[j] == neg_pivot) {
            j++;
            continue;
        }
        int32_t val;
        if (i < n1 && (j >= n2 || c1[i] < c2[j])) {
            val = c1[i++];
        } else if (j < n2 && (i >= n1 || c2[j] < c1[i])) {
            val = c2[j++];
        } else {
            val = c1[i];
            i++;
            j++;
        }
        if (S->tmp_res.len == 0 || S->tmp_res.data[S->tmp_res.len - 1] != val) {
            S->tmp_res.data[S->tmp_res.len++] = val;
        }
    }

    uint64_t h = hash_enc_clause(S->tmp_res.data, S->tmp_res.len);
    int32_t existing = pdb_find(S, S->tmp_res.data, S->tmp_res.len, h);
    if (existing >= 0) {
        return existing;
    }

    int32_t new_pidx = pdb_append_raw(S, S->tmp_res.data, S->tmp_res.len, 1);
    if (new_pidx < 0) return -1;

    if (!iv_push(&S->step_pivot, decode_lit(pivot_enc)) ||
        !iv_push(&S->step_idx1, idx1) ||
        !iv_push(&S->step_idx2, idx2)) {
        S->oom = 1;
        return -1;
    }
    if (S->tmp_res.len > 0) {
        if (!iv_reserve(&S->res_lits, S->res_lits.len + S->tmp_res.len)) {
            S->oom = 1;
            return -1;
        }
        for (int32_t k = 0; k < S->tmp_res.len; k++) {
            S->res_lits.data[S->res_lits.len++] = decode_lit(S->tmp_res.data[k]);
        }
    }
    if (!iv_push(&S->res_offsets, S->res_lits.len)) {
        S->oom = 1;
        return -1;
    }
    S->resolution_steps++;
    return new_pidx;
}

/* -------------------------------------------------------------------------
 * Watched Clause Addition & Enqueue
 * ------------------------------------------------------------------------- */

static int32_t add_watched_clause(
    Solver *S,
    const int32_t *lits,
    int32_t len,
    int32_t pidx,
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
    S->clauses[cid].pidx = pidx;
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

static int enqueue(Solver *S, int32_t lit, int32_t reason_cid, int32_t reason_pidx) {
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
    S->reason_pidx[v] = reason_pidx;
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
        S->reason_pidx[v] = -1;
        heap_insert(S, v);
    }
    S->dlevel = target_level;
    S->qhead = S->trail_len;
}

/* -------------------------------------------------------------------------
 * 2-Watched-Literal BCP with MiniSat Blocker Optimization
 * ------------------------------------------------------------------------- */

static int32_t propagate(Solver *S) {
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
                    /* Refresh wdata pointer in case watches[p] was same? Never same since cl[1] != false_lit */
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
                /* Conflict! Preserve remaining watches before returning */
                while (i < wlen) {
                    wdata[j++] = wdata[i++];
                }
                ws->len = j;
                return cid;
            }
            enqueue(S, first, cid, ch->pidx);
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
    if (ra->lbd != rb->lbd) return rb->lbd - ra->lbd; /* higher LBD deleted first */
    if (ra->len != rb->len) return rb->len - ra->len; /* longer deleted first */
    return ra->cid - rb->cid;
}

static void reduce_db(Solver *S) {
    /* Always called at decision level 0 right after restart */
    int32_t count = 0;
    for (int32_t cid = S->n_orig_clauses; cid < S->n_clauses; cid++) {
        ClauseHdr *ch = &S->clauses[cid];
        if (!ch->learned || ch->deleted) continue;
        if (ch->len <= 2 || ch->lbd <= 2) continue;
        /* Never delete a clause currently acting as a level-0 reason */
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

    /* Compact watch lists to drop deleted clauses */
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
 * 1-UIP Conflict Analysis (Fast Mode)
 * ------------------------------------------------------------------------- */

static int analyze_conflict_fast(Solver *S, int32_t confl_cid, int32_t *out_bj_level, int32_t *out_lbd) {
    int32_t curr_level = S->dlevel;
    int32_t seen_cnt = 0;
    int32_t counter = 0;
    int32_t trail_idx = S->trail_len - 1;
    int32_t p = -1;
    int32_t cid = confl_cid;

    S->tmp_learned.len = 0;
    if (!iv_push(&S->tmp_learned, 0)) {
        S->oom = 1;
        return 0;
    }

    while (1) {
        ClauseHdr *ch = &S->clauses[cid];
        const int32_t *cl = S->lit_pool.data + ch->start;
        int32_t clen = ch->len;
        int32_t start_k = (p == -1) ? 0 : 1;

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

        while (!S->seen[S->trail[trail_idx] >> 1]) {
            trail_idx--;
        }
        p = S->trail[trail_idx--];
        int32_t pv = p >> 1;
        S->seen[pv] = 0;
        counter--;
        if (counter == 0) break;
        cid = S->reason[pv];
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

/* -------------------------------------------------------------------------
 * 1-UIP Conflict Analysis with Exact Binary Resolution Proof Logging
 * ------------------------------------------------------------------------- */

static int32_t resolve_level0_literals(Solver *S, int32_t curr_pidx) {
    if (S->pdb[curr_pidx].len == 0) return curr_pidx;

    int32_t lvl0_end = (S->dlevel > 0) ? S->trail_lim[0] : S->trail_len;
    S->curr_stamp++;
    int32_t stamp = S->curr_stamp;

    const int32_t *cl = S->pdb_lits.data + S->pdb[curr_pidx].start;
    int32_t clen = S->pdb[curr_pidx].len;
    int32_t n_lvl0 = 0;
    for (int32_t i = 0; i < clen; i++) {
        S->curr_mark[cl[i]] = stamp;
        if (S->level[cl[i] >> 1] == 0) n_lvl0++;
    }

    for (int32_t t_idx = lvl0_end - 1; t_idx >= 0 && n_lvl0 > 0; t_idx--) {
        int32_t p_enc = S->trail[t_idx];
        int32_t neg_p = p_enc ^ 1;
        if (S->curr_mark[neg_p] != stamp) continue;

        int32_t v = p_enc >> 1;
        int32_t r_pidx = S->reason_pidx[v];
        if (r_pidx < 0) {
            S->oom = 1;
            return -1;
        }
        curr_pidx = add_resolvent(S, p_enc, r_pidx, curr_pidx);
        if (curr_pidx < 0) return -1;

        /* Refresh mark from new resolvent */
        S->curr_stamp++;
        stamp = S->curr_stamp;
        cl = S->pdb_lits.data + S->pdb[curr_pidx].start;
        clen = S->pdb[curr_pidx].len;
        n_lvl0 = 0;
        for (int32_t i = 0; i < clen; i++) {
            S->curr_mark[cl[i]] = stamp;
            if (S->level[cl[i] >> 1] == 0) n_lvl0++;
        }
    }
    return curr_pidx;
}

static int analyze_conflict_with_proof(
    Solver *S,
    int32_t confl_pidx,
    int32_t *out_bj_level,
    int32_t *out_lbd,
    int32_t *out_learned_pidx
) {
    int32_t curr_level = S->dlevel;
    int32_t curr_pidx = confl_pidx;

    S->curr_stamp++;
    int32_t stamp = S->curr_stamp;
    const int32_t *cl = S->pdb_lits.data + S->pdb[curr_pidx].start;
    int32_t clen = S->pdb[curr_pidx].len;
    int32_t n_at_curr = 0;
    for (int32_t i = 0; i < clen; i++) {
        int32_t q = cl[i];
        S->curr_mark[q] = stamp;
        bump_var(S, q >> 1);
        if (S->level[q >> 1] == curr_level) n_at_curr++;
    }

    int32_t lvl_start = S->trail_lim[curr_level - 1];
    int32_t t_idx = S->trail_len - 1;

    while (n_at_curr > 1 && t_idx >= lvl_start) {
        int32_t p_enc = S->trail[t_idx--];
        int32_t neg_p = p_enc ^ 1;
        if (S->curr_mark[neg_p] != stamp) continue;

        int32_t v = p_enc >> 1;
        int32_t r_pidx = S->reason_pidx[v];
        if (r_pidx < 0) {
            S->oom = 1;
            return 0;
        }
        const int32_t *rl = S->pdb_lits.data + S->pdb[r_pidx].start;
        int32_t rlen = S->pdb[r_pidx].len;
        for (int32_t i = 0; i < rlen; i++) {
            bump_var(S, rl[i] >> 1);
        }

        curr_pidx = add_resolvent(S, p_enc, r_pidx, curr_pidx);
        if (curr_pidx < 0) return 0;

        S->curr_stamp++;
        stamp = S->curr_stamp;
        cl = S->pdb_lits.data + S->pdb[curr_pidx].start;
        clen = S->pdb[curr_pidx].len;
        n_at_curr = 0;
        for (int32_t i = 0; i < clen; i++) {
            int32_t q = cl[i];
            S->curr_mark[q] = stamp;
            if (S->level[q >> 1] == curr_level) n_at_curr++;
        }
    }

    curr_pidx = resolve_level0_literals(S, curr_pidx);
    if (curr_pidx < 0) return 0;

    *out_learned_pidx = curr_pidx;
    cl = S->pdb_lits.data + S->pdb[curr_pidx].start;
    clen = S->pdb[curr_pidx].len;

    S->tmp_learned.len = 0;
    if (clen == 0) {
        *out_bj_level = 0;
        *out_lbd = 0;
        return 1;
    }

    int32_t uip_lit = -1;
    for (int32_t i = 0; i < clen; i++) {
        if (S->level[cl[i] >> 1] == curr_level) {
            uip_lit = cl[i];
            break;
        }
    }

    if (uip_lit != -1) {
        if (!iv_push(&S->tmp_learned, uip_lit)) {
            S->oom = 1;
            return 0;
        }
        for (int32_t i = 0; i < clen; i++) {
            if (cl[i] != uip_lit) {
                if (!iv_push(&S->tmp_learned, cl[i])) {
                    S->oom = 1;
                    return 0;
                }
            }
        }
    } else {
        for (int32_t i = 0; i < clen; i++) {
            if (!iv_push(&S->tmp_learned, cl[i])) {
                S->oom = 1;
                return 0;
            }
        }
    }

    int32_t llen = S->tmp_learned.len;
    int32_t *lits = S->tmp_learned.data;
    *out_lbd = compute_lbd(S, lits, llen);

    if (uip_lit == -1) {
        int32_t bj = 0;
        for (int32_t i = 0; i < llen; i++) {
            int32_t lv = S->level[lits[i] >> 1];
            if (lv > bj) bj = lv;
        }
        *out_bj_level = bj;
    } else if (llen == 1) {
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

static void record_learned_clause(Solver *S, const int32_t *lits, int32_t len) {
    if (!S->log_learned) return;
    if (S->max_learned_cap > 0 && S->n_logged_learned >= S->max_learned_cap) return;
    if (!iv_reserve(&S->learned_lits, S->learned_lits.len + len)) {
        S->oom = 1;
        return;
    }
    for (int32_t i = 0; i < len; i++) {
        S->learned_lits.data[S->learned_lits.len++] = decode_lit(lits[i]);
    }
    if (!iv_push(&S->learned_offsets, S->learned_lits.len)) {
        S->oom = 1;
        return;
    }
    S->n_logged_learned++;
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
    int32_t log_proof,
    int32_t log_learned,
    int32_t max_learned_cap,
    int32_t enable_lbd_reduce
) {
    memset(S, 0, sizeof(Solver));
    S->n_vars = n_vars;
    S->log_proof = log_proof;
    S->log_learned = log_learned;
    S->max_learned_cap = max_learned_cap;
    S->enable_lbd_reduce = enable_lbd_reduce;
    S->var_inc = 1.0;
    S->var_decay = 0.95;
    S->reduce_limit = 2000;
    S->init_conflict_pidx = -1;

    iv_init(&S->lit_pool);
    iv_init(&S->tmp_learned);
    iv_init(&S->tmp_res);
    iv_init(&S->pdb_lits);
    iv_init(&S->step_pivot);
    iv_init(&S->step_idx1);
    iv_init(&S->step_idx2);
    iv_init(&S->res_offsets);
    iv_init(&S->res_lits);
    iv_init(&S->learned_offsets);
    iv_init(&S->learned_lits);

    if (log_proof) {
        if (!iv_push(&S->res_offsets, 0)) return 0;
    }
    if (log_learned) {
        if (!iv_push(&S->learned_offsets, 0)) return 0;
    }

    int32_t nv = (n_vars > 0) ? n_vars : 1;
    S->watches = (WatchVec *)calloc((size_t)(2 * nv), sizeof(WatchVec));
    S->value = (int8_t *)malloc((size_t)nv * sizeof(int8_t));
    S->saved_phase = (int8_t *)malloc((size_t)nv * sizeof(int8_t));
    S->level = (int32_t *)malloc((size_t)nv * sizeof(int32_t));
    S->reason = (int32_t *)malloc((size_t)nv * sizeof(int32_t));
    S->reason_pidx = (int32_t *)malloc((size_t)nv * sizeof(int32_t));
    S->trail = (int32_t *)malloc((size_t)nv * sizeof(int32_t));
    S->trail_lim = (int32_t *)malloc((size_t)(nv + 1) * sizeof(int32_t));
    S->activity = (double *)calloc((size_t)nv, sizeof(double));
    S->heap = (int32_t *)malloc((size_t)nv * sizeof(int32_t));
    S->heap_pos = (int32_t *)malloc((size_t)nv * sizeof(int32_t));
    S->seen = (uint8_t *)calloc((size_t)nv, sizeof(uint8_t));
    S->seen_list = (int32_t *)malloc((size_t)nv * sizeof(int32_t));
    S->lbd_mark = (int32_t *)calloc((size_t)(nv + 2), sizeof(int32_t));
    S->curr_mark = (int32_t *)calloc((size_t)(2 * nv), sizeof(int32_t));

    if (!S->watches || !S->value || !S->saved_phase || !S->level || !S->reason ||
        !S->reason_pidx || !S->trail || !S->trail_lim || !S->activity || !S->heap ||
        !S->heap_pos || !S->seen || !S->seen_list || !S->lbd_mark || !S->curr_mark) {
        return 0;
    }

    for (int32_t i = 0; i < 2 * n_vars; i++) wv_init(&S->watches[i]);
    for (int32_t v = 0; v < n_vars; v++) {
        S->value[v] = -1;
        S->saved_phase[v] = 1;
        S->level[v] = -1;
        S->reason[v] = -1;
        S->reason_pidx[v] = -1;
        S->heap_pos[v] = -1;
    }

    if (log_proof && n_clauses > 0) {
        int32_t ht_cap = 1024;
        while (ht_cap < n_clauses * 4) ht_cap <<= 1;
        S->pdb_ht = (int32_t *)calloc((size_t)ht_cap, sizeof(int32_t));
        if (!S->pdb_ht) return 0;
        S->pdb_ht_cap = ht_cap;
    }

    /* Load input clauses */
    IntVec scratch;
    iv_init(&scratch);
    for (int32_t pidx = 0; pidx < n_clauses; pidx++) {
        int32_t s0 = clause_offsets[pidx];
        int32_t s1 = clause_offsets[pidx + 1];
        int32_t rlen = s1 - s0;
        scratch.len = 0;
        if (rlen > 0 && !iv_reserve(&scratch, rlen)) {
            iv_free(&scratch);
            return 0;
        }
        for (int32_t k = 0; k < rlen; k++) {
            int32_t dl = clause_lits[s0 + k];
            int32_t av = (dl > 0) ? dl : -dl;
            if (av < 1 || av > n_vars) {
                iv_free(&scratch);
                return 0;
            }
            scratch.data[scratch.len++] = encode_lit(dl);
        }
        sort_int32(scratch.data, scratch.len);
        /* Deduplicate and check tautology */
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

        if (log_proof) {
            /* Always store input clause at exact index pidx in proof_db */
            uint64_t h = hash_enc_clause(scratch.data, scratch.len);
            int32_t dup = pdb_find(S, scratch.data, scratch.len, h);
            if (pdb_append_raw(S, scratch.data, scratch.len, dup < 0 ? 1 : 0) < 0) {
                iv_free(&scratch);
                return 0;
            }
        }

        if (taut) continue;
        if (ulen == 0) {
            S->has_empty_input = 1;
            continue;
        }
        if (S->has_empty_input || S->init_conflict) continue;

        for (int32_t k = 0; k < ulen; k++) {
            S->activity[scratch.data[k] >> 1] += 1.0;
        }
        if (ulen == 1) {
            if (!enqueue(S, scratch.data[0], -1, pidx)) {
                S->init_conflict = 1;
                S->init_conflict_pidx = pidx;
            }
        } else {
            if (add_watched_clause(S, scratch.data, ulen, pidx, 0, 0) < 0) {
                iv_free(&scratch);
                return 0;
            }
        }
    }
    iv_free(&scratch);
    S->n_orig_clauses = S->n_clauses;

    /* Populate VSIDS heap with all unassigned variables */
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
    free(S->reason_pidx);
    free(S->trail);
    free(S->trail_lim);
    free(S->activity);
    free(S->heap);
    free(S->heap_pos);
    free(S->seen);
    free(S->seen_list);
    free(S->lbd_mark);
    free(S->curr_mark);
    iv_free(&S->tmp_learned);
    iv_free(&S->tmp_res);
    free(S->pdb);
    iv_free(&S->pdb_lits);
    free(S->pdb_ht);
    iv_free(&S->step_pivot);
    iv_free(&S->step_idx1);
    iv_free(&S->step_idx2);
    iv_free(&S->res_offsets);
    iv_free(&S->res_lits);
    iv_free(&S->learned_offsets);
    iv_free(&S->learned_lits);
}

/* -------------------------------------------------------------------------
 * Public Entry Point
 * ------------------------------------------------------------------------- */

int32_t cdcl_solve(
    int32_t n_vars,
    int32_t n_clauses,
    const int32_t *clause_offsets,
    const int32_t *clause_lits,
    int32_t max_conflicts,
    int32_t log_proof,
    int32_t log_learned,
    int32_t max_learned_cap,
    int32_t enable_lbd_reduce,
    CdclOutput *out
) {
    memset(out, 0, sizeof(CdclOutput));
    out->status = -2;
    out->n_vars = n_vars;

    Solver S;
    if (!solver_init(
            &S, n_vars, n_clauses, clause_offsets, clause_lits,
            log_proof, log_learned, max_learned_cap, enable_lbd_reduce)) {
        solver_free(&S);
        return -2;
    }

    int32_t status = -2;

    if (S.has_empty_input) {
        status = 0;
    } else if (S.init_conflict) {
        if (log_proof) {
            int32_t ep = resolve_level0_literals(&S, S.init_conflict_pidx);
            if (ep < 0 || S.oom || S.pdb[ep].len != 0) {
                status = -2;
            } else {
                status = 0;
            }
        } else {
            status = 0;
        }
    } else if (n_vars == 0) {
        status = 1;
    } else {
        int64_t restart_idx = 1;
        int64_t restart_base = 64;
        int64_t conflicts_since_restart = 0;
        int64_t conflict_limit = restart_base * luby(restart_idx);

        while (1) {
            int32_t confl = propagate(&S);
            if (S.oom || confl == -2) {
                status = -2;
                break;
            }
            if (confl != -1) {
                S.conflicts++;
                conflicts_since_restart++;
                if (S.dlevel == 0) {
                    if (log_proof) {
                        int32_t ep = resolve_level0_literals(&S, S.clauses[confl].pidx);
                        if (ep < 0 || S.oom || S.pdb[ep].len != 0) {
                            status = -2;
                        } else {
                            status = 0;
                        }
                    } else {
                        status = 0;
                    }
                    break;
                }

                if (max_conflicts > 0 && S.conflicts > max_conflicts) {
                    status = -1;
                    break;
                }

                int32_t bj_level = 0;
                int32_t lbd = 0;
                int32_t learned_pidx = -1;
                int ok_an = 0;
                if (log_proof) {
                    ok_an = analyze_conflict_with_proof(
                        &S, S.clauses[confl].pidx, &bj_level, &lbd, &learned_pidx);
                } else {
                    ok_an = analyze_conflict_fast(&S, confl, &bj_level, &lbd);
                }
                if (!ok_an || S.oom) {
                    status = -2;
                    break;
                }

                int32_t llen = S.tmp_learned.len;
                if (llen == 0) {
                    status = 0;
                    break;
                }

                record_learned_clause(&S, S.tmp_learned.data, llen);
                if (S.oom) {
                    status = -2;
                    break;
                }

                if (bj_level < S.dlevel - 1) {
                    S.backjumps++;
                }
                backjump(&S, bj_level);

                if (llen == 1) {
                    if (!enqueue(&S, S.tmp_learned.data[0], -1, learned_pidx)) {
                        if (log_proof) {
                            int32_t ep = resolve_level0_literals(&S, learned_pidx);
                            status = (ep >= 0 && !S.oom && S.pdb[ep].len == 0) ? 0 : -2;
                        } else {
                            status = 0;
                        }
                        break;
                    }
                } else {
                    int32_t new_cid = add_watched_clause(
                        &S, S.tmp_learned.data, llen, learned_pidx, lbd, 1);
                    if (new_cid < 0 || S.oom) {
                        status = -2;
                        break;
                    }
                    if (!enqueue(&S, S.tmp_learned.data[0], new_cid, learned_pidx)) {
                        if (log_proof) {
                            int32_t ep = resolve_level0_literals(&S, learned_pidx);
                            status = (ep >= 0 && !S.oom && S.pdb[ep].len == 0) ? 0 : -2;
                        } else {
                            status = 0;
                        }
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
                enqueue(&S, next_lit, -1, -1);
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
    out->resolution_steps = S.resolution_steps;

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

    if (log_proof && status == 0) {
        /* Transfer ownership of proof arrays to out */
        out->n_steps = S.step_pivot.len;
        out->step_pivot = S.step_pivot.data;
        out->step_idx1 = S.step_idx1.data;
        out->step_idx2 = S.step_idx2.data;
        out->res_offsets = S.res_offsets.data;
        out->res_lits = S.res_lits.data;
        S.step_pivot.data = NULL;
        S.step_idx1.data = NULL;
        S.step_idx2.data = NULL;
        S.res_offsets.data = NULL;
        S.res_lits.data = NULL;
    }

    if (log_learned) {
        /* Transfer ownership of learned clause arrays to out */
        out->n_logged_learned = S.n_logged_learned;
        out->learned_offsets = S.learned_offsets.data;
        out->learned_lits = S.learned_lits.data;
        S.learned_offsets.data = NULL;
        S.learned_lits.data = NULL;
    }

    solver_free(&S);
    return out->status;
}

void cdcl_free_output(CdclOutput *out) {
    if (!out) return;
    free(out->model);
    free(out->step_pivot);
    free(out->step_idx1);
    free(out->step_idx2);
    free(out->res_offsets);
    free(out->res_lits);
    free(out->learned_offsets);
    free(out->learned_lits);
    memset(out, 0, sizeof(CdclOutput));
}
