/*
 * c_cdcl_super.c — Fused C99 (-O3 -std=c99 -Wall -Wextra -Werror) Super-Solver for
 * pnp-lab Wave 32 (Campaign 3, Option 3 Vertical Deep Dive: H-333 .. H-342).
 *
 * Unifies FOUR engines in a single zero-warning C99 shared library:
 *   1. 2-Watched-Literal 1-UIP CDCL (VSIDS binary max-heap, phase saving, Luby
 *      restarts, LBD clause-DB reduction, optional deterministic seed perturbation).
 *   2. Native In-Processing Clause Vivification (level-0 BCP probing with skip_cid,
 *      exact LRAT hint extraction for all three strengthening cases: conflict,
 *      implied-true truncation, and redundant/level-0 literal elimination).
 *   3. Native 2-Watched-Literal Incremental XOR (CDCL(+)) with lazy multi-word
 *      bitset GF(2) RREF + minimal GF(2)-witness reason clauses, supporting both
 *      explicit (guarded or unguarded) XORs and automatic CNF XOR extraction.
 *   4. Native Hint-Indexed LRAT Emitter with backward dependency trimming, compact
 *      ID remapping, and exact last-use clause-deletion (`d`) step emission.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* -------------------------------------------------------------------------
 * Public C ABI Config & Output Structs
 * ------------------------------------------------------------------------- */

typedef struct {
    int32_t max_conflicts;        /* 0 = unlimited */
    int32_t enable_lbd_reduce;    /* 1 = on, 0 = off */

    /* In-processing Vivification */
    int32_t enable_vivify;        /* 1 = on, 0 = off */
    int32_t vivify_interval;      /* conflicts between rounds (0 => default 200) */
    int32_t vivify_max_lbd;       /* max LBD of candidates (0 => default 6) */
    int32_t vivify_max_per_round; /* max clauses per round (0 => default 128) */

    /* Native 2-WL Watched-XOR + Lazy GF(2) RREF */
    int32_t enable_xor;           /* 1 = enable XOR engine, 0 = pure CNF */
    int32_t auto_extract_xors;    /* 1 = auto-extract 2..4-XORs from CNF */
    int32_t xor_watched;          /* 1 = 2-WL watched XOR + lazy RREF, 0 = eager RREF */
    int32_t lazy_rref_interval;   /* decisions between lazy RREF checks (0 => default 16) */

    /* Native LRAT Proof Logging */
    int32_t log_lrat;             /* 1 = record LRAT proof on UNSAT */
    int32_t trim_lrat;            /* 1 = backward-trim unused learned steps & remap IDs */
    int32_t emit_deletions;       /* 1 = emit exact last-use `d` deletion steps */

    /* Optional deterministic perturbation & Luby restart base */
    uint32_t rand_seed;           /* 0 = canonical deterministic order */
    int32_t restart_base;         /* 0 => default 64 */
} SuperCdclConfig;

typedef struct {
    int32_t status;               /* 1 = SAT, 0 = UNSAT, -1 = LIMIT, -2 = ERROR */
    int64_t decisions;
    int64_t propagations;
    int64_t conflicts;
    int64_t learned_clauses;
    int64_t backjumps;
    int64_t restarts;

    /* Vivification telemetry */
    int64_t vivify_rounds;
    int64_t vivify_clauses_checked;
    int64_t vivify_clauses_strengthened;
    int64_t vivify_lits_removed;
    int64_t vivify_units_derived;

    /* XOR / GF(2) telemetry */
    int64_t xor_extracted;
    int64_t xor_total;
    int64_t xor_watched_props;
    int64_t xor_watched_conflicts;
    int64_t xor_rref_calls;
    int64_t xor_rref_props;
    int64_t xor_rref_conflicts;

    /* SAT model */
    int32_t n_vars;
    int8_t *model;                /* length n_vars if status == 1, else NULL */

    /* Native LRAT proof output (populated if log_lrat && status == 0) */
    int32_t lrat_raw_steps;
    int32_t lrat_n_steps;
    int32_t lrat_n_adds;
    int32_t lrat_n_dels;
    int32_t lrat_peak_active;
    uint8_t *lrat_step_kind;      /* 0 = ADD, 1 = DEL, length lrat_n_steps */
    int32_t *lrat_step_cid;       /* cid for ADD (0 for DEL), length lrat_n_steps */
    int32_t *lrat_clause_offsets; /* length lrat_n_steps + 1 */
    int32_t *lrat_clause_lits;    /* 1-indexed signed lits for ADD */
    int32_t *lrat_hint_offsets;   /* length lrat_n_steps + 1 */
    int32_t *lrat_hint_ids;       /* antecedent cids for ADD, deleted cids for DEL */
} SuperCdclOutput;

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
 * Clause, XOR & LRAT Record Structures
 * ------------------------------------------------------------------------- */

typedef struct {
    int32_t start;
    int32_t len;
    int32_t lrat_id;
    int32_t lbd;
    uint8_t learned;
    uint8_t deleted;
    uint8_t vivified;
} ClauseHdr;

typedef struct {
    int32_t guard_start;
    int32_t guard_len;
    int32_t var_start;   /* index into xor_var_pool (mutable for 2-WL swaps!) */
    int32_t var_len;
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

typedef struct {
    int32_t cid;
    int32_t cl_start;
    int32_t cl_len;
    int32_t hint_start;
    int32_t hint_len;
} RawLratStep;

/* -------------------------------------------------------------------------
 * Solver State
 * ------------------------------------------------------------------------- */

typedef struct {
    int32_t n_vars;
    int32_t n_words;
    int32_t n_input_clauses;
    int32_t n_orig_watched;
    SuperCdclConfig cfg;
    int32_t oom;

    /* Watched CNF clause store */
    ClauseHdr *clauses;
    int32_t n_clauses;
    int32_t cap_clauses;
    IntVec lit_pool;
    WatchVec *watches;     /* length 2 * n_vars */

    /* Assignment & implication graph */
    int8_t *value;         /* -1 unassigned, 0 False, 1 True */
    int8_t *saved_phase;   /* 0 or 1 */
    int32_t *level;        /* decision level or -1 */
    int32_t *reason;       /* watched cid or -1 */
    int32_t *reason_lrat;  /* LRAT cid or -1 */
    int32_t *trail;
    int32_t trail_len;
    int32_t *trail_lim;
    int32_t dlevel;
    int32_t qhead;
    int32_t xor_qhead;

    /* VSIDS binary max-heap */
    double *activity;
    double var_inc;
    double var_decay;
    int32_t *heap;
    int32_t *heap_pos;
    int32_t heap_sz;

    /* Scratch buffers for 1-UIP, LBD, Vivification, LRAT */
    uint8_t *seen;
    int32_t *seen_list;
    int32_t *lbd_mark;
    int32_t lbd_stamp;
    int32_t *dep_mark;
    int32_t dep_stamp;
    IntVec tmp_learned;
    IntVec tmp_curr_hints;
    IntVec tmp_hints;
    IntVec tmp_xor_reason;
    IntVec viv_cleaned;
    IntVec viv_kept;

    /* LBD reduction accounting */
    int32_t active_learned;
    int32_t reduce_limit;

    /* Native LRAT raw log (ADD steps before trimming) */
    int32_t next_lrat_id;
    RawLratStep *lrat_raw;
    int32_t lrat_raw_len;
    int32_t lrat_raw_cap;
    IntVec lrat_cl_pool;   /* 1-indexed signed literals */
    IntVec lrat_hint_pool; /* LRAT cids */

    /* XOR constraint store & 2-WL XOR watches */
    XorEq *xors;
    int32_t n_xors;
    int32_t cap_xors;
    int32_t has_guarded_xors;
    IntVec xor_guard_pool;
    IntVec xor_var_pool;
    uint64_t *xor_masks;   /* length cap_xors * n_words */
    IntVec *xor_watches;   /* length n_vars (for unguarded XORs of len >= 2) */
    int32_t n_eq_words;

    /* Preallocated GF(2) RREF workspace */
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
    int32_t has_empty_input;
    int32_t empty_input_lid;
    int32_t init_conflict;
    int32_t init_conflict_lid;
    int32_t init_conflict_lit;

    /* Telemetry */
    int64_t decisions;
    int64_t propagations;
    int64_t conflicts;
    int64_t learned_clauses;
    int64_t backjumps;
    int64_t restarts;

    int64_t vivify_rounds;
    int64_t vivify_clauses_checked;
    int64_t vivify_clauses_strengthened;
    int64_t vivify_lits_removed;
    int64_t vivify_units_derived;

    int64_t xor_extracted;
    int64_t xor_watched_props;
    int64_t xor_watched_conflicts;
    int64_t xor_rref_calls;
    int64_t xor_rref_props;
    int64_t xor_rref_conflicts;
} Solver;

/* -------------------------------------------------------------------------
 * Utility Inline Functions
 * ------------------------------------------------------------------------- */

static inline int32_t encode_lit(int32_t lit) {
    if (lit > 0) return (lit - 1) << 1;
    return (((-lit) - 1) << 1) | 1;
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
    while (((int64_t)1 << k) - 1 < i) k++;
    if (i == ((int64_t)1 << k) - 1) return (int64_t)1 << (k - 1);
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

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    if (x == 0) x = 2463534242u;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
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
        if (r < sz && heap_higher(S, S->heap[r], S->heap[l])) best = r;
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
        for (int32_t i = 0; i < S->n_vars; i++) S->activity[i] *= 1e-100;
        S->var_inc *= 1e-100;
    }
    if (S->heap_pos[v] != -1) heap_sift_up(S, S->heap_pos[v]);
}

static inline void decay_activities(Solver *S) {
    S->var_inc /= S->var_decay;
}

/* -------------------------------------------------------------------------
 * LRAT Raw Step Recording
 * ------------------------------------------------------------------------- */

static int32_t lrat_record_add(
    Solver *S,
    const int32_t *enc_lits,
    int32_t len,
    const int32_t *hints,
    int32_t hint_len
) {
    if (!S->cfg.log_lrat) return -1;
    if (S->lrat_raw_len == S->lrat_raw_cap) {
        int32_t ncap = S->lrat_raw_cap ? (S->lrat_raw_cap << 1) : 256;
        RawLratStep *nr = (RawLratStep *)realloc(
            S->lrat_raw, (size_t)ncap * sizeof(RawLratStep)
        );
        if (!nr) {
            S->oom = 1;
            return -1;
        }
        S->lrat_raw = nr;
        S->lrat_raw_cap = ncap;
    }

    int32_t cl_start = S->lrat_cl_pool.len;
    if (len > 0) {
        if (!iv_reserve(&S->lrat_cl_pool, cl_start + len)) {
            S->oom = 1;
            return -1;
        }
        for (int32_t i = 0; i < len; i++) {
            S->lrat_cl_pool.data[S->lrat_cl_pool.len++] = decode_lit(enc_lits[i]);
        }
    }

    int32_t hint_start = S->lrat_hint_pool.len;
    if (hint_len > 0) {
        if (!iv_reserve(&S->lrat_hint_pool, hint_start + hint_len)) {
            S->oom = 1;
            return -1;
        }
        memcpy(S->lrat_hint_pool.data + hint_start, hints, (size_t)hint_len * sizeof(int32_t));
        S->lrat_hint_pool.len += hint_len;
    }

    int32_t cid = S->next_lrat_id++;
    RawLratStep *st = &S->lrat_raw[S->lrat_raw_len++];
    st->cid = cid;
    st->cl_start = cl_start;
    st->cl_len = len;
    st->hint_start = hint_start;
    st->hint_len = hint_len;
    return cid;
}

/* Emit level-0 empty clause derivation given conflict clause cid (or unit lid). */
static int lrat_emit_level0_empty(Solver *S, int32_t confl_cid, int32_t confl_lid, int32_t unit_lit) {
    if (!S->cfg.log_lrat) return 1;
    int32_t lvl0_end = (S->dlevel > 0) ? S->trail_lim[0] : S->trail_len;
    S->dep_stamp++;
    int32_t stamp = S->dep_stamp;

    if (confl_cid >= 0) {
        const ClauseHdr *ch = &S->clauses[confl_cid];
        const int32_t *cl = S->lit_pool.data + ch->start;
        for (int32_t k = 0; k < ch->len; k++) {
            S->dep_mark[cl[k] >> 1] = stamp;
        }
    } else if (unit_lit >= 0) {
        S->dep_mark[unit_lit >> 1] = stamp;
    }

    for (int32_t t = lvl0_end - 1; t >= 0; t--) {
        int32_t v = S->trail[t] >> 1;
        if (S->dep_mark[v] != stamp) continue;
        int32_t rcid = S->reason[v];
        if (rcid >= 0) {
            const ClauseHdr *rch = &S->clauses[rcid];
            const int32_t *rcl = S->lit_pool.data + rch->start;
            for (int32_t k = 0; k < rch->len; k++) {
                int32_t u = rcl[k] >> 1;
                if (u != v) S->dep_mark[u] = stamp;
            }
        }
    }

    S->tmp_hints.len = 0;
    for (int32_t t = 0; t < lvl0_end; t++) {
        int32_t v = S->trail[t] >> 1;
        if (S->dep_mark[v] == stamp && S->reason_lrat[v] >= 0) {
            if (!iv_push(&S->tmp_hints, S->reason_lrat[v])) {
                S->oom = 1;
                return 0;
            }
        }
    }
    if (!iv_push(&S->tmp_hints, confl_lid)) {
        S->oom = 1;
        return 0;
    }
    return lrat_record_add(S, NULL, 0, S->tmp_hints.data, S->tmp_hints.len) >= 0;
}

/* -------------------------------------------------------------------------
 * Watched Clause Addition, Enqueue & Backjump
 * ------------------------------------------------------------------------- */

static int32_t add_watched_clause(
    Solver *S,
    const int32_t *lits,
    int32_t len,
    int32_t lrat_id,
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
    S->clauses[cid].lrat_id = lrat_id;
    S->clauses[cid].lbd = lbd;
    S->clauses[cid].learned = learned;
    S->clauses[cid].deleted = 0;
    S->clauses[cid].vivified = 0;

    if (!wv_push(&S->watches[lits[0] ^ 1], cid, lits[1]) ||
        !wv_push(&S->watches[lits[1] ^ 1], cid, lits[0])) {
        S->oom = 1;
        return -1;
    }
    if (learned) S->active_learned++;
    return cid;
}

static int enqueue(Solver *S, int32_t lit, int32_t reason_cid, int32_t reason_lrat) {
    int8_t cur = lit_val(S, lit);
    if (cur != -1) return cur == 1;
    int32_t v = lit >> 1;
    int8_t pol = (int8_t)((lit & 1) == 0 ? 1 : 0);
    S->value[v] = pol;
    S->saved_phase[v] = pol;
    S->level[v] = S->dlevel;
    S->reason[v] = reason_cid;
    S->reason_lrat[v] = reason_lrat;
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
        S->reason_lrat[v] = -1;
        heap_insert(S, v);
    }
    S->dlevel = target_level;
    S->qhead = S->trail_len;
    S->xor_qhead = S->trail_len;
}

/* -------------------------------------------------------------------------
 * 2-Watched-Literal BCP (with optional skip_cid for Vivification)
 * ------------------------------------------------------------------------- */

static int32_t propagate_bcp_ex(Solver *S, int32_t skip_cid) {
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
            int32_t cid = w.cid;
            if (cid == skip_cid) {
                wdata[j++] = w;
                i++;
                continue;
            }
            if (lit_val(S, w.blocker) == 1) {
                wdata[j++] = w;
                i++;
                continue;
            }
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
                while (i < wlen) wdata[j++] = wdata[i++];
                ws->len = j;
                return cid;
            }
            enqueue(S, first, cid, ch->lrat_id);
        }
        ws->len = j;
    }
    return -1;
}

static inline int32_t propagate_bcp(Solver *S) {
    return propagate_bcp_ex(S, -1);
}

/* -------------------------------------------------------------------------
 * LBD Computation & Clause Database Reduction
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

static int cmp_viv_cand(const void *a, const void *b) {
    const RedCand *ra = (const RedCand *)a;
    const RedCand *rb = (const RedCand *)b;
    if (ra->lbd != rb->lbd) return ra->lbd - rb->lbd; /* low LBD first */
    if (ra->len != rb->len) return rb->len - ra->len; /* longer first */
    return ra->cid - rb->cid;
}

static void compact_watches(Solver *S) {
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
}

static void reduce_db(Solver *S) {
    int32_t count = 0;
    for (int32_t cid = S->n_orig_watched; cid < S->n_clauses; cid++) {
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
    for (int32_t cid = S->n_orig_watched; cid < S->n_clauses; cid++) {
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
    compact_watches(S);
    S->reduce_limit += 500;
}

/* -------------------------------------------------------------------------
 * Native C99 In-Processing Clause Vivification (with Exact LRAT Hints!)
 * Returns: 1 = OK (still satisfiable at level 0), 0 = UNSAT derived, -1 = OOM
 * ------------------------------------------------------------------------- */

static int vivify_learned_inprocessing(Solver *S) {
    /* Must be called at decision level 0 */
    S->vivify_rounds++;
    int32_t max_lbd = S->cfg.vivify_max_lbd > 0 ? S->cfg.vivify_max_lbd : 6;
    int32_t max_per = S->cfg.vivify_max_per_round > 0 ? S->cfg.vivify_max_per_round : 128;

    int32_t count = 0;
    for (int32_t cid = S->n_orig_watched; cid < S->n_clauses; cid++) {
        ClauseHdr *ch = &S->clauses[cid];
        if (!ch->learned || ch->deleted || ch->vivified) continue;
        if (ch->len < 3 || ch->lbd > max_lbd) continue;
        int32_t first_v = S->lit_pool.data[ch->start] >> 1;
        if (S->reason[first_v] == cid) continue;
        count++;
    }
    if (count == 0) return 1;

    RedCand *cands = (RedCand *)malloc((size_t)count * sizeof(RedCand));
    if (!cands) {
        S->oom = 1;
        return -1;
    }
    int32_t idx = 0;
    for (int32_t cid = S->n_orig_watched; cid < S->n_clauses; cid++) {
        ClauseHdr *ch = &S->clauses[cid];
        if (!ch->learned || ch->deleted || ch->vivified) continue;
        if (ch->len < 3 || ch->lbd > max_lbd) continue;
        int32_t first_v = S->lit_pool.data[ch->start] >> 1;
        if (S->reason[first_v] == cid) continue;
        cands[idx].cid = cid;
        cands[idx].lbd = ch->lbd;
        cands[idx].len = ch->len;
        idx++;
    }
    qsort(cands, (size_t)idx, sizeof(RedCand), cmp_viv_cand);
    int32_t limit = (idx < max_per) ? idx : max_per;

    int any_deleted = 0;
    for (int32_t ci = 0; ci < limit; ci++) {
        int32_t cid = cands[ci].cid;
        ClauseHdr *ch = &S->clauses[cid];
        if (ch->deleted) continue;
        ch->vivified = 1;
        int32_t orig_len = ch->len;
        int32_t orig_lid = ch->lrat_id;
        int32_t orig_lbd = ch->lbd;
        if (orig_len < 2) continue;

        /* Level-0 check: skip if satisfied, collect unassigned literals */
        int sat_l0 = 0;
        S->viv_cleaned.len = 0;
        {
            const int32_t *cl = S->lit_pool.data + ch->start;
            for (int32_t k = 0; k < orig_len; k++) {
                int8_t lv = lit_val(S, cl[k]);
                if (lv == 1) {
                    sat_l0 = 1;
                    break;
                }
                if (lv == -1) {
                    if (!iv_push(&S->viv_cleaned, cl[k])) {
                        free(cands);
                        S->oom = 1;
                        return -1;
                    }
                }
            }
        }
        if (sat_l0) continue;

        S->vivify_clauses_checked++;

        if (S->viv_cleaned.len == 0) {
            if (!lrat_emit_level0_empty(S, cid, orig_lid, -1)) {
                free(cands);
                return -1;
            }
            free(cands);
            return 0;
        }

        if (S->viv_cleaned.len == 1) {
            int32_t unit_lit = S->viv_cleaned.data[0];
            int32_t new_lid = -1;
            if (S->cfg.log_lrat) {
                /* Trace level-0 dependencies of all dropped literals in cid, then cid */
                S->dep_stamp++;
                int32_t stamp = S->dep_stamp;
                const int32_t *cl = S->lit_pool.data + S->clauses[cid].start;
                for (int32_t k = 0; k < orig_len; k++) {
                    if (cl[k] != unit_lit) S->dep_mark[cl[k] >> 1] = stamp;
                }
                for (int32_t t = S->trail_len - 1; t >= 0; t--) {
                    int32_t v = S->trail[t] >> 1;
                    if (S->dep_mark[v] != stamp) continue;
                    int32_t rcid = S->reason[v];
                    if (rcid >= 0) {
                        const ClauseHdr *rch = &S->clauses[rcid];
                        const int32_t *rcl = S->lit_pool.data + rch->start;
                        for (int32_t k = 0; k < rch->len; k++) {
                            int32_t u = rcl[k] >> 1;
                            if (u != v) S->dep_mark[u] = stamp;
                        }
                    }
                }
                S->tmp_hints.len = 0;
                for (int32_t t = 0; t < S->trail_len; t++) {
                    int32_t v = S->trail[t] >> 1;
                    if (S->dep_mark[v] == stamp && S->reason_lrat[v] >= 0) {
                        if (!iv_push(&S->tmp_hints, S->reason_lrat[v])) {
                            free(cands);
                            S->oom = 1;
                            return -1;
                        }
                    }
                }
                if (!iv_push(&S->tmp_hints, orig_lid)) {
                    free(cands);
                    S->oom = 1;
                    return -1;
                }
                new_lid = lrat_record_add(S, &unit_lit, 1, S->tmp_hints.data, S->tmp_hints.len);
                if (new_lid < 0) {
                    free(cands);
                    return -1;
                }
            }
            S->clauses[cid].deleted = 1;
            S->active_learned--;
            any_deleted = 1;
            S->vivify_clauses_strengthened++;
            S->vivify_lits_removed += (orig_len - 1);
            S->vivify_units_derived++;

            if (!enqueue(S, unit_lit, -1, new_lid)) {
                if (!lrat_emit_level0_empty(S, -1, new_lid, unit_lit)) {
                    free(cands);
                    return -1;
                }
                free(cands);
                return 0;
            }
            int32_t pconfl = propagate_bcp(S);
            if (pconfl == -2 || S->oom) {
                free(cands);
                return -1;
            }
            if (pconfl >= 0) {
                if (!lrat_emit_level0_empty(S, pconfl, S->clauses[pconfl].lrat_id, -1)) {
                    free(cands);
                    return -1;
                }
                free(cands);
                return 0;
            }
            continue;
        }

        /* Sort cleaned literals by VSIDS activity descending (insertion sort; small clause) */
        int32_t cln = S->viv_cleaned.len;
        int32_t *probe = S->viv_cleaned.data;
        for (int32_t a = 1; a < cln; a++) {
            int32_t key = probe[a];
            double ka = S->activity[key >> 1];
            int32_t b = a - 1;
            while (b >= 0 && S->activity[probe[b] >> 1] < ka) {
                probe[b + 1] = probe[b];
                b--;
            }
            probe[b + 1] = key;
        }

        /* Core vivification probe under BCP excluding `cid` */
        S->viv_kept.len = 0;
        int32_t viv_confl_cid = -1;
        int32_t viv_implied_lit = -1;
        int oom_hit = 0;

        for (int32_t k = 0; k < cln; k++) {
            int32_t lit = probe[k];
            int8_t lv = lit_val(S, lit);
            if (lv == 0) {
                /* Already falsified by BCP of earlier ~kept => redundant! */
                continue;
            }
            if (lv == 1) {
                /* Already implied TRUE by ~kept => truncate keeping lit! */
                if (!iv_push(&S->viv_kept, lit)) {
                    oom_hit = 1;
                    break;
                }
                viv_implied_lit = lit;
                break;
            }
            if (!iv_push(&S->viv_kept, lit)) {
                oom_hit = 1;
                break;
            }
            S->trail_lim[S->dlevel++] = S->trail_len;
            enqueue(S, lit ^ 1, -1, -1);
            int32_t confl = propagate_bcp_ex(S, cid);
            if (confl == -2 || S->oom) {
                oom_hit = 1;
                break;
            }
            if (confl >= 0) {
                viv_confl_cid = confl;
                break;
            }
        }

        if (oom_hit) {
            backjump(S, 0);
            free(cands);
            S->oom = 1;
            return -1;
        }

        int32_t new_len = S->viv_kept.len;
        if (new_len < orig_len) {
            int32_t new_lid = -1;
            if (S->cfg.log_lrat) {
                /* Extract exact minimal forward-ordered LRAT hint chain while trail is intact! */
                S->dep_stamp++;
                int32_t stamp = S->dep_stamp;
                int32_t final_lid = -1;
                int32_t skip_var = -1;
                int32_t stop_t = S->trail_len - 1;

                if (viv_confl_cid >= 0) {
                    /* Case A: conflict clause viv_confl_cid (!= cid) */
                    const ClauseHdr *fch = &S->clauses[viv_confl_cid];
                    const int32_t *fcl = S->lit_pool.data + fch->start;
                    final_lid = fch->lrat_id;
                    for (int32_t k = 0; k < fch->len; k++) {
                        S->dep_mark[fcl[k] >> 1] = stamp;
                    }
                } else if (viv_implied_lit >= 0) {
                    /* Case B: viv_implied_lit was propagated TRUE by rcid */
                    int32_t iv = viv_implied_lit >> 1;
                    skip_var = iv;
                    int32_t rcid = S->reason[iv];
                    final_lid = S->reason_lrat[iv];
                    if (rcid >= 0) {
                        const ClauseHdr *rch = &S->clauses[rcid];
                        const int32_t *rcl = S->lit_pool.data + rch->start;
                        for (int32_t k = 0; k < rch->len; k++) {
                            int32_t u = rcl[k] >> 1;
                            if (u != iv) S->dep_mark[u] = stamp;
                        }
                    }
                } else {
                    /* Case C: only redundant / level-0-falsified lits dropped => cid is conflict */
                    const ClauseHdr *och = &S->clauses[cid];
                    const int32_t *ocl = S->lit_pool.data + och->start;
                    final_lid = och->lrat_id;
                    for (int32_t k = 0; k < och->len; k++) {
                        int in_kept = 0;
                        for (int32_t m = 0; m < new_len; m++) {
                            if (S->viv_kept.data[m] == ocl[k]) {
                                in_kept = 1;
                                break;
                            }
                        }
                        if (!in_kept) S->dep_mark[ocl[k] >> 1] = stamp;
                    }
                }

                for (int32_t t = stop_t; t >= 0; t--) {
                    int32_t v = S->trail[t] >> 1;
                    if (v == skip_var) continue;
                    if (S->dep_mark[v] != stamp) continue;
                    if (S->reason_lrat[v] < 0) continue; /* decision (~lit in kept) */
                    int32_t rcid = S->reason[v];
                    if (rcid >= 0) {
                        const ClauseHdr *rch = &S->clauses[rcid];
                        const int32_t *rcl = S->lit_pool.data + rch->start;
                        for (int32_t k = 0; k < rch->len; k++) {
                            int32_t u = rcl[k] >> 1;
                            if (u != v) S->dep_mark[u] = stamp;
                        }
                    }
                }

                S->tmp_hints.len = 0;
                for (int32_t t = 0; t <= stop_t; t++) {
                    int32_t v = S->trail[t] >> 1;
                    if (v == skip_var) continue;
                    if (S->dep_mark[v] == stamp && S->reason_lrat[v] >= 0) {
                        if (!iv_push(&S->tmp_hints, S->reason_lrat[v])) {
                            backjump(S, 0);
                            free(cands);
                            S->oom = 1;
                            return -1;
                        }
                    }
                }
                if (!iv_push(&S->tmp_hints, final_lid)) {
                    backjump(S, 0);
                    free(cands);
                    S->oom = 1;
                    return -1;
                }
                new_lid = lrat_record_add(
                    S, S->viv_kept.data, new_len, S->tmp_hints.data, S->tmp_hints.len
                );
                if (new_lid < 0) {
                    backjump(S, 0);
                    free(cands);
                    return -1;
                }
            }

            backjump(S, 0);

            S->clauses[cid].deleted = 1;
            S->active_learned--;
            any_deleted = 1;
            S->vivify_clauses_strengthened++;
            S->vivify_lits_removed += (orig_len - new_len);

            if (new_len == 0) {
                free(cands);
                return 0;
            }
            if (new_len == 1) {
                S->vivify_units_derived++;
                if (!enqueue(S, S->viv_kept.data[0], -1, new_lid)) {
                    if (!lrat_emit_level0_empty(S, -1, new_lid, S->viv_kept.data[0])) {
                        free(cands);
                        return -1;
                    }
                    free(cands);
                    return 0;
                }
                int32_t pconfl = propagate_bcp(S);
                if (pconfl == -2 || S->oom) {
                    free(cands);
                    return -1;
                }
                if (pconfl >= 0) {
                    if (!lrat_emit_level0_empty(S, pconfl, S->clauses[pconfl].lrat_id, -1)) {
                        free(cands);
                        return -1;
                    }
                    free(cands);
                    return 0;
                }
            } else {
                int32_t new_lbd = (orig_lbd < new_len) ? orig_lbd : new_len;
                int32_t ncid = add_watched_clause(
                    S, S->viv_kept.data, new_len, new_lid, new_lbd, 1
                );
                if (ncid < 0 || S->oom) {
                    free(cands);
                    return -1;
                }
            }
        } else {
            backjump(S, 0);
        }
    }

    free(cands);
    if (any_deleted) compact_watches(S);
    return 1;
}

/* -------------------------------------------------------------------------
 * XOR Storage, Auto-Extraction, 2-WL Watched-XOR & GF(2) RREF Engine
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
    if (guard_len > 0) S->has_guarded_xors = 1;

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

    /* Store deduplicated (mod-2) variable list in xor_var_pool for 2-WL XOR */
    int32_t vstart = S->xor_var_pool.len;
    for (int32_t w = 0; w < S->n_words; w++) {
        uint64_t m = mask[w];
        while (m != 0ULL) {
            int32_t b = __builtin_ctzll(m);
            m &= m - 1ULL;
            if (!iv_push(&S->xor_var_pool, (w << 6) + b)) {
                S->oom = 1;
                return 0;
            }
        }
    }
    int32_t vlen = S->xor_var_pool.len - vstart;

    S->xors[xid].guard_start = gstart;
    S->xors[xid].guard_len = guard_len;
    S->xors[xid].var_start = vstart;
    S->xors[xid].var_len = vlen;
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
            vars[0] = base.v0; vars[1] = base.v1;
            vlen = 2; ev_m = EVEN2; od_m = ODD2;
        } else if (base.v3 < 0) {
            vars[0] = base.v0; vars[1] = base.v1; vars[2] = base.v2;
            vlen = 3; ev_m = EVEN3; od_m = ODD3;
        } else {
            vars[0] = base.v0; vars[1] = base.v1; vars[2] = base.v2; vars[3] = base.v3;
            vlen = 4; ev_m = EVEN4; od_m = ODD4;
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

/* Native 2-Watched-Literal XOR propagation (O(1) amortized per assignment).
 * Return values:
 *   0  : no conflict, no propagation
 *   1  : at least one XOR unit propagation enqueued
 *  -1  : XOR conflict with reason stored in S->tmp_xor_reason
 *  -2  : level-0 / unconditional UNSAT
 *  -4  : OOM
 */
static int propagate_watched_xors(Solver *S) {
    if (!S->xor_watches) return 0;
    int did_prop = 0;

    while (S->xor_qhead < S->trail_len) {
        int32_t v_ass = S->trail[S->xor_qhead++] >> 1;
        IntVec *ws = &S->xor_watches[v_ass];
        int32_t i = 0;
        int32_t j = 0;
        int32_t wlen = ws->len;
        int32_t *wdata = ws->data;

        while (i < wlen) {
            int32_t xid = wdata[i];
            XorEq *eq = &S->xors[xid];
            int32_t *row = S->xor_var_pool.data + eq->var_start;
            int32_t rlen = eq->var_len;

            if (row[0] == v_ass) {
                row[0] = row[1];
                row[1] = v_ass;
            }
            int replaced = 0;
            for (int32_t k = 2; k < rlen; k++) {
                int32_t cv = row[k];
                if (S->value[cv] == -1) {
                    row[1] = cv;
                    row[k] = v_ass;
                    if (!iv_push(&S->xor_watches[cv], xid)) {
                        S->oom = 1;
                        return -4;
                    }
                    replaced = 1;
                    break;
                }
            }
            if (replaced) {
                i++;
                continue;
            }

            wdata[j++] = xid;
            i++;

            int32_t other_v = row[0];
            uint8_t parity = eq->rhs;
            for (int32_t k = 1; k < rlen; k++) {
                parity ^= (uint8_t)S->value[row[k]];
            }

            if (S->value[other_v] == -1) {
                /* Unit propagation! Build exact reason clause */
                int32_t forced_lit = (other_v << 1) | (parity ? 0 : 1);
                S->tmp_xor_reason.len = 0;
                if (!iv_push(&S->tmp_xor_reason, forced_lit)) {
                    S->oom = 1;
                    return -4;
                }
                for (int32_t k = 1; k < rlen; k++) {
                    int32_t rv = row[k];
                    int32_t flit = (S->value[rv] == 1) ? ((rv << 1) | 1) : (rv << 1);
                    if (!iv_push(&S->tmp_xor_reason, flit)) {
                        S->oom = 1;
                        return -4;
                    }
                }
                int32_t rl_len = S->tmp_xor_reason.len;
                int32_t *rl = S->tmp_xor_reason.data;
                if (rl_len == 1) {
                    enqueue(S, forced_lit, -1, -1);
                } else {
                    int32_t best_k = 1;
                    int32_t best_lv = S->level[rl[1] >> 1];
                    for (int32_t k = 2; k < rl_len; k++) {
                        int32_t lv = S->level[rl[k] >> 1];
                        if (lv > best_lv) {
                            best_lv = lv;
                            best_k = k;
                        }
                    }
                    int32_t tmp = rl[1];
                    rl[1] = rl[best_k];
                    rl[best_k] = tmp;

                    int32_t lbd = compute_lbd(S, rl + 1, rl_len - 1) + 1;
                    int32_t cid = add_watched_clause(S, rl, rl_len, -1, lbd, 1);
                    if (cid < 0) return -4;
                    enqueue(S, forced_lit, cid, -1);
                }
                S->xor_watched_props++;
                did_prop = 1;
            } else if (((uint8_t)S->value[other_v] ^ parity) != 0) {
                /* XOR Conflict! Preserve remaining watches before returning */
                while (i < wlen) wdata[j++] = wdata[i++];
                ws->len = j;
                S->xor_watched_conflicts++;

                S->tmp_xor_reason.len = 0;
                for (int32_t k = 0; k < rlen; k++) {
                    int32_t rv = row[k];
                    int32_t flit = (S->value[rv] == 1) ? ((rv << 1) | 1) : (rv << 1);
                    if (!iv_push(&S->tmp_xor_reason, flit)) {
                        S->oom = 1;
                        return -4;
                    }
                }
                if (S->dlevel == 0 || S->tmp_xor_reason.len == 0) return -2;
                return -1;
            }
        }
        ws->len = j;
    }
    return did_prop;
}

static inline int32_t first_set_bit(const uint64_t *words, int32_t n_words) {
    for (int32_t w = 0; w < n_words; w++) {
        uint64_t x = words[w];
        if (x != 0ULL) return (w << 6) + __builtin_ctzll(x);
    }
    return -1;
}

static inline int is_singleton_bit(const uint64_t *words, int32_t n_words, int32_t bit_idx) {
    int32_t tw = bit_idx >> 6;
    uint64_t tm = (uint64_t)1 << (bit_idx & 63);
    for (int32_t w = 0; w < n_words; w++) {
        if (words[w] != ((w == tw) ? tm : 0ULL)) return 0;
    }
    return 1;
}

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
            int32_t flit = (S->value[v] == 1) ? ((v << 1) | 1) : (v << 1);
            if (S->gf2_lit_mark[flit] != stamp) {
                S->gf2_lit_mark[flit] = stamp;
                if (!iv_push(&S->tmp_xor_reason, flit)) {
                    S->oom = 1;
                    return 0;
                }
            }
        }
    }
    return 1;
}

static int propagate_gf2_rref(Solver *S) {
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
        if (active) S->gf2_active_idx[n_active++] = xid;
    }
    if (n_active == 0) return 0;

    S->xor_rref_calls++;
    int32_t nw = S->n_words;
    int32_t n_aw = (n_active + 63) >> 6;
    if (n_aw < 1) n_aw = 1;

    memset(S->gf2_assigned, 0, (size_t)nw * sizeof(uint64_t));
    memset(S->gf2_true, 0, (size_t)nw * sizeof(uint64_t));
    for (int32_t t = 0; t < S->trail_len; t++) {
        int32_t lit = S->trail[t];
        int32_t v = lit >> 1;
        uint64_t bit = (uint64_t)1 << (v & 63);
        S->gf2_assigned[v >> 6] |= bit;
        if ((lit & 1) == 0) S->gf2_true[v >> 6] |= bit;
    }

    int32_t n_pivots = 0;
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

        memset(S->gf2_tmp_prov, 0, (size_t)n_aw * sizeof(uint64_t));
        S->gf2_tmp_prov[aidx >> 6] = (uint64_t)1 << (aidx & 63);

        while (1) {
            int32_t pv = first_set_bit(S->gf2_tmp_rem, nw);
            if (pv < 0) {
                if (rhs == 1) {
                    for (int32_t k = 0; k < n_pivots; k++) {
                        S->gf2_pivot_row[S->gf2_pivot_vars[k]] = -1;
                    }
                    S->xor_rref_conflicts++;
                    if (!build_minimal_xor_reason(S, S->gf2_tmp_prov, n_aw, -1)) return -4;
                    if (S->tmp_xor_reason.len == 0 || S->dlevel == 0) return -2;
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
                memcpy(S->gf2_prov + (size_t)r * (size_t)n_aw, S->gf2_tmp_prov,
                       (size_t)n_aw * sizeof(uint64_t));
                S->gf2_rhs[r] = rhs;
                break;
            }
            const uint64_t *prem = S->gf2_rem + (size_t)prow * (size_t)nw;
            const uint64_t *pprov = S->gf2_prov + (size_t)prow * (size_t)n_aw;
            for (int32_t w = 0; w < nw; w++) S->gf2_tmp_rem[w] ^= prem[w];
            for (int32_t ew = 0; ew < n_aw; ew++) S->gf2_tmp_prov[ew] ^= pprov[ew];
            rhs ^= S->gf2_rhs[prow];
        }
    }

    if (n_pivots == 0) return 0;

    sort_int32(S->gf2_pivot_vars, n_pivots);
    for (int32_t idx = n_pivots - 1; idx >= 0; idx--) {
        int32_t pv = S->gf2_pivot_vars[idx];
        int32_t prow = S->gf2_pivot_row[pv];
        int32_t pw = pv >> 6;
        uint64_t pbit = (uint64_t)1 << (pv & 63);
        const uint64_t *prem = S->gf2_rem + (size_t)prow * (size_t)nw;
        const uint64_t *pprov = S->gf2_prov + (size_t)prow * (size_t)n_aw;
        uint8_t prhs = S->gf2_rhs[prow];

        for (int32_t j = 0; j < idx; j++) {
            int32_t qv = S->gf2_pivot_vars[j];
            int32_t qrow = S->gf2_pivot_row[qv];
            uint64_t *qrem = S->gf2_rem + (size_t)qrow * (size_t)nw;
            if (qrem[pw] & pbit) {
                uint64_t *qprov = S->gf2_prov + (size_t)qrow * (size_t)n_aw;
                for (int32_t w = pw; w < nw; w++) qrem[w] ^= prem[w];
                for (int32_t ew = 0; ew < n_aw; ew++) qprov[ew] ^= pprov[ew];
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
            const uint64_t *rprov = S->gf2_prov + (size_t)row * (size_t)n_aw;
            if (!build_minimal_xor_reason(S, rprov, n_aw, implied_lit)) {
                for (int32_t k = 0; k < n_pivots; k++) {
                    S->gf2_pivot_row[S->gf2_pivot_vars[k]] = -1;
                }
                return -4;
            }
            int32_t rlen = S->tmp_xor_reason.len;
            if (rlen == 1) {
                enqueue(S, implied_lit, -1, -1);
                S->level[pv] = 0;
            } else {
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
                int32_t cid = add_watched_clause(S, rl, rlen, -1, lbd, 1);
                if (cid < 0) {
                    for (int32_t k = 0; k < n_pivots; k++) {
                        S->gf2_pivot_row[S->gf2_pivot_vars[k]] = -1;
                    }
                    return -4;
                }
                enqueue(S, implied_lit, cid, -1);
            }
            S->xor_rref_props++;
            did_prop = 1;
        }
    }

    for (int32_t k = 0; k < n_pivots; k++) {
        S->gf2_pivot_row[S->gf2_pivot_vars[k]] = -1;
    }
    return did_prop;
}

/* Unified Propagation:
 * Return values:
 *  >= 0 : CNF conflict clause ID
 *  -1   : no conflict (fixpoint reached)
 *  -2   : level-0 / unconditional UNSAT (XOR)
 *  -3   : XOR conflict with reason in S->tmp_xor_reason
 *  -5   : OOM / error
 */
static int32_t propagate_all(Solver *S, int force_rref) {
    while (1) {
        int32_t prev_trail = S->trail_len;
        int32_t confl = propagate_bcp(S);
        if (S->oom || confl == -2) return -5;
        if (confl >= 0) return confl;

        if (!S->cfg.enable_xor || S->n_xors == 0) return -1;

        if (S->cfg.xor_watched) {
            int wrc = propagate_watched_xors(S);
            if (wrc == -4) return -5;
            if (wrc == -2) return -2;
            if (wrc == -1) return -3;
            if (S->trail_len > prev_trail) continue;

            if (force_rref) {
                int grc = propagate_gf2_rref(S);
                force_rref = 0;
                if (grc == -4) return -5;
                if (grc == -2) return -2;
                if (grc == -1) return -3;
                if (S->trail_len > prev_trail) continue;
            }
            return -1;
        } else {
            int grc = propagate_gf2_rref(S);
            if (grc == -4) return -5;
            if (grc == -2) return -2;
            if (grc == -1) return -3;
            if (S->trail_len == prev_trail) return -1;
        }
    }
}

/* -------------------------------------------------------------------------
 * 1-UIP Conflict Analysis (Unified: Fast, XOR-Reason, and Native LRAT!)
 * ------------------------------------------------------------------------- */

static int analyze_conflict_unified(
    Solver *S,
    int32_t confl_cid,         /* >= 0 for CNF conflict, -1 for XOR buffer conflict */
    const int32_t *init_lits,  /* used if confl_cid < 0 */
    int32_t init_len,
    int32_t *out_bj_level,
    int32_t *out_lbd,
    int32_t *out_lrat_id
) {
    *out_lrat_id = -1;
    const int32_t *c_lits = (confl_cid >= 0) ? (S->lit_pool.data + S->clauses[confl_cid].start) : init_lits;
    int32_t c_len = (confl_cid >= 0) ? S->clauses[confl_cid].len : init_len;

    int32_t max_lvl = 0;
    for (int32_t k = 0; k < c_len; k++) {
        int32_t lv = S->level[c_lits[k] >> 1];
        if (lv > max_lvl) max_lvl = lv;
    }
    if (max_lvl == 0) {
        S->tmp_learned.len = 0;
        *out_bj_level = 0;
        *out_lbd = 0;
        if (S->cfg.log_lrat && confl_cid >= 0) {
            if (!lrat_emit_level0_empty(S, confl_cid, S->clauses[confl_cid].lrat_id, -1)) return 0;
        }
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
    int32_t cid = confl_cid;
    int record_lrat = S->cfg.log_lrat && (confl_cid >= 0);

    S->tmp_learned.len = 0;
    if (!iv_push(&S->tmp_learned, 0)) {
        S->oom = 1;
        return 0;
    }
    if (record_lrat) {
        S->dep_stamp++;
        S->tmp_curr_hints.len = 0;
    }
    int32_t l0_stamp = S->dep_stamp;

    while (1) {
        const int32_t *cl;
        int32_t clen;
        int32_t start_k;
        if (p == -1 && confl_cid < 0) {
            cl = init_lits;
            clen = init_len;
            start_k = 0;
        } else {
            ClauseHdr *ch = &S->clauses[cid];
            cl = S->lit_pool.data + ch->start;
            clen = ch->len;
            start_k = (p == -1) ? 0 : 1;
        }

        for (int32_t k = start_k; k < clen; k++) {
            int32_t q = cl[k];
            int32_t v = q >> 1;
            int32_t lv = S->level[v];
            if (lv == 0) {
                if (record_lrat) S->dep_mark[v] = l0_stamp;
                continue;
            }
            if (!S->seen[v] && lv > 0) {
                S->seen[v] = 1;
                S->seen_list[seen_cnt++] = v;
                bump_var(S, v);
                if (lv == curr_level) {
                    counter++;
                } else {
                    if (!iv_push(&S->tmp_learned, q)) {
                        S->oom = 1;
                        return 0;
                    }
                }
            }
        }

        while (trail_idx >= 0 && !S->seen[S->trail[trail_idx] >> 1]) trail_idx--;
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
        if (record_lrat) {
            if (!iv_push(&S->tmp_curr_hints, S->clauses[cid].lrat_id)) {
                S->oom = 1;
                return 0;
            }
        }
    }

    S->tmp_learned.data[0] = p ^ 1;
    for (int32_t i = 0; i < seen_cnt; i++) S->seen[S->seen_list[i]] = 0;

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

    if (record_lrat) {
        /* Expand level-0 dependencies backwards along level-0 trail */
        int32_t lvl0_end = S->trail_lim[0];
        for (int32_t t = lvl0_end - 1; t >= 0; t--) {
            int32_t v = S->trail[t] >> 1;
            if (S->dep_mark[v] != l0_stamp) continue;
            int32_t rcid = S->reason[v];
            if (rcid >= 0) {
                const ClauseHdr *rch = &S->clauses[rcid];
                const int32_t *rcl = S->lit_pool.data + rch->start;
                for (int32_t k = 0; k < rch->len; k++) {
                    int32_t u = rcl[k] >> 1;
                    if (u != v) S->dep_mark[u] = l0_stamp;
                }
            }
        }

        S->tmp_hints.len = 0;
        for (int32_t t = 0; t < lvl0_end; t++) {
            int32_t v = S->trail[t] >> 1;
            if (S->dep_mark[v] == l0_stamp && S->reason_lrat[v] >= 0) {
                if (!iv_push(&S->tmp_hints, S->reason_lrat[v])) {
                    S->oom = 1;
                    return 0;
                }
            }
        }
        for (int32_t i = S->tmp_curr_hints.len - 1; i >= 0; i--) {
            if (!iv_push(&S->tmp_hints, S->tmp_curr_hints.data[i])) {
                S->oom = 1;
                return 0;
            }
        }
        if (!iv_push(&S->tmp_hints, S->clauses[confl_cid].lrat_id)) {
            S->oom = 1;
            return 0;
        }
        int32_t lid = lrat_record_add(S, lits, llen, S->tmp_hints.data, S->tmp_hints.len);
        if (lid < 0) return 0;
        *out_lrat_id = lid;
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
 * LRAT Export: Backward Trimming, Compact ID Remapping & Last-Use Deletions
 * ------------------------------------------------------------------------- */

static int export_lrat_proof(Solver *S, SuperCdclOutput *out) {
    int32_t n_orig = S->n_input_clauses;
    int32_t n_raw = S->lrat_raw_len;
    out->lrat_raw_steps = n_raw;
    if (n_raw <= 0) return 1;

    /* Find final empty-clause step */
    int32_t last_idx = -1;
    for (int32_t i = n_raw - 1; i >= 0; i--) {
        if (S->lrat_raw[i].cl_len == 0) {
            last_idx = i;
            break;
        }
    }
    if (last_idx < 0) return 0;

    int32_t max_raw_cid = n_orig + n_raw;
    uint8_t *used = (uint8_t *)calloc((size_t)max_raw_cid, sizeof(uint8_t));
    int32_t *remap = (int32_t *)malloc((size_t)max_raw_cid * sizeof(int32_t));
    if (!used || !remap) {
        free(used);
        free(remap);
        return 0;
    }

    if (S->cfg.trim_lrat) {
        used[S->lrat_raw[last_idx].cid] = 1;
        for (int32_t i = last_idx; i >= 0; i--) {
            const RawLratStep *st = &S->lrat_raw[i];
            if (!used[st->cid]) continue;
            const int32_t *hs = S->lrat_hint_pool.data + st->hint_start;
            for (int32_t k = 0; k < st->hint_len; k++) {
                int32_t h = hs[k];
                if (h >= 0 && h < max_raw_cid) used[h] = 1;
            }
        }
    } else {
        for (int32_t c = 0; c < max_raw_cid; c++) used[c] = 1;
    }

    /* Remap kept ADD step cids densely: 0..n_orig-1 unchanged, kept derived -> n_orig.. */
    for (int32_t c = 0; c < n_orig; c++) remap[c] = c;
    int32_t n_kept = 0;
    for (int32_t i = 0; i <= last_idx; i++) {
        int32_t ocid = S->lrat_raw[i].cid;
        if (used[ocid]) {
            remap[ocid] = n_orig + n_kept;
            n_kept++;
        } else {
            remap[ocid] = -1;
        }
    }

    int32_t *kept_indices = (int32_t *)malloc((size_t)n_kept * sizeof(int32_t));
    if (!kept_indices) {
        free(used);
        free(remap);
        return 0;
    }
    int32_t ki = 0;
    for (int32_t i = 0; i <= last_idx; i++) {
        if (used[S->lrat_raw[i].cid]) kept_indices[ki++] = i;
    }

    int32_t total_cids = n_orig + n_kept;
    int32_t *last_use = NULL;
    int32_t *del_head = NULL;
    int32_t *del_next = NULL;
    int32_t init_del_head = -1;

    if (S->cfg.emit_deletions) {
        last_use = (int32_t *)malloc((size_t)total_cids * sizeof(int32_t));
        del_head = (int32_t *)malloc((size_t)n_kept * sizeof(int32_t));
        del_next = (int32_t *)malloc((size_t)total_cids * sizeof(int32_t));
        if (!last_use || !del_head || !del_next) {
            free(used); free(remap); free(kept_indices);
            free(last_use); free(del_head); free(del_next);
            return 0;
        }
        for (int32_t c = 0; c < total_cids; c++) {
            last_use[c] = -1;
            del_next[c] = -1;
        }
        for (int32_t s = 0; s < n_kept; s++) del_head[s] = -1;

        for (int32_t s = 0; s < n_kept; s++) {
            const RawLratStep *st = &S->lrat_raw[kept_indices[s]];
            const int32_t *hs = S->lrat_hint_pool.data + st->hint_start;
            for (int32_t k = 0; k < st->hint_len; k++) {
                int32_t nh = remap[hs[k]];
                if (nh >= 0 && nh < total_cids) last_use[nh] = s;
            }
        }

        /* Bucket cids by their exact last_use step (never delete the final empty clause) */
        for (int32_t c = total_cids - 2; c >= 0; c--) {
            int32_t lu = last_use[c];
            if (lu == -1) {
                if (c < n_orig) {
                    del_next[c] = init_del_head;
                    init_del_head = c;
                }
            } else if (lu < n_kept - 1) {
                del_next[c] = del_head[lu];
                del_head[lu] = c;
            }
        }
    }

    /* Build output buffers */
    uint8_t *kinds = NULL;
    int32_t *cids = NULL;
    int32_t cap_out = n_kept * 2 + 4;
    kinds = (uint8_t *)malloc((size_t)cap_out * sizeof(uint8_t));
    cids = (int32_t *)malloc((size_t)cap_out * sizeof(int32_t));
    IntVec cl_off, cl_lits, h_off, h_ids;
    iv_init(&cl_off); iv_init(&cl_lits); iv_init(&h_off); iv_init(&h_ids);

    if (!kinds || !cids || !iv_push(&cl_off, 0) || !iv_push(&h_off, 0)) {
        free(used); free(remap); free(kept_indices);
        free(last_use); free(del_head); free(del_next);
        free(kinds); free(cids);
        iv_free(&cl_off); iv_free(&cl_lits); iv_free(&h_off); iv_free(&h_ids);
        return 0;
    }

    int32_t n_out = 0;
    int32_t n_adds = 0;
    int32_t n_dels = 0;
    int32_t cur_active = n_orig;
    int32_t peak_active = cur_active;

    /* Optional initial deletion of unused original clauses */
    if (S->cfg.emit_deletions && init_del_head != -1) {
        int32_t del_cnt = 0;
        for (int32_t c = init_del_head; c != -1; c = del_next[c]) {
            if (!iv_push(&h_ids, c)) goto oom_export;
            del_cnt++;
        }
        kinds[n_out] = 1;
        cids[n_out] = 0;
        n_out++;
        n_dels++;
        if (!iv_push(&cl_off, cl_lits.len) || !iv_push(&h_off, h_ids.len)) goto oom_export;
        cur_active -= del_cnt;
        /* Reset peak_active AFTER pruning dead original clauses? Track true peak across proof: */
        peak_active = cur_active;
    }

    for (int32_t s = 0; s < n_kept; s++) {
        const RawLratStep *st = &S->lrat_raw[kept_indices[s]];
        int32_t new_cid = remap[st->cid];
        const int32_t *cl = S->lrat_cl_pool.data + st->cl_start;
        for (int32_t k = 0; k < st->cl_len; k++) {
            if (!iv_push(&cl_lits, cl[k])) goto oom_export;
        }
        const int32_t *hs = S->lrat_hint_pool.data + st->hint_start;
        for (int32_t k = 0; k < st->hint_len; k++) {
            if (!iv_push(&h_ids, remap[hs[k]])) goto oom_export;
        }
        kinds[n_out] = 0;
        cids[n_out] = new_cid;
        n_out++;
        n_adds++;
        if (!iv_push(&cl_off, cl_lits.len) || !iv_push(&h_off, h_ids.len)) goto oom_export;

        cur_active++;
        if (cur_active > peak_active) peak_active = cur_active;

        if (S->cfg.emit_deletions && del_head[s] != -1) {
            int32_t del_cnt = 0;
            for (int32_t c = del_head[s]; c != -1; c = del_next[c]) {
                if (!iv_push(&h_ids, c)) goto oom_export;
                del_cnt++;
            }
            kinds[n_out] = 1;
            cids[n_out] = 0;
            n_out++;
            n_dels++;
            if (!iv_push(&cl_off, cl_lits.len) || !iv_push(&h_off, h_ids.len)) goto oom_export;
            cur_active -= del_cnt;
        }
    }

    out->lrat_n_steps = n_out;
    out->lrat_n_adds = n_adds;
    out->lrat_n_dels = n_dels;
    out->lrat_peak_active = peak_active;
    out->lrat_step_kind = kinds;
    out->lrat_step_cid = cids;
    out->lrat_clause_offsets = cl_off.data;
    out->lrat_clause_lits = cl_lits.data;
    out->lrat_hint_offsets = h_off.data;
    out->lrat_hint_ids = h_ids.data;

    free(used); free(remap); free(kept_indices);
    free(last_use); free(del_head); free(del_next);
    return 1;

oom_export:
    free(used); free(remap); free(kept_indices);
    free(last_use); free(del_head); free(del_next);
    free(kinds); free(cids);
    iv_free(&cl_off); iv_free(&cl_lits); iv_free(&h_off); iv_free(&h_ids);
    return 0;
}

/* -------------------------------------------------------------------------
 * Solver Init & Cleanup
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
    const SuperCdclConfig *cfg
) {
    memset(S, 0, sizeof(Solver));
    S->n_vars = n_vars;
    S->n_words = (n_vars > 0) ? ((n_vars + 63) >> 6) : 1;
    S->n_input_clauses = n_clauses;
    S->cfg = *cfg;
    S->var_inc = 1.0;
    S->var_decay = 0.95;
    S->reduce_limit = 2000;
    S->next_lrat_id = n_clauses;
    S->empty_input_lid = -1;
    S->init_conflict_lid = -1;
    S->init_conflict_lit = -1;

    iv_init(&S->lit_pool);
    iv_init(&S->tmp_learned);
    iv_init(&S->tmp_curr_hints);
    iv_init(&S->tmp_hints);
    iv_init(&S->tmp_xor_reason);
    iv_init(&S->viv_cleaned);
    iv_init(&S->viv_kept);
    iv_init(&S->lrat_cl_pool);
    iv_init(&S->lrat_hint_pool);
    iv_init(&S->xor_guard_pool);
    iv_init(&S->xor_var_pool);

    int32_t nv = (n_vars > 0) ? n_vars : 1;
    S->watches = (WatchVec *)calloc((size_t)(2 * nv), sizeof(WatchVec));
    S->value = (int8_t *)malloc((size_t)nv * sizeof(int8_t));
    S->saved_phase = (int8_t *)malloc((size_t)nv * sizeof(int8_t));
    S->level = (int32_t *)malloc((size_t)nv * sizeof(int32_t));
    S->reason = (int32_t *)malloc((size_t)nv * sizeof(int32_t));
    S->reason_lrat = (int32_t *)malloc((size_t)nv * sizeof(int32_t));
    S->trail = (int32_t *)malloc((size_t)nv * sizeof(int32_t));
    S->trail_lim = (int32_t *)malloc((size_t)(nv + 1) * sizeof(int32_t));
    S->activity = (double *)calloc((size_t)nv, sizeof(double));
    S->heap = (int32_t *)malloc((size_t)nv * sizeof(int32_t));
    S->heap_pos = (int32_t *)malloc((size_t)nv * sizeof(int32_t));
    S->seen = (uint8_t *)calloc((size_t)nv, sizeof(uint8_t));
    S->seen_list = (int32_t *)malloc((size_t)nv * sizeof(int32_t));
    S->lbd_mark = (int32_t *)calloc((size_t)(nv + 2), sizeof(int32_t));
    S->dep_mark = (int32_t *)calloc((size_t)nv, sizeof(int32_t));

    if (!S->watches || !S->value || !S->saved_phase || !S->level || !S->reason ||
        !S->reason_lrat || !S->trail || !S->trail_lim || !S->activity || !S->heap ||
        !S->heap_pos || !S->seen || !S->seen_list || !S->lbd_mark || !S->dep_mark) {
        return 0;
    }

    for (int32_t i = 0; i < 2 * n_vars; i++) wv_init(&S->watches[i]);
    uint32_t rng = cfg->rand_seed;
    for (int32_t v = 0; v < n_vars; v++) {
        S->value[v] = -1;
        S->saved_phase[v] = (cfg->rand_seed != 0) ? (int8_t)(xorshift32(&rng) & 1u) : 1;
        S->level[v] = -1;
        S->reason[v] = -1;
        S->reason_lrat[v] = -1;
        S->heap_pos[v] = -1;
        if (cfg->rand_seed != 0) {
            S->activity[v] = (double)(xorshift32(&rng) & 0xFFFFu) * 1e-6;
        }
    }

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
            if (ulen > 0 && scratch.data[ulen - 1] == (el ^ 1)) taut = 1;
            scratch.data[ulen++] = el;
        }
        scratch.len = ulen;
        if (taut) continue;
        if (ulen == 0) {
            S->has_empty_input = 1;
            S->empty_input_lid = ci;
            continue;
        }
        if (S->has_empty_input || S->init_conflict) continue;

        for (int32_t k = 0; k < ulen; k++) {
            S->activity[scratch.data[k] >> 1] += 1.0;
        }
        if (ulen == 1) {
            if (!enqueue(S, scratch.data[0], -1, ci)) {
                S->init_conflict = 1;
                S->init_conflict_lid = ci;
                S->init_conflict_lit = scratch.data[0];
            }
        } else {
            if (add_watched_clause(S, scratch.data, ulen, ci, 0, 0) < 0) {
                iv_free(&scratch);
                free(cands);
                return 0;
            }
        }

        if (cfg->enable_xor && cfg->auto_extract_xors && ulen >= 2 && ulen <= 5) {
            const int32_t *d = scratch.data;
            if (ulen == 2) {
                XorCand c = {-1, -1, d[0] >> 1, d[1] >> 1, -1, -1,
                             (uint8_t)(((d[0] & 1) << 1) | (d[1] & 1))};
                if (!cand_push(&cands, &cand_len, &cand_cap, c)) {
                    iv_free(&scratch); free(cands); return 0;
                }
            } else if (ulen == 3) {
                XorCand c = {-1, -1, d[0] >> 1, d[1] >> 1, d[2] >> 1, -1,
                             (uint8_t)(((d[0] & 1) << 2) | ((d[1] & 1) << 1) | (d[2] & 1))};
                if (!cand_push(&cands, &cand_len, &cand_cap, c)) {
                    iv_free(&scratch); free(cands); return 0;
                }
            } else if (ulen == 4) {
                XorCand c4 = {
                    -1, -1, d[0] >> 1, d[1] >> 1, d[2] >> 1, d[3] >> 1,
                    (uint8_t)(((d[0] & 1) << 3) | ((d[1] & 1) << 2) |
                              ((d[2] & 1) << 1) | (d[3] & 1))
                };
                if (!cand_push(&cands, &cand_len, &cand_cap, c4)) {
                    iv_free(&scratch); free(cands); return 0;
                }
                for (int32_t g = 0; g < 4; g++) {
                    int32_t b[3];
                    int32_t bi = 0;
                    for (int32_t k = 0; k < 4; k++) if (k != g) b[bi++] = d[k];
                    XorCand cg = {
                        d[g], -1, b[0] >> 1, b[1] >> 1, b[2] >> 1, -1,
                        (uint8_t)(((b[0] & 1) << 2) | ((b[1] & 1) << 1) | (b[2] & 1))
                    };
                    if (!cand_push(&cands, &cand_len, &cand_cap, cg)) {
                        iv_free(&scratch); free(cands); return 0;
                    }
                }
            } else if (ulen == 5) {
                for (int32_t g1 = 0; g1 < 5; g1++) {
                    for (int32_t g2 = g1 + 1; g2 < 5; g2++) {
                        int32_t b[3];
                        int32_t bi = 0;
                        for (int32_t k = 0; k < 5; k++) if (k != g1 && k != g2) b[bi++] = d[k];
                        int32_t gl0 = d[g1], gl1 = d[g2];
                        if (gl0 > gl1) { int32_t t = gl0; gl0 = gl1; gl1 = t; }
                        XorCand cg = {
                            gl0, gl1, b[0] >> 1, b[1] >> 1, b[2] >> 1, -1,
                            (uint8_t)(((b[0] & 1) << 2) | ((b[1] & 1) << 1) | (b[2] & 1))
                        };
                        if (!cand_push(&cands, &cand_len, &cand_cap, cg)) {
                            iv_free(&scratch); free(cands); return 0;
                        }
                    }
                }
            }
        }
    }

    if (cfg->enable_xor && cfg->auto_extract_xors && !S->has_empty_input && !S->init_conflict && cand_len > 0) {
        if (!extract_xors_from_cands(S, cands, cand_len)) {
            iv_free(&scratch);
            free(cands);
            return 0;
        }
    }
    free(cands);

    if (cfg->enable_xor && !S->has_empty_input && !S->init_conflict && n_explicit_xors > 0) {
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
                if (av < 1 || av > n_vars || !iv_push(&gtmp, encode_lit(dl))) {
                    iv_free(&gtmp); iv_free(&scratch); return 0;
                }
            }
            scratch.len = 0;
            for (int32_t k = v0; k < v1; k++) {
                int32_t v = xor_vars[k];
                if (v < 1 || v > n_vars) {
                    iv_free(&gtmp); iv_free(&scratch); return 0;
                }
                S->activity[v - 1] += 1.0;
                if (!iv_push(&scratch, v - 1)) {
                    iv_free(&gtmp); iv_free(&scratch); return 0;
                }
            }
            if (!add_xor_eq(S, gtmp.data, gtmp.len, scratch.data, scratch.len,
                            (uint8_t)(xor_rhs[xi] & 1))) {
                iv_free(&gtmp); iv_free(&scratch); return 0;
            }
        }
        iv_free(&gtmp);
    }

    iv_free(&scratch);
    S->n_orig_watched = S->n_clauses;

    /* Setup GF(2) workspace & 2-WL XOR watches if XORs exist */
    if (cfg->enable_xor && S->n_xors > 0) {
        int32_t nx = S->n_xors;
        int32_t nw = S->n_words;
        S->n_eq_words = (nx + 63) >> 6;
        if (S->n_eq_words < 1) S->n_eq_words = 1;
        int32_t max_piv = (nx < nv) ? nx : nv;
        if (max_piv < 1) max_piv = 1;

        S->gf2_rem = (uint64_t *)malloc((size_t)max_piv * (size_t)nw * sizeof(uint64_t));
        S->gf2_prov = (uint64_t *)malloc((size_t)max_piv * (size_t)S->n_eq_words * sizeof(uint64_t));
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
        for (int32_t v = 0; v < nv; v++) S->gf2_pivot_row[v] = -1;

        if (cfg->xor_watched) {
            S->xor_watches = (IntVec *)calloc((size_t)nv, sizeof(IntVec));
            if (!S->xor_watches) return 0;
            for (int32_t v = 0; v < nv; v++) iv_init(&S->xor_watches[v]);
            for (int32_t xid = 0; xid < S->n_xors; xid++) {
                const XorEq *eq = &S->xors[xid];
                if (eq->guard_len > 0) continue;
                if (eq->var_len == 0) {
                    if (eq->rhs == 1) S->init_conflict = 1;
                } else if (eq->var_len == 1) {
                    int32_t v0 = S->xor_var_pool.data[eq->var_start];
                    int32_t lit = (v0 << 1) | (eq->rhs ? 0 : 1);
                    if (!enqueue(S, lit, -1, -1)) S->init_conflict = 1;
                } else {
                    const int32_t *row = S->xor_var_pool.data + eq->var_start;
                    if (!iv_push(&S->xor_watches[row[0]], xid) ||
                        !iv_push(&S->xor_watches[row[1]], xid)) {
                        return 0;
                    }
                }
            }
        }
    }

    for (int32_t v = 0; v < n_vars; v++) {
        if (S->value[v] == -1) heap_insert(S, v);
    }
    return 1;
}

static void solver_free(Solver *S) {
    if (S->watches) {
        for (int32_t i = 0; i < 2 * S->n_vars; i++) wv_free(&S->watches[i]);
        free(S->watches);
    }
    if (S->xor_watches) {
        for (int32_t v = 0; v < S->n_vars; v++) iv_free(&S->xor_watches[v]);
        free(S->xor_watches);
    }
    free(S->clauses);
    iv_free(&S->lit_pool);
    free(S->value);
    free(S->saved_phase);
    free(S->level);
    free(S->reason);
    free(S->reason_lrat);
    free(S->trail);
    free(S->trail_lim);
    free(S->activity);
    free(S->heap);
    free(S->heap_pos);
    free(S->seen);
    free(S->seen_list);
    free(S->lbd_mark);
    free(S->dep_mark);
    iv_free(&S->tmp_learned);
    iv_free(&S->tmp_curr_hints);
    iv_free(&S->tmp_hints);
    iv_free(&S->tmp_xor_reason);
    iv_free(&S->viv_cleaned);
    iv_free(&S->viv_kept);
    free(S->lrat_raw);
    iv_free(&S->lrat_cl_pool);
    iv_free(&S->lrat_hint_pool);
    free(S->xors);
    iv_free(&S->xor_guard_pool);
    iv_free(&S->xor_var_pool);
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
 * Final Full-Assignment XOR Verification Helper (for lazy watched mode)
 * Returns 1 if all active XORs hold, 0 if one is violated (reason in tmp_xor_reason)
 * ------------------------------------------------------------------------- */

static int verify_all_xors_at_full_model(Solver *S) {
    if (!S->cfg.enable_xor || S->n_xors == 0) return 1;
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
        if (!active) continue;
        const int32_t *row = S->xor_var_pool.data + eq->var_start;
        uint8_t par = eq->rhs;
        for (int32_t k = 0; k < eq->var_len; k++) {
            par ^= (uint8_t)S->value[row[k]];
        }
        if (par != 0) {
            S->tmp_xor_reason.len = 0;
            const int32_t *gs = S->xor_guard_pool.data + eq->guard_start;
            for (int32_t k = 0; k < eq->guard_len; k++) {
                if (!iv_push(&S->tmp_xor_reason, gs[k])) {
                    S->oom = 1;
                    return -1;
                }
            }
            for (int32_t k = 0; k < eq->var_len; k++) {
                int32_t rv = row[k];
                int32_t flit = (S->value[rv] == 1) ? ((rv << 1) | 1) : (rv << 1);
                if (!iv_push(&S->tmp_xor_reason, flit)) {
                    S->oom = 1;
                    return -1;
                }
            }
            return 0;
        }
    }
    return 1;
}

/* -------------------------------------------------------------------------
 * Public Entry Points
 * ------------------------------------------------------------------------- */

int32_t cdcl_super_solve(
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
    const SuperCdclConfig *cfg,
    SuperCdclOutput *out
) {
    memset(out, 0, sizeof(SuperCdclOutput));
    out->status = -2;
    out->n_vars = n_vars;

    if (!cfg) return -2;

    Solver S;
    if (!solver_init(
            &S, n_vars, n_clauses, clause_offsets, clause_lits,
            n_explicit_xors, xor_guard_offsets, xor_guard_lits,
            xor_var_offsets, xor_vars, xor_rhs, cfg)) {
        solver_free(&S);
        return -2;
    }

    int32_t status = -2;

    if (S.has_empty_input) {
        if (S.cfg.log_lrat) {
            int32_t h = S.empty_input_lid;
            if (lrat_record_add(&S, NULL, 0, &h, 1) < 0) status = -2;
            else status = 0;
        } else {
            status = 0;
        }
    } else if (S.init_conflict) {
        if (S.cfg.log_lrat && S.init_conflict_lid >= 0) {
            if (!lrat_emit_level0_empty(&S, -1, S.init_conflict_lid, S.init_conflict_lit)) {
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
        int64_t restart_base = (cfg->restart_base > 0) ? (int64_t)cfg->restart_base : 64;
        int64_t conflicts_since_restart = 0;
        int64_t conflict_limit = restart_base * luby(restart_idx);

        int64_t vivify_interval = (cfg->vivify_interval > 0) ? (int64_t)cfg->vivify_interval : 200;
        int64_t next_vivify = vivify_interval;

        int32_t lazy_rref_int = (cfg->lazy_rref_interval > 0) ? cfg->lazy_rref_interval : 16;
        int32_t dec_since_rref = 0;
        int first_prop = 1;

        while (1) {
            int force_rref = first_prop;
            first_prop = 0;
            if (S.cfg.enable_xor && S.cfg.xor_watched && S.n_xors > 0) {
                if (dec_since_rref >= lazy_rref_int) {
                    force_rref = 1;
                    dec_since_rref = 0;
                }
            }

            int32_t confl = propagate_all(&S, force_rref);
            if (S.oom || confl == -5) {
                status = -2;
                break;
            }
            if (confl == -2) {
                status = 0;
                break;
            }
            if (confl != -1) {
                S.conflicts++;
                conflicts_since_restart++;

                if (S.dlevel == 0) {
                    if (confl >= 0 && S.cfg.log_lrat) {
                        if (!lrat_emit_level0_empty(&S, confl, S.clauses[confl].lrat_id, -1)) {
                            status = -2;
                        } else {
                            status = 0;
                        }
                    } else {
                        status = 0;
                    }
                    break;
                }

                if (cfg->max_conflicts > 0 && S.conflicts > cfg->max_conflicts) {
                    status = -1;
                    break;
                }

                int32_t bj_level = 0;
                int32_t lbd = 0;
                int32_t learned_lid = -1;
                int ok_an;
                if (confl >= 0) {
                    ok_an = analyze_conflict_unified(
                        &S, confl, NULL, 0, &bj_level, &lbd, &learned_lid
                    );
                } else {
                    ok_an = analyze_conflict_unified(
                        &S, -1, S.tmp_xor_reason.data, S.tmp_xor_reason.len,
                        &bj_level, &lbd, &learned_lid
                    );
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

                if (bj_level < S.dlevel - 1) S.backjumps++;
                backjump(&S, bj_level);

                if (llen == 1) {
                    if (!enqueue(&S, S.tmp_learned.data[0], -1, learned_lid)) {
                        if (S.cfg.log_lrat) {
                            if (!lrat_emit_level0_empty(&S, -1, learned_lid, S.tmp_learned.data[0])) {
                                status = -2;
                            } else {
                                status = 0;
                            }
                        } else {
                            status = 0;
                        }
                        break;
                    }
                } else {
                    int32_t ncid = add_watched_clause(
                        &S, S.tmp_learned.data, llen, learned_lid, lbd, 1
                    );
                    if (ncid < 0 || S.oom) {
                        status = -2;
                        break;
                    }
                    if (!enqueue(&S, S.tmp_learned.data[0], ncid, learned_lid)) {
                        if (S.cfg.log_lrat) {
                            if (!lrat_emit_level0_empty(&S, ncid, learned_lid, -1)) {
                                status = -2;
                            } else {
                                status = 0;
                            }
                        } else {
                            status = 0;
                        }
                        break;
                    }
                }

                S.learned_clauses++;
                decay_activities(&S);

                /* In-processing Vivification trigger */
                if (cfg->enable_vivify && S.conflicts >= next_vivify) {
                    backjump(&S, 0);
                    int vrc = vivify_learned_inprocessing(&S);
                    if (vrc < 0 || S.oom) {
                        status = -2;
                        break;
                    }
                    if (vrc == 0) {
                        status = 0;
                        break;
                    }
                    next_vivify = S.conflicts + vivify_interval;
                    conflicts_since_restart = 0;
                    continue;
                }

                if (conflicts_since_restart >= conflict_limit) {
                    backjump(&S, 0);
                    S.restarts++;
                    restart_idx++;
                    conflicts_since_restart = 0;
                    conflict_limit = restart_base * luby(restart_idx);
                    if (cfg->enable_lbd_reduce && S.active_learned >= S.reduce_limit) {
                        reduce_db(&S);
                    }
                }
            } else {
                int32_t next_lit = pick_branch_literal(&S);
                if (next_lit == -1) {
                    int xok = verify_all_xors_at_full_model(&S);
                    if (xok < 0 || S.oom) {
                        status = -2;
                        break;
                    }
                    if (xok == 1) {
                        status = 1;
                        break;
                    }
                    /* Violated XOR found at full model -> analyze conflict! */
                    S.conflicts++;
                    if (S.dlevel == 0) {
                        status = 0;
                        break;
                    }
                    int32_t bj_level = 0, lbd = 0, learned_lid = -1;
                    if (!analyze_conflict_unified(
                            &S, -1, S.tmp_xor_reason.data, S.tmp_xor_reason.len,
                            &bj_level, &lbd, &learned_lid) || S.oom) {
                        status = -2;
                        break;
                    }
                    int32_t llen = S.tmp_learned.len;
                    if (llen == 0) {
                        status = 0;
                        break;
                    }
                    backjump(&S, bj_level);
                    if (llen == 1) {
                        if (!enqueue(&S, S.tmp_learned.data[0], -1, -1)) {
                            status = 0;
                            break;
                        }
                    } else {
                        int32_t ncid = add_watched_clause(
                            &S, S.tmp_learned.data, llen, -1, lbd, 1
                        );
                        if (ncid < 0 || S.oom) {
                            status = -2;
                            break;
                        }
                        enqueue(&S, S.tmp_learned.data[0], ncid, -1);
                    }
                    S.learned_clauses++;
                    decay_activities(&S);
                    continue;
                }
                S.trail_lim[S.dlevel++] = S.trail_len;
                S.decisions++;
                dec_since_rref++;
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

    out->vivify_rounds = S.vivify_rounds;
    out->vivify_clauses_checked = S.vivify_clauses_checked;
    out->vivify_clauses_strengthened = S.vivify_clauses_strengthened;
    out->vivify_lits_removed = S.vivify_lits_removed;
    out->vivify_units_derived = S.vivify_units_derived;

    out->xor_extracted = S.xor_extracted;
    out->xor_total = S.n_xors;
    out->xor_watched_props = S.xor_watched_props;
    out->xor_watched_conflicts = S.xor_watched_conflicts;
    out->xor_rref_calls = S.xor_rref_calls;
    out->xor_rref_props = S.xor_rref_props;
    out->xor_rref_conflicts = S.xor_rref_conflicts;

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

    if (status == 0 && cfg->log_lrat) {
        if (!export_lrat_proof(&S, out)) {
            out->status = -2;
        }
    }

    solver_free(&S);
    return out->status;
}

void cdcl_super_free_output(SuperCdclOutput *out) {
    if (!out) return;
    free(out->model);
    free(out->lrat_step_kind);
    free(out->lrat_step_cid);
    free(out->lrat_clause_offsets);
    free(out->lrat_clause_lits);
    free(out->lrat_hint_offsets);
    free(out->lrat_hint_ids);
    memset(out, 0, sizeof(SuperCdclOutput));
}
