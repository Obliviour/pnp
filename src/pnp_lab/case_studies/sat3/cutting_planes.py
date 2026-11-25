"""Frontier #5B: Probe-Net Cutting Planes Proof Checker & Exact Zero-Float Refuter.

Inspired by the Nov 2026 18-Square Packing proof (a global 21-point pigeonhole probe net
coupled with exact zero-float symbolic verification):

Visual Mental Model ("The 21-Point Probe Net -> Global Cutting Planes"):
- Standard CDCL / Resolution only cancels ONE Boolean switch at a time (`(A v x)` + `(B v ~x)`
  -> `(A v B)`). It cannot count globally, so Haken (1985) proved Resolution requires
  exponential `2^(Omega(n))` steps on the Pigeonhole Principle `PHP_n`!
- **Cutting Planes (Chvátal 1973; Cook, Coullard & Turán 1987)** translates clauses into exact
  integer linear inequalities `sum_i c_i x_i >= b` over `x_i in {0, 1}` (pure Python `int`,
  zero floating-point arithmetic!) and adds ONE global counting superpower:
      **Chvátal–Gomory Division-Rounding Cut (`div`):**
      If every coefficient `c_i` is divisible by a positive integer `d > 0`, dividing by `d`
      forces the integer left-hand side to be at least `ceil(b / d)`!
- That single integer ceiling step acts like the 21-point pigeonhole probe net:
  1. On `K3` 2-Coloring (`x_1, x_2, x_3 in {0, 1}`):
     - `2(x1 + x2 + x3) >= 3`  --[`div 2`]-->  `x1 + x2 + x3 >= 2`
     - `-2(x1 + x2 + x3) >= -3` --[`div 2`]--> `-(x1 + x2 + x3) >= -1`
     - `add` -> **`0 >= 1`** (contradiction in 5 inference steps, 2 CG cuts!).
  2. On `PHP_n` (`n + 1` pigeons into `n` holes):
     - Inductive clique strengthening derives each hole's global At-Most-One cardinality probe
       `-sum_i p_{i,j} >= -1` from its pairwise binary clauses in `2(n - 1)` inference steps
       (`n - 1` CG division cuts by `k = 2, ..., n`, using `ceil(-(2k - 1)/k) = -1`!).
     - Across all `n` holes: **`2n(n - 1) + 3 = O(n^2)` exact Cutting-Planes inference steps**
       crushing `PHP_20` (420 variables, 4,221 clauses) in milliseconds where pure Resolution /
       CDCL provably requires `> 2^20` steps!
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from pnp_lab.case_studies.sat3.hard_instances import generate_php
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.core.types import Assignment, CNF, Clause


def _is_strict_int(val: object) -> bool:
    """Return True iff `val` is a Python `int` and NOT a `bool`."""
    return isinstance(val, int) and not isinstance(val, bool)


def ceil_div(numerator: int, denominator: int) -> int:
    """Exact zero-float integer ceiling division `ceil(numerator / denominator)` for `denominator > 0`."""
    if not _is_strict_int(numerator) or not _is_strict_int(denominator):
        raise TypeError("ceil_div requires exact integer arguments (zero floats)")
    if denominator <= 0:
        raise ValueError(f"ceil_div requires positive denominator, got {denominator}")
    return -((-numerator) // denominator)


@dataclass(frozen=True)
class PBConstraint:
    """Exact Pseudo-Boolean integer linear inequality: `sum_v coeffs[v] * x_v >= rhs` over `x_v in {0, 1}`.

    Zero floats anywhere: every variable key `v >= 1`, every coefficient `c != 0`, and `rhs`
    are strictly Python `int`. Zero coefficients are canonicalized out on construction.
    """

    coeffs: Dict[int, int]
    rhs: int

    def __post_init__(self) -> None:
        if not _is_strict_int(self.rhs):
            raise TypeError(f"PBConstraint.rhs must be an exact int, got {type(self.rhs).__name__}")
        clean: Dict[int, int] = {}
        for var in sorted(self.coeffs.keys()):
            coeff = self.coeffs[var]
            if not _is_strict_int(var) or var < 1:
                raise ValueError(f"Variable id must be a positive int >= 1, got {var!r}")
            if not _is_strict_int(coeff):
                raise TypeError(
                    f"Coefficient for x_{var} must be an exact int, got {type(coeff).__name__}"
                )
            if coeff != 0:
                clean[var] = coeff
        object.__setattr__(self, "coeffs", clean)

    def is_contradiction(self) -> bool:
        """Return True iff the constraint is `0 >= rhs` with `rhs > 0`."""
        return len(self.coeffs) == 0 and self.rhs > 0

    def is_trivially_true(self) -> bool:
        """Return True iff the constraint is `0 >= rhs` with `rhs <= 0`."""
        return len(self.coeffs) == 0 and self.rhs <= 0

    def evaluate(self, assignment: Assignment) -> int:
        """Evaluate exact integer LHS `sum_v coeffs[v] * x_v` under a Boolean assignment."""
        total = 0
        for v, c in self.coeffs.items():
            if assignment[v]:
                total += c
        return total

    def is_satisfied(self, assignment: Assignment) -> bool:
        """Return True iff `assignment` satisfies `sum_v c_v x_v >= rhs`."""
        return self.evaluate(assignment) >= self.rhs

    def pretty(self) -> str:
        """Human-readable algebraic formatting such as `2*x1 - x2 >= 1` or `0 >= 1`."""
        if not self.coeffs:
            return f"0 >= {self.rhs}"
        terms: List[str] = []
        for idx, (v, c) in enumerate(sorted(self.coeffs.items())):
            abs_c = abs(c)
            term_body = f"x{v}" if abs_c == 1 else f"{abs_c}*x{v}"
            if idx == 0:
                terms.append(f"-{term_body}" if c < 0 else term_body)
            else:
                terms.append(f"- {term_body}" if c < 0 else f"+ {term_body}")
        return f"{' '.join(terms)} >= {self.rhs}"


def clause_to_pb(clause: Clause) -> PBConstraint:
    """Convert any CNF clause into its exact 0/1 integer linear inequality `PBConstraint`.

    For positive literals `P` and negative literals `N`:
        `sum_{v in P} x_v + sum_{v in N} (1 - x_v) >= 1`
        `<=> sum_{v in P} x_v - sum_{v in N} x_v >= 1 - |N|`.

    - Deduplicates repeated literals.
    - Tautological clauses (`v` and `-v` both present) return `0 >= 0`.
    - The empty clause `()` returns `0 >= 1` (immediate contradiction).
    """
    seen = set()
    coeffs: Dict[int, int] = {}
    n_neg = 0
    for lit in clause:
        if not _is_strict_int(lit) or lit == 0:
            raise ValueError(f"Invalid CNF literal {lit!r}")
        if -lit in seen:
            return PBConstraint({}, 0)  # Tautology: always satisfied
        if lit in seen:
            continue
        seen.add(lit)
        v = abs(lit)
        if lit > 0:
            coeffs[v] = 1
        else:
            coeffs[v] = -1
            n_neg += 1
    return PBConstraint(coeffs, 1 - n_neg)


@dataclass(frozen=True)
class CPStep:
    """Single auditable step in a zero-float Cutting Planes refutation proof.

    Supported rules:
        1. `"axiom"`:
           - Input clause axiom: `clause_idx` indexes into `clauses`; `derived == clause_to_pb(clauses[clause_idx])`.
           - Boolean lower bound: `bound_var >= 1, bound_kind == "lower"`; `derived == PBConstraint({v: 1}, 0)`.
           - Boolean upper bound: `bound_var >= 1, bound_kind == "upper"`; `derived == PBConstraint({v: -1}, -1)`.
        2. `"add"`:
           - Positive integer linear combination of prior lines `refs` with positive integer
             `weights` (defaults to all `1`s when `weights is None`).
        3. `"mul"`:
           - Multiply single prior line `refs=(idx,)` by positive integer `factor > 0`.
        4. `"div"` (Chvátal–Gomory Division-Rounding Cut):
           - Divide single prior line `refs=(idx,)` by positive integer `divisor > 0` when every
             coefficient is an exact multiple of `divisor`, rounding RHS UP to `ceil(rhs / divisor)`.
    """

    rule: str
    derived: PBConstraint
    clause_idx: Optional[int] = None
    bound_var: Optional[int] = None
    bound_kind: Optional[str] = None
    refs: Tuple[int, ...] = ()
    weights: Optional[Tuple[int, ...]] = None
    factor: Optional[int] = None
    divisor: Optional[int] = None


@dataclass(frozen=True)
class CPVerificationReport:
    """Detailed audit report returned by `verify_cp_proof_detailed`."""

    valid: bool
    error: Optional[str]
    total_steps: int
    axiom_steps: int
    add_steps: int
    mul_steps: int
    div_steps: int
    inference_steps: int
    contradiction_line: Optional[int]
    contradiction: Optional[PBConstraint]


def verify_cp_proof_detailed(clauses: CNF, proof: Sequence[CPStep]) -> CPVerificationReport:
    """Strictly verify a Cutting Planes refutation proof with zero floating-point operations.

    Checks EVERY step against exact integer arithmetic rules and requires a derived
    contradiction `0 >= k` (`k > 0`) before returning `valid=True`.
    """
    db: List[PBConstraint] = []
    n_axioms = 0
    n_adds = 0
    n_muls = 0
    n_divs = 0
    contradiction_line: Optional[int] = None
    contradiction: Optional[PBConstraint] = None

    def _fail(msg: str) -> CPVerificationReport:
        return CPVerificationReport(
            valid=False,
            error=msg,
            total_steps=len(proof),
            axiom_steps=n_axioms,
            add_steps=n_adds,
            mul_steps=n_muls,
            div_steps=n_divs,
            inference_steps=n_adds + n_muls + n_divs,
            contradiction_line=contradiction_line,
            contradiction=contradiction,
        )

    for line_idx, step in enumerate(proof):
        if not isinstance(step, CPStep) or not isinstance(step.derived, PBConstraint):
            return _fail(f"Line {line_idx}: malformed CPStep or derived PBConstraint")

        rule = step.rule
        if rule == "axiom":
            n_axioms += 1
            if step.clause_idx is not None:
                if step.bound_var is not None or step.bound_kind is not None:
                    return _fail(f"Line {line_idx}: axiom cannot specify both clause_idx and bound")
                if not _is_strict_int(step.clause_idx) or not (0 <= step.clause_idx < len(clauses)):
                    return _fail(f"Line {line_idx}: clause_idx {step.clause_idx!r} out of range")
                expected = clause_to_pb(clauses[step.clause_idx])
            elif step.bound_var is not None and step.bound_kind in ("lower", "upper"):
                if not _is_strict_int(step.bound_var) or step.bound_var < 1:
                    return _fail(f"Line {line_idx}: invalid bound_var {step.bound_var!r}")
                if step.bound_kind == "lower":
                    expected = PBConstraint({step.bound_var: 1}, 0)
                else:
                    expected = PBConstraint({step.bound_var: -1}, -1)
            else:
                return _fail(
                    f"Line {line_idx}: axiom must specify clause_idx or (bound_var, bound_kind)"
                )

        elif rule == "add":
            n_adds += 1
            if len(step.refs) < 1:
                return _fail(f"Line {line_idx}: add rule requires at least 1 reference")
            weights = step.weights if step.weights is not None else (1,) * len(step.refs)
            if len(weights) != len(step.refs):
                return _fail(f"Line {line_idx}: add weights length mismatch")
            acc_coeffs: Dict[int, int] = {}
            acc_rhs = 0
            for ref, w in zip(step.refs, weights):
                if not _is_strict_int(ref) or not (0 <= ref < line_idx):
                    return _fail(f"Line {line_idx}: add ref {ref!r} out of range [0, {line_idx})")
                if not _is_strict_int(w) or w <= 0:
                    return _fail(f"Line {line_idx}: add weight must be positive int, got {w!r}")
                src = db[ref]
                acc_rhs += w * src.rhs
                for v, c in src.coeffs.items():
                    acc_coeffs[v] = acc_coeffs.get(v, 0) + w * c
            expected = PBConstraint(acc_coeffs, acc_rhs)

        elif rule == "mul":
            n_muls += 1
            if len(step.refs) != 1:
                return _fail(f"Line {line_idx}: mul rule requires exactly 1 reference")
            ref = step.refs[0]
            if not _is_strict_int(ref) or not (0 <= ref < line_idx):
                return _fail(f"Line {line_idx}: mul ref {ref!r} out of range [0, {line_idx})")
            if not _is_strict_int(step.factor) or step.factor <= 0:
                return _fail(f"Line {line_idx}: mul factor must be positive int, got {step.factor!r}")
            src = db[ref]
            expected = PBConstraint(
                {v: c * step.factor for v, c in src.coeffs.items()},
                src.rhs * step.factor,
            )

        elif rule == "div":
            n_divs += 1
            if len(step.refs) != 1:
                return _fail(f"Line {line_idx}: div rule requires exactly 1 reference")
            ref = step.refs[0]
            if not _is_strict_int(ref) or not (0 <= ref < line_idx):
                return _fail(f"Line {line_idx}: div ref {ref!r} out of range [0, {line_idx})")
            if not _is_strict_int(step.divisor) or step.divisor <= 0:
                return _fail(
                    f"Line {line_idx}: div divisor must be positive int, got {step.divisor!r}"
                )
            src = db[ref]
            d = step.divisor
            for v, c in src.coeffs.items():
                if (c % d) != 0:
                    return _fail(
                        f"Line {line_idx}: div by {d} rejected — coefficient {c} of x_{v} "
                        f"is not divisible by {d} (weaken with Boolean bounds first!)"
                    )
            expected = PBConstraint(
                {v: c // d for v, c in src.coeffs.items()},
                ceil_div(src.rhs, d),
            )

        else:
            return _fail(f"Line {line_idx}: unknown rule {rule!r}")

        if step.derived != expected:
            return _fail(
                f"Line {line_idx} ({rule}): derived {step.derived.pretty()} != "
                f"expected {expected.pretty()}"
            )

        db.append(step.derived)
        if contradiction_line is None and step.derived.is_contradiction():
            contradiction_line = line_idx
            contradiction = step.derived

    if contradiction_line is None:
        return _fail("Proof ended without deriving a contradiction `0 >= k` (k > 0)")

    return CPVerificationReport(
        valid=True,
        error=None,
        total_steps=len(proof),
        axiom_steps=n_axioms,
        add_steps=n_adds,
        mul_steps=n_muls,
        div_steps=n_divs,
        inference_steps=n_adds + n_muls + n_divs,
        contradiction_line=contradiction_line,
        contradiction=contradiction,
    )


def verify_cp_proof(clauses: CNF, proof: Sequence[CPStep]) -> bool:
    """Return True iff `proof` is a sound, zero-float Cutting Planes refutation of `clauses`."""
    return verify_cp_proof_detailed(clauses, proof).valid


class CPProofBuilder:
    """Ergonomic builder for constructing verified Cutting Planes proofs step-by-step."""

    def __init__(self, clauses: CNF) -> None:
        self.clauses: CNF = list(clauses)
        self.steps: List[CPStep] = []
        self._clause_axiom_cache: Dict[int, int] = {}
        self._lower_bound_cache: Dict[int, int] = {}
        self._upper_bound_cache: Dict[int, int] = {}

    def _emit(self, step: CPStep) -> int:
        idx = len(self.steps)
        self.steps.append(step)
        return idx

    def axiom_clause(self, clause_idx: int) -> int:
        if clause_idx in self._clause_axiom_cache:
            return self._clause_axiom_cache[clause_idx]
        pb = clause_to_pb(self.clauses[clause_idx])
        idx = self._emit(CPStep(rule="axiom", derived=pb, clause_idx=clause_idx))
        self._clause_axiom_cache[clause_idx] = idx
        return idx

    def axiom_lower(self, var: int) -> int:
        """Emit Boolean lower bound `x_var >= 0`."""
        if var in self._lower_bound_cache:
            return self._lower_bound_cache[var]
        idx = self._emit(
            CPStep(
                rule="axiom",
                derived=PBConstraint({var: 1}, 0),
                bound_var=var,
                bound_kind="lower",
            )
        )
        self._lower_bound_cache[var] = idx
        return idx

    def axiom_upper(self, var: int) -> int:
        """Emit Boolean upper bound `-x_var >= -1` (`x_var <= 1`)."""
        if var in self._upper_bound_cache:
            return self._upper_bound_cache[var]
        idx = self._emit(
            CPStep(
                rule="axiom",
                derived=PBConstraint({var: -1}, -1),
                bound_var=var,
                bound_kind="upper",
            )
        )
        self._upper_bound_cache[var] = idx
        return idx

    def add(self, refs: Sequence[int], weights: Optional[Sequence[int]] = None) -> int:
        ref_tuple = tuple(refs)
        w_tuple = tuple(weights) if weights is not None else None
        eff_w = w_tuple if w_tuple is not None else (1,) * len(ref_tuple)
        acc_coeffs: Dict[int, int] = {}
        acc_rhs = 0
        for r, w in zip(ref_tuple, eff_w):
            src = self.steps[r].derived
            acc_rhs += w * src.rhs
            for v, c in src.coeffs.items():
                acc_coeffs[v] = acc_coeffs.get(v, 0) + w * c
        return self._emit(
            CPStep(
                rule="add",
                derived=PBConstraint(acc_coeffs, acc_rhs),
                refs=ref_tuple,
                weights=w_tuple,
            )
        )

    def mul(self, ref: int, factor: int) -> int:
        src = self.steps[ref].derived
        derived = PBConstraint(
            {v: c * factor for v, c in src.coeffs.items()},
            src.rhs * factor,
        )
        return self._emit(CPStep(rule="mul", derived=derived, refs=(ref,), factor=factor))

    def div(self, ref: int, divisor: int) -> int:
        src = self.steps[ref].derived
        for v, c in src.coeffs.items():
            if (c % divisor) != 0:
                raise ValueError(
                    f"Coefficient {c} of x_{v} is not divisible by {divisor}; "
                    f"use weaken_and_div() first"
                )
        derived = PBConstraint(
            {v: c // divisor for v, c in src.coeffs.items()},
            ceil_div(src.rhs, divisor),
        )
        return self._emit(CPStep(rule="div", derived=derived, refs=(ref,), divisor=divisor))

    def weaken_and_div(self, ref: int, divisor: int) -> int:
        """Weaken non-divisible coefficients with explicit Boolean bounds (`x_v >= 0` or `-x_v >= -1`),
        then apply an exact Chvátal–Gomory division-rounding cut by `divisor`.

        For any variable `v` whose coefficient `c` is not divisible by `divisor`:
          - Let `r = c % divisor` (`0 < r < divisor`).
          - Adding `(divisor - r) * (x_v >= 0)` raises `c` up to the next multiple of `divisor`
            while preserving `rhs` (sound because `x_v >= 0` and `divisor - r > 0`).
        """
        src = self.steps[ref].derived
        extra_refs: List[int] = [ref]
        extra_weights: List[int] = [1]
        for v, c in sorted(src.coeffs.items()):
            rem = c % divisor
            if rem != 0:
                pad = divisor - rem
                lb_idx = self.axiom_lower(v)
                extra_refs.append(lb_idx)
                extra_weights.append(pad)
        target_ref = ref if len(extra_refs) == 1 else self.add(extra_refs, extra_weights)
        return self.div(target_ref, divisor)


# ---------------------------------------------------------------------------
# Automated Refuter #1: Pigeonhole Principle PHP_n in O(n^2) Cutting-Planes Steps
# ---------------------------------------------------------------------------


def refute_php_cutting_planes(
    n_holes: int,
) -> Tuple[CNF, int, List[CPStep], Dict[str, object]]:
    """Construct and strictly verify an O(n^2)-inference-step Cutting Planes refutation of `PHP_n`.

    Algebraic Probe-Net Strategy (Cook–Coullard–Turán 1987):
      1. Sum the `n + 1` pigeon-at-least-one clauses to derive `sum_{i,j} p_{i,j} >= n + 1`.
      2. For each hole `j in 0..n - 1`, inductively grow the clique At-Most-One probe
         `C_k : -sum_{i=0}^{k-1} p_{i,j} >= -1` from `k = 2` up to `k = n + 1`:
           - Combine `(k - 1) * C_k` + the `k` pairwise clauses `(-p_{i,j} - p_{k,j} >= -1)`
             to obtain `-k * sum_{i=0}^{k} p_{i,j} >= -(2k - 1)`.
           - Apply ONE Chvátal–Gomory division cut by `k`:
             `-sum_{i=0}^{k} p_{i,j} >= ceil(-(2k - 1) / k) = -1`!
      3. Sum all `n` hole probes to obtain `-sum_{i,j} p_{i,j} >= -n`.
      4. Add step (1) and step (3) -> **`0 >= 1`**!

    Total inference steps (`add` + `div`): `2 * n * (n - 1) + 3` for `n >= 2` (strictly `O(n^2)`),
    with `n * (n - 1)` exact Chvátal–Gomory division cuts.
    """
    if not _is_strict_int(n_holes) or n_holes < 1:
        raise ValueError(f"refute_php_cutting_planes requires integer n_holes >= 1, got {n_holes!r}")

    t0 = time.perf_counter()
    clauses, n_vars = generate_php(n_holes)
    n_pigeons = n_holes + 1

    # Map (hole, i1, i2) -> exact clause index in `clauses` matching `generate_php`
    pair_clause_idx: Dict[Tuple[int, int, int], int] = {}
    cursor = n_pigeons
    for j in range(n_holes):
        for i1 in range(n_pigeons):
            for i2 in range(i1 + 1, n_pigeons):
                pair_clause_idx[(j, i1, i2)] = cursor
                cursor += 1
    assert cursor == len(clauses)

    builder = CPProofBuilder(clauses)

    # 1. Global pigeon lower bound: sum_{i,j} p_{i,j} >= n + 1
    pigeon_lines = [builder.axiom_clause(i) for i in range(n_pigeons)]
    all_pigeons_line = builder.add(pigeon_lines)

    # 2. Hole At-Most-One probes: for each hole j, derive -sum_{i=0}^{n} p_{i,j} >= -1
    hole_probe_lines: List[int] = []
    for j in range(n_holes):
        # Base case k = 2: pairwise clause (-p_{0,j} - p_{1,j} >= -1)
        clique_line = builder.axiom_clause(pair_clause_idx[(j, 0, 1)])
        for k in range(2, n_pigeons):
            # Combine (k - 1) * C_k + sum_{i=0}^{k-1} pair(i, k, j)
            # -> -k * sum_{i=0}^{k} p_{i,j} >= -(2k - 1)
            refs = [clique_line] + [
                builder.axiom_clause(pair_clause_idx[(j, i, k)]) for i in range(k)
            ]
            weights = [k - 1] + [1] * k
            scaled_clique = builder.add(refs, weights)
            # Chvátal–Gomory cut by k: ceil(-(2k - 1) / k) == -1
            clique_line = builder.div(scaled_clique, k)
        hole_probe_lines.append(clique_line)

    # 3. Sum all hole At-Most-One probes: -sum_{i,j} p_{i,j} >= -n
    if len(hole_probe_lines) == 1:
        all_holes_line = hole_probe_lines[0]
    else:
        all_holes_line = builder.add(hole_probe_lines)

    # 4. Contradiction: (sum >= n + 1) + (-sum >= -n) -> 0 >= 1
    builder.add((all_pigeons_line, all_holes_line))

    t_gen_ms = (time.perf_counter() - t0) * 1000.0
    t_ver = time.perf_counter()
    report = verify_cp_proof_detailed(clauses, builder.steps)
    t_ver_ms = (time.perf_counter() - t_ver) * 1000.0

    if not report.valid:
        raise RuntimeError(f"Internal error: generated PHP_{n_holes} CP proof failed: {report.error}")

    stats: Dict[str, object] = {
        "n_holes": n_holes,
        "n_pigeons": n_pigeons,
        "n_vars": n_vars,
        "n_clauses": len(clauses),
        "verified": report.valid,
        "total_steps": report.total_steps,
        "axiom_steps": report.axiom_steps,
        "inference_steps": report.inference_steps,
        "add_steps": report.add_steps,
        "mul_steps": report.mul_steps,
        "cg_div_cuts": report.div_steps,
        "contradiction": report.contradiction.pretty() if report.contradiction else None,
        "gen_ms": round(t_gen_ms, 3),
        "verify_ms": round(t_ver_ms, 3),
        "total_ms": round(t_gen_ms + t_ver_ms, 3),
    }
    return clauses, n_vars, builder.steps, stats


# ---------------------------------------------------------------------------
# Automated Refuter #2: K_3 2-Coloring via Two Divide-by-2 Chvátal-Gomory Cuts
# ---------------------------------------------------------------------------


def generate_k3_2coloring_compact() -> Tuple[CNF, int]:
    """Generate the compact 3-variable, 6-clause UNSAT CNF for 2-Coloring triangle `K_3`.

    Variable `x_v in {0, 1}` is the color of vertex `v in {1, 2, 3}`.
    Each triangle edge `(u, v)` forbids same color via `(x_u OR x_v)` and `(-x_u OR -x_v)`.
    """
    clauses: CNF = [
        (1, 2),
        (2, 3),
        (1, 3),
        (-1, -2),
        (-2, -3),
        (-1, -3),
    ]
    return clauses, 3


def refute_k3_2col_cutting_planes() -> Tuple[CNF, int, List[CPStep], Dict[str, object]]:
    """Refute `K3_2Coloring` via two exact divide-by-2 Chvátal–Gomory cuts:

      1. `2(x1 + x2 + x3) >= 3`   --[`div 2`]--> `x1 + x2 + x3 >= 2`
      2. `-2(x1 + x2 + x3) >= -3` --[`div 2`]--> `-(x1 + x2 + x3) >= -1`
      3. `add` -> **`0 >= 1`**!
    """
    t0 = time.perf_counter()
    clauses, n_vars = generate_k3_2coloring_compact()
    builder = CPProofBuilder(clauses)

    # Positive triangle sum: 2(x1 + x2 + x3) >= 3  ->  x1 + x2 + x3 >= 2
    p0 = builder.axiom_clause(0)  # x1 + x2 >= 1
    p1 = builder.axiom_clause(1)  # x2 + x3 >= 1
    p2 = builder.axiom_clause(2)  # x1 + x3 >= 1
    pos_sum = builder.add((p0, p1, p2))
    pos_cut = builder.div(pos_sum, 2)

    # Negative triangle sum: -2(x1 + x2 + x3) >= -3  ->  -(x1 + x2 + x3) >= -1
    n0 = builder.axiom_clause(3)  # -x1 - x2 >= -1
    n1 = builder.axiom_clause(4)  # -x2 - x3 >= -1
    n2 = builder.axiom_clause(5)  # -x1 - x3 >= -1
    neg_sum = builder.add((n0, n1, n2))
    neg_cut = builder.div(neg_sum, 2)

    # Final contradiction: 0 >= 1
    builder.add((pos_cut, neg_cut))

    t_gen_ms = (time.perf_counter() - t0) * 1000.0
    t_ver = time.perf_counter()
    report = verify_cp_proof_detailed(clauses, builder.steps)
    t_ver_ms = (time.perf_counter() - t_ver) * 1000.0
    if not report.valid:
        raise RuntimeError(f"Internal error: K3_2Coloring CP proof failed: {report.error}")

    stats: Dict[str, object] = {
        "name": "K3_2Coloring_compact",
        "n_vars": n_vars,
        "n_clauses": len(clauses),
        "verified": report.valid,
        "total_steps": report.total_steps,
        "axiom_steps": report.axiom_steps,
        "inference_steps": report.inference_steps,
        "cg_div_cuts": report.div_steps,
        "pos_cut": builder.steps[pos_cut].derived.pretty(),
        "neg_cut": builder.steps[neg_cut].derived.pretty(),
        "contradiction": report.contradiction.pretty() if report.contradiction else None,
        "gen_ms": round(t_gen_ms, 4),
        "verify_ms": round(t_ver_ms, 4),
    }
    return clauses, n_vars, builder.steps, stats


def refute_k3_2col_onehot_cutting_planes() -> Tuple[CNF, int, List[CPStep], Dict[str, object]]:
    """Refute the 6-variable one-hot `K3_2Coloring` CNF (from Track 5 `lp_vs_ilp_sat.py`) via
    two divide-by-2 Chvátal–Gomory color-clique cuts -> `0 >= 1`."""
    # Exact same encoding as `generate_k3_2coloring_cnf()`:
    # var(v, c) = 2*v + c + 1 for v in {0, 1, 2}, c in {0, 1}
    def vid(v: int, c: int) -> int:
        return 2 * v + c + 1

    clauses: CNF = []
    for v in range(3):
        clauses.append((vid(v, 0), vid(v, 1)))
        clauses.append((-vid(v, 0), -vid(v, 1)))
    for u, v in ((0, 1), (1, 2), (0, 2)):
        for c in (0, 1):
            clauses.append((-vid(u, c), -vid(v, c)))

    builder = CPProofBuilder(clauses)
    # Vertex at-least-one clauses are at indices 0, 2, 4 -> sum >= 3
    v_sum = builder.add(
        (builder.axiom_clause(0), builder.axiom_clause(2), builder.axiom_clause(4))
    )
    # Edge clauses for color 0 are indices 6, 8, 10 -> -2*(x_{0,0}+x_{1,0}+x_{2,0}) >= -3 -> div 2 -> >= -1
    c0_sum = builder.add(
        (builder.axiom_clause(6), builder.axiom_clause(8), builder.axiom_clause(10))
    )
    c0_cut = builder.div(c0_sum, 2)
    # Edge clauses for color 1 are indices 7, 9, 11 -> -2*(x_{0,1}+x_{1,1}+x_{2,1}) >= -3 -> div 2 -> >= -1
    c1_sum = builder.add(
        (builder.axiom_clause(7), builder.axiom_clause(9), builder.axiom_clause(11))
    )
    c1_cut = builder.div(c1_sum, 2)
    # Combine: (sum >= 3) + (-sum_c0 >= -1) + (-sum_c1 >= -1) -> 0 >= 1
    builder.add((v_sum, c0_cut, c1_cut))

    report = verify_cp_proof_detailed(clauses, builder.steps)
    if not report.valid:
        raise RuntimeError(f"Internal error: K3_2Coloring one-hot CP proof failed: {report.error}")

    stats: Dict[str, object] = {
        "name": "K3_2Coloring_onehot",
        "n_vars": 6,
        "n_clauses": len(clauses),
        "verified": report.valid,
        "total_steps": report.total_steps,
        "axiom_steps": report.axiom_steps,
        "inference_steps": report.inference_steps,
        "cg_div_cuts": report.div_steps,
        "contradiction": report.contradiction.pretty() if report.contradiction else None,
    }
    return clauses, 6, builder.steps, stats


def run_frontier5b_experiments(
    php_sizes: Sequence[int] = (2, 3, 5, 7, 10, 15, 20),
    cdcl_max_n: int = 6,
) -> Dict[str, object]:
    """Run Frontier #5B experiments: O(n^2) Cutting Planes refutations of `PHP_n` (`n = 2..20`)
    and `K3_2Coloring`, contrasted against exponential CDCL/Resolution blowup on small `PHP_n`."""
    t_all = time.perf_counter()
    php_rows: List[Dict[str, object]] = []

    for n_holes in php_sizes:
        clauses, n_vars, _, cp_stats = refute_php_cutting_planes(n_holes)
        row = dict(cp_stats)
        if n_holes <= cdcl_max_n:
            t_c = time.perf_counter()
            sol, cdcl_stats = solve_cdcl(clauses, n_vars)
            cdcl_ms = (time.perf_counter() - t_c) * 1000.0
            assert sol is None, f"PHP_{n_holes} must be UNSAT!"
            row["cdcl_conflicts"] = int(cdcl_stats["conflicts"])
            row["cdcl_decisions"] = int(cdcl_stats["decisions"])
            row["cdcl_ms"] = round(cdcl_ms, 3)
        else:
            row["cdcl_conflicts"] = None
            row["cdcl_decisions"] = None
            row["cdcl_ms"] = None
            row["cdcl_note"] = f"skipped (Haken 1985: Resolution/CDCL exponential 2^Omega({n_holes}))"
        php_rows.append(row)

    _, _, _, k3_compact_stats = refute_k3_2col_cutting_planes()
    _, _, _, k3_onehot_stats = refute_k3_2col_onehot_cutting_planes()

    return {
        "frontier": "5B_probe_net_cutting_planes",
        "php_scaling": php_rows,
        "k3_2coloring_compact": k3_compact_stats,
        "k3_2coloring_onehot": k3_onehot_stats,
        "total_elapsed_s": round(time.perf_counter() - t_all, 3),
    }


__all__ = [
    "CPProofBuilder",
    "CPStep",
    "CPVerificationReport",
    "PBConstraint",
    "ceil_div",
    "clause_to_pb",
    "generate_k3_2coloring_compact",
    "refute_k3_2col_cutting_planes",
    "refute_k3_2col_onehot_cutting_planes",
    "refute_php_cutting_planes",
    "run_frontier5b_experiments",
    "verify_cp_proof",
    "verify_cp_proof_detailed",
]
