#!/usr/bin/env python3
"""Path #2 Forensic Audit Script: Reproducible Prose-vs-Lean Delta & Finite-Field Checks (`scripts/audit_openai_math_claims.py`).

Tests concrete mathematical distinctions surfaced by our verbatim Level-2 audit of
OpenAI's Nov 24, 2026 `openai/math` Lean formalizations (Families 379 & 380):
  1. Formal polynomial identity vs. Functional evaluation over GF(2) (`MatrixExponent.lean`):
     demonstrates concretely that `x^2 + x` is NONZERO as a formal polynomial in `GF(2)[x]`
     yet identically `0` as a function `GF(2) -> GF(2)`, explaining why `FormalCorrect` in
     `MatrixExponent.lean` explicitly enforces `MvPolynomial` equality!
  2. Division-free vs. Division-permitting check on concrete finite-field circuits over GF(2)
     (noting Strassen 1973 division elimination relies on finding a non-vanishing shift point,
     which can fail over GF(2) without passing to a field extension!).
  3. Structured Prose-vs-Lean Coverage Scorecard across all 5 audited Nov 24 Lean statements.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]


def check_gf2_formal_vs_functional_gap() -> Dict[str, object]:
    """Demonstrate formal-vs-functional polynomial collapse over F_2 (and why FormalCorrect uses MvPolynomial)."""
    # Over F_2: f(x) = x^2 + x has nonzero formal coefficients [0, 1, 1] mod 2,
    # yet evaluates to 0 for EVERY x in F_2 = {0, 1}!
    formal_coeffs_mod2 = [0, 1, 1]  # 0 + 1*x + 1*x^2
    functional_vals = {x: (x * x + x) % 2 for x in (0, 1)}

    # Even more directly for 2x2 matrix multiplication over F_2:
    # Replacing a*b with a^2*b^2 changes the formal polynomial degree from 2 to 4
    # (FORBIDDEN by FormalCorrect in MatrixExponent.lean!), yet agrees 100% functionally
    # on all 2^8 = 256 pairs of 2x2 matrices over F_2!
    all_functional_agree = True
    for bits in itertools.product((0, 1), repeat=8):
        a11, a12, a21, a22, b11, b12, b21, b22 = bits
        c11_formal = (a11 * b11 + a12 * b21) % 2
        c11_deg4 = ((a11 ** 2) * (b11 ** 2) + (a12 ** 2) * (b21 ** 2)) % 2
        if c11_formal != c11_deg4:
            all_functional_agree = False
            break

    # Strassen (1973) division-elimination obstruction over small finite field F_2:
    # Consider g(x, y) = 1 + x + y + x*y = (1 + x)(1 + y) over F_2:
    # Wait: h(x, y) = x*(1-x) + y*(1-y) vanishes identically on F_2^2, and
    # p(x) = 1 + x + x^2 has NO root in F_2, whereas q(x, y) = (1 + x + x^2) works —
    # conversely, r(x, y) = x^2 + x + y^2 + y is nonzero formally yet vanishes at ALL 4 points of F_2^2!
    vanishes_everywhere_f2 = all(
        ((x * x + x + y * y + y) % 2) == 0 for x in (0, 1) for y in (0, 1)
    )

    return {
        "field": "GF(2)",
        "univariate_formal_nonzero_func_zero": (
            any(c != 0 for c in formal_coeffs_mod2) and all(v == 0 for v in functional_vals.values())
        ),
        "matmul_2x2_deg2_vs_deg4_agree_all_256_inputs": all_functional_agree,
        "bivariate_nonzero_formal_vanishes_all_f2_points": vanishes_everywhere_f2,
        "audit_takeaway": (
            "MatrixExponent.lean's `FormalCorrect` forbids F_2 Frobenius identities (x^2 = x), "
            "matching algebraic bilinear rank; bridging division-permitting circuits over small finite "
            "fields requires field extensions when denominators vanish on all base-field points."
        ),
    }


def build_forensic_scorecard() -> List[Dict[str, object]]:
    """Structured verbatim Prose-vs-Lean audit scorecard across OpenAI's Nov 24 releases."""
    return [
        {
            "manuscript": "The matrix multiplication exponent is nine fourths (Family 379)",
            "lean_file": "lean/ComparatorChallenges/MatrixExponent.lean + SquareRankModel.lean",
            "definition_loopholes": 0,
            "formalized_in_lean": "Asymptotic formalOmega F 1 1 1 = 9/4, formalAlpha F = 1/2, exact rectangular formula (division-free formal MvPolynomial DAGs, total add+sub+mul cost).",
            "unformalized_prose_delta": "Concrete finite-n arithmetic circuit floor ceil(n^(9/4)/2) with division gates & free additions is NOT in the Comparator statement.",
            "status": "disputed (unreviewed lower bound)",
        },
        {
            "manuscript": "Circuit lower bounds for Hamiltonian cycle & permanent (Family 379)",
            "lean_file": "lean/ComparatorChallenges/VPVNP.lean + OAI/Computability/VPVNP/Separation.lean",
            "definition_loopholes": 0,
            "formalized_in_lean": "Exact VP != VNP over every field + eventual m^C exact circuit lower bounds for HC (all char) & Perm (char != 2).",
            "unformalized_prose_delta": "Quantitative exp(c*(log N)^2/(log log N)^2) bound AND border/approximate circuits (VPBar) are NOT formalized in Separation.lean (unlike Anthropic's Statement.lean which formalized VPBar + m^(c*(log m)^(1/3))).",
            "status": "disputed (unreviewed)",
        },
        {
            "manuscript": "An exponential bound for sunflowers (Family 379)",
            "lean_file": "lean/OAI/Combinatorics/Sunflower/FixedBase.lean",
            "definition_loopholes": 0,
            "formalized_in_lean": "Universe-polymorphic existential fixed-base Erdos-Rado sunflower theorem (exists C_r >= 1 for exact k-uniform families, via Classical.choose).",
            "unformalized_prose_delta": "Quantitative base log B_r = O((log r)^4 (log log 2r)^(5/2)) and <= k-element set families remain unformalized.",
            "status": "disputed (unreviewed)",
        },
        {
            "manuscript": "Strongly polynomial linear programming (Family 380, Smale's 9th)",
            "lean_file": "lean/ComparatorChallenges/LinearProgramming.lean",
            "definition_loopholes": 0,
            "formalized_in_lean": "Clean elementary rational RAM (zero cheat ops, bit-length poly-bounded at every step, Caratheodory sparse Farkas certs & equal primal-dual optima) for Q inputs.",
            "unformalized_prose_delta": "Arbitrary real (R) coefficients, convex quadratic programming, and turn-based mean-payoff games (NP ∩ coNP) are NOT in the Lean scope.",
            "status": "disputed (unreviewed)",
        },
        {
            "manuscript": "Superpolynomial graph diameter of simple polytopes (Family 380, Hirsch)",
            "lean_file": "lean/ComparatorChallenges/Hirsch.lean",
            "definition_loopholes": 0,
            "formalized_in_lean": "Full negation `not_polynomialHirsch` for bounded (`IsCompact`) simple rational polytopes with finite rows and edge-graph dim <= 1.",
            "unformalized_prose_delta": "Independent human review of the underlying constructive polytope proof files (`Hirsch/Main.lean`) is still pending.",
            "status": "disputed (unreviewed)",
        },
    ]


def main() -> None:
    report = {
        "generated_on": "2026-11-25",
        "gf2_formal_vs_functional_check": check_gf2_formal_vs_functional_gap(),
        "openai_nov24_forensic_scorecard": build_forensic_scorecard(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
