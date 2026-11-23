"""Core data structures and the P vs. NP Case Study taxonomy."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

Literal = int  # +k represents x_k; -k represents NOT x_k (1-indexed)
Clause = Tuple[Literal, ...]
CNF = List[Clause]
Assignment = Dict[int, bool]


class ComplexityClass(str, Enum):
    P = "P"
    NP_COMPLETE = "NP-Complete"
    SHARP_P_COMPLETE = "#P-Complete"
    PSPACE_COMPLETE = "PSPACE-Complete"
    NP_HARD_UNDECIDABLE = "NP-Hard (Undecidable)"


@dataclass(frozen=True)
class SolveResult:
    """Standardized solver output for cross-solver parity and benchmarking."""

    solver_name: str
    satisfiable: bool
    assignment: Optional[Assignment] = None
    elapsed_ms: float = 0.0
    memory_mb: float = 0.0
    nodes_visited: Optional[int] = None
    solution_count: Optional[int] = None
    metadata: Dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class CaseStudySpec:
    """Formal descriptor for each P vs. NP research sub-area (case study)."""

    id: str
    title: str
    complexity_class: ComplexityClass
    in_np: bool
    what_it_is: str
    thing_to_understand: str
    p_vs_np_role: str
    wiki_path: str
    status: str


CASE_STUDY_REGISTRY: Tuple[CaseStudySpec, ...] = (
    CaseStudySpec(
        id="cs01-3sat",
        title="3-SAT (Switches & Padlocks)",
        complexity_class=ComplexityClass.NP_COMPLETE,
        in_np=True,
        what_it_is="Decide whether a 3-CNF Boolean formula has at least one satisfying True/False assignment.",
        thing_to_understand=(
            "The 2-SAT -> 3-SAT computational cliff, the sharp phase transition at alpha ~= 4.26, "
            "and why All-Lines Matmul hits an O(2^n) RAM wall while DPLL/CDCL prune search trees."
        ),
        p_vs_np_role="Canonical NP-Complete anchor (Cook-Levin): solving 3-SAT in polynomial time implies P = NP.",
        wiki_path="wiki/case-studies/cs01-3sat.md",
        status="Active (Baseline + Benchmarks + Tests)",
    ),
    CaseStudySpec(
        id="cs02-tractable-twins",
        title="2-SAT & 3-XOR-SAT (P-Side Control Group)",
        complexity_class=ComplexityClass.P,
        in_np=True,
        what_it_is="Structural twins of 3-SAT: 2-literal OR clauses (2-SAT) and 3-literal XOR parity clauses (3-XOR-SAT).",
        thing_to_understand=(
            "Why tiny structural changes unlock polynomial time: 2-SAT yields linear implication graphs "
            "(Tarjan SCC, O(n+m)) and 3-XOR-SAT yields GF(2) Gaussian elimination (O(n^3)), whereas 3-SAT's "
            "inclusive OR introduces non-linear product terms (xy, xz, yz, xyz)."
        ),
        p_vs_np_role="Control group isolating the exact algebraic/combinatorial boundary separating P from NP-Complete.",
        wiki_path="wiki/case-studies/cs02-tractable-twins.md",
        status="Active (Solvers + Tests Implemented)",
    ),
    CaseStudySpec(
        id="cs03-graph-coloring",
        title="Graph k-Coloring & Polynomial Reductions",
        complexity_class=ComplexityClass.NP_COMPLETE,
        in_np=True,
        what_it_is="Assign k colors to vertices of a graph so no adjacent vertices share a color (2-Coloring in P vs. 3-Coloring NP-Complete).",
        thing_to_understand=(
            "How polynomial-time reductions work mechanically: encoding every 3-Coloring graph instance into "
            "an equisatisfiable 3-SAT formula so any fast 3-SAT solver automatically solves graph coloring."
        ),
        p_vs_np_role="Demonstrates NP-Completeness universality across domains (Karp's 21 problems).",
        wiki_path="wiki/case-studies/cs03-graph-coloring-reduction.md",
        status="Active (Reduction Encoder + Tests Implemented)",
    ),
    CaseStudySpec(
        id="cs04-sharp-3sat",
        title="#3-SAT Model Counting & Tensor Networks",
        complexity_class=ComplexityClass.SHARP_P_COMPLETE,
        in_np=False,
        what_it_is="Count the exact number of satisfying assignments of a 3-CNF formula rather than finding just one.",
        thing_to_understand=(
            "How clause constraints become local tensors and why contracting a tensor network compresses "
            "the 2^n state space; also how Oct 2026 ETH refutations actually count #3-SAT via SWAP-singlet decompositions."
        ),
        p_vs_np_role="Bridges decision (NP) to counting (#P) and connects directly to modern tensor-network complexity proofs.",
        wiki_path="wiki/case-studies/cs04-sharp-3sat-tensors.md",
        status="Planned (Milestone 3 — Tensor Contraction)",
    ),
    CaseStudySpec(
        id="cs05-np-hard-beyond-np",
        title="NP-Hard Beyond NP (Optimization, TQBF, Halting)",
        complexity_class=ComplexityClass.NP_HARD_UNDECIDABLE,
        in_np=False,
        what_it_is="Problems at least as hard as NP-Complete but lacking polynomial-time verifiers (e.g., Weighted MAX-SAT/TSP-Opt, TQBF in PSPACE-Complete, Halting Problem).",
        thing_to_understand=(
            "Why NP-Hard != NP-Complete: without an O(poly(n)) certificate verifier, a problem sits outside NP "
            "and cannot collapse into P even in worlds where P = NP (for undecidable problems)."
        ),
        p_vs_np_role="Defines the upper outer boundary of NP so we never conflate NP-Complete with NP-Hard.",
        wiki_path="wiki/case-studies/cs05-np-hard-beyond-np.md",
        status="Documented (Case Study Analysis + Taxonomy)",
    ),
    CaseStudySpec(
        id="cs06-eth-lean-frontier",
        title="ETH Refutation & Lean 4 Verification Frontier",
        complexity_class=ComplexityClass.NP_COMPLETE,
        in_np=True,
        what_it_is="Machine-checked Lean 4 formalizations of 3-SAT complexity, including the Oct 2026 OpenAI & Anthropic 2^o(n) ETH refutation claims.",
        thing_to_understand=(
            "The three-way gap between asymptotic subexponential bounds (2^o(n), crossover > 2^(10^9)), "
            "polynomial time (P = NP), and practical SAT solving — plus what a Lean kernel certifies vs. what humans must audit."
        ),
        p_vs_np_role="Establishes rigorous formal verification standards (Lean 4 + axiom/statement auditing) for our lab.",
        wiki_path="wiki/case-studies/cs06-eth-lean-frontier.md",
        status="Active (Lean 4 Testbed + Code Analysis + Paper)",
    ),
)
