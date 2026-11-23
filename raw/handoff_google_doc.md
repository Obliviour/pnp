# **3-SAT & P vs. NP Exploration — Antigravity Migration Handoff**

*A comprehensive specifications document for bootstrapping the Python research and benchmarking workspace in Antigravity.*

# **1\. Project Overview & Objective**

## **Goal**

Migrate our ongoing exploration of the P vs. NP problem—specifically attacking 3-SAT through visual, matrix, and systems-inspired perspectives—into a structured Python research and benchmarking workspace in Antigravity.

## **Working Style & Preferences**

* **Visual-First Intuition:** Prioritize high-level mental models and mechanical clarity over heavy abstract mathematical notation.  
* **Systems Analogies:** Directly bridge theoretical computational complexity concepts to concrete engineering analogies (e.g., matrix multiplication, distributed sharding, attention mechanism/KV caches, and tensor networks).  
* **Empirical Verification:** Validate every solver heuristic, paradigm, and theoretical insight through automated unit tests, strict solution parity checks, and standardized scaling benchmarks.

# **2\. Context & Key Insights Established So Far**

This section synthesizes the theoretical and practical foundation developed to date, providing full context continuity for agent instances operating in the workspace.

## **Complexity Classes Hierarchy**

* **P (Polynomial Time):** Decision problems solvable by a deterministic Turing machine in time bounded by a polynomial \$O(n^k)\$ (e.g., \$n, n^2, n^3\$).  
* **NP (Nondeterministic Polynomial Time):** Decision problems whose positive instances can be verified in polynomial time given a certificate/proof.  
* **NP-Complete:** The hardest decision problems within NP. A polynomial-time solution to any single NP-Complete problem immediately yields \$P \= NP\$ across all NP problems via polynomial-time reductions.  
* **NP-Hard:** Problems at least as hard as the hardest problems in NP, but not required to be in NP (they may not be decidable or verifiable in polynomial time). Consequently, NP-Hard can never equal P.

## **3-SAT Mental Model: Switches & Padlocks**

* **Variables (\$x\_1, x\_2, \\dots, x\_n\$):** Conceptualized as binary light switches (True / False, On / Off).  
* **Clauses (\$C\_1, C\_2, \\dots, C\_m\$):** Conceptualized as physical padlocks connected in series, where each padlock requires an `OR` combination of 3 literal contacts to open.  
* **Fundamental SAT Problem:** Determine rapidly whether there exists a global switch setting that unlocks every padlock simultaneously (SAT / Yes), or prove that every possible switch combination leaves at least one padlock locked (UNSAT / No).

## **The 2-SAT vs. 3-SAT Computational Cliff**

* **2-SAT (\$P\$):** Implication graphs (\$A \\implies B\$) allow forced linear-time propagation (\$O(m)\$ via strongly connected components / Tarjan's algorithm).  
* **3-SAT (NP-Complete):** Adding a 3rd literal per clause creates conditional choice, forcing non-deterministic branching and introducing exponential search spaces.  
* **Analogy in Graph Theory:** 2-Coloring is solvable in linear time (\$P\$) using simple bipartite breadth-first search, whereas 3-Coloring immediately scales into NP-Completeness.

## **Phase Transition Dynamics (\$\\alpha \\approx 4.26\$)**

Random 3-SAT instances exhibit a classic phase transition depending on the clause-to-variable ratio \$\\alpha \= m/n\$:

* **Under-constrained (\$\\alpha \< 4.0\$):** High density of satisfying solutions; instances are computationally trivial (Easy-SAT).  
* **Over-constrained (\$\\alpha \> 4.5\$):** Conflicts propagate rapidly; instances are quickly proven UNSAT via early subtree pruning (Easy-UNSAT).  
* **Critical Threshold (\$\\alpha \\approx 4.26\$):** The peak of algorithmic complexity where instances transition sharply from \~100% SAT to \~100% UNSAT. Solvers face maximum search depth and minimum early pruning signals.

## **XOR-SAT vs. 3-SAT**

* **3-XOR-SAT (\$P\$):** Solvable in \$O(n^3)\$ time using linear algebra over Galois Field 2 (mod-2 Gaussian elimination).  
* **The Structural Difference:** Converting an inclusive `OR` clause (\$x \\lor y \\lor z\$) into an `XOR` parity constraint introduces non-linear higher-order product terms (\$xy, xz, yz, xyz\$) under Boolean algebra, destroying linear row-reduction properties.

## **Sparse Matrix Pathfinding & Distributed Sharding**

* **Matrix Representation:** Representing 3-SAT as a \$m \\times n\$ sparse matrix (where rows are clauses, columns are variables, and entries indicate polarity \$+1, \-1, 0\$) models SAT solving as constrained pathfinding under the *Column-Lock Rule* (a variable cannot simultaneously be assigned \$+1\$ and \$-1\$).  
* **Sharding Limits:** Data-parallel search partitioning (e.g., Cube-and-Conquer) across \$K\$ distributed compute devices shaves at most \$\\log\_2(K)\$ variables off the \$2^n\$ search tree. Allocating 1,000,000 parallel GPU workers reduces effective problem scale by only \$\\sim 20\$ variables.

## **Attention Mechanisms & All-Lines Matmul**

* **Self-Attention Analogy:** Transformer-style attention dynamically pairs clauses to eliminate historical path amnesia in \$O(n^2)\$ space/time, but cannot avoid the fundamental \$2^n\$ combinatorial explosion of search branches.  
* **All-Lines Matrix Multiplication:** Evaluating all potential assignments simultaneously can be written algebraically as:  
  \$\$\\mathbf{A}*{(m \\times 2n)} \\cdot \\mathbf{B}*{(2n \\times 2^n)} \= \\mathbf{C}\_{(m \\times 2^n)}\$\$  
  Filtering for columns in \$\\mathbf{C}\$ with non-zero entries across all \$m\$ clauses isolates valid assignments. However, Matrix \$\\mathbf{B}\$ requires \$2^n\$ columns, causing memory space complexity to scale exponentially (\$O(2^n)\$ RAM explosion).

## **Recent AI-Assisted Research Trends (Late 2026\)**

* **AI-Assisted Formal Proofs:** Research combining automated reasoning with interactive theorem provers (Lean 4\) has attacked the Exponential Time Hypothesis (ETH) using tensor-network compression and low-rank decompositions to establish tighter subexponential upper bounds for 3-SAT and count problems (\#3-SAT).  
* **AI-Evolved Solver Heuristics:** Systems utilizing evolutionary programming and reinforcement learning (such as AESAT and SATLUTION) have auto-generated hybrid domain-specific variable selection heuristics, setting runtime records in modern SAT Competitions.

# **3\. Baseline Python Implementation (`sat_benchmark.py`)**

Below is the self-contained baseline Python script providing data generation, \$O(m)\$ verification, brute-force Matrix Multiplication solving, and DPLL backtracking with unit propagation.

```py
import random
import time
import numpy as np


def generate_random_3sat(n_vars: int, ratio: float = 4.26, seed: int = 42):
    """
    Generate a random 3-SAT formula.
    Positive int k = variable x_k is True; negative int -k = NOT x_k.
    """
    rng = random.Random(seed)
    n_clauses = int(round(n_vars * ratio))
    clauses = []
    for _ in range(n_clauses):
        vars_in_clause = rng.sample(range(1, n_vars + 1), 3)
        clause = tuple(v if rng.random() < 0.5 else -v for v in vars_in_clause)
        clauses.append(clause)
    return clauses


def verify_solution(clauses, assignment: dict) -> bool:
    """The O(m) NP verifier: checks if every clause has at least one True literal."""
    for clause in clauses:
        if not any(
            assignment[abs(lit)] if lit > 0 else not assignment[abs(lit)]
            for lit in clause
        ):
            return False
    return True


# ---------------------------------------------------------------------------
# METHOD 1: Brute-Force Matmul — (Clauses x 2n) @ (2n x 2^n)
# ---------------------------------------------------------------------------
def solve_matmul(clauses, n_vars: int):
    n_clauses = len(clauses)
    n_lines = 1 << n_vars  # 2^n candidate assignments

    # Matrix A: (n_clauses, 2 * n_vars)
    # Columns 2*(v-1) and 2*(v-1)+1 represent +x_v and -x_v
    A = np.zeros((n_clauses, 2 * n_vars), dtype=np.float32)
    for row, clause in enumerate(clauses):
        for lit in clause:
            col = 2 * (abs(lit) - 1) + (0 if lit > 0 else 1)
            A[row, col] = 1.0

    # Matrix B: (2 * n_vars, 2^n) — every possible True/False line as a column
    all_states = np.arange(n_lines, dtype=np.uint32)
    B = np.empty((2 * n_vars, n_lines), dtype=np.float32)
    for v in range(n_vars):
        bits = ((all_states >> v) & 1).astype(np.float32)
        B[2 * v] = bits           # +x_v
        B[2 * v + 1] = 1.0 - bits # -x_v

    # C = A @ B -> each cell counts how many literals in that clause are satisfied
    C = A @ B

    # Cancel any column containing a 0; keep columns where every clause is >= 1
    valid_cols = np.where(np.all(C >= 0.5, axis=0))[0]
    mem_mb = (A.nbytes + B.nbytes + C.nbytes) / (1024 ** 2)

    if len(valid_cols) == 0:
        return None, mem_mb

    winner = int(valid_cols[0])
    assignment = {v + 1: bool((winner >> v) & 1) for v in range(n_vars)}
    return assignment, mem_mb


# ---------------------------------------------------------------------------
# METHOD 2: Backtracking with Unit Propagation (Basic DPLL)
# ---------------------------------------------------------------------------
def solve_backtracking(clauses, n_vars: int):
    nodes_visited = 0

    def propagate(assignment: dict):
        """Force any variable that is the last surviving literal in a clause."""
        assignment = dict(assignment)
        changed = True
        while changed:
            changed = False
            for clause in clauses:
                satisfied = False
                unassigned = []
                for lit in clause:
                    var = abs(lit)
                    if var not in assignment:
                        unassigned.append(lit)
                    else:
                        val = assignment[var] if lit > 0 else not assignment[var]
                        if val:
                            satisfied = True
                            break
                if satisfied:
                    continue
                if len(unassigned) == 0:
                    return None  # Conflict: all 3 literals are False
                if len(unassigned) == 1:
                    # Unit clause: only one way to keep this clause alive
                    forced = unassigned[0]
                    assignment[abs(forced)] = forced > 0
                    changed = True
        return assignment

    def search(assignment: dict):
        nonlocal nodes_visited
        nodes_visited += 1

        assignment = propagate(assignment)
        if assignment is None:
            return None  # Dead end -> backtrack

        if len(assignment) == n_vars:
            return assignment  # All variables assigned with zero conflicts

        # Pick next unassigned variable and branch
        next_var = next(v for v in range(1, n_vars + 1) if v not in assignment)
        for guess in (True, False):
            assignment[next_var] = guess
            result = search(assignment)
            if result is not None:
                return result
        return None

    solution = search({})
    return solution, nodes_visited


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------
if __name__ == "__main__":

    print(f"{'n':>4} | {'Clauses':>7} | {'Matmul Time':>12} | {'Matmul RAM':>10} | {'Backtrack Time':>14} | {'BT Nodes':>9} | {'Result'}")
|---|---|---|---|---|

    for n in [8, 12, 16, 18, 20, 30, 40, 50]:
        clauses = generate_random_3sat(n, ratio=4.26, seed=n)

        # Skip matmul above n=20 to avoid blowing up RAM (n=22 is ~1.6 GB)
        if n <= 20:
            t0 = time.perf_counter()
            sol_mm, mem_mb = solve_matmul(clauses, n)
            t_mm = time.perf_counter() - t0
            mm_time_str = f"{t_mm * 1000:9.2f} ms"
            mm_mem_str = f"{mem_mb:7.1f} MB"
        else:
            sol_mm = "SKIPPED"
            mm_time_str = "   (OOM wall)"
            mm_mem_str = f"~{(4.26*n*(1<<n)*4)/(1024**3):.0f} GB"

        t0 = time.perf_counter()
        sol_bt, nodes = solve_backtracking(clauses, n)
        t_bt = time.perf_counter() - t0

        # Sanity check: verify solution & confirm both methods agree
        if sol_bt is not None:
            assert verify_solution(clauses, sol_bt)
        if sol_mm != "SKIPPED":
            assert (sol_mm is not None) == (sol_bt is not None)

        verdict = "SAT" if sol_bt is not None else "UNSAT"
        print(
            f"{n:>4} | {len(clauses):>7} | {mm_time_str:>12} | {mm_mem_str:>10} | "
            f"{t_bt * 1000:11.2f} ms | {nodes:>9} | {verdict}"
        )
```

# **4\. Proposed Antigravity Workspace Layout**

When initializing the `sat-lab` repository in Antigravity, structure the modular codebase using standard Python packaging conventions:t  
sat-lab/  
├── AGENTS.md  
├── pyproject.toml  
├── README.md  
├── src/  
│   └── sat\_lab/  
│       ├── init.py  
│       ├── generator.py  
│       ├── verifier.py  
│       └── solvers/  
│           ├── **init**.py  
│           ├── matmul.py  
│           ├── dpll.py  
│           ├── cdcl.py  
│           ├── tensor\_counter.py  
│           └── xor\_gauss.py  
├── benchmarks/  
│   └── run\_scaling.py  
└── tests/  
└── test\_solvers.py

````

### Module Responsibilities
* **`AGENTS.md`:** Context, architectural principles, coding conventions, and command invocation instructions for AI agent sessions.
* **`src/sat_lab/generator.py`:** Standardized generators for random 3-SAT (at variable ratios), 3-XOR-SAT, and graph problem reduction encodings (e.g., 3-Coloring $\to$ 3-SAT).
* **`src/sat_lab/verifier.py`:** $O(m)$ correctness verifier (`verify_solution`) used as a mandatory truth check.
* **`src/sat_lab/solvers/matmul.py`:** Vectorized dense and sparse tensor product baseline solver.
* **`src/sat_lab/solvers/dpll.py`:** Recursive backtracking algorithm with unit propagation.
* **`src/sat_lab/solvers/cdcl.py`:** Conflict-Driven Clause Learning implementation featuring 2-watched literals and non-chronological backjumping.
* **`src/sat_lab/solvers/tensor_counter.py`:** Tensor-network contraction algorithms (#3-SAT model counting).
* **`src/sat_lab/solvers/xor_gauss.py`:** Polynomial-time matrix reduction solver over $\mathbb{GF}(2)$.
* **`benchmarks/run_scaling.py`:** Automated suite measuring execution times, node counts, and memory footprints across variable dimensions $n$ and clause ratios $\alpha$.
* **`tests/test_solvers.py`:** Automated test suite verifying cross-solver parity against truth certificates across multi-seed configurations.

## 5. Recommended Next Milestones for Antigravity

| Milestone | Technical Scope | Acceptance Criteria |
| :--- | :--- | :--- |
| **Milestone 1 — Project Scaffold & Baseline Tests** | Extract Section 3 code into `src/sat_lab/` layout. Set up `pyproject.toml` dependencies (`numpy`, `pytest`). Write parity test suite. | `pytest` passes 50 randomized seeds for $n = 4 \dots 14$, matching `solve_matmul` and `solve_backtracking` results with zero assertion failures. |
| **Milestone 2 — CDCL Upgrade** | Build modern Conflict-Driven Clause Learning algorithm in `cdcl.py` (First Unique Implication Point clause learning, backjumping, VSIDS heuristics). | Successfully solve $n = 100$ random 3-SAT instances at critical threshold $\alpha = 4.26$ in $< 2.0$ seconds without out-of-memory errors. |
| **Milestone 3 — Tensor-Network Contraction (#3-SAT)** | Implement exact model counting in `tensor_counter.py` using `numpy.einsum` or `opt_einsum` to compress spatial representations of state spaces. | Evaluate total solution counts (#3-SAT) up to $n = 30$ while maintaining memory footprint $< 500$ MB (compared to 16 GB for uncompressed Matmul). |
| **Milestone 4 — Hybrid XOR / Mod-2 Gaussian Elimination** | Implement linear solver in `xor_gauss.py` over $\mathbb{GF}(2)$ for 3-XOR-SAT and construct mixed-formula parity extractors. | Solve pure 3-XOR-SAT formulas up to $n = 1000$ variables in $O(n^3)$ time, identifying linear vs non-linear branch boundaries. |
| **Milestone 5 — Visual Phase-Transition & Scaling Plots** | Create automated plotting routines using `matplotlib` / `seaborn` rendering performance curves across variable ratios. | Generate publication-ready figures showing runtime, peak memory usage, and the phase transition sharp peak at $\alpha \approx 4.26$. |

## 6. Ready-to-Paste Kickoff Prompt for Antigravity

Copy and paste the code block below directly into your Antigravity execution session to initiate workspace setup:

```text
Read this migration handoff document and bootstrap a new Python workspace called `sat-lab` following Section 4 (Proposed Antigravity Workspace Layout).

1. Create `AGENTS.md` capturing our working style, project goals, and test command (`pytest`).
2. Extract and modularize the baseline code from Section 3 into `src/sat_lab/` (`generator.py`, `verifier.py`, `solvers/matmul.py`, `solvers/dpll.py`) and `benchmarks/run_scaling.py`.
3. Write `tests/test_solvers.py` verifying that `solve_matmul` and `solve_backtracking` agree on 50 random 3-SAT instances (n = 4..14) and that every SAT result passes `verify_solution`.
4. Run `pytest` and the baseline benchmark, then summarize the results and ask which milestone from Section 5 (CDCL, Tensor-Network Contraction, XOR Gaussian Elimination, or Visual Scaling Plots) we should tackle first.
````

