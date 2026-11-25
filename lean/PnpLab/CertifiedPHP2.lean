/-
  Auto-generated Python -> Lean 4 UNSAT Certificate (`php2`)
  Machine-generated UNSAT certificate for `php2` (6 vars, 9 clauses, 10 steps).
  Verified by `PnpLab.ProofCert.checkTrace_sound` with zero `sorry` and zero `Classical.choice`.
-/

import PnpLab.ProofCert

namespace PnpLab.Generated

def php2CNF : CNF 6 :=
  [ [(0, true), (1, true)],
    [(2, true), (3, true)],
    [(4, true), (5, true)],
    [(0, false), (2, false)],
    [(0, false), (4, false)],
    [(2, false), (4, false)],
    [(1, false), (3, false)],
    [(1, false), (5, false)],
    [(3, false), (5, false)] ]

def php2Trace : List (ResStep 6) :=
  [ ⟨(5, true), 2, 8, [(3, false), (4, true)]⟩,
    ⟨(4, false), 4, 9, [(0, false), (3, false)]⟩,
    ⟨(3, true), 1, 10, [(0, false), (2, true)]⟩,
    ⟨(2, false), 3, 11, [(0, false)]⟩,
    ⟨(5, true), 2, 7, [(1, false), (4, true)]⟩,
    ⟨(4, false), 5, 13, [(1, false), (2, false)]⟩,
    ⟨(2, true), 1, 14, [(1, false), (3, true)]⟩,
    ⟨(3, false), 6, 15, [(1, false)]⟩,
    ⟨(1, true), 0, 16, [(0, true)]⟩,
    ⟨(0, true), 17, 12, []⟩ ]

theorem php2_unsat : ¬ Satisfiable php2CNF :=
  checkTrace_sound php2CNF php2Trace (by decide)

#print axioms php2_unsat

end PnpLab.Generated
