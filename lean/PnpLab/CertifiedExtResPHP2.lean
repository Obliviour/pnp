/-
  Auto-generated Python -> Lean 4 Extended Resolution UNSAT Certificate (`php2`)
  Cook's (1976) Extended Resolution refutation of PHP_2 (6 base vars + 4 Tseitin extensions -> 10 vars, 9 + 12 = 21 extended clauses, 22 resolution steps).
  Verified by `PnpLab.NextFrontiers` (`unsat_of_extAnd_unsat` / `unsat_of_extOr_unsat`)
  and `PnpLab.ProofCert.checkTrace_sound` with zero `sorry`, zero custom axioms,
  and zero `Classical.choice`.
-/

import PnpLab.NextFrontiers

namespace PnpLab.Generated

def php2BaseCNF : CNF 6 :=
  [ [(0, true), (1, true)],
    [(2, true), (3, true)],
    [(4, true), (5, true)],
    [(0, false), (2, false)],
    [(0, false), (4, false)],
    [(2, false), (4, false)],
    [(1, false), (3, false)],
    [(1, false), (5, false)],
    [(3, false), (5, false)] ]

/-- Extension #1: fresh var `x_6 ↔ (1, true) ∧ (4, true)`. -/
def php2Ext1CNF : CNF 7 :=
  liftCNF php2BaseCNF ++ extAndClauses (1, true) (4, true)

/-- Extension #2: fresh var `x_7 ↔ (0, true) ∨ (6, true)`. -/
def php2Ext2CNF : CNF 8 :=
  liftCNF php2Ext1CNF ++ extOrClauses (0, true) (6, true)

/-- Extension #3: fresh var `x_8 ↔ (3, true) ∧ (4, true)`. -/
def php2Ext3CNF : CNF 9 :=
  liftCNF php2Ext2CNF ++ extAndClauses (3, true) (4, true)

/-- Extension #4: fresh var `x_9 ↔ (2, true) ∨ (8, true)`. -/
def php2ExtCNF : CNF 10 :=
  liftCNF php2Ext3CNF ++ extOrClauses (2, true) (8, true)

def php2CookTrace : List (ResStep 10) :=
  [ ⟨(0, true), 0, 12, [(1, true), (7, true)]⟩,
    ⟨(6, true), 11, 13, [(1, false), (4, false), (7, true)]⟩,
    ⟨(4, true), 2, 22, [(1, false), (5, true), (7, true)]⟩,
    ⟨(5, true), 23, 7, [(1, false), (7, true)]⟩,
    ⟨(1, true), 21, 24, [(7, true)]⟩,
    ⟨(2, true), 1, 18, [(3, true), (9, true)]⟩,
    ⟨(8, true), 17, 19, [(3, false), (4, false), (9, true)]⟩,
    ⟨(4, true), 2, 27, [(3, false), (5, true), (9, true)]⟩,
    ⟨(5, true), 28, 8, [(3, false), (9, true)]⟩,
    ⟨(3, true), 26, 29, [(9, true)]⟩,
    ⟨(4, true), 16, 4, [(0, false), (8, false)]⟩,
    ⟨(2, true), 20, 3, [(0, false), (8, true), (9, false)]⟩,
    ⟨(8, true), 32, 31, [(0, false), (9, false)]⟩,
    ⟨(1, true), 9, 6, [(3, false), (6, false)]⟩,
    ⟨(3, true), 15, 34, [(6, false), (8, false)]⟩,
    ⟨(4, true), 10, 5, [(2, false), (6, false)]⟩,
    ⟨(2, true), 20, 36, [(6, false), (8, true), (9, false)]⟩,
    ⟨(8, true), 37, 35, [(6, false), (9, false)]⟩,
    ⟨(0, true), 14, 33, [(6, true), (7, false), (9, false)]⟩,
    ⟨(6, true), 39, 38, [(7, false), (9, false)]⟩,
    ⟨(7, true), 25, 40, [(9, false)]⟩,
    ⟨(9, true), 30, 41, []⟩ ]

theorem php2_ext_unsat : ¬ Satisfiable php2ExtCNF :=
  checkTrace_sound php2ExtCNF php2CookTrace (by decide)

theorem cook_php2_unsat : ¬ Satisfiable php2BaseCNF :=
  unsat_of_extAnd_unsat php2BaseCNF (1, true) (4, true) <|
  unsat_of_extOr_unsat php2Ext1CNF (0, true) (6, true) <|
  unsat_of_extAnd_unsat php2Ext2CNF (3, true) (4, true) <|
  unsat_of_extOr_unsat php2Ext3CNF (2, true) (8, true) php2_ext_unsat

#print axioms cook_php2_unsat

end PnpLab.Generated
