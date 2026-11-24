/-
  PnpLab.Audit — Axiom Hygiene & Trusted Computing Base (TCB) Audit Script

  Mirrors Anthropic's `scripts/PrintAxioms.lean` workflow.
  Every exported theorem MUST depend only on Lean's standard axioms
  (at most `[propext, Classical.choice, Quot.sound]`, and ideally zero axioms
  for constructive proofs like `verifySolution_eq_true`).
-/

import PnpLab.Basic
import PnpLab.Resolution

#print axioms PnpLab.evalLit_eq_true
#print axioms PnpLab.evalClause_eq_true
#print axioms PnpLab.verifySolution_eq_true
#print axioms PnpLab.satisfiable_of_verify
#print axioms PnpLab.sat_empty_cnf
#print axioms PnpLab.unsat_of_empty_clause
#print axioms PnpLab.satisfiable_tail
#print axioms PnpLab.unit_forced
#print axioms PnpLab.negLit_conflict
#print axioms PnpLab.resolution_sound
#print axioms PnpLab.learned_clause_preserves_sat
#print axioms PnpLab.resDeriv_sound
#print axioms PnpLab.unsat_of_resDeriv_empty
#print axioms PnpLab.demo_contradiction_unsat
