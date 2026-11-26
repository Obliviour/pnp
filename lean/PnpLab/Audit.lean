/-
  PnpLab.Audit — Axiom Hygiene & Trusted Computing Base (TCB) Audit Script

  Mirrors Anthropic's `scripts/PrintAxioms.lean` workflow.
  Every exported theorem MUST depend only on Lean's standard axioms
  (at most `[propext, Classical.choice, Quot.sound]`, and ideally zero axioms
  for constructive proofs like `verifySolution_eq_true`).
-/

import PnpLab.Basic
import PnpLab.Resolution
import PnpLab.Algebraic
import PnpLab.Reduction
import PnpLab.ProofCert
import PnpLab.CertifiedPHP2
import PnpLab.FrontierTracks
import PnpLab.NextFrontiers
import PnpLab.CertifiedExtResPHP2
import PnpLab.LadermanFastCert
import PnpLab.CampaignTheorems
import PnpLab.Campaign2Part1
import PnpLab.Campaign2Part2
import PnpLab.Campaign2Part3
import PnpLab.Campaign2Part4
import PnpLab.DepthOption1
import PnpLab.LRATCert
import PnpLab.DepthOption2
import PnpLab.DepthOption4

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
#print axioms PnpLab.circuitSize_pos
#print axioms PnpLab.nodeCount_eq
#print axioms PnpLab.evalMod2_eq_evalCircuit_mod2
#print axioms PnpLab.det2_ne_perm2_witness
#print axioms PnpLab.det2_mod2_eq_perm2_mod2
#print axioms PnpLab.det3_ne_perm3_witness
#print axioms PnpLab.det3_mod2_eq_perm3_mod2
#print axioms PnpLab.circuit_perm2_exists
#print axioms PnpLab.evalDAG_step_top
#print axioms PnpLab.evalDAG_repeatedSquaring
#print axioms PnpLab.strassen_2x2_correct
#print axioms PnpLab.omega_formula_square_check
#print axioms PnpLab.encode2Col_length
#print axioms PnpLab.encode2Col_clause_length
#print axioms PnpLab.satisfies_encode2Col_iff
#print axioms PnpLab.encode2Col_iff_is2Colorable
#print axioms PnpLab.triangle_not_2colorable
#print axioms PnpLab.triangle_is_3colorable
#print axioms PnpLab.encode2Col_triangle_unsat
#print axioms PnpLab.isResolvent_sound
#print axioms PnpLab.checkStep_sound
#print axioms PnpLab.checkTraceAux_sound
#print axioms PnpLab.checkTrace_sound
#print axioms PnpLab.verified_unsat_by_checker
#print axioms PnpLab.Generated.php2_unsat
#print axioms PnpLab.tripod_nine_fourths_exact
#print axioms PnpLab.triangle_perimeter_nonneg
#print axioms PnpLab.rank_submultiplicative_pow
#print axioms PnpLab.strassen_rank_pow_bound
#print axioms PnpLab.sunflower3_witness
#print axioms PnpLab.evalMono_monotone
#print axioms PnpLab.not_gate_breaks_monotonicity
#print axioms PnpLab.not_circuit_no_mono_equiv
#print axioms PnpLab.halfAssign_isHalfBounded
#print axioms PnpLab.litHalfVal_halfAssign
#print axioms PnpLab.half_assign_satisfies_every_3clause
#print axioms PnpLab.boolToHalf_isHalfBounded
#print axioms PnpLab.lp_relaxation_sound
#print axioms PnpLab.all8CNF_is_3cnf
#print axioms PnpLab.all8_3sat_unsat_but_lp_feasible
#print axioms PnpLab.extendAssign_lt
#print axioms PnpLab.extendAssign_last
#print axioms PnpLab.extAnd_preserves_sat
#print axioms PnpLab.extOr_preserves_sat
#print axioms PnpLab.unsat_of_extAnd_unsat
#print axioms PnpLab.unsat_of_extOr_unsat
#print axioms PnpLab.unsat_of_extAnd_trace
#print axioms PnpLab.unsat_of_extOr_trace
#print axioms PnpLab.walk_potential_telescope
#print axioms PnpLab.cycle_weight_nonneg_of_potential
#print axioms PnpLab.walk_dual_potential_telescope
#print axioms PnpLab.cycle_weight_nonpos_of_dual_potential
#print axioms PnpLab.cp_ceil_div_sound
#print axioms PnpLab.cp_floor_div_sound
#print axioms PnpLab.k3_cutting_planes_refutation
#print axioms PnpLab.tiltedClauseEnergy3_boolToHalf_zero_of_sat
#print axioms PnpLab.tilted_midpoint_energy_pos
#print axioms PnpLab.tilted_midpoint_breaks_lp_illusion
#print axioms PnpLab.Generated.php2_ext_unsat
#print axioms PnpLab.Generated.cook_php2_unsat
#print axioms PnpLab.laderman_3x3_correct
#print axioms PnpLab.laderman_beats_schoolbook
#print axioms PnpLab.laderman_rank_pow_bound
#print axioms PnpLab.checkRevStep_sound
#print axioms PnpLab.checkRevTraceAux_sound
#print axioms PnpLab.checkRevTrace_sound
#print axioms PnpLab.verified_demo_rev_unsat
#print axioms PnpLab.comm2_fast5_correct
#print axioms PnpLab.quat_fast9_correct
#print axioms PnpLab.connected150_3x3_correct
#print axioms PnpLab.xorAddEq_sound
#print axioms PnpLab.xorDeriv_sound
#print axioms PnpLab.unsat_of_xorDeriv_contradiction
#print axioms PnpLab.impPath_sound
#print axioms PnpLab.unsat_of_dual_imp_cycle
#print axioms PnpLab.williams_split_ov_iff_sat
#print axioms PnpLab.frobenius_mod2_vanishes
#print axioms PnpLab.frobenius_mod3_vanishes
#print axioms PnpLab.frobenius2_nonzero_mod3
#print axioms PnpLab.frobenius_mod2_mod3_and_sep
#print axioms PnpLab.addLinIneq_sound
#print axioms PnpLab.scaleLinIneq_sound
#print axioms PnpLab.linDeriv_sound
#print axioms PnpLab.unsat_of_linIneq_contradiction
#print axioms PnpLab.gt4_unsat
#print axioms PnpLab.schur2_5_unsat
#print axioms PnpLab.php3_rev_unsat
#print axioms PnpLab.quat_fast8_unit_correct
#print axioms PnpLab.connected147_3x3_correct
#print axioms PnpLab.sym3_fast15_correct
#print axioms PnpLab.comm3_fast20_correct
#print axioms PnpLab.huangEntry_symm
#print axioms PnpLab.huangEntry_sq_eq_n_id
#print axioms PnpLab.fooling_set_rect_at_most_one
#print axioms PnpLab.fooling_set_cover_lower_bound
#print axioms PnpLab.sperner1d_parity
#print axioms PnpLab.sperner1d_exists
#print axioms PnpLab.clause3_distinct_sat_count_eq_7
#print axioms PnpLab.exists_ge_of_sum_ge
#print axioms PnpLab.clause3_sat_count_eq_7
#print axioms PnpLab.exists_assignment_seven_eighths
#print axioms PnpLab.mod3_e2_resonance_layers
#print axioms PnpLab.mod3_e2_agree_n8_eq_219
#print axioms PnpLab.mod3_n6_nonsym_beats_sym
#print axioms PnpLab.ramsey_k6_unsat
#print axioms PnpLab.vdw_3_3_9_unsat
#print axioms PnpLab.mutilated4_unsat
#print axioms PnpLab.gt5_unsat
#print axioms PnpLab.rect224_fast14_correct
#print axioms PnpLab.sym3_mat3_fast18_correct
#print axioms PnpLab.jordan3_fast19_scaled_correct
#print axioms PnpLab.skew3_char2_rank8_correct
#print axioms PnpLab.skew3_diag_linear_indep_int
#print axioms PnpLab.skew3_diag_kernel_mod2
#print axioms PnpLab.cayley_hamilton_2x2
#print axioms PnpLab.berkowitz_det3_divfree
#print axioms PnpLab.bva_extension_equisat
#print axioms PnpLab.bce_elimination_equisat
#print axioms PnpLab.bv_walsh_orthogonality
#print axioms PnpLab.handshaking_sum_even
#print axioms PnpLab.odd_degree_count_even
#print axioms PnpLab.minplus_noncancellative
#print axioms PnpLab.minplus_distrib
#print axioms PnpLab.checkRevTraceAux_append
#print axioms PnpLab.unsat_of_selectChunked
#print axioms PnpLab.vdw_3_4_18_unsat
#print axioms PnpLab.schur3_14_sym_unsat
#print axioms PnpLab.perm2_as_det2_correct
#print axioms PnpLab.grenet7_perm3_correct
#print axioms PnpLab.ut4_fast19_correct
#print axioms PnpLab.w3_border_rank2_exact
#print axioms PnpLab.bini_border_rank5_exact
#print axioms PnpLab.schonhage_213_121_border7_exact
#print axioms PnpLab.sym2_fast5_scaled_correct
#print axioms PnpLab.complex2x2_f5_rank14_correct
#print axioms PnpLab.fischer_waring3_exact
#print axioms PnpLab.glynn_perm3_exact
#print axioms PnpLab.maj5_b2_9gate_correct
#print axioms PnpLab.rup_preserves_sat
#print axioms PnpLab.rup_refutation_preserves_sat
#print axioms PnpLab.rat_preserves_sat
#print axioms PnpLab.veripb_sat_sound
#print axioms PnpLab.veripb_div_sound
#print axioms PnpLab.induction_pc_unsat
#print axioms PnpLab.sumcheck_round_complete
#print axioms PnpLab.np_search_to_decision_step
#print axioms PnpLab.schonhage_414_191_border17_exact
#print axioms PnpLab.ut5_fast32_correct
#print axioms PnpLab.perm3_waring16_exact
#print axioms PnpLab.mat2_sq_fast5_correct
#print axioms PnpLab.winograd_c3_rank4_exact
#print axioms PnpLab.winograd_c4_rank5_exact
#print axioms PnpLab.skew_n_trace_even
#print axioms PnpLab.lll_ops_preserve_unimodular
#print axioms PnpLab.blelloch_carry_assoc
#print axioms PnpLab.blr_linearity_complete
#print axioms PnpLab.bent4_blr_reject_eq_120
#print axioms PnpLab.qbf2_counterexample_sound
#print axioms PnpLab.qbf2_strategy_sound
#print axioms PnpLab.maxsat_unsat_core_ub
#print axioms PnpLab.bgs_unqueried_witness_exists
#print axioms PnpLab.sumCuts_double_eq
#print axioms PnpLab.exists_cut_ge_half_edges
#print axioms PnpLab.sedenion_zero_divisor
#print axioms PnpLab.tseitin_k4_unsat
#print axioms PnpLab.bit_php2_unsat
#print axioms PnpLab.finSum_zero
#print axioms PnpLab.finSum_congr
#print axioms PnpLab.finSum_add
#print axioms PnpLab.finSum_sub
#print axioms PnpLab.finSum_neg
#print axioms PnpLab.finSum_mul_left
#print axioms PnpLab.finSum_mul_right
#print axioms PnpLab.finSum_comm
#print axioms PnpLab.skipIdx_ne
#print axioms PnpLab.skipIdx_zero
#print axioms PnpLab.skipIdx_succ_zero
#print axioms PnpLab.skipIdx_succ_succ
#print axioms PnpLab.finSum_skipIdx_add
#print axioms PnpLab.insertAt_self
#print axioms PnpLab.insertAt_skipIdx
#print axioms PnpLab.findNonzero_some
#print axioms PnpLab.findNonzero_none
#print axioms PnpLab.exists_nontrivial_z_combo_of_lt
#print axioms PnpLab.bilin_rank_ge_of_scaled_indep_outputs
#print axioms PnpLab.bilin_rank_ge_of_indep_outputs
#print axioms PnpLab.skew3Mul_outputs_indep
#print axioms PnpLab.skew3_int_rank_ge_9
#print axioms PnpLab.subVec_ne
#print axioms PnpLab.dot_subVec_kill
#print axioms PnpLab.dot_subVec_push
#print axioms PnpLab.substitution_kills_one_term
#print axioms PnpLab.evalScheme_swapUV
#print axioms PnpLab.substitution_kills_one_term_v
#print axioms PnpLab.evalScheme_rotate_eq
#print axioms PnpLab.bini_int_rank_ge_6
#print axioms PnpLab.ut3_int_rank_ge_10
#print axioms PnpLab.mat3_fast23_nnz141_correct
#print axioms PnpLab.zorn_octonion_fast22_correct
#print axioms PnpLab.ClauseMap.getAux_setAux_cases
#print axioms PnpLab.ClauseMap.get_set_cases
#print axioms PnpLab.checkRUPHints_sound
#print axioms PnpLab.checkLRAT_sound
#print axioms PnpLab.checkNatRUP_sound
#print axioms PnpLab.checkNatLRATTree_sound
#print axioms PnpLab.php3_lrat_unsat
#print axioms PnpLab.php4_lrat_unsat
#print axioms PnpLab.vdw_4_4_35_lrat_unsat
#print axioms PnpLab.php5_lrat_unsat
#print axioms PnpLab.markov_3bit_not_count
#print axioms PnpLab.markov_3bit_xor_count
#print axioms PnpLab.markov_3bit_inverter_2not
#print axioms PnpLab.markov_7bit_inverter_3not
#print axioms PnpLab.boolPopcount_eq_self_add_countOthers
#print axioms PnpLab.berkowitz_slice_pseudonegation
#print axioms PnpLab.berkowitz_slice_clamp_correct
#print axioms PnpLab.maj5_mc3_and_count
#print axioms PnpLab.maj5_mc3_or_count
#print axioms PnpLab.maj5_mc3_not_count
#print axioms PnpLab.maj5_mc3_anf_correct
#print axioms PnpLab.maj5_mon_formula_13gate_correct
#print axioms PnpLab.clique3_k5_mon_gate_count
#print axioms PnpLab.clique3_k5_mon_not_count
#print axioms PnpLab.clique3_k5_mon_xor_count
#print axioms PnpLab.clique3_k5_mon_unfold
#print axioms PnpLab.clique3_k5_monotone_correct
#print axioms PnpLab.perm3_bool_mon_gate_count
#print axioms PnpLab.perm3_bool_mon_not_count
#print axioms PnpLab.perm3_bool_mon_xor_count
#print axioms PnpLab.perm3_bool_mon_unfold
#print axioms PnpLab.perm3_bool_monotone_correct
#print axioms PnpLab.slice5_multi_u2_21gate_correct
#print axioms PnpLab.cutPairsList_eq_mul
#print axioms PnpLab.k5_maxcut_opt_le_6
#print axioms PnpLab.k5_maxcut_witness_6
#print axioms PnpLab.k7_maxcut_opt_le_12
#print axioms PnpLab.k7_maxcut_witness_12
#print axioms PnpLab.sym2_psd_of_det_nonneg
#print axioms PnpLab.k7_sos6_block_dim_sum
#print axioms PnpLab.k7_sos6_strict_gap_rat
#print axioms PnpLab.minFin_le
#print axioms PnpLab.exists_minFin
#print axioms PnpLab.apsp_neg_triangle_iff
#print axioms PnpLab.tropical_square_monotone
#print axioms PnpLab.tropical_square_zero_diag_le
#print axioms PnpLab.det3_applyBkz3Op
#print axioms PnpLab.bkz_unimodular_det_inv_3x3
#print axioms PnpLab.bkz_unimodular_det_inv_3x3_id
