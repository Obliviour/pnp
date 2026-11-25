import Lake
open Lake DSL

package «pnp_lab_lean» where
  leanOptions := #[
    ⟨`autoImplicit, false⟩,
    ⟨`relaxedAutoImplicit, false⟩
  ]

@[default_target]
lean_lib «PnpLab» where
  roots := #[
    `PnpLab.Basic,
    `PnpLab.Resolution,
    `PnpLab.Algebraic,
    `PnpLab.Reduction,
    `PnpLab.ProofCert,
    `PnpLab.CertifiedPHP2,
    `PnpLab.FrontierTracks,
    `PnpLab.NextFrontiers,
    `PnpLab.CertifiedExtResPHP2,
    `PnpLab.LadermanFastCert,
    `PnpLab.CampaignTheorems,
    `PnpLab.Audit
  ]
