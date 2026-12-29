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
    `PnpLab.Campaign2Part1,
    `PnpLab.Campaign2Part2,
    `PnpLab.Campaign2Part3,
    `PnpLab.Campaign2Part4,
    `PnpLab.DepthOption1,
    `PnpLab.LRATCert,
    `PnpLab.DepthOption2,
    `PnpLab.DepthOption4,
    `PnpLab.BqpCryptoLab,
    `PnpLab.TensorDeepStrike,
    `PnpLab.VeriPBCert,
    `PnpLab.Schur160Cert,
    `PnpLab.GeomPolytope,
    `PnpLab.GeomSymmetry,
    `PnpLab.GeomSpheres,
    `PnpLab.GeomSpectral,
    `PnpLab.GeomSynthesis,
    `PnpLab.FrontierDec2026,
    `PnpLab.KarchmerWigderson,
    `PnpLab.FineGrainedSeth,
    `PnpLab.RazEuclideanPrice,
    `PnpLab.BilevelCdcl,
    `PnpLab.QacLocalization,
    `PnpLab.Campaign8Frontiers,
    `PnpLab.WorldRecordTensors,
    `PnpLab.Audit
  ]
