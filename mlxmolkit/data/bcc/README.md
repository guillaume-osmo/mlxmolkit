# Bond charge correction (BCC) tables

- `original-am1-bcc.json`: the original AM1-BCC correction table (Jakalian, Jack and
  Bayly, J. Comput. Chem. 2002, 23, 1623) as ported to SMIRKS by OpenFF Recharge.
  Byte-identical to `openff/recharge/data/bcc/original-am1-bcc.json` in
  https://github.com/openforcefield/openff-recharge (MIT; see `LICENSE` in this folder).
  282 parameters. Loaded by `mlxmolkit.am1bcc.load_original_am1_bcc_parameters()`.
- `pm6-bcc.json`: the same 282 parameters, unchanged, plus 53 extra SMIRKS (provenance
  code `PM6EXT`) for bonds the original table does not cover (B, P, S, As, Se, Br with
  C/N/O/F/H). All 53 extra values are 0.0: they only extend coverage so a PM6 baseline
  can run with `validate_bcc_coverage=True`; they add no fitted correction. Pass it with
  `parameters=load_original_am1_bcc_parameters(path=...)`.
