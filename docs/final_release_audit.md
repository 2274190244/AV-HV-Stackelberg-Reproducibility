# Final Release Audit

Audit date: 2026-08-28

## Scope

This audit covers only the reproducibility and release layer. Frozen baseline
code and outputs, approved sensitivity results, scientific model logic and
reported baseline conclusions were not changed.

For public release, private local paths were removed from
`baseline_frozen/AV_HV_baseline_database_v1/docs/implementation_plan.md`.
This approved documentation-only redaction changed no code, configuration,
output or scientific value. Of the 62 retained baseline files, 61 remain
byte-identical to the pre-redaction inventory and this is the sole permitted
hash difference.

## Release-contract results

- Authoritative baseline tests: 132 passed, 0 failed.
- Sensitivity/publication tests: 169 passed, 0 failed.
- Publication/release contract tests within that suite: 7 passed, 0 failed.
- Read-only release validator: 65/65 checks passed.
- Registered sensitivity executions represented by approved outputs: 71.

## Resolved issues

- Table 6 now has an exact source export for completion, final deferral,
  final-action change, rear-margin violation and prediction error.
- Table 7 has an exact nine-row source export in manuscript display order.
- Figure 10 is assembled deterministically in the exact manuscript layout.
- Supporting Figure S3 is a byte-identical alias of the matched zero-noise
  interval-mean Figure R4 and therefore has one canonical source.
- The validator is read-only by default; `--write-report` is explicit and its
  checks cover Tables 6-7, Figures 9-10, the assembly manifest and the release
  manifest.
- Supporting Materials filenames and the Section 14 source snapshot match the
  final release. Legacy packaging helpers are explicitly excluded.
- Figure 4 source indexing and current equation references are corrected in
  the release layer; frozen baseline comments retain legacy labels with a
  documented mapping in README.md.
- A public-release privacy scan found no credentials, secrets, personal email
  addresses or private local paths after the approved documentation redaction.

## Scientific boundary

The release reproduces model-implied outcomes in a designed two-vehicle
scenario bank. It does not support population-significance inference,
real-world accident probabilities or causal road-safety claims.

## Final status

No remaining scientific or reproducibility inconsistency was found in the
audited release contents. Publication hashes and the ZIP hash are recorded in
the external `FINAL_RELEASE_SHA256.csv` after deterministic packaging.
