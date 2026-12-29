# Dataset selection: assessment of V3 against the pre-written criteria

Date: 2026-12-29. Applies docs/DATASET_SELECTION.md. Judged from the generator, data dictionary and audit only, never from model scores. V2 will be assessed with the same template in Phase V3-13. No primary-dataset decision is made here.

| # | Criterion | V3 assessment | Evidence |
|---|---|---|---|
| 1 | Integrity | MET: 231 executed checks pass (schema, spacing, windows, splits, formulas, labels recomputed from the audit key, no patient overlap) | reports/audit/AUDIT_SUMMARY.md |
| 2 | Documented mechanism | MET: generator, SIMULATION_MODEL.md and a coefficient table with each coefficient labelled literature-direction or assumption. Caveat: EEG band-power levels, delays and pathway weights are assumptions | docs/dataset_v3/ |
| 3 | Shortcuts examined | EXAMINED, with caveats: record length reveals the outcome by construction (retrospective AUROC 0.84, excluded from inputs); elapsed time has small skill (AUROC 0.53-0.55, lift 1.04-1.19); laboratory clock lift 1.48; static fields lift 1.96. No numeric no-skill threshold was defined in advance, so none is claimed | F-015 to F-018 |
| 4 | Sample size | MET: patients with a positive 12 h window 1,471 / 216 / 253 (V2 test: 68) | F-003 |
| 5 | Testability | DOCUMENTED, not assumed: the hazard uses exponentially weighted exposures (3-6 h) and delayed latent states, so history can matter; whether it helps is tested empirically in V3-3 | docs/dataset_v3/SIMULATION_MODEL.md |
| 6 | No edits after results | MET: files are byte-identical to the shipped package (SHA-256 verified); any change creates a new version name | Step 7 hash check |

Decision: every results table includes four reference rows (constant, elapsed-time-only, static-only, laboratory-clock-only).
