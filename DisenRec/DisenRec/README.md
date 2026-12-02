# DisenRec — Adversarial Acoustic Disentanglement for Genre-Unbiased Music Recommendation

Research-internship project. Read `docs/methodology/research_specification.md`
and `docs/methodology/research_assumption_register.md` first — they record,
with evidence, where this implementation matches the original pitch and
where/why it had to depart from it (dataset scale, missing loudness feature,
BPR redefinition, no raw-audio path, no MP3 files present in this
environment). `docs/results/final_report.md` has the full writeup: methods,
results, ablations, baselines, cold-start, disentanglement verification,
limitations, and a hostile-reviewer Q&A.

## Setup

```bash
pip install -r requirements.txt
```

Data already included under `data/raw/metadata/` (`fma-rock-vs-hiphop.csv`,
`echonest-metrics.json` — a public FMA/Echo Nest teaching-dataset mirror; see
Assumption Register Issue E for why this, not the full 106k-track FMA, is
what's used).

## Reproduce everything, in order

```bash
export PYTHONPATH=.
python3 tests/test_smoke.py                    # Phase 0/10: every module's self-check
python3 scripts/dataset_audit.py                # Phase 2: dataset forensics
python3 -m disenrec.preprocessing.quality       # Phase 3: data quality
python3 scripts/run_ablations.py                # Phase 11/16: train full model + 4 ablations
python3 scripts/run_evaluation.py               # Phase 15/17/18: metrics, baselines, cold-start
python3 scripts/run_embedding_analysis.py       # Phase 12/13: disentanglement probe + PCA figure
python3 app/app.py                              # Phase 21: web demo at http://localhost:5000
```

All randomness is seeded (`seed=42` throughout); re-running should reproduce
the numbers in `outputs/reports/` exactly on the same PyTorch/CUDA build.

## What this is and isn't

- Input is the 8 available Echo Nest acoustic features (not 9 — no loudness
  field in the retrievable dataset; see Issue D), not raw audio or MFCCs.
- The "BPR" triplets are genre-based (anchor/positive same genre, negative
  different genre), not built from real user listening interactions — none
  exist for this dataset and none were fabricated (see Issue B).
- The catalog covers 2 genres (Rock, Hip-Hop) and 4,802 tracks, not FMA's
  full 161-genre, 106k-track catalog (see Issue E).
- No MP3 upload demo: no audio files are present in this environment (see
  Issue I). The web app recommends from tracks already in the catalog.

None of this is hidden — every gap is logged in the assumption register with
its justification and how it was validated.
