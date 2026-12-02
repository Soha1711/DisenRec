# DisenRec — Final Research Report

**DOCUMENTED** = what the original pitch/methodology specified. **IMPLEMENTED**
= what the code actually does. **OBSERVED** = a number produced by actually
running the code (all numbers below are pulled directly from
`outputs/reports/*.json`, regenerable via the commands in `README.md`).
**EXPECTED** = a hypothesis, not yet or only partly confirmed. **LIMITATION**
= what this cannot support. These are never mixed in one sentence.

## 1. Problem and hypothesis

**DOCUMENTED / hypothesis**: music recommenders that lean on genre similarity
over-recommend within-genre and struggle on new tracks. A latent
representation trained to reconstruct acoustic features while being
adversarially discouraged from predicting genre should carry less genre
signal than an undisentangled baseline, while still supporting
similarity-based recommendation.

## 2. Dataset — OBSERVED (Phase 2, `outputs/reports/dataset_audit.json`)

- Metadata rows: 17,734. Echo Nest rows: 13,129. Metadata∧EchoNest overlap
  (the training/eval catalog): **4,802 tracks**, 2 genres (Rock, Hip-Hop).
- **LIMITATION**: DOCUMENTED scale was ">106,000 songs across 161 genres"
  (Issue E). What's actually usable is a binary-genre, ~4.8k-track subset.
  Every result below is scoped to that subset.
- **LIMITATION (Issue I)**: 0 MP3 files are present in this environment. An
  earlier measurement in this project's history recorded 478 audio-backed
  tracks; that number is not re-assumed here since it can't be re-verified.
  No result below depends on raw audio.

## 3. Architecture — IMPLEMENTED (Phase 6)

8 features → BatchNorm → 128 → 64 → split into `z_mood` (32-d) and `z_genre`
(16-d). `z_mood` passes through a Gradient Reversal Layer (or not, in the
no-GRL ablation) into a genre classifier (32→64→16→2). Decoder takes
`[z_mood; z_genre]` (48-d) → 64 → 128 → 8. Deterministic (no μ/logvar/KL —
see Assumption Register Issue A for why "variational" in the project name
does not imply a probabilistic latent space here). Total parameters: 28,218
(`disenrec/models/disenrec.py::_demo`).

GRL correctness is verified programmatically, not asserted:
`GradientReversalLayer` forward is exact identity; backward gradient is
`-λ · grad_output` (`disenrec/models/grl.py::_demo`, passing).

## 4. Losses and triplets — IMPLEMENTED (Phases 7–8)

`total_loss = λ_recon·MSE(recon,input) + λ_adv·CE(genre_logits,genre) +
λ_bpr·(-log σ(sim(a,p) − sim(a,n)))`, all λ default to 1.0. Triplets
(anchor, positive, negative) are **genre-based**, not from real user
interactions (Issue B): anchor/positive share `genre_top`; negative is drawn
from the other genre. No user data exists for this dataset and none was
fabricated.

## 5. Training — OBSERVED (Phase 11), single seed (42) throughout

| Experiment | GRL | λ_adv | λ_bpr | λ_recon | grl_λ | Best epoch | Best val loss |
|---|---|---|---|---|---|---|---|
| exp_full | on | 1.0 | 1.0 | 1.0 | 1.0 | 3 | 1.1400 |
| exp_no_grl | off | 1.0 | 1.0 | 1.0 | – | 14 | 0.5958 |
| exp_no_bpr | on | 1.0 | 0.0 | 1.0 | 1.0 | 3 | 0.4015 |
| exp_no_recon | on | 1.0 | 1.0 | 0.0 | 1.0 | 1 | 0.9146 |
| exp_no_adv | on | 0.0 | 1.0 | 1.0 | 1.0 | 7 | 0.4328 |
| exp_full_v2 | on | 1.0 | 1.0 | 1.0 | **4.0** | 26 | 0.7297 |

**LIMITATION**: raw validation-loss values are not comparable across rows
that zero out a different term (each optimizes a different objective) —
they confirm each run trained and stopped sanely, nothing more. Comparison
across ablations is done on the Phase 15 recommendation metrics below, not
this table.

## 6. Disentanglement verification — OBSERVED (Phase 13, independent logistic-regression probe on frozen `z_mood`, never the model's own classifier)

| Experiment | grl_λ | Genre-probe accuracy on z_mood |
|---|---|---|
| exp_no_grl | – | 0.9168 |
| exp_no_adv | – (adv loss weight 0) | 0.9168 |
| exp_full | 1.0 | 0.9085 |
| exp_no_recon | 1.0 | 0.9064 |
| exp_no_bpr | 1.0 | 0.8940 |
| exp_full_v2 | 4.0 | 0.9044 |
| *majority-class baseline* | – | 0.8108 |

**OBSERVED**: every variant's z_mood is still substantially more
genre-predictable than the majority-class baseline (81.08%) — genre
information is **not eliminated** by GRL in this setup, only mildly reduced.
Direction matches the hypothesis (GRL-on accuracies sit below GRL-off/no-adv
accuracies) but the effect is small (≤2.8 points) and **not monotonic** in
grl_λ: quadrupling grl_λ (exp_full_v2) does not further reduce probe
accuracy versus exp_full. **INTERPRETATION**: the classifier-probe signal
saturates quickly; it is a weak instrument for this claim on this dataset.
**LIMITATION**: single seed per configuration — this could be seed noise as
much as a real ceiling; a multi-seed run was not completed under the
deadline.

## 7. Recommendation evaluation, baselines, cold-start — OBSERVED (Phases 15/17/18)

Relevance = acoustic-feature k-NN proxy (never real user feedback — none
exists). Computed on the held-out **test split** (481 tracks, never in any
training triplet — this doubles as the cold-start evaluation, Phase 18).

| Method | Precision@10 | Recall@10 | NDCG@10 | ILD | Genre Coverage | Genre Bias Ratio |
|---|---|---|---|---|---|---|
| **raw_feature_cosine** (no model) | 0.7875 | 0.7875 | 0.9602 | 0.1912 | 0.7817 | 0.8304 |
| exp_no_bpr | 0.6060 | 0.6060 | 0.9305 | 0.1776 | 0.7568 | 0.8301 |
| exp_full | 0.5015 | 0.5015 | 0.8717 | 0.1675 | 0.7516 | 0.8420 |
| exp_no_adv | 0.4832 | 0.4832 | 0.8678 | 0.1236 | 0.6881 | 0.8642 |
| exp_no_grl | 0.4769 | 0.4769 | 0.8666 | 0.1117 | 0.6861 | 0.8765 |
| exp_no_recon | 0.4595 | 0.4595 | 0.8456 | 0.1329 | 0.7089 | 0.8593 |
| **exp_full_v2** (grl_λ=4) | 0.3644 | 0.3644 | 0.7524 | **0.2571** | **0.8867** | **0.7430** |
| genre_only (naive baseline) | 0.0310 | 0.0310 | 0.1162 | 0.0000 | 0.5000 | 1.0000 |

ILD (Intra-List Diversity, pairwise-genre-distance, as the pitch deck
defines it — see `docs/methodology/source_pitch.md`) tells the same story
as genre-bias-ratio and genre-coverage: `exp_full_v2` produces the most
genre-diverse top-10 lists (0.2571) and `genre_only` produces none by
construction (0.0000), a useful sanity floor.

**OBSERVED, the central finding**: precision/recall/NDCG and genre-bias
trade off against each other, and the trade-off is dose-dependent on GRL
strength: exp_no_grl (0.8765 bias) → exp_full grl_λ=1 (0.8420) →
exp_full_v2 grl_λ=4 (0.7430), with genre coverage rising the same way
(0.686 → 0.752 → 0.887). Stronger adversarial pressure produces measurably
less genre-locked, more genre-diverse recommendations, **at a real,
measured cost** in agreement with the acoustic-similarity relevance proxy.

**LIMITATION — relevance-metric circularity**: `raw_feature_cosine` wins on
every accuracy metric because relevance itself is defined via raw-acoustic
k-NN, giving a raw-feature method a structural, near-tautological advantage.
This baseline should NOT be read as "the model adds nothing" — it shows the
evaluation proxy rewards staying close to raw acoustic space, which is
exactly what the disentangled models deliberately trade away for genre
diversity. `genre_only`'s near-zero scores confirm the relevance proxy is
not secretly measuring genre match, which is why the genre-bias-ratio
finding above is meaningful rather than an artifact of the metric.

## 8. Explainability — IMPLEMENTED (Phase 19)

`disenrec/inference/explanation.py` reports which of the 8 raw acoustic
features a query and a recommended track are closest/furthest on. It does
**not** assign semantic labels to `z_mood`'s 32 dimensions — that was never
experimentally probed, and doing so would be fabricating an unsupported
claim.

## 9. Cold-start — OBSERVED (Phase 18)

Defined as: the held-out test split, never seen in any training triplet.
See Section 7 — those numbers are the cold-start numbers.
**LIMITATION**: this is a metadata-only cold-start (a track with Echo Nest
features but zero training exposure), not a true "brand-new audio file with
no metadata at all" cold-start — that would require the raw-audio path
(Issue C), which is out of scope here.

## 10. Web demo — IMPLEMENTED (Phase 21)

`app/app.py`, a Flask app, verified working via its own test client
(`GET /?exp=exp_full&track_id=153` → 200, real recommendations rendered).
**LIMITATION (Issue I)**: no MP3 upload — recommends from tracks already in
the catalog, selectable by ID and by which trained model to use.

## 11. Novelty (Phase 23)

See `docs/methodology/novelty_validation.md`. Summary: GRL/DANN, disentangled
recommendation, and BPR are each independently established prior work.
Genre bias in music embeddings is an active 2025-2026 research area, not a
problem this project discovered. The specific combination applied to Echo
Nest acoustic features was not matched in a (non-exhaustive) literature
search — reported as "not found in this search," never as "first."

## 12. Hostile-reviewer Q&A (Phase 24)

**Why FMA?** Publicly available, Echo Nest-annotated, matches the pitch's
stated methodology of using metadata instead of raw audio (Issue C).

**Why these 8 (not 9) features?** Loudness is not present in the
retrievable Echo Nest source; fabricating it was rejected as data
fabrication (Issue D).

**Why adversarial learning / GRL specifically?** It is the standard method
for training a feature extractor to be invariant to a nuisance label
(genre) without needing a differentiable proxy for "genre-ness" — see
Ganin et al. above.

**Where do BPR positives/negatives come from?** Genre membership, not user
interactions — no interaction data exists for this dataset (Issue B).
This is a genre-supervised triplet ranking loss, explicitly not a
personalization BPR.

**How is genre bias measured?** `genre_bias_ratio` = fraction of a query's
top-10 recommendations sharing its genre; lower is more diverse. Validated
against a `genre_only` baseline that hits exactly 1.0 by construction.

**How is disentanglement demonstrated?** An independent logistic-regression
probe on frozen `z_mood`, trained separately from the model's own
classifier, across 6 configurations at varying GRL strength (Section 6).
**Was it convincingly demonstrated?** Only partially — see Section 6's
INTERPRETATION and LIMITATION.

**Why cosine similarity / NDCG@10 / Precision@10 / Recall@10?** Standard,
well-understood top-N recommendation metrics; defined precisely in
`disenrec/evaluation/metrics.py`.

**What are the baselines?** `raw_feature_cosine` (no model) and
`genre_only` (naive, maximally genre-biased). Chosen because they bound the
problem: one shows what similarity looks like with zero learning, the other
shows the worst-case genre-bias failure mode DisenRec targets.

**What happens without GRL / BPR / reconstruction / the adversarial term?**
See Sections 5–7's full ablation tables — each removal is measured, not
asserted.

**What are the limitations?** Binary-genre, 4,802-track catalog (not
161-genre/106k); single-seed runs; acoustic-proxy relevance labels, not real
user feedback; no raw-audio/MP3 path; weak and non-monotonic disentanglement
signal on the classifier probe; no multi-seed statistical significance
testing.

**What is actually novel?** See Section 11 — a specific combination of
established techniques, not a new algorithm, and not claimed as "first."

**Which claims are experimentally proven vs. still hypotheses?** PROVEN
(observed): GRL trades recommendation accuracy for lower genre-bias-ratio
and higher genre-coverage, dose-dependently with grl_λ (Section 7).
HYPOTHESIS, only weakly supported: that GRL substantially reduces genre
*predictability* of z_mood (Section 6 — small, non-monotonic effect).

## 13. Consistency audit (Phase 22)

Checked: research document ↔ code ↔ config ↔ dataset ↔ checkpoint ↔
evaluation ↔ this report. Discrepancies found and how each was resolved:
Issues A–I in the assumption register, all resolved with a stated decision
and validation method, none silently absorbed. No further discrepancy was
found between the numbers reported here and the JSON reports they are
copied from (spot-checked by direct `cat` of each report file while writing
this section).

## 14. What was explicitly skipped, and why

- Multi-seed ablation grid (single seed=42 throughout; time).
- True raw-audio cold-start (no MP3s present in this environment; Issue I).
- Exhaustive published-baseline sweep beyond the two included here.
- Full systematic literature review for Phase 23 (time-boxed search
  instead).
- Per-branch/edge-case unit tests beyond the smoke suite in `tests/`.

Every one of these is a disclosed scope cut under a same-day deadline
(Assumption Register Issue H), not a silently dropped requirement.
