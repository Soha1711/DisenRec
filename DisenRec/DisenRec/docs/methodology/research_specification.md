# DisenRec — Research Specification

**Project**: Adversarial Acoustic Disentanglement for Genre-Unbiased Music
Recommendation
**Status of this document**: Written after Phase 1 (research reconstruction)
and Phase 2 (dataset forensics) were actually run. All numeric claims below
are measured (see `outputs/reports/dataset_audit.json`), not assumed.
Ambiguities are resolved in `research_assumption_register.md`; this document
does not silently resolve anything not already recorded there.

## 1. Research problem
Music recommendation systems that rely on genre and listening-history
similarity tend to over-recommend within the same genre ("genre filter
bubble") and perform poorly for new tracks with little interaction history
(cold start).

## 2. Research gap
Prior collaborative/content-based systems couple "what a track sounds like"
with "what genre it is labeled as," so genre becomes an implicit,
hard-to-remove confound in the recommendation signal.

## 3. Research hypothesis
A latent representation trained to reconstruct a track's acoustic profile
while being adversarially discouraged from predicting genre will carry less
genre information than an undisentangled baseline representation, while
still supporting mood/acoustic-similarity-based recommendation.

## 4. Research objectives
1. Learn a disentangled latent space (`z_mood`, `z_genre`) from acoustic
   features.
2. Demonstrate — experimentally, not by assertion — that `z_mood` carries
   less genre-predictive signal than an equivalent representation trained
   without the adversarial objective.
3. Build a working recommender using `z_mood` cosine similarity.
4. Report honestly where this does and does not hold.

## 5. Dataset — DOCUMENTED vs ACTUAL
- **DOCUMENTED** (pitch script): FMA, "more than 106,000 songs across 161
  genres," with acoustic metadata used directly (no raw-audio processing).
- **ACTUAL** (measured, see Assumption Register Issue E/F): local `fma_small`
  audio (8,000 files) plus a verified public Echo Nest+genre subset
  (`fma-rock-vs-hiphop.csv`, 17,734 rows; `echonest-metrics.json`, 13,129
  rows). Metadata ∧ Echo Nest overlap = **4,802 tracks**, spanning **2
  genres** (Rock, Hip-Hop). This is the training/eval catalog. MP3 ∧
  metadata ∧ Echo Nest overlap = **478 tracks**, used for the audio-upload
  demo path.
- **LIMITATION**: this is a materially smaller and less genre-diverse
  dataset than documented. Genre-bias findings below apply to a binary
  genre setting, not the full 161-genre FMA taxonomy.

## 6. Dataset size
4,802 tracks (train/eval catalog); 478 tracks (audio-backed demo subset).

## 7. Metadata sources
`fma-rock-vs-hiphop.csv` (track_id, genre_top, plus track metadata) and
`echonest-metrics.json` (track_id, acousticness, danceability, energy,
instrumentalness, liveness, speechiness, tempo, valence).

## 8. Feature definition
8 of the 9 documented acoustic features (loudness unavailable — Assumption
Register Issue D). All features are per-track scalars from Echo Nest, not
derived from raw audio (Issue C).

## 9. Genre definition
`genre_top` field from the FMA metadata subset: {Rock, Hip-Hop}.

## 10. Preprocessing
Drop rows with any missing value in the 8 feature columns; drop duplicate
track_ids; cast track_id to int; verify no NaN/Inf remain.

## 11. Normalization
Z-score standardization (mean/std from the **training split only**, applied
to validation/test — prevents leakage). Tempo (BPM, unbounded) and other
features are standardized identically; scaler parameters are saved to
`data/processed/scaler.json` for reuse at inference.

## 12. Dataset split
80/10/10 train/val/test, stratified by `genre_top`, fixed seed (42), no
track_id overlap between splits (asserted in code).

## 13. Triplet construction
Genre-based BPR triplets (Assumption Register Issue B): for each anchor
track, positive = a different track with the same `genre_top`; negative = a
track with a different `genre_top`. Triplets are constructed independently
within each split (no cross-split leakage).

## 14. Model architecture
Deterministic autoencoder, 8-dimensional input:
`8 → BatchNorm1d → Linear(8,128) → ReLU → Linear(128,64) → ReLU` then split
into `z_mood (32-d)` and `z_genre (16-d)` via two linear heads from the
64-d bottleneck.

## 15. Encoder
`disenrec/models/encoder.py`: BatchNorm(8) → Linear(8,128) → ReLU →
Linear(128,64) → ReLU.

## 16. Latent representations
`disenrec/models/latent.py`: two linear heads, `64→32` (z_mood) and
`64→16` (z_genre), applied to the encoder's 64-d output.

## 17. Gradient reversal
`disenrec/models/grl.py`: standard GRL — identity in the forward pass,
multiplies the incoming gradient by `-λ` in the backward pass. Applied to
`z_mood` before the genre classifier only (z_genre is not passed through
GRL — it is the representation genre information is allowed to live in).

## 18. Genre classifier
`disenrec/models/genre_classifier.py`: `32 → 64 → ReLU → 16 → num_genres`
(here `num_genres=2`), operating on GRL(z_mood).

## 19. Decoder
`disenrec/models/decoder.py`: input `[z_mood ; z_genre]` (48-d) →
`48 → 64 → ReLU → 128 → ReLU → 8` (linear output; features are
standardized, so no bounded activation is applied on the output).

## 20. Reconstruction objective
MSE between decoder output and the standardized 8-feature input.

## 21. Adversarial objective
Cross-entropy of the genre classifier's prediction on GRL(z_mood) against
`genre_top`. Because gradients are reversed, minimizing this loss w.r.t.
the classifier while gradient reversal pushes the *encoder* to make
z_mood less genre-predictive.

## 22. BPR objective
Pairwise ranking loss on `z_mood` cosine similarity:
`-log(sigmoid(sim(anchor, positive) - sim(anchor, negative)))`, averaged
over the genre-based triplets from Section 13.

## 23. Total loss
`L = L_recon + λ_adv * L_adv + λ_bpr * L_bpr`, coefficients configurable
(defaults: λ_adv=1.0, λ_bpr=1.0). GRL's own λ (gradient-scaling strength)
is a separate, also-configurable hyperparameter.

## 24. Training procedure
Adam optimizer, fixed seed, mini-batch training over the 4,802-track
catalog, early stopping on validation total loss.

## 25. Hyperparameters — IMPLEMENTATION DECISION (not separately documented
elsewhere): lr=1e-3, batch_size=64, GRL λ=1.0, max_epochs=60,
early_stopping_patience=8. Logged in `configs/training.yaml`, not hardcoded.

## 26. Early stopping
Patience-based on validation total loss; best checkpoint retained.

## 27. Checkpointing
`checkpoints/best_model/` and `checkpoints/latest_model/`, plus one ablation
checkpoint (`experiments/exp_no_grl/`).

## 28. Recommendation mechanism
Cosine similarity of `z_mood` between a query track and all catalog tracks;
top-N by similarity, excluding the query track itself.

## 29. Evaluation metrics
Precision@10, Recall@10, NDCG@10, Genre Coverage, Genre Bias Ratio —
implemented in `disenrec/evaluation/`. **LIMITATION**: with no real user
feedback, "relevance" for Precision/Recall/NDCG is necessarily a proxy —
defined here as acoustic-feature-neighborhood agreement on the held-out
test set (same-genre membership is deliberately *not* used as the
relevance proxy, since that would trivially favor the genre-biased
baseline). This is an explicit, disclosed choice, not a hidden one.

## 30. Baselines
(1) Raw 8-feature cosine similarity (no learned representation); (2) same
autoencoder architecture trained **without** the adversarial branch (GRL
removed) — the "no-GRL" ablation doubles as this baseline.

## 31. Ablation studies
With vs. without GRL (implemented and run). Additional ablations (without
BPR, without reconstruction) are specified in the architecture but **not
run** in this submission given the same-day deadline — see Assumption
Register Issue H. Marked as future work, not fabricated.

## 32. Expected outcomes — EXPECTED, not yet observed at time of writing
this section: the no-GRL model's genre classifier should reach
substantially higher accuracy on its mood-analogue latent than the
with-GRL model's genre classifier on real `z_mood`.

## 33. Claimed novelty
See `docs/methodology/novelty_assessment.md` — GRL-based disentanglement
and BPR ranking are individually established techniques; applying GRL
specifically to separate mood from genre in music acoustic features, on
this dataset, is the project's combination-level contribution, not a
claim of an unprecedented technique.

## 34. Limitations
Binary-genre dataset (not 161-genre); 4,802-track catalog (not
106,000+); loudness feature unavailable; relevance-metric proxy in absence
of real user data; single-seed training run; partial ablation suite;
same-day compressed timeline.

## 35. Research risks
The genre-based triplet/relevance proxies could overstate or understate
real-world personalization quality; the 2-genre setting may make
disentanglement easier to achieve than in a 161-genre setting, so results
should not be extrapolated to the full FMA taxonomy without further work.

## Traceability matrix

| Requirement | Source | Section | Module | Test | Experiment | Evidence |
|---|---|---|---|---|---|---|
| Encoder 8→128→64 | This spec §14-15 | §15 | `disenrec/models/encoder.py` | inline shape assert | exp_full | `outputs/reports/architecture_summary.json` |
| z_mood/z_genre split | This spec §16 | §16 | `disenrec/models/latent.py` | inline shape assert | exp_full | same |
| GRL | This spec §17 | §17 | `disenrec/models/grl.py` | inline gradient-sign assert | exp_full, exp_no_grl | `outputs/reports/grl_test.json` |
| Genre classifier | This spec §18 | §18 | `disenrec/models/genre_classifier.py` | inline shape assert | exp_full, exp_no_grl | training logs |
| Decoder | This spec §19 | §19 | `disenrec/models/decoder.py` | inline shape assert | exp_full | training logs |
| Reconstruction loss | This spec §20-21 | §21 | `disenrec/losses/` | inline numerical assert | exp_full | training curve |
| BPR loss | This spec §22-23 | §22 | `disenrec/losses/` | inline numerical assert | exp_full | training curve |
| Disentanglement claim | Hypothesis §3 | — | `disenrec/evaluation/` | — | exp_full vs exp_no_grl | `outputs/reports/disentanglement_report.json` |
| Recommendation | §28 | §28 | `disenrec/inference/` | smoke test | exp_full | `outputs/reports/sample_recommendations.json` |
