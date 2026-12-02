# Source Pitch Deck (verbatim transcription)

Transcribed from the user-supplied `DisenRec_Presentation.pptx.pdf` on
2026-09-22. This is the primary source document the assumption register's
"pitch script" citations refer to. Treated as DOCUMENTED requirements/claims
to check the implementation against -- not as verified fact in itself (see
the FACT-CHECK notes inline and `novelty_validation.md`).

## Slide 1 -- Title
DisenRec: Adversarial Acoustic Disentanglement for Genre-Unbiased Music
Recommendation. "Breaking filter bubbles by separating how a song feels from
what genre it belongs to." Dataset: FMA | Method: Adversarial VAE | Public Data.

## Slide 2-3 -- Problem
Genre filter bubble + cold-start failure in collaborative/content-based
filtering. Illustrative example: a user loves a track for its acoustic
mood, not its genre, and gets pigeonholed.

## Slide 4 -- Solution
Split acoustic features into z_mood (feeling) and z_genre (genre identity)
via adversarial training; recommend on z_mood similarity only.

## Slide 5 -- Novelty comparison table
Claims DisenRec is "the first to adversarially disentangle pre-computed
high-level Echo Nest acoustic features for genre-unbiased cold-start music
recommendation," comparing against "DWHRec (2024) Hypergraph" and
"DisCover (2023) Disentanglement."

**FACT-CHECK (done 2026-09-22, see `novelty_validation.md` for full
citations)**: DWHRec 2024 plausibly matches a real paper, *Against Filter
Bubbles: Diversified Music Recommendation via Weighted Hypergraph Embedding
Learning* (arXiv 2402.16299). **DisCover (2023) is misattributed in this
slide**: the real 2023 paper with that name, *DisCover: Disentangled Music
Representation Learning for Cover Song Identification* (SIGIR 2023, arXiv
2307.09775), disentangles representations for **cover-song identification**,
not cold-start recommendation -- it does not have the "Cold-Start Ready: Yes
/ Raw audio only / No User History: Yes" properties this slide's table
assigns it. This comparison-table row should not be repeated as-is without
correction.

## Slide 6 -- Dataset & features (DOCUMENTED, not what was achievable)
FMA `fma_medium`, 106,574 tracks, 161 genres, files `echonest.csv` +
`tracks.csv`. **9** Echo Nest features including **Loudness** (dB).
**STATUS**: the full FMA metadata bundle (hosted at
`os.unil.cloud.switch.ch`, and mirrors on Kaggle/HuggingFace/Zenodo) is
blocked by this environment's organization egress policy (403 on every
attempt, re-checked 2026-09-22) -- unchanged from the earlier attempt logged
as Assumption Register Issue E. The 13,129-row Echo Nest source actually
used has no Loudness field (Issue D).

## Slide 7 -- Architecture
9 features -> Encoder FC (128->64) -> [z_mood 32, z_genre 16] -> GRL ->
genre classifier; decoder w/ reconstruction; L_rec (MSE) + L_adv (CE via
GRL) + L_bpr (BPR). Training: 13,129 tracks, Adam lr=1e-3, batch=256,
~30 epochs, <2h on one GPU. **IMPLEMENTED**: matches this almost exactly
(8, not 9, input features; batch=64 not 256; single-GPU-optional CPU run;
60 max epochs with early stopping, not a fixed 30 -- see
`research_specification.md` and `final_report.md` for the actual numbers).

## Slide 8 -- Success metrics and DOCUMENTED targets
NDCG@10 baseline 0.42 -> target 0.47+; Precision@10 0.31 -> 0.35+;
Recall@10 0.28 -> 0.32+; ILD 0.31 -> 0.55+; Genre Coverage 22% -> 45%+;
Genre Bias Ratio 0.78 -> 0.40 or below. **These are the pitch's own stated
targets, not this implementation's baselines** -- they were not derived
from this project's data (this catalog has 2 genres, not 16, so "45% genre
coverage of 16 genres" doesn't directly map). See
`docs/results/pitch_target_comparison.md` for how the actual measured
numbers compare.

## Slide 9 -- Illustrative example
"Blinding Lights" (The Weeknd) -> cross-genre recommendations. Explicitly
illustrative/hypothetical (not verified against training data, and not in
this project's 2-genre Rock/Hip-Hop catalog); not implemented literally.
