# Pitch Targets vs. Observed Results

The pitch deck (`docs/methodology/source_pitch.md`, slide 8) states its own
baseline->target numbers. **These targets were not derived from this
project's actual data or catalog** -- they assume FMA's full 161/16-genre
scale, which is unreachable in this environment (Issue E). Comparing anyway,
for transparency, using `exp_full` (grl_lambda=1, the pitch's literal
architecture) from `outputs/reports/evaluation_report.json`:

| Metric | Pitch baseline | Pitch target | exp_full (OBSERVED) | Directly comparable? |
|---|---|---|---|---|
| NDCG@10 | 0.42 | 0.47+ | 0.8717 | NO -- different relevance definition (this project has no real user feedback; pitch doesn't state its relevance ground truth either) |
| Precision@10 | 0.31 | 0.35+ | 0.5015 | NO -- same reason |
| Recall@10 | 0.28 | 0.32+ | 0.5015 | NO -- same reason |
| ILD | 0.31 | 0.55+ | 0.1675 | PARTIALLY -- pitch's ILD ("average pairwise genre distance") is the same formula used here; but with only 2 genres instead of 16, the maximum possible ILD is mechanically lower (any pair is either same or different genre -- see NOTE below) |
| Genre Coverage | 22% | 45%+ | 0.7516 (of 2 genres) | NO -- "% of 16 genres" vs "% of 2 genres" are different denominators |
| Genre Bias Ratio | 0.78 | 0.40 or below | 0.8420 | PARTIALLY comparable (same formula), but a 2-genre catalog makes 0.40 mechanically harder to reach than in a 16-genre catalog -- see NOTE |

**NOTE on why absolute numbers can't be judged against the pitch's targets**:
with only 2 genres, `genre_bias_ratio` for a random recommender already
averages near the training-set genre prior (~0.81 Rock / ~0.19 Hip-Hop in
this catalog, per `research_specification.md` Section 12), so 0.40 is not
achievable without near-perfect genre balancing at the cost of relevance --
whereas with 16 genres, spreading recommendations across genres pulls the
ratio down much faster. The pitch's targets implicitly assume the 16-genre
catalog throughout.

**What IS comparable across catalog sizes**: the *direction and ordering* of
the effect. The pitch's central claim is "adversarial disentanglement
reduces genre bias and increases diversity." That direction is confirmed in
this project's actual results (see `final_report.md` Section 7): genre bias
ratio falls and ILD/genre-coverage rise as GRL strength increases
(exp_no_grl -> exp_full -> exp_full_v2). The pitch's specific numeric
targets are not met or refuted here because they were never applicable to
this project's smaller, binary-genre catalog.
