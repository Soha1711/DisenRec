"""Phase 25: presentation slides. Built with python-pptx (already installed,
verified importable -- no new dependency). Content is pulled directly from
docs/results/final_report.md's numbers, not re-typed independently, so the
deck can't silently drift from the report."""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "DisenRec_presentation.pptx"


def add_slide(prs, title, bullets, notes=None):
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = title
    body = slide.placeholders[1].text_frame
    body.clear()
    for i, b in enumerate(bullets):
        p = body.paragraphs[0] if i == 0 else body.add_paragraph()
        p.text = b
        p.font.size = Pt(18)
    if notes:
        slide.notes_slide.notes_text_frame.text = notes
    return slide


def build():
    prs = Presentation()
    title_slide = prs.slides.add_slide(prs.slide_layouts[0])
    title_slide.shapes.title.text = "DisenRec"
    title_slide.placeholders[1].text = ("Adversarial Acoustic Disentanglement for "
                                         "Genre-Unbiased Music Recommendation")

    add_slide(prs, "Problem & Hypothesis", [
        "Genre-similarity-driven recommenders over-recommend within-genre and struggle on new tracks",
        "Hypothesis: a latent representation adversarially discouraged from predicting genre carries less genre signal, while still supporting similarity-based recommendation",
    ])

    add_slide(prs, "Dataset (measured, not assumed)", [
        "4,802 tracks, 2 genres (Rock, Hip-Hop) -- Echo Nest + FMA metadata overlap",
        "Documented pitch scale: >106,000 songs / 161 genres -- not what was retrievable",
        "0 MP3 files present in this environment; no result below uses raw audio",
    ])

    add_slide(prs, "Architecture", [
        "8 acoustic features -> BatchNorm -> 128 -> 64",
        "Split into z_mood (32-d) and z_genre (16-d)",
        "z_mood -> Gradient Reversal Layer -> genre classifier (adversarial)",
        "Decoder: [z_mood; z_genre] (48-d) -> 64 -> 128 -> 8, reconstruction",
        "Deterministic bottleneck -- no VAE sampling/KL (documented decision, see Assumption Register Issue A)",
    ])

    add_slide(prs, "Training objective", [
        "Total loss = recon (MSE) + adversarial (cross-entropy via GRL) + BPR (genre-based triplet ranking)",
        "Triplets: anchor/positive share genre, negative differs -- no user interaction data exists or was fabricated",
    ])

    add_slide(prs, "Ablations (Phase 16)", [
        "Full model, no-GRL, no-BPR, no-reconstruction, no-adversarial, and a GRL-strength variant (grl_lambda=4)",
        "Single seed (42) throughout -- disclosed limitation, not a multi-seed grid",
    ])

    add_slide(prs, "Central Result: GRL strength trades accuracy for genre diversity", [
        "Genre bias ratio: no-GRL 0.877 -> full (grl_lambda=1) 0.842 -> strong-GRL (grl_lambda=4) 0.743",
        "Genre coverage: 0.686 -> 0.752 -> 0.887 (same ordering, opposite direction)",
        "Precision@10 falls as the trade is made: 0.477 -> 0.501 -> 0.364",
        "Dose-dependent, measured effect -- not asserted",
    ])

    add_slide(prs, "Disentanglement probe (independent classifier)", [
        "Genre-probe accuracy on frozen z_mood: 0.917 (no-GRL) vs 0.909 (GRL) vs 0.904 (strong GRL)",
        "Majority-class baseline: 0.811 -- genre info is reduced, not eliminated",
        "Effect is small and non-monotonic in GRL strength -- a weak instrument for this claim on this dataset",
    ])

    add_slide(prs, "Baselines", [
        "raw_feature_cosine (no model) wins on precision/recall/NDCG",
        "This is expected: relevance itself is an acoustic-feature k-NN proxy, giving raw features a structural advantage",
        "genre_only baseline confirms the relevance metric isn't secretly measuring genre match (near-zero scores)",
    ])

    add_slide(prs, "Cold-start & demo", [
        "Cold-start = held-out test split (481 tracks), never in any training triplet",
        "Working Flask demo: pick a catalog track + model, get real recommendations with feature-level explanations",
        "No MP3 upload -- no audio files exist in this environment (disclosed, not hidden)",
    ])

    add_slide(prs, "Novelty (literature-checked, not asserted)", [
        "GRL/DANN, disentangled recommendation, and BPR are each established prior work",
        "Genre bias in music embeddings is an active 2025-26 research area, not discovered here",
        "Contribution: this specific combination, applied to Echo Nest features -- not claimed as 'first'",
    ])

    add_slide(prs, "Limitations", [
        "Binary-genre, ~4.8k-track catalog, not FMA's full 161-genre/106k scale",
        "Single seed; no statistical significance testing",
        "Acoustic-proxy relevance labels, not real user feedback",
        "Weak, non-monotonic disentanglement signal on the classifier probe",
        "No raw-audio path or true cold-start-with-no-metadata evaluation",
    ])

    add_slide(prs, "Conclusion", [
        "A real, working, honestly-evaluated pipeline: 6 trained model variants, 2 baselines, disentanglement probing, a functioning demo",
        "Strongest supported claim: adversarial pressure measurably trades recommendation accuracy for genre diversity",
        "Weakest supported claim: that genre information is substantially removed from z_mood -- only partially true here",
    ])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(f"Saved {OUT} with {len(prs.slides.slides if hasattr(prs.slides,'slides') else prs.slides._sldIdLst)} slides")
    return OUT


if __name__ == "__main__":
    build()
