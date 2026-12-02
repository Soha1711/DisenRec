"""Phase 35 (testing requirements), scoped per Assumption Register Issue H:
this runs every module's own already-existing `_demo()` self-check (shape
assertions, gradient-flow checks, numeric checks -- see each module) as a
single pytest-discoverable smoke suite, rather than duplicating a second,
separate assertion set. LIMITATION: this is smoke coverage, not a
per-branch/edge-case unit-test suite for every module (disclosed, not
hidden, per the same-day deadline scope decision in Issue H).
"""
import importlib

MODULES_WITH_DEMO = [
    "disenrec.losses.reconstruction",
    "disenrec.losses.adversarial",
    "disenrec.losses.bpr",
    "disenrec.models.encoder",
    "disenrec.models.latent",
    "disenrec.models.grl",
    "disenrec.models.genre_classifier",
    "disenrec.models.decoder",
    "disenrec.models.fusion",
    "disenrec.models.disenrec",
    "disenrec.dataset.feature_pipeline",
    "disenrec.dataset.splitter",
    "disenrec.dataset.triplet_generator",
    "disenrec.evaluation.metrics",
    "disenrec.inference.recommender",
    "disenrec.inference.explanation",
    "disenrec.inference.inference_pipeline",
    "disenrec.preprocessing.quality",
]


def test_all_module_demos_run_without_error():
    for name in MODULES_WITH_DEMO:
        mod = importlib.import_module(name)
        assert hasattr(mod, "_demo"), f"{name} has no _demo() self-check"
        mod._demo()  # raises on failure -- no separate assertion needed


if __name__ == "__main__":
    test_all_module_demos_run_without_error()
    print(f"tests/test_smoke.py OK: {len(MODULES_WITH_DEMO)} module self-checks passed")
