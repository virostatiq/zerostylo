import subprocess
import sys
from pathlib import Path

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _run_example(script_name: str, *extra_args: str) -> str:
    proc = subprocess.run(
        [sys.executable, str(EXAMPLES_DIR / script_name), *extra_args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def test_example_01_authorship_attribution():
    out = _run_example("01_authorship_attribution.py")
    assert "Top-1 Accuracy: 6/6" in out


def test_example_02_explainability_and_outliers():
    out = _run_example("02_explainability_and_outliers.py")
    assert "Pair Explanation: academic_a vs. academic_b" in out
    assert "Conflict C:" in out
    assert "seriously?!" in out or "crazy mess" in out
    assert "Slovenian essay" in out


def test_example_03_ai_features_and_normalization():
    out = _run_example("03_ai_features_and_normalization.py")
    assert "track_a shape: (3, 278)" in out
    assert "track_b_en shape: (3, 173)" in out
    assert "shuffle_excess shape: (3, 30)" in out
    assert "normalize_confusables=True  exact match: True" in out
    assert "normalize_confusables=False exact match: False" in out


def test_example_04_benchmark_quick():
    out = _run_example("04_benchmark_throughput.py", "--quick")
    assert "extract_ai_distill_batch" in out
    assert "symz_topk" in out


def test_example_05_plots_quick(tmp_path: Path):
    import pytest

    pytest.importorskip("matplotlib")
    _run_example("05_spectrogram_and_plots.py", "--quick", "--out-dir", str(tmp_path))
    for name in (
        "positional_spectrogram.png",
        "explainability_pair_and_outliers.png",
        "throughput_benchmark.png",
    ):
        assert (tmp_path / name).exists()
        assert (tmp_path / name).stat().st_size > 10_000


def test_example_06_corpus_index():
    out = _run_example("06_corpus_index_and_crosscheck.py")
    assert "Workflow A: One-to-Many Query" in out
    assert "Workflow B: Many-to-Many Alias Cross-Check" in out
    assert "Mutual-#1 pairs found: 3" in out


def test_example_07_windowed_ai_annotation(tmp_path: Path):
    import pytest

    out = _run_example("07_windowed_ai_annotation.py")
    assert "[FLAGGED" in out
    assert "[NORMAL" in out
    pytest.importorskip("matplotlib")
    plot_file = tmp_path / "windowed_ai_annotation.png"
    _run_example("07_windowed_ai_annotation.py", "--plot", str(plot_file))
    assert plot_file.exists() and plot_file.stat().st_size > 10_000


def test_example_08_within_author_whitening_and_fw_bigrams():
    out = _run_example("08_within_author_whitening_and_fw_bigrams.py")
    assert "Bigrams_FW vocab size:" in out
    assert "Within-author whitened Top-1:" in out


def test_example_09_spectrogram_geometry_and_flow_distillations():
    out = _run_example("09_spectrogram_geometry_and_flow_distillations.py")
    assert "Spectrogram shapes (8-bin parity):" in out
    assert "Polar CSR shape:" in out
    assert "Punct vs Syntax" in out
    assert "Conditional kNN (k=3):" in out
    assert "Intra-Document Dispersion" in out
