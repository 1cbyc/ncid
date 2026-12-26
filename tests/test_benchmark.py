from pathlib import Path

from ncid.benchmark import run_benchmark


def test_v2_benchmark_runs_cleanly(tmp_path: Path) -> None:
    out = tmp_path / "bench.json"
    report = run_benchmark(output_path=out, n_bootstrap=100)
    assert out.exists()
    assert report["records"] == 408
    assert report["splits"] == {"train": 192, "validation": 48, "test": 96, "challenge": 72}
    assert report["selected_by_validation"] in {
        "tfidf_logreg", "tfidf_cnb", "tfidf_sgd_log", "tfidf_calibrated_svc"
    }
    assert report["models"]["tfidf_logreg"]["test_macro_f1"] > report["models"]["majority"]["test_macro_f1"]
    assert report["multi_label_challenge"]["count"] == 72
