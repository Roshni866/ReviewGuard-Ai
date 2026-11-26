import os
import shutil

import numpy as np
import pandas as pd
import pytest

from configs.settings import PROJECT_ROOT
from src.inference.predictor import (HIGH, LOW, MODERATE, ArtifactError, InputError, ReviewPredictor,
                                     safe_for_spreadsheet)
from utils.helpers import load_json

REVIEW = {"review_title": "Great", "review_text": "I love this amazing product and it works very well",
          "review_rating": 5}
KEYS = {"text_probability", "behaviour_probability", "final_probability", "category", "classification",
        "thresholds", "history", "missing_features", "warnings", "explanations"}


def test_pipeline_outputs(synthetic_run):
    m = synthetic_run / "reports" / "metrics"
    results = load_json(m / "model_results.json")
    assert set(results) == {"tfidf_logreg", "tfidf_svm", "random_forest", "xgboost", "bilstm", "fusion"}
    split = load_json(m / "primary_split.json")
    assert all(v == 0 for pair in split["overlap"].values() for v in pair.values())
    checks = load_json(m / "leakage_checks.json")
    structural = [c for c in checks if "permuted" not in c["check"]]   # permutation is noisy on tiny data
    assert all(c["passed"] for c in structural), structural
    assert "SYNTHETIC" in (synthetic_run / "reports" / "experiment_report.md").read_text()


def test_models_load_and_synthetic_is_refused(synthetic_run, predictor):
    with pytest.raises(ArtifactError, match="synthetic"):
        ReviewPredictor(synthetic_run / "models")


def test_missing_and_altered_artifacts(tmp_path, synthetic_run, predictor):
    with pytest.raises(ArtifactError, match="manifest.json is missing"):
        ReviewPredictor(tmp_path)
    broken = tmp_path / "m"
    shutil.copytree(synthetic_run / "models", broken)
    (broken / "fusion" / "fusion.json").write_text("{}")
    with pytest.raises(ArtifactError, match="differ from the manifest"):
        ReviewPredictor(broken, allow_synthetic=True)
    (broken / "bilstm" / "model.pt").unlink()
    with pytest.raises(ArtifactError, match="bilstm/model.pt"):
        ReviewPredictor(broken, allow_synthetic=True)


def test_single_prediction_schema(predictor):
    r = predictor.predict_one(REVIEW)
    assert KEYS <= set(r)
    for k in ("text_probability", "behaviour_probability", "final_probability"):
        assert 0 <= r[k] <= 1
    assert r["category"] in {LOW, MODERATE, HIGH}
    assert r["history"]["reviewer"]["state"] == "not provided"
    assert np.isclose(r["final_probability"],
                      predictor.fusion.predict_proba([r["text_probability"]], [r["behaviour_probability"]])[0])
    total = r["explanations"]["behaviour_base_log_odds"] + sum(d["shap"] for d in r["explanations"]["behaviour"])
    assert np.isclose(1 / (1 + np.exp(-total)), r["behaviour_probability"], atol=1e-4)
    assert r["explanations"]["text"]["tokens"]
    assert predictor.predict_one(REVIEW)["final_probability"] == r["final_probability"]


def test_history_states(predictor, raw_frame):
    row = raw_frame.sort_values("review_date").iloc[-1]
    r = predictor.predict_one({**REVIEW, "reviewer_id": row.reviewer_id, "product_title": row.product_title,
                               "review_date": "2020-12-31"}, explain=False)
    assert r["history"]["reviewer"]["state"] == "available"
    assert r["history"]["product"]["state"] == "available"
    assert predictor.predict_one({**REVIEW, "reviewer_id": row.reviewer_id}, explain=False
                                 )["history"]["reviewer"]["state"] == "needs date"


@pytest.mark.parametrize("change,message", [
    ({"review_text": "  "}, "empty"), ({"review_rating": 7}, "star rating"),
    ({"review_rating": 4.5}, "star rating"), ({"number_of_helpful": -1}, "helpful"),
    ({"number_of_photos": "many"}, "photo"), ({"review_date": "31st of never"}, "date"),
    ({"review_date": "2999-01-01"}, "future"), ({"review_text": "a" * 20001}, "exceeds"),
])
def test_invalid_input(predictor, change, message):
    with pytest.raises(InputError, match=message):
        predictor.predict_one({**REVIEW, **change})


def test_bulk_minimal_columns_and_row_errors(predictor):
    out = predictor.predict_frame(pd.DataFrame({"text": ["nice item works", "", "broke fast"],
                                                "rating": ["5", "3", "11"]}))
    assert out.status.tolist() == ["scored", "not scored", "not scored"]
    assert out.suspicion_score.notna().tolist() == [True, False, False]
    only_text = predictor.predict_frame(pd.DataFrame({"review_text": ["nice item works"]}))
    assert only_text.status[0] == "scored"


def test_bulk_matches_single(predictor):
    one = predictor.predict_one(REVIEW, explain=False)
    many = predictor.predict_frame(pd.DataFrame([REVIEW, {**REVIEW, "review_text": "completely other words here"}]))
    assert np.isclose(many.suspicion_score[0], one["final_probability"], atol=1e-5)


def test_bulk_sample_file(predictor):
    out = predictor.predict_frame(pd.read_csv(PROJECT_ROOT / "demo_data" / "sample_reviews.csv", dtype=str))
    assert (out.status == "scored").all()


def test_bulk_schema_errors(predictor):
    with pytest.raises(InputError, match="review_text"):
        predictor.predict_frame(pd.DataFrame({"foo": [1]}))
    with pytest.raises(InputError, match="no rows"):
        predictor.predict_frame(pd.DataFrame({"review_text": []}))


def test_spreadsheet_formula_guard():
    out = safe_for_spreadsheet(pd.DataFrame({"review_text": ["=HYPERLINK(1)", "fine"], "n": [-1.0, 2.0], "e": ["", ""]}))
    assert out.e.tolist() == ["", ""]
    assert out.review_text.tolist() == ["'=HYPERLINK(1)", "fine"] and out.n.tolist() == [-1.0, 2.0]


@pytest.mark.skipif(not (PROJECT_ROOT / "models" / "manifest.json").is_file()
                    or os.environ.get("REVIEWGUARD_MODEL_DIR") is not None, reason="real models not trained")
def test_real_artifacts_smoke():
    model = ReviewPredictor(PROJECT_ROOT / "models")
    assert not model.manifest["data"]["synthetic"]
    out = model.predict_frame(pd.read_csv(PROJECT_ROOT / "demo_data" / "sample_reviews.csv", dtype=str))
    assert (out.status == "scored").all() and out.suspicion_score.between(0, 1).all()
    assert model.predict_one(REVIEW)["category"] in {LOW, MODERATE, HIGH}


def test_model_bundle_roundtrip_and_path_guard(tmp_path, synthetic_run, predictor):
    import zipfile

    from scripts.fetch_models import extract, fetch, pack

    digest = pack(tmp_path / "b.zip", synthetic_run / "models")
    assert len(digest) == 64
    extract(tmp_path / "b.zip", tmp_path / "out")
    assert ReviewPredictor(tmp_path / "out", allow_synthetic=True).predict_one(REVIEW, explain=False)
    with zipfile.ZipFile(tmp_path / "evil.zip", "w") as z:
        z.writestr("../escape.txt", "x")
    with pytest.raises(ValueError, match="Unsafe"):
        extract(tmp_path / "evil.zip", tmp_path / "out2")
    with pytest.raises(ValueError, match="HTTPS"):
        fetch("http://example.com/m.zip", digest, tmp_path / "out3")
