import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.synthetic import make_reviews  # noqa: E402


@pytest.fixture(scope="session")
def raw_frame():
    return make_reviews()


@pytest.fixture(scope="session")
def synthetic_zip(tmp_path_factory, raw_frame):
    path = tmp_path_factory.mktemp("data") / "synthetic.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("public_reviews_dataset_cleaned.csv", raw_frame.to_csv(index=False))
        z.writestr("__MACOSX/._public_reviews_dataset_cleaned.csv", b"\x00\x05junk")
    return path


@pytest.fixture(scope="session")
def synthetic_run(tmp_path_factory, synthetic_zip):
    """A complete quick pipeline run in a temporary directory."""
    from src.pipeline import main

    root = tmp_path_factory.mktemp("run")
    main(["all", "--quick", "--synthetic", "--full-splits", "--data", str(synthetic_zip),
          "--output-root", str(root)])
    return root


@pytest.fixture(scope="session")
def predictor(synthetic_run):
    from src.inference.predictor import ReviewPredictor

    return ReviewPredictor(synthetic_run / "models", allow_synthetic=True)
