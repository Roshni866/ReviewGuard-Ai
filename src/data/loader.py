"""Safe loading of the review CSV (plain or zipped)."""
from __future__ import annotations

import contextlib
import re
import warnings
import zipfile
from pathlib import Path
from typing import Iterator

import pandas as pd

from configs.settings import CSV_NAME

# Names used on the dataset documentation page -> names used by this project.
COLUMN_ALIASES = {
    "reviewer_classified_real": "reviewer_classified_honest",
    "deleted_by_amazon": "review_is_removed_by_amazon",
}
ID_COLUMNS = ["asin", "review_id", "reviewer_id"]
ENCODINGS = ("utf-8", "utf-8-sig", "latin-1")


def normalise_name(name: str) -> str:
    name = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip().lower()).strip("_")
    return COLUMN_ALIASES.get(name, name)


@contextlib.contextmanager
def _open_csv(path: Path) -> Iterator:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            members = [m for m in z.namelist() if m.lower().endswith(".csv")
                       and not m.startswith("__MACOSX") and not Path(m).name.startswith("._")]
            if not members:
                raise ValueError(f"No CSV file inside archive {path.name}")
            exact = [m for m in members if Path(m).name == CSV_NAME]
            if not exact and len(members) > 1:
                raise ValueError(f"Several CSVs in {path.name} and none named {CSV_NAME}: {members}")
            with z.open((exact or members)[0]) as fh:
                yield fh
    else:
        with open(path, "rb") as fh:
            yield fh


def load_reviews(path: str | Path, usecols: list[str] | None = None,
                 nrows: int | None = None) -> pd.DataFrame:
    """Load reviews. Malformed lines are skipped and counted in ``df.attrs``.

    Identifier columns are read as strings so leading zeros survive.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    wanted = None if usecols is None else {normalise_name(c) for c in usecols}
    last_error: Exception | None = None
    for encoding in ENCODINGS:
        try:
            with _open_csv(path) as fh:
                header = pd.read_csv(fh, nrows=0, encoding=encoding).columns.tolist()
            dtype = {c: str for c in header if normalise_name(c) in ID_COLUMNS}
            with _open_csv(path) as fh, warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", pd.errors.ParserWarning)
                df = pd.read_csv(
                    fh, encoding=encoding, dtype=dtype, low_memory=False, nrows=nrows,
                    on_bad_lines="warn",
                    usecols=None if wanted is None else (lambda c: normalise_name(c) in wanted),
                )
            skipped = sum(len(re.findall(r"Skipping line", str(w.message))) for w in caught
                          if issubclass(w.category, pd.errors.ParserWarning))
            df.columns = [normalise_name(c) for c in df.columns]
            if df.columns.duplicated().any():
                raise ValueError(f"Duplicate columns after normalisation: {list(df.columns)}")
            df.attrs.update(encoding=encoding, malformed_rows_skipped=int(skipped),
                            source=path.name)
            return df
        except UnicodeDecodeError as exc:
            last_error = exc
    raise ValueError(f"Could not decode {path.name}: {last_error}")
