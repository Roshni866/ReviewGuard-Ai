import numpy as np
import pandas as pd
import pytest

from src.data.cleaning import clean_reviews, clean_text, to_flag
from src.data.labeling import build_labels
from src.data.loader import load_reviews
from src.data.validation import SchemaError, validate_schema


def test_load_zip_ignores_mac_metadata(synthetic_zip, raw_frame):
    df = load_reviews(synthetic_zip)
    assert df.shape == raw_frame.shape
    validate_schema(df)


def test_load_latin1_bad_lines_and_aliases(tmp_path):
    path = tmp_path / "x.csv"
    path.write_bytes("ASIN,review_id,Deleted By Amazon,review_text\n00123,r1,1,caf\xe9\n1,r2,0,ok,extra,extra\n2,r3,0,fine\n"
                     .encode("latin-1"))
    df = load_reviews(path)
    assert df.attrs["encoding"] == "latin-1" and df.attrs["malformed_rows_skipped"] == 1
    assert df["asin"].tolist() == ["00123", "2"]
    assert "review_is_removed_by_amazon" in df.columns


def test_missing_file_and_columns(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_reviews(tmp_path / "none.csv")
    with pytest.raises(SchemaError, match="review_text"):
        validate_schema(pd.DataFrame({"asin": ["a"]}))


def test_clean_text_keeps_signal():
    assert clean_text("  WOW!!!<br />So   good &amp; cheap :) \x00") == "WOW!!! So good & cheap :)"
    assert clean_text(None) == "" and clean_text(np.nan) == ""


def test_cleaning_handles_invalid_values_without_mutating(raw_frame):
    df = raw_frame.head(6).copy()
    df.loc[0, "review_rating"] = 9
    df.loc[1, "review_date"] = "not a date"
    df.loc[2, "number_of_helpful"] = -3
    df.loc[3, ["review_title", "review_text"]] = None
    df = pd.concat([df, df.iloc[[4]]], ignore_index=True)
    before = df.copy()
    out, log = clean_reviews(df)
    pd.testing.assert_frame_equal(df, before)
    assert log["duplicate_review_ids"] == 1 and len(out) == 6
    assert np.isnan(out.review_rating[0]) and pd.isna(out.review_date[1]) and np.isnan(out.number_of_helpful[2])
    assert out.empty_text[3] and log["invalid_ratings"] == 1


def test_flag_parsing():
    out = to_flag(pd.Series([True, "False", "1.0", 0, None, "maybe"]))
    assert out.iloc[:4].tolist() == [1, 0, 1, 0] and out.iloc[4:].isna().all()


def _row(**kw):
    base = dict(fake_review_product=np.nan, reviewer_classified_fake=0.0, reviewer_classified_honest=0.0,
                reviewer_labeled_fake=np.nan, reviewer_labeled_honest=np.nan, review_is_removed_by_amazon=0.0,
                review_rating=5.0, review_date=pd.Timestamp("2020-02-01"),
                fake_review_campaign_start_date=pd.Timestamp("2020-01-01"))
    return {**base, **kw}


@pytest.mark.parametrize("evidence,expected", [
    (dict(fake_review_product=1, reviewer_classified_fake=1), 1),
    (dict(fake_review_product=1, reviewer_labeled_fake=1), 1),
    (dict(fake_review_product=1), -1),                       # product flag alone
    (dict(fake_review_product=0, reviewer_classified_fake=1), -1),
    (dict(reviewer_classified_fake=1), -1),
    (dict(fake_review_product=0), -1),                       # unlabelled is not honest
    (dict(fake_review_product=0, reviewer_classified_honest=1), 0),
    (dict(reviewer_classified_honest=1), -1),                # missing flag is not "not flagged"
    (dict(fake_review_product=0, reviewer_classified_honest=1, review_is_removed_by_amazon=1), -1),
    (dict(fake_review_product=1, reviewer_classified_fake=1, reviewer_labeled_honest=1), -1),
    (dict(review_is_removed_by_amazon=1, fake_review_product=1), -1),
])
def test_label_rules(evidence, expected):
    assert build_labels(pd.DataFrame([_row(**evidence)])).iloc[0] == expected


def test_strict_rule_requires_campaign_and_rating():
    base = dict(fake_review_product=1, reviewer_classified_fake=1)
    df = pd.DataFrame([_row(**base), _row(**base, review_rating=4), _row(**base, review_date=pd.Timestamp("2019-01-01")),
                       _row(**base, fake_review_campaign_start_date=pd.NaT)])
    assert build_labels(df, "strict_campaign_5star").tolist() == [1, -1, -1, -1]
