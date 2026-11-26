import numpy as np
import pandas as pd

from src.features.behavioural_features import (FEATURE_NAMES, FORBIDDEN_FEATURE_SOURCES, HistoryStore,
                                               build_features, mask_history)
from src.features.text_features import PAD_ID, SEP, Vocabulary, combine_text, pad_batch, tokenize


def _events():
    return pd.DataFrame({
        "asin": ["p", "p", "p", "p", "q"], "reviewer_id": ["u", "u", "u", "v", "u"],
        "review_id": list("abcde"),
        "review_date": pd.to_datetime(["2020-01-01", "2020-01-10", "2020-03-01", "2020-03-01", "2020-04-01"]),
        "review_rating": [5, 3, 1, 4, 2], "review_text": ["Good!"] * 5, "review_title": ["T"] * 5,
        "number_of_helpful": [0] * 5, "number_of_photos": [0] * 5})


def test_history_is_strictly_past():
    df = _events()
    f = build_features(df, HistoryStore.from_reviews(df))
    assert f.reviewer_prior_reviews.tolist()[:3] == [0, 1, 2]
    assert np.isnan(f.reviewer_prior_rating_mean[0]) and f.reviewer_prior_rating_mean[2] == 4
    assert np.isnan(f.reviewer_prior_rating_std[1]) and np.isclose(f.reviewer_prior_rating_std[2], np.sqrt(2))
    assert f.reviewer_days_since_prev[1] == 9 and f.reviewer_prior_30d.tolist()[:3] == [0, 1, 0]
    assert f.product_prior_reviews.tolist()[:4] == [0, 1, 2, 2]   # same-day rows do not see each other


def test_future_rows_never_change_features():
    df = _events()
    full = build_features(df.iloc[:2], HistoryStore.from_reviews(df))
    past = build_features(df.iloc[:2], HistoryStore.from_reviews(df.iloc[:2]))
    pd.testing.assert_frame_equal(full, past)


def test_unknown_information_stays_missing():
    store = HistoryStore.from_reviews(_events())
    q = pd.DataFrame({"review_text": ["hello"], "reviewer_id": ["stranger"], "review_date": ["2021-01-01"]})
    f = build_features(q, store)
    assert list(f.columns) == FEATURE_NAMES
    for col in ("review_rating", "helpful_votes_log", "photo_count", "reviewer_prior_reviews",
                "product_prior_reviews"):
        assert np.isnan(f[col].iloc[0])


def test_store_roundtrip_hashes_ids_and_skips_known(tmp_path):
    df = _events()
    store = HistoryStore.from_reviews(df)
    store.save(tmp_path / "h.csv.gz")
    loaded = HistoryStore.load(tmp_path / "h.csv.gz")
    assert "u" not in set(loaded.events.reviewer_key)
    pd.testing.assert_frame_equal(build_features(df, store), build_features(df, loaded))
    assert len(loaded.extended_with(df).events) == len(df)


def test_no_forbidden_features_and_masking():
    assert not set(FEATURE_NAMES) & set(FORBIDDEN_FEATURE_SOURCES)
    df = _events()
    f = build_features(df, HistoryStore.from_reviews(df))
    masked = mask_history(f, 1.0, 0)
    assert masked.reviewer_prior_reviews.isna().all() and masked.review_rating.notna().all()
    assert f.reviewer_prior_reviews.notna().all()


def test_tokenisation_vocabulary_and_padding(tmp_path):
    combined = combine_text("Don't BUY", "It broke!!")
    assert tokenize(combined) == ["don't", "buy", SEP, "it", "broke", "!", "!"]
    assert combine_text(None, None).strip() == SEP
    vocab = Vocabulary.build([combined, combined], 100, 2, 5)
    vocab.save(tmp_path / "v.json")
    again = Vocabulary.load(tmp_path / "v.json")
    assert again.itos == vocab.itos
    seqs = again.encode([combined, "zzz"])
    assert len(seqs[0]) == 5 and seqs[1].tolist() == [1]
    ids, lengths = pad_batch(seqs)
    assert ids.shape == (2, 5) and lengths.tolist() == [5, 1] and (ids[1, 1:] == PAD_ID).all()


def test_padding_does_not_change_predictions():
    import torch

    from src.models.bilstm import BiLSTMClassifier, predict_logits

    torch.manual_seed(0)
    model = BiLSTMClassifier(20, 8, 6, 0.3).eval()
    short, long = np.array([3, 4, 5]), np.arange(3, 15)
    alone = predict_logits(model, [short])
    together = predict_logits(model, [short, long])
    assert np.isclose(alone[0], together[0], atol=1e-5)
