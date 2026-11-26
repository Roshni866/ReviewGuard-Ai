"""Consistent data tables."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from configs.settings import MODEL_LABELS

METRIC_NAMES = {"precision": "Precision", "recall": "Recall", "f1": "F1", "macro_f1": "Macro-F1",
                "balanced_accuracy": "Balanced acc.", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC",
                "pr_auc_non_suspicious": "PR-AUC (non-susp.)"}


def table(df: pd.DataFrame, **kwargs) -> None:
    st.dataframe(df, width="stretch", hide_index=True, **kwargs)


def metrics_table(rows: dict[str, dict]) -> None:
    df = pd.DataFrame([{"Model": MODEL_LABELS.get(m, m), **{label: r.get(k) for k, label in METRIC_NAMES.items()}}
                       for m, r in rows.items()])
    table(df, column_config={v: st.column_config.NumberColumn(format="%.3f") for v in METRIC_NAMES.values()})
