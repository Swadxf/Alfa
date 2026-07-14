from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import NA_TOKENS


def normalize_text(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip()


def to_numeric(series: pd.Series) -> pd.Series:
    """Parse numbers stored with either comma or dot decimal separators."""

    normalized = normalize_text(series).str.replace(",", ".", regex=False)
    return pd.to_numeric(normalized, errors="coerce")


def _non_missing(series: pd.Series) -> pd.Series:
    values = normalize_text(series)
    return values[values.notna() & ~values.isin(NA_TOKENS)]


def _safe_days_since_epoch(dates: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=dates.index, dtype="float32")
    mask = dates.notna()
    out.loc[mask] = (dates.loc[mask] - pd.Timestamp("1970-01-01")).dt.days.astype("float32")
    return out


@dataclass
class FeaturePreprocessor:
    """Infer feature types and transform raw CSV strings into model-ready columns."""

    id_col: str = "id"
    target_col: str = "target"
    weight_col: str = "w"
    min_numeric_ratio: float = 0.9
    blocked_cols: tuple[str, ...] = ("first_salary_income",)
    blocked_prefixes: tuple[str, ...] = ("label_",)
    numeric_cols: list[str] = field(default_factory=list)
    categorical_cols: list[str] = field(default_factory=list)
    date_cols: list[str] = field(default_factory=list)
    dropped_cols: list[str] = field(default_factory=list)

    def fit(self, train: pd.DataFrame, test: pd.DataFrame | None = None) -> "FeaturePreprocessor":
        ignored = {self.id_col, self.target_col, self.weight_col}
        feature_cols = [
            col
            for col in train.columns
            if col not in ignored and not self._is_blocked_feature(col)
        ]
        self.dropped_cols = [
            col
            for col in train.columns
            if col not in ignored and self._is_blocked_feature(col)
        ]
        frames = [train[feature_cols]]
        if test is not None:
            frames.append(test[feature_cols])

        combined = pd.concat(frames, ignore_index=True)
        self.numeric_cols = []
        self.categorical_cols = []
        self.date_cols = []

        for col in feature_cols:
            values = _non_missing(combined[col])
            if values.empty:
                self.numeric_cols.append(col)
                continue

            date_ratio = values.str.match(r"^\d{4}-\d{2}-\d{2}$", na=False).mean()
            if date_ratio > 0.5:
                self.date_cols.append(col)
                continue

            numeric_ratio = to_numeric(values).notna().mean()
            if numeric_ratio >= self.min_numeric_ratio:
                self.numeric_cols.append(col)
            else:
                self.categorical_cols.append(col)

        return self

    def _is_blocked_feature(self, col: str) -> bool:
        lowered = col.lower()
        blocked_cols = {value.lower() for value in self.blocked_cols}
        if lowered in blocked_cols:
            return True
        return any(lowered.startswith(prefix.lower()) for prefix in self.blocked_prefixes)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        columns: dict[str, pd.Series] = {}

        for col in self.numeric_cols:
            columns[col] = to_numeric(df[col]).astype("float32")

        for col in self.date_cols:
            text = normalize_text(df[col])
            dates = pd.to_datetime(text.mask(text.isin(NA_TOKENS)), format="%Y-%m-%d", errors="coerce")
            columns[f"{col}__year"] = dates.dt.year.astype("float32")
            columns[f"{col}__month"] = dates.dt.month.astype("float32")
            columns[f"{col}__quarter"] = dates.dt.quarter.astype("float32")
            columns[f"{col}__day"] = dates.dt.day.astype("float32")
            columns[f"{col}__dayofyear"] = dates.dt.dayofyear.astype("float32")
            columns[f"{col}__is_month_end"] = dates.dt.is_month_end.astype("int8")
            columns[f"{col}__days_since_epoch"] = _safe_days_since_epoch(dates)
            columns[f"{col}__missing"] = dates.isna().astype("int8")

        if "dt" in self.date_cols and "period_last_act_ad" in self.date_cols:
            dt = pd.to_datetime(normalize_text(df["dt"]), format="%Y-%m-%d", errors="coerce")
            last_act = pd.to_datetime(normalize_text(df["period_last_act_ad"]), format="%Y-%m-%d", errors="coerce")
            columns["days_from_last_activity_to_dt"] = (dt - last_act).dt.days.astype("float32")

        for col in self.categorical_cols:
            values = normalize_text(df[col])
            values = values.mask(values.isna() | values.isin(NA_TOKENS), "__MISSING__")
            columns[col] = values.astype(str)

        out = pd.DataFrame(columns, index=df.index)
        self._add_row_summary_features(out)
        return out

    def cat_feature_indices(self, transformed: pd.DataFrame) -> list[int]:
        return [transformed.columns.get_loc(col) for col in self.categorical_cols if col in transformed.columns]

    def _add_row_summary_features(self, out: pd.DataFrame) -> None:
        numeric_existing = [col for col in self.numeric_cols if col in out.columns]
        if not numeric_existing:
            return

        numeric_frame = out[numeric_existing]
        out["row_numeric_missing_cnt"] = numeric_frame.isna().sum(axis=1).astype("float32")
        out["row_numeric_zero_cnt"] = numeric_frame.eq(0).sum(axis=1).astype("float32")

        groups = {
            "income_salary": ("salary", "income", "payout"),
            "credit_limits": ("limit",),
            "turnovers": ("turn", "amount", "summarur", "sum"),
            "balances": ("balance", "curbal", "amt"),
        }

        lowered = {col: col.lower() for col in numeric_existing}
        for group_name, tokens in groups.items():
            cols = [col for col in numeric_existing if any(token in lowered[col] for token in tokens)]
            if len(cols) < 2:
                continue
            block = out[cols]
            out[f"{group_name}__mean"] = block.mean(axis=1).astype("float32")
            out[f"{group_name}__max"] = block.max(axis=1).astype("float32")
            out[f"{group_name}__non_missing_cnt"] = block.notna().sum(axis=1).astype("float32")
