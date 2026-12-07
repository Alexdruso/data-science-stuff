"""Feature engineering for PS S6E12 — employee attrition (`attrition`, binary, AUC).

`build_features()` owns the row-order invariant: it sorts by SORT_KEY FIRST,
then derives columns. Every `results/oof_*.parquet` is keyed by `id`, but `y`
and ids must still come from this function.

The original dataset (uditjain13/employee-attrition-and-hr-analytics-2026, 5k
rows) lives in data/orig/ and is loaded by `load_original()` with negative ids
so it can be appended to train folds as extra rows (never scored).
"""

from pathlib import Path

import polars as pl

TARGET = "attrition"
SORT_KEY: list[str] = ["id"]
EXCLUDE_COLS: frozenset[str] = frozenset({"id", TARGET, "is_orig"})

CAT_COLS: list[str] = [
    "gender",
    "marital_status",
    "education_level",
    "department",
    "job_role",
    "work_mode",
]
BOOL_COLS: list[str] = ["uses_ai_tools_at_work"]
NUM_COLS: list[str] = [
    "age",
    "job_level",
    "monthly_income",
    "stock_option_level",
    "salary_hike_pct",
    "years_at_company",
    "total_working_years",
    "years_since_promotion",
    "num_prior_companies",
    "commute_minutes",
    "overtime_hours_per_week",
    "business_travel_days_per_year",
    "training_hours",
    "manager_support_score",
    "burnout_score",
    "engagement_score",
    "work_life_balance_score",
    "performance_rating",
    "last_review_score",
    "perceived_ai_job_risk",
]
RAW_COLS: list[str] = NUM_COLS + CAT_COLS + BOOL_COLS


def _encode_target(df: pl.DataFrame) -> pl.DataFrame:
    if TARGET in df.columns and df[TARGET].dtype == pl.String:
        df = df.with_columns((pl.col(TARGET) == "Yes").cast(pl.Int8).alias(TARGET))
    return df


def load_original(data_dir: Path) -> pl.DataFrame:
    """Original rows with ids -1..-n, in the competition column layout."""
    orig = pl.read_csv(data_dir / "orig" / "employee_attrition_hr_2026.csv")
    orig = orig.with_columns(
        (-pl.int_range(1, orig.height + 1)).cast(pl.Int64).alias("id")
    ).drop("employee_id")
    orig = _encode_target(orig.select(["id", *RAW_COLS, TARGET]))
    return orig.with_columns([pl.col(c).cast(pl.Int8) for c in BOOL_COLS])


def build_features(df: pl.DataFrame) -> pl.DataFrame:
    """Sort by SORT_KEY, cast booleans to Int8 and the target (Yes/No) to Int8."""
    df = df.sort(SORT_KEY)
    df = df.with_columns([pl.col(c).cast(pl.Int8) for c in BOOL_COLS])
    return _encode_target(df)
