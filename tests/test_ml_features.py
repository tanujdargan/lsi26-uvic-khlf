"""Checks for the partial-day drop and the days_since_start origin."""

import pandas as pd

from ml.features import build_features, load_daily_frame
from upopolis import parse_ga4_export


def test_partial_export_day_is_dropped():
    df = load_daily_frame()
    assert df["Date"].max() == parse_ga4_export().window_end - pd.Timedelta(days=1)


def test_tail_features_keep_training_time_scale():
    df = load_daily_frame()
    tail = build_features(df.tail(60), origin=df["Date"].min())
    assert tail["days_since_start"].iloc[-1] == build_features(df)["days_since_start"].iloc[-1]
