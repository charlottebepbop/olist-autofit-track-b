#!/usr/bin/env python3
"""Prepare time-blocked CV training data (train_temporal.csv) and matching holdout (test_temporal.csv).

Drops raw purchase_ts (preventing ordinal timeline memorization) while retaining
purchase_month, purchase_dow, purchase_hour and all approval-time features.
Assigns contiguous chronological blocks to the native Autofit 'fold' column:
  fold = -1 : < 2017-10-01 (pinned to train)
  fold =  0 : 2017-10-01 .. 2017-11-30
  fold =  1 : 2017-12-01 .. 2018-01-15
  fold =  2 : 2018-01-16 .. 2018-02-28
  fold =  3 : 2018-03-01 .. 2018-04-15
  fold =  4 : 2018-04-16 .. 2018-05-31
"""
import pathlib
import numpy as np
import pandas as pd

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")

ts = pd.to_datetime(train["purchase_ts"])
conditions = [
    ts < "2017-10-01",
    (ts >= "2017-10-01") & (ts < "2017-12-01"),
    (ts >= "2017-12-01") & (ts < "2018-01-16"),
    (ts >= "2018-01-16") & (ts < "2018-03-01"),
    (ts >= "2018-03-01") & (ts < "2018-04-16"),
    ts >= "2018-04-16",
]
choices = [-1, 0, 1, 2, 3, 4]
train_t = train.drop(columns=["purchase_ts"]).copy()
train_t["fold"] = np.select(conditions, choices, default=4)

test_t = test.drop(columns=["purchase_ts"]).copy()

train_t.to_csv(DATA / "train_temporal.csv", index=False)
test_t.to_csv(DATA / "test_temporal.csv", index=False)

print(f"train_temporal.csv: rows={len(train_t)}, cols={len(train_t.columns)} (incl. fold & target)")
for f, grp in train_t.groupby("fold"):
    idx = grp.index
    print(f"  fold={f:2d}: rows={len(grp):6d} | {ts.loc[idx].min().date()} -> {ts.loc[idx].max().date()} | is_late={grp['is_late'].mean():.4f} ({int(grp['is_late'].sum())})")
print(f"test_temporal.csv:  rows={len(test_t)}, cols={len(test_t.columns)} | is_late={test_t['is_late'].mean():.4f} ({int(test_t['is_late'].sum())})")
