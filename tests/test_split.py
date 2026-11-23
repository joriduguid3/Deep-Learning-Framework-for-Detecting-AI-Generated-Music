import pandas as pd
import pytest

from src.data.split import check_no_leakage, group_split

FRACTIONS = {"train": 0.7, "val": 0.15, "test": 0.15}


def make_df():
    # 100 groups per label, 3 clips per group
    rows = [{"label": lab, "group": f"{lab}_{g}"} for lab in (0, 1) for g in range(100) for _ in range(3)]
    return pd.DataFrame(rows)


def test_groups_never_cross_splits():
    check_no_leakage(group_split(make_df(), FRACTIONS, seed=1))


def test_fractions_roughly_respected():
    out = group_split(make_df(), FRACTIONS, seed=1)
    share = out["split"].value_counts(normalize=True)
    assert share["train"] == pytest.approx(0.7, abs=0.02)
    assert share["test"] == pytest.approx(0.15, abs=0.02)


def test_same_seed_same_split():
    a = group_split(make_df(), FRACTIONS, seed=7)
    b = group_split(make_df(), FRACTIONS, seed=7)
    assert (a["split"] == b["split"]).all()


def test_leak_is_detected():
    bad = pd.DataFrame({"group": ["x", "x"], "split": ["train", "test"]})
    with pytest.raises(ValueError):
        check_no_leakage(bad)
