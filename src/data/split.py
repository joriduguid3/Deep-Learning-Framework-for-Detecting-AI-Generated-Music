"""Group-aware, label-stratified train/val/test split.

Every clip has a `group` (the source track or prompt it came from). All clips that
share a group go to the same split, so the model is never tested on a song it saw
during training. Groups are split separately for each label to keep classes balanced.
"""
import numpy as np
import pandas as pd


def group_split(df, fractions, seed):
    """Return a copy of `df` with a new `split` column ('train', 'val' or 'test').

    df:        DataFrame with at least `label` and `group` columns.
    fractions: dict like {"train": 0.7, "val": 0.15, "test": 0.15}.
    """
    assert abs(sum(fractions.values()) - 1.0) < 1e-6, "split fractions must sum to 1"
    rng = np.random.default_rng(seed)
    names = list(fractions)
    group_to_split = {}

    for _, part in df.groupby("label"):
        groups = rng.permutation(sorted(part["group"].unique()))
        cuts = np.cumsum([fractions[n] for n in names])[:-1] * len(groups)
        for name, chunk in zip(names, np.split(groups, cuts.round().astype(int))):
            for g in chunk:
                group_to_split[g] = name

    out = df.copy()
    out["split"] = out["group"].map(group_to_split)
    return out


def check_no_leakage(df):
    """Raise if any group appears in more than one split."""
    per_group = df.groupby("group")["split"].nunique()
    leaked = per_group[per_group > 1]
    if len(leaked):
        raise ValueError(f"{len(leaked)} groups appear in more than one split, e.g. {list(leaked.index[:5])}")


if __name__ == "__main__":
    # Quick demo: python -m src.data.split
    demo = pd.DataFrame({"label": [0] * 20 + [1] * 20, "group": [f"g{i // 2}" for i in range(40)]})
    result = group_split(demo, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=0)
    check_no_leakage(result)
    print(result.groupby(["split", "label"]).size())
