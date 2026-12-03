import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from repeated_nested_cv import feature_profile_groups


def test_feature_profile_groups_keep_exact_rows_together():
    X = pd.DataFrame({"age": [20, 20, 30, 30, 40], "sex": ["F", "F", "M", "M", "F"]})
    y = np.array([0, 1, 0, 0, 1])  # identical profile is allowed to have mixed labels
    groups = feature_profile_groups(X)
    assert groups[0] == groups[1]
    assert groups[2] == groups[3]
    assert groups[0] != groups[2]
    assert groups[4] not in {groups[0], groups[2]}
    # Function only creates group IDs; it does not deduplicate or rewrite labels.
    assert y.tolist() == [0, 1, 0, 0, 1]


def test_stratified_group_folds_have_no_exact_profile_overlap():
    X = pd.DataFrame({"profile": np.repeat(np.arange(30), 2)})
    y = np.tile([0, 1], 30)
    groups = feature_profile_groups(X)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for tr, te in splitter.split(X, y, groups):
        assert set(groups[tr]).isdisjoint(set(groups[te]))


def test_grouped_nested_split_can_be_built_for_inner_and_outer():
    X = pd.DataFrame({"profile": np.repeat(np.arange(60), 2)})
    y = np.tile([0, 1], 60)
    groups = feature_profile_groups(X)
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for tr, te in outer.split(X, y, groups):
        assert set(groups[tr]).isdisjoint(set(groups[te]))
        inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=43)
        for itr, iva in inner.split(X.iloc[tr], y[tr], groups[tr]):
            assert set(groups[tr][itr]).isdisjoint(set(groups[tr][iva]))


def test_participant_id_grouping_has_no_participant_overlap():
    ids = np.array([f"p{i}" for i in range(60) for _ in range(2)])
    y = np.tile([0, 1], 60)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=12)
    for tr, te in splitter.split(np.zeros((len(ids), 1)), y, ids):
        assert set(ids[tr]).isdisjoint(set(ids[te]))


def test_fast_grouped_split_balances_singletons_and_keeps_mixed_label_profiles():
    from repeated_nested_cv import _fast_stratified_group_splits
    # 200 unique rows plus mixed-label multirow groups; duplicates must remain intact.
    unique = np.arange(200)
    X = pd.DataFrame({"x": np.r_[unique, np.repeat([1000, 1001, 1002], 4)]})
    y = np.r_[np.tile([0, 1], 100), [0, 1, 0, 1] * 3]
    groups = np.r_[np.array([f"u{i}" for i in unique]),
                   np.repeat(["dup_a", "dup_b", "dup_c"], 4)]
    splits = _fast_stratified_group_splits(X, y, groups, n_splits=5, seed=42)
    test_indices = np.concatenate([te for _, te in splits])
    assert sorted(test_indices.tolist()) == list(range(len(y)))
    for tr, te in splits:
        assert set(groups[tr]).isdisjoint(set(groups[te]))
        assert len(np.unique(y[te])) == 2


def test_fast_grouped_split_is_deterministic_and_handles_all_unique_groups():
    from repeated_nested_cv import _fast_stratified_group_splits
    X = pd.DataFrame({"x": np.arange(100)})
    y = np.tile([0, 1], 50)
    groups = np.array([f"p{i}" for i in range(100)])
    a = _fast_stratified_group_splits(X, y, groups, n_splits=5, seed=17)
    b = _fast_stratified_group_splits(X, y, groups, n_splits=5, seed=17)
    assert all(np.array_equal(x[1], z[1]) for x, z in zip(a, b))
