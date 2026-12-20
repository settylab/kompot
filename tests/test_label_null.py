"""Tests for the condition-label permutation null, FDRSettings(null="labels").

Covers the default cell-level shuffle (independent of donors) and the
optional donor-preserving mode (``donor_col``).  All data are synthetic.
"""

import math

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import kompot
from kompot import DifferentialExpression, FDRSettings, GPSettings, OutputSettings
from kompot.anndata._label_null import (
    _LS_WARN_BELOW,
    _length_scale_ratios,
    cell_label_assignments,
    donor_label_assignments,
)
from kompot.anndata.fdr_utils import compute_fdr_statistics


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_donor_adata(n_donors=(4, 4), cells_per_donor=15, n_genes=12, seed=0,
                      donor_effect=0.0):
    """Synthetic AnnData: donors nested in two conditions, 3-D cell states."""
    rng = np.random.default_rng(seed)
    cond, donor, rows = [], [], []
    for c, nd in zip(("A", "B"), n_donors):
        for d in range(nd):
            name = f"{c}{d}"
            cond += [c] * cells_per_donor
            donor += [name] * cells_per_donor
    n = len(cond)
    X = rng.normal(size=(n, 3))
    expr = rng.normal(size=(n, n_genes)) + 0.5 * X[:, :1]
    if donor_effect:
        offsets = {d: rng.normal(scale=donor_effect, size=n_genes) for d in set(donor)}
        expr += np.array([offsets[d] for d in donor])
    adata = ad.AnnData(
        X=expr,
        obs=pd.DataFrame(
            {"condition": cond, "donor": donor},
            index=[f"c{i}" for i in range(n)],
        ),
        var=pd.DataFrame(index=[f"g{i}" for i in range(n_genes)]),
    )
    adata.obsm["X_state"] = X
    return adata


def _de(adata, fdr, gp=None, **kw):
    gp = gp or GPSettings(n_landmarks=20, random_state=0, use_empirical_variance=False)
    return kompot.de(
        adata,
        "condition",
        "A",
        "B",
        obsm_key="X_state",
        gp=gp,
        fdr=fdr,
        output=OutputSettings(copy=True, return_full_results=True,
                              return_null_data=True, progress=False),
        **kw,
    )


# ---------------------------------------------------------------------------
# 1. Choosing the relabellings
# ---------------------------------------------------------------------------


class TestAssignments:
    def test_equal_counts_enumerates_all_distinct_splits(self):
        d1, d2 = ["a", "b", "c"], ["d", "e", "f"]
        got, info = donor_label_assignments(d1, d2, n_permutations=100, seed=0)
        # C(6,3) = 20 assignments, 10 distinct splits, minus the observed one
        assert info == {"n_possible": 9, "enumerated": True}
        assert len(got) == 9
        sets = {frozenset(g) for g in got}
        assert len(sets) == 9
        # neither the observed split nor its swap
        assert frozenset(d1) not in sets and frozenset(d2) not in sets
        # one orientation per split
        assert all(frozenset("abcdef") - s not in sets for s in sets)
        assert all(len(g) == 3 for g in got)

    def test_unequal_counts(self):
        got, info = donor_label_assignments(["a", "b"], ["c", "d", "e"], 100, 0)
        assert info["n_possible"] == math.comb(5, 2) - 1 == len(got)
        assert frozenset(["a", "b"]) not in {frozenset(g) for g in got}
        assert all(len(g) == 2 for g in got)

    def test_draw_is_seeded_without_replacement(self):
        d1 = [f"a{i}" for i in range(6)]
        d2 = [f"b{i}" for i in range(6)]
        a, _ = donor_label_assignments(d1, d2, 25, seed=3)
        b, _ = donor_label_assignments(d1, d2, 25, seed=3)
        c, _ = donor_label_assignments(d1, d2, 25, seed=4)
        assert a == b
        assert a != c
        assert len({frozenset(g) for g in a}) == 25
        assert frozenset(d1) not in {frozenset(g) for g in a}

    def test_large_design_samples_distinct(self):
        # C(40, 20) is far above the enumeration cap: the random-draw path.
        d1 = [f"a{i:02d}" for i in range(20)]
        d2 = [f"b{i:02d}" for i in range(20)]
        got, info = donor_label_assignments(d1, d2, 50, seed=0)
        assert not info["enumerated"]
        sets = {frozenset(g) for g in got}
        assert len(sets) == 50
        assert frozenset(d1) not in sets and frozenset(d2) not in sets
        again, _ = donor_label_assignments(d1, d2, 50, seed=0)
        assert got == again

    def test_input_order_does_not_matter(self):
        a, _ = donor_label_assignments(["c", "a", "b"], ["f", "d", "e"], 5, 1)
        b, _ = donor_label_assignments(["a", "b", "c"], ["d", "e", "f"], 5, 1)
        assert a == b

    def test_donor_in_both_conditions_raises(self):
        with pytest.raises(ValueError, match="exactly one condition"):
            donor_label_assignments(["a", "b"], ["b", "c"], 5, 0)

    def test_no_alternative_split_raises(self):
        with pytest.raises(ValueError, match="allow none"):
            donor_label_assignments(["a"], ["b"], 5, 0)


# ---------------------------------------------------------------------------
# 2. Settings
# ---------------------------------------------------------------------------


class TestCellAssignments:
    def test_sizes_and_seed(self):
        a = cell_label_assignments(30, 20, 6, seed=0)
        b = cell_label_assignments(30, 20, 6, seed=0)
        c = cell_label_assignments(30, 20, 6, seed=1)
        assert len(a) == 6
        assert all(len(x) == 30 and len(set(x.tolist())) == 30 for x in a)
        assert all(x.min() >= 0 and x.max() < 50 for x in a)
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
        assert not all(np.array_equal(x, y) for x, y in zip(a, c))

    def test_mixes_conditions(self):
        # on average n1 * n1 / n of condition 1's cells stay in condition 1
        a = cell_label_assignments(500, 500, 20, seed=0)
        stay = np.mean([np.mean(x < 500) for x in a])
        assert 0.45 < stay < 0.55


class TestSettings:
    def test_default_is_gene_null(self):
        s = FDRSettings()
        assert s.null == "genes" and s.donor_col is None

    def test_labels_needs_no_donor_col(self):
        s = FDRSettings(null="labels")
        assert s.donor_col is None and s.n_label_permutations == 20

    def test_donor_col_without_label_null_raises(self):
        with pytest.raises(ValueError, match="only by null='labels'"):
            FDRSettings(donor_col="donor")

    def test_unknown_null(self):
        with pytest.raises(ValueError, match="'null' must be one of"):
            FDRSettings(null="donor")

    def test_bad_k(self):
        with pytest.raises(Exception):
            FDRSettings(null="labels", n_label_permutations=0)

    def test_external_null_conflict(self):
        with pytest.raises(ValueError, match="cannot be combined"):
            FDRSettings(null="labels", null_mahalanobis=np.ones(3))


# ---------------------------------------------------------------------------
# 3. kompot.de with the donor-label null
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def adata4v4():
    return _make_donor_adata()


@pytest.fixture(scope="module")
def label_run(adata4v4):
    fdr = FDRSettings(null="labels", n_label_permutations=4, permutation_seed=0)
    return _de(adata4v4, fdr)


@pytest.fixture(scope="module")
def donor_run(adata4v4):
    fdr = FDRSettings(null="labels", donor_col="donor", n_label_permutations=4,
                      permutation_seed=0)
    return _de(adata4v4, fdr)


def _manual_null_block(adata, in1, landmarks):
    X = adata.obsm["X_state"]
    E = np.asarray(adata.X)
    m = DifferentialExpression(n_landmarks=20, random_state=0,
                               use_empirical_variance=False, batch_size=100)
    m.fit(X[in1], E[in1], X[~in1], E[~in1], landmarks=landmarks,
          sigma=1.0, ls_factor=10.0)
    return m.predict(X, compute_mahalanobis=True, progress=False)["mahalanobis_distances"]


class TestCellShuffle:
    def test_every_gene_in_every_relabelling(self, label_run, adata4v4):
        res, _ = label_run
        info = res["label_null"]
        G = adata4v4.n_vars
        assert info["unit"] == "cells"
        assert info["n_permutations"] == 4
        assert info["n_null"] == 4 * G
        assert res["null"]["n_null"] == 4 * G
        assert res["null"]["source"] == "label_permutations"
        # no gene-shuffle null genes were generated
        assert len(res["null"]["gene_indices"] or []) == 0

    def test_null_matches_a_manual_refit(self, label_run, adata4v4):
        """Block k of the null is the refit under relabelling k (cells A then B)."""
        res, _ = label_run
        null = np.asarray(res["null"]["mahalanobis"])
        G = adata4v4.n_vars
        a = adata4v4
        isA = (a.obs["condition"] == "A").to_numpy()
        order = np.concatenate([np.flatnonzero(isA), np.flatnonzero(~isA)])
        k = 2
        idx = cell_label_assignments(int(isA.sum()), int((~isA).sum()), 4, seed=0)[k]
        in1 = np.zeros(a.n_obs, dtype=bool)
        in1[order[idx]] = True
        d = _manual_null_block(a, in1, res["landmarks"])
        np.testing.assert_allclose(null[k * G:(k + 1) * G], d, rtol=1e-6, atol=1e-8)

    def test_works_with_one_donor_per_condition(self):
        a = _make_donor_adata(n_donors=(1, 1), cells_per_donor=40)
        res, _ = _de(a, FDRSettings(null="labels", n_label_permutations=2))
        assert res["label_null"]["n_null"] == 2 * a.n_vars
        assert np.isfinite(res["table"]["pvalue"]).all()

    def test_pools_into_the_existing_fdr_path(self, label_run, adata4v4):
        """The FDR columns are compute_fdr_statistics(real, pooled null)."""
        res, _ = label_run
        null = np.asarray(res["null"]["mahalanobis"])
        real = res["table"]["mahalanobis"].to_numpy()
        p, lfdr, tfdr, sig = compute_fdr_statistics(real, null, fdr_threshold=0.05)
        np.testing.assert_array_equal(res["table"]["pvalue"].to_numpy(), p)
        np.testing.assert_array_equal(res["table"]["local_fdr"].to_numpy(), lfdr)
        np.testing.assert_array_equal(res["table"]["tail_fdr"].to_numpy(), tfdr)
        # and the same as passing that null as an external null
        res2, _ = _de(adata4v4, FDRSettings(null_genes=0, null_mahalanobis=null))
        np.testing.assert_array_equal(res2["table"]["pvalue"].to_numpy(), p)
        np.testing.assert_array_equal(res2["table"]["local_fdr"].to_numpy(), lfdr)

    def test_real_gene_results_unchanged(self, label_run, adata4v4):
        """The observed contrast is the same fit with any null."""
        res, _ = label_run
        res0, _ = _de(adata4v4, FDRSettings(null_genes=0))
        for col in ("mean_lfc", "mahalanobis"):
            np.testing.assert_array_equal(res["table"][col].to_numpy(),
                                          res0["table"][col].to_numpy())

    def test_seed_reproduces_bitwise(self, label_run, adata4v4):
        res, _ = label_run
        again, _ = _de(adata4v4, FDRSettings(null="labels", n_label_permutations=4,
                                             permutation_seed=0))
        np.testing.assert_array_equal(again["null"]["mahalanobis"], res["null"]["mahalanobis"])
        other, _ = _de(adata4v4, FDRSettings(null="labels", n_label_permutations=4,
                                             permutation_seed=1))
        assert not np.array_equal(other["null"]["mahalanobis"], res["null"]["mahalanobis"])

    def test_run_record(self, label_run):
        _, out = label_run
        from kompot.anndata.utils import get_json_metadata
        params = get_json_metadata(out, "kompot_de.last_run_info")["params"]
        assert params["fdr"]["null"] == "labels"
        assert params["fdr"]["donor_col"] is None
        assert params["fdr"]["n_label_permutations"] == 4
        assert params["fdr"]["permutation_seed"] == 0
        assert params["label_null"]["unit"] == "cells"
        assert params["label_null"]["n_permutations"] == 4

    def test_combine_with_internal(self, adata4v4):
        res, _ = _de(adata4v4, FDRSettings(null="labels", n_label_permutations=2,
                                           null_genes=7, combine_with_internal=True))
        G = adata4v4.n_vars
        assert res["null"]["n_null"] == 2 * G + 7
        assert res["null"]["source"] == "combined"

    def test_default_run_has_no_label_null(self, adata4v4):
        res, _ = _de(adata4v4, FDRSettings(null_genes=50, null_seed=1))
        assert "label_null" not in res
        assert res["null"]["source"] == "internal"
        explicit, _ = _de(adata4v4, FDRSettings(null_genes=50, null_seed=1, null="genes"))
        np.testing.assert_array_equal(res["table"]["pvalue"].to_numpy(),
                                      explicit["table"]["pvalue"].to_numpy())


class TestDonorPreserving:
    def test_moves_whole_donors(self, donor_run, adata4v4):
        res, _ = donor_run
        info = res["label_null"]
        G = adata4v4.n_vars
        assert info["unit"] == "donors"
        assert info["n_permutations"] == 4
        assert info["n_null"] == 4 * G
        assert info["n_possible"] == math.comb(8, 4) // 2 - 1
        k = 1
        in1 = adata4v4.obs["donor"].isin(set(info["assignments_condition1"][k])).to_numpy()
        d = _manual_null_block(adata4v4, in1, res["landmarks"])
        null = np.asarray(res["null"]["mahalanobis"])
        np.testing.assert_allclose(null[k * G:(k + 1) * G], d, rtol=1e-6, atol=1e-8)

    def test_k_capped_at_distinct_relabellings(self):
        a = _make_donor_adata(n_donors=(2, 2), cells_per_donor=20)
        res, _ = _de(a, FDRSettings(null="labels", donor_col="donor",
                                    n_label_permutations=50))
        # 2 v 2: C(4,2)/2 = 3 splits, minus the observed one
        assert res["label_null"]["n_permutations"] == 2
        assert res["label_null"]["n_null"] == 2 * a.n_vars

    def test_few_donors_warns(self):
        import logging

        class _Collect(logging.Handler):
            def __init__(self):
                super().__init__(logging.WARNING)
                self.messages = []

            def emit(self, record):
                self.messages.append(record.getMessage())

        h = _Collect()
        log = logging.getLogger("kompot")
        log.addHandler(h)
        try:
            a = _make_donor_adata(n_donors=(3, 3), cells_per_donor=15)
            _de(a, FDRSettings(null="labels", donor_col="donor", n_label_permutations=2))
        finally:
            log.removeHandler(h)
        assert any("null is coarse" in m for m in h.messages)


class TestErrors:
    def test_missing_column(self, adata4v4):
        with pytest.raises(ValueError, match="not found in adata.obs"):
            _de(adata4v4, FDRSettings(null="labels", donor_col="nope"))

    def test_not_nested(self, adata4v4):
        a = adata4v4.copy()
        a.obs["donor"] = a.obs["donor"].astype(str)
        a.obs.iloc[0, a.obs.columns.get_loc("donor")] = "B0"  # an A cell from a B donor
        with pytest.raises(ValueError, match="exactly one condition"):
            _de(a, FDRSettings(null="labels", donor_col="donor", n_label_permutations=2))

    def test_missing_donor_values(self, adata4v4):
        a = adata4v4.copy()
        a.obs["donor"] = a.obs["donor"].astype(object)
        a.obs.iloc[3, a.obs.columns.get_loc("donor")] = None
        with pytest.raises(ValueError, match="missing values"):
            _de(a, FDRSettings(null="labels", donor_col="donor", n_label_permutations=2))

    def test_sample_col_rejected(self, adata4v4):
        with pytest.raises(ValueError, match="sample_col"):
            _de(adata4v4, FDRSettings(null="labels"), sample_col="donor")

    def test_groups_rejected(self, adata4v4):
        with pytest.raises(ValueError, match="groups"):
            _de(adata4v4, FDRSettings(null="labels"), filter=kompot.FilterSettings(groups="donor"))


# ---------------------------------------------------------------------------
# 4. Identical coordinates in the two conditions
# ---------------------------------------------------------------------------


def _make_duplicated_adata(jitter=0.0, n_shared=60):
    """Every cell state occurs once in each condition (plus optional jitter)."""
    rng = np.random.default_rng(1)
    S = rng.normal(size=(n_shared, 3))
    X = np.vstack([S, S + jitter * rng.normal(size=S.shape)])
    a = ad.AnnData(
        X=rng.normal(size=(2 * n_shared, 8)) + X[:, :1],
        obs=pd.DataFrame(
            {"condition": ["A"] * n_shared + ["B"] * n_shared},
            index=[f"c{i}" for i in range(2 * n_shared)],
        ),
        var=pd.DataFrame(index=[f"g{i}" for i in range(8)]),
    )
    a.obsm["X_state"] = X
    return a


class TestDuplicatedCoordinates:
    @pytest.mark.parametrize("scheme", ["condition1", "condition2", "symmetric", "separate"])
    @pytest.mark.parametrize("jitter", [0.0, 1e-9])
    def test_collapsed_length_scale_raises(self, scheme, jitter):
        a = _make_duplicated_adata(jitter)
        gp = GPSettings(n_landmarks=20, random_state=0, param_scheme=scheme)
        # the observed contrast alone is unaffected ...
        res, _ = _de(a, FDRSettings(null_genes=0), gp=gp)
        assert np.isfinite(res["table"]["mahalanobis"]).all()
        # ... but relabelling puts identical states into one condition
        with pytest.raises(ValueError, match="estimated length scale"):
            _de(a, FDRSettings(null="labels", n_label_permutations=2), gp=gp)

    def test_one_shared_state_is_enough(self):
        a = _make_duplicated_adata(jitter=0.5)
        a.obsm["X_state"][60] = a.obsm["X_state"][0]
        with pytest.raises(ValueError, match="estimated length scale"):
            _de(a, FDRSettings(null="labels", n_label_permutations=20))

    def test_explicit_length_scale_works(self):
        a = _make_duplicated_adata()
        gp = GPSettings(n_landmarks=20, random_state=0, ls=5.0)
        res, _ = _de(a, FDRSettings(null="labels", n_label_permutations=2), gp=gp)
        assert np.isfinite(res["null"]["mahalanobis"]).all()

    @pytest.mark.parametrize("scheme", ["condition1", "condition2", "symmetric", "separate"])
    @pytest.mark.parametrize("diffuse_first", [True, False])
    def test_ordinary_separated_conditions_pass(self, scheme, diffuse_first):
        """Far-apart conditions of very different size and spread are not flagged."""
        rng = np.random.default_rng(2)
        diffuse = 20 * rng.normal(size=(60, 3)) + 100
        dense = rng.normal(size=(540, 3))
        parts = (diffuse, dense) if diffuse_first else (dense, diffuse)
        X, n1 = np.vstack(parts), len(parts[0])
        masks = []
        for idx in cell_label_assignments(n1, len(X) - n1, 5, seed=0):
            m = np.zeros(len(X), dtype=bool)
            m[idx] = True
            masks.append(m)
        ratios = [ls / ref for ls, ref in _length_scale_ratios(X, n1, masks, 10.0, scheme)]
        assert len(ratios) == 5
        assert min(ratios) > _LS_WARN_BELOW


def test_explicit_ls_does_not_log_the_default_scheme_as_ignored():
    """With an explicit ls, neither the observed fit nor the refits report the
    default scheme as ignored; a scheme that was asked for is reported."""
    import logging

    adata = _make_donor_adata(seed=4)
    fdr = FDRSettings(null="labels", n_label_permutations=2)
    records = []

    class _Collect(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    log, h = logging.getLogger("kompot"), _Collect()
    old = log.level
    log.addHandler(h)
    log.setLevel(logging.INFO)
    try:
        _de(adata, fdr, gp=GPSettings(n_landmarks=20, random_state=0, ls=5.0))
        default = [m for m in records if "param_scheme" in m and "ignored" in m]
        records.clear()
        _de(adata, fdr, gp=GPSettings(n_landmarks=20, random_state=0, ls=5.0,
                                      param_scheme="pooled"))
        chosen = [m for m in records if "param_scheme='pooled' ignored" in m]
    finally:
        log.removeHandler(h)
        log.setLevel(old)
    assert default == []
    assert chosen  # control: the message is visible to this handler
