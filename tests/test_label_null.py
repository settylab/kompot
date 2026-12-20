"""Tests for FDRSettings(null=...): "genes" (default), "labels" and "donors".

All data are synthetic.
"""

import argparse
import dataclasses
import math
from pathlib import Path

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
from kompot.anndata.utils import get_json_metadata
from kompot.cli.de import FDR_CONFIG_KEYS, add_de_parser
from kompot.cli.utils import load_config
from kompot.settings import DEFAULT_NULL_PERMUTATIONS, NULL_METHODS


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
        assert s.null == "genes"
        assert s.donor_col is None and s.null_permutations is None
        assert s.null_seed == 42

    def test_every_null_constructs(self):
        assert NULL_METHODS == ("genes", "labels", "donors")
        FDRSettings(null="genes")
        FDRSettings(null="labels")
        FDRSettings(null="donors", donor_col="donor")

    def test_donors_needs_donor_col(self):
        with pytest.raises(ValueError, match="null='donors' needs 'donor_col'"):
            FDRSettings(null="donors")

    @pytest.mark.parametrize("null", ["genes", "labels"])
    def test_donor_col_with_another_null_raises(self, null):
        with pytest.raises(ValueError, match="only by null='donors'"):
            FDRSettings(null=null, donor_col="donor")

    def test_permutations_with_gene_null_raises(self):
        with pytest.raises(ValueError, match="'null_permutations' is used only by"):
            FDRSettings(null_permutations=5)

    def test_unknown_null(self):
        with pytest.raises(ValueError, match="'null' must be one of"):
            FDRSettings(null="donor")

    @pytest.mark.parametrize("k", [0, -1, 2.5, True, "5"])
    def test_bad_number_of_permutations(self, k):
        with pytest.raises(ValueError, match="'null_permutations' must be"):
            FDRSettings(null="labels", null_permutations=k)

    @pytest.mark.parametrize("kw", [dict(null="labels"),
                                    dict(null="donors", donor_col="donor")])
    @pytest.mark.parametrize("ext", [dict(null_mahalanobis=np.ones(3)),
                                     dict(null_expression=(np.ones((3, 1)),) * 2)])
    def test_external_null_conflict(self, kw, ext):
        with pytest.raises(ValueError, match="cannot be combined"):
            FDRSettings(**kw, **ext)

    def test_fields_edited_after_construction_are_checked(self, adata4v4):
        """Without the check in de(), this would shuffle single cells."""
        s = FDRSettings()
        s.null = "donors"
        with pytest.raises(ValueError, match="null='donors' needs 'donor_col'"):
            _de(adata4v4, s)


# ---------------------------------------------------------------------------
# 3. kompot.de with the relabelling nulls
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def adata4v4():
    return _make_donor_adata()


@pytest.fixture(scope="module")
def label_run(adata4v4):
    fdr = FDRSettings(null="labels", null_permutations=4, null_seed=0)
    return _de(adata4v4, fdr)


@pytest.fixture(scope="module")
def donor_run(adata4v4):
    fdr = FDRSettings(null="donors", donor_col="donor", null_permutations=4,
                      null_seed=0)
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
        info = res["null_distribution"]
        G = adata4v4.n_vars
        assert info["null"] == info["source"] == "labels"
        assert info["n_permutations"] == 4
        assert info["n_null"] == 4 * G
        assert res["null"]["n_null"] == 4 * G
        assert res["null"]["source"] == "labels"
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
        res, _ = _de(a, FDRSettings(null="labels", null_permutations=2))
        assert res["null_distribution"]["n_null"] == 2 * a.n_vars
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
        again, _ = _de(adata4v4, FDRSettings(null="labels", null_permutations=4,
                                             null_seed=0))
        np.testing.assert_array_equal(again["null"]["mahalanobis"], res["null"]["mahalanobis"])
        other, _ = _de(adata4v4, FDRSettings(null="labels", null_permutations=4,
                                             null_seed=1))
        assert not np.array_equal(other["null"]["mahalanobis"], res["null"]["mahalanobis"])

    def test_combine_with_internal(self, adata4v4):
        res, _ = _de(adata4v4, FDRSettings(null="labels", null_permutations=2,
                                           null_genes=7, combine_with_internal=True))
        G = adata4v4.n_vars
        assert res["null"]["n_null"] == 2 * G + 7
        assert res["null"]["source"] == "combined"

    def test_default_run_has_no_label_null(self, adata4v4):
        res, _ = _de(adata4v4, FDRSettings(null_genes=50, null_seed=1))
        assert res["null"]["source"] == "internal"
        explicit, _ = _de(adata4v4, FDRSettings(null_genes=50, null_seed=1, null="genes"))
        np.testing.assert_array_equal(res["table"]["pvalue"].to_numpy(),
                                      explicit["table"]["pvalue"].to_numpy())


class TestDonorPreserving:
    def test_moves_whole_donors(self, donor_run, adata4v4):
        res, _ = donor_run
        info = res["null_distribution"]
        G = adata4v4.n_vars
        assert info["null"] == info["source"] == "donors"
        assert info["n_permutations"] == 4
        assert info["n_null"] == 4 * G
        assert info["n_permutations_possible"] == math.comb(8, 4) // 2 - 1
        k = 1
        in1 = adata4v4.obs["donor"].isin(set(info["donor_assignments"][k])).to_numpy()
        d = _manual_null_block(adata4v4, in1, res["landmarks"])
        null = np.asarray(res["null"]["mahalanobis"])
        np.testing.assert_allclose(null[k * G:(k + 1) * G], d, rtol=1e-6, atol=1e-8)

    def test_k_capped_at_distinct_relabellings(self):
        a = _make_donor_adata(n_donors=(2, 2), cells_per_donor=20)
        res, _ = _de(a, FDRSettings(null="donors", donor_col="donor",
                                    null_permutations=50))
        # 2 v 2: C(4,2)/2 = 3 splits, minus the observed one
        assert res["null_distribution"]["n_permutations"] == 2
        assert res["null_distribution"]["n_null"] == 2 * a.n_vars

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
            _de(a, FDRSettings(null="donors", donor_col="donor", null_permutations=2))
        finally:
            log.removeHandler(h)
        assert any("null is coarse" in m for m in h.messages)


RECORD_FIELDS = {"null", "source", "n_null", "n_permutations", "n_permutations_possible",
                 "n_donors_condition1", "n_donors_condition2", "donor_assignments"}


class TestRunRecord:
    """The run record has the same fields for every null."""

    @staticmethod
    def _params(out):
        return get_json_metadata(out, "kompot_de.last_run_info")["params"]

    def test_genes(self, adata4v4):
        res, out = _de(adata4v4, FDRSettings(null_genes=30))
        p = self._params(out)
        assert p["null_distribution"] == {
            **dict.fromkeys(RECORD_FIELDS), "null": "genes", "source": "internal", "n_null": 30,
        } == res["null_distribution"]
        assert (p["fdr"]["null"], p["fdr"]["null_genes"], p["fdr"]["null_seed"]) == ("genes", 30, 42)
        assert p["fdr"]["null_permutations"] is None and p["fdr"]["donor_col"] is None

    def test_labels(self, label_run, adata4v4):
        res, out = label_run
        p = self._params(out)
        assert p["null_distribution"] == {
            **dict.fromkeys(RECORD_FIELDS), "null": "labels", "source": "labels",
            "n_null": 4 * adata4v4.n_vars, "n_permutations": 4,
        } == res["null_distribution"]
        assert (p["fdr"]["null"], p["fdr"]["null_permutations"], p["fdr"]["null_seed"]) == ("labels", 4, 0)
        assert p["fdr"]["null_genes"] is None and p["fdr"]["donor_col"] is None

    def test_donors(self, donor_run, adata4v4):
        res, out = donor_run
        p = self._params(out)
        d = p["null_distribution"]
        assert set(d) == RECORD_FIELDS and d == res["null_distribution"]
        assert (d["null"], d["source"], d["n_null"]) == ("donors", "donors", 4 * adata4v4.n_vars)
        assert (d["n_permutations"], d["n_permutations_possible"]) == (4, 34)
        assert (d["n_donors_condition1"], d["n_donors_condition2"]) == (4, 4)
        assert len(d["donor_assignments"]) == 4
        assert (p["fdr"]["null"], p["fdr"]["donor_col"]) == ("donors", "donor")
        assert p["fdr"]["null_genes"] is None

    @pytest.mark.parametrize("fdr, source, n", [
        (FDRSettings(null_genes=0), None, 0),
        (FDRSettings(null_genes=0, null_mahalanobis=np.linspace(0.1, 5, 40)), "external", 40),
    ])
    def test_no_null_and_external_null(self, adata4v4, fdr, source, n):
        d = self._params(_de(adata4v4, fdr)[1])["null_distribution"]
        assert d == {**dict.fromkeys(RECORD_FIELDS), "null": "genes", "source": source, "n_null": n}

    def test_default_number_of_permutations_is_recorded(self):
        a = _make_donor_adata(n_donors=(1, 1), cells_per_donor=25, n_genes=3)
        p = self._params(_de(a, FDRSettings(null="labels"))[1])
        assert DEFAULT_NULL_PERMUTATIONS == 20
        assert p["fdr"]["null_permutations"] == p["null_distribution"]["n_permutations"] == 20

    @pytest.mark.parametrize("which", ["label_run", "donor_run"])
    def test_record_reproduces_the_run(self, which, request, adata4v4):
        res, out = request.getfixturevalue(which)
        again, _ = _de(adata4v4, kompot.RunInfo(out, analysis_type="de").to_settings()["fdr"])
        np.testing.assert_array_equal(again["null"]["mahalanobis"], res["null"]["mahalanobis"])


class TestErrors:
    def test_missing_column(self, adata4v4):
        with pytest.raises(ValueError, match="not found in adata.obs"):
            _de(adata4v4, FDRSettings(null="donors", donor_col="nope"))

    def test_not_nested(self, adata4v4):
        a = adata4v4.copy()
        a.obs["donor"] = a.obs["donor"].astype(str)
        a.obs.iloc[0, a.obs.columns.get_loc("donor")] = "B0"  # an A cell from a B donor
        with pytest.raises(ValueError, match="exactly one condition"):
            _de(a, FDRSettings(null="donors", donor_col="donor", null_permutations=2))

    def test_missing_donor_values(self, adata4v4):
        a = adata4v4.copy()
        a.obs["donor"] = a.obs["donor"].astype(object)
        a.obs.iloc[3, a.obs.columns.get_loc("donor")] = None
        with pytest.raises(ValueError, match="missing values"):
            _de(a, FDRSettings(null="donors", donor_col="donor", null_permutations=2))

    @pytest.mark.parametrize("fdr", [FDRSettings(null="labels"),
                                     FDRSettings(null="donors", donor_col="donor")])
    def test_unsupported_combinations(self, adata4v4, fdr):
        with pytest.raises(ValueError, match="sample_col"):
            _de(adata4v4, fdr, sample_col="donor")
        with pytest.raises(ValueError, match="groups"):
            _de(adata4v4, fdr, filter=kompot.FilterSettings(groups="donor"))
        with pytest.raises(ValueError, match="pre-fitted"):
            _de(adata4v4, fdr, model=kompot.ModelSettings(function_predictor1=lambda x: x))

    def test_no_other_donor_split(self):
        a = _make_donor_adata(n_donors=(1, 1), cells_per_donor=40)
        with pytest.raises(ValueError, match="allow none"):
            _de(a, FDRSettings(null="donors", donor_col="donor"))


# ---------------------------------------------------------------------------
# 4. The command line
# ---------------------------------------------------------------------------


class TestCommandLine:
    @pytest.fixture(scope="class")
    def h5ad(self, adata4v4, tmp_path_factory):
        path = tmp_path_factory.mktemp("cli") / "in.h5ad"
        adata4v4.write_h5ad(path)
        return path

    @staticmethod
    def _run(h5ad, tmp_path, *args, config=None, suffix=".yaml"):
        out = tmp_path / "out.h5ad"
        argv = ["de", str(h5ad), "-o", str(out), "--groupby", "condition",
                "--condition1", "A", "--condition2", "B", "--obsm-key", "X_state",
                "--n-landmarks", "20", "--no-progress", *args]
        # the seed fixes the landmarks; there is no option for it
        cfg = tmp_path / f"cfg{suffix}"
        cfg.write_text(config or "random_state: 0\n")
        argv += ["-c", str(cfg)]
        parser = argparse.ArgumentParser()
        add_de_parser(parser.add_subparsers())
        ns = parser.parse_args(argv)
        ns.func(ns)
        return ad.read_h5ad(out)

    @staticmethod
    def _assert_same(cli, adata, fdr):
        ref = kompot.de(adata, "condition", "A", "B", obsm_key="X_state",
                        gp=GPSettings(n_landmarks=20, random_state=0), fdr=fdr,
                        output=OutputSettings(copy=True, progress=False))
        cols = [c for c in ref.var if c.startswith("kompot_de")]
        assert any("local_fdr" in c for c in cols) and any("is_de" in c for c in cols)
        for c in cols:
            x, y = cli.var[c].to_numpy(), ref.var[c].to_numpy()
            if y.dtype.kind == "f":  # multi-threaded runs are not bitwise reproducible
                np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-9)
            else:
                np.testing.assert_array_equal(x, y)
        a, b = (get_json_metadata(x, "kompot_de.last_run_info")["params"] for x in (cli, ref))
        assert a["fdr"] == b["fdr"] and a["null_distribution"] == b["null_distribution"]

    @pytest.mark.parametrize("args, fdr", [
        ([], FDRSettings()),
        (["--null", "genes"], FDRSettings()),
        (["--null", "labels", "--null-permutations", "2", "--null-seed", "3"],
         FDRSettings(null="labels", null_permutations=2, null_seed=3)),
        (["--null", "donors", "--donor-col", "donor", "--null-permutations", "2"],
         FDRSettings(null="donors", donor_col="donor", null_permutations=2)),
        (["--null", "labels", "--null-permutations", "2", "--null-genes", "7",
          "--combine-with-internal"],
         FDRSettings(null="labels", null_permutations=2, null_genes=7,
                     combine_with_internal=True)),
    ])
    def test_options_match_python(self, h5ad, adata4v4, tmp_path, args, fdr):
        self._assert_same(self._run(h5ad, tmp_path, *args), adata4v4, fdr)

    @pytest.mark.parametrize("suffix, config", [
        (".yaml", "random_state: 0\nnull: donors\ndonor_col: donor\nnull_permutations: 2\n"),
        (".yaml", "random_state: 0\n'null': donors\ndonor_col: donor\nnull_permutations: 2\n"),
        (".json", '{"random_state": 0, "null": "donors", "donor_col": "donor", "null_permutations": 2}'),
    ])
    def test_config_file(self, h5ad, adata4v4, tmp_path, suffix, config):
        """A bare ``null:`` key, which YAML reads as None, works as well."""
        self._assert_same(self._run(h5ad, tmp_path, config=config, suffix=suffix), adata4v4,
                          FDRSettings(null="donors", donor_col="donor", null_permutations=2))

    def test_option_overrides_config(self, h5ad, adata4v4, tmp_path):
        out = self._run(h5ad, tmp_path, "--null", "genes", config="random_state: 0\nnull: labels\n")
        self._assert_same(out, adata4v4, FDRSettings())

    def test_null_set_twice_in_config(self, h5ad, tmp_path):
        with pytest.raises(ValueError, match="sets 'null' twice"):
            self._run(h5ad, tmp_path, config="null: labels\n'null': genes\n")

    @pytest.mark.parametrize("args, kw", [
        (["--null", "donors"], dict(null="donors")),
        (["--donor-col", "donor"], dict(donor_col="donor")),
        (["--null", "labels", "--donor-col", "donor"], dict(null="labels", donor_col="donor")),
        (["--null", "cells"], dict(null="cells")),
        (["--null-permutations", "3"], dict(null_permutations=3)),
        (["--null", "labels", "--null-permutations", "0"],
         dict(null="labels", null_permutations=0)),
    ])
    def test_same_errors_as_python(self, h5ad, tmp_path, args, kw):
        with pytest.raises(ValueError) as py:
            FDRSettings(**kw)
        with pytest.raises(ValueError) as cli:
            self._run(h5ad, tmp_path, *args)
        assert str(cli.value) == str(py.value)

    def test_missing_donor_column(self, h5ad, tmp_path):
        with pytest.raises(ValueError, match="not found in adata.obs"):
            self._run(h5ad, tmp_path, "--null", "donors", "--donor-col", "nope")

    def test_every_setting_has_a_config_key(self):
        fields = {f.name for f in dataclasses.fields(FDRSettings)}
        assert set(FDR_CONFIG_KEYS.values()) == fields - {"null_mahalanobis", "null_expression"}

    def test_template_holds_the_defaults(self):
        path = Path(kompot.__file__).parent / "cli/templates/de_config_template.yaml"
        config = load_config(str(path))
        config["null"] = config.pop(None)
        kw = {field: config[key] for key, field in FDR_CONFIG_KEYS.items()}
        assert FDRSettings(**kw) == FDRSettings(null_genes=2000)


# ---------------------------------------------------------------------------
# 5. Identical coordinates in the two conditions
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
            _de(a, FDRSettings(null="labels", null_permutations=2), gp=gp)

    def test_one_shared_state_is_enough(self):
        a = _make_duplicated_adata(jitter=0.5)
        a.obsm["X_state"][60] = a.obsm["X_state"][0]
        with pytest.raises(ValueError, match="estimated length scale"):
            _de(a, FDRSettings(null="labels", null_permutations=20))

    def test_explicit_length_scale_works(self):
        a = _make_duplicated_adata()
        gp = GPSettings(n_landmarks=20, random_state=0, ls=5.0)
        res, _ = _de(a, FDRSettings(null="labels", null_permutations=2), gp=gp)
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
    fdr = FDRSettings(null="labels", null_permutations=2)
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
