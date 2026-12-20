"""Condition-label permutation null for :func:`kompot.de`.

The default null (``FDRSettings(null="genes")``) shuffles expression values
across cells for a sample of genes and fits them alongside the real genes.  It
is nearly free, because the null genes share the fit of the real genes.

The label null (``FDRSettings(null="labels")``) instead permutes the
condition labels of the cells, keeping the number of cells per condition
fixed, refits both condition models on the relabelled cells and scores every
gene.  One relabelling serves all genes, and every gene is scored in every
relabelling.  The distances of all genes over all relabellings are pooled and
passed to the same FDR computation as any external null.  The shuffle is
independent of donors, so it needs no replicates.

Optionally (``donor_col``), whole donors are moved between the conditions
instead of single cells.  That keeps each donor's cells together, but needs
several donors per condition, and the number of distinct relabellings is
small.

This null keeps the group sizes and each gene's own expression pattern, so the
null reflects unequal group sizes. It does not reflect conditions that are
spread differently over the cell states: after relabelling, both groups have
about the same share of cells in every state. Like the gene shuffle, it does not carry
variation between samples, so differences between donors can be called as
condition effects. The donor-preserving mode (``donor_col``) carries that
variation, but needs several donors per condition. The label null is not claimed to be
generally more or less sensitive than the gene-shuffle null.

Each relabelling costs one further fit of the two condition models, so ``K``
relabellings take about ``1 + K`` times the fitting work of a run without a
null, and up to about that factor in run time.
"""

import itertools
import logging
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger("kompot")

#: Donor-preserving mode: below this many donors in either condition the option
#: warns, because the number of distinct relabellings is small.
MIN_DONORS_PER_CONDITION = 4

#: A relabelling whose estimated length scale is below this fraction of the
#: smallest observed one is refused; between the two fractions it warns.
#: Permuting labels does not otherwise shrink nearest-neighbour distances this
#: much, so a drop points at cells with (nearly) identical coordinates.
_LS_REFUSE_BELOW = 0.1
_LS_WARN_BELOW = 0.5

#: Enumerate every assignment when there are at most this many in total;
#: otherwise draw them at random.
_MAX_ENUMERATE = 200_000


def _sorted_unique(values) -> list:
    """Unique values in a stable, type-robust order (sorted by their str)."""
    uniq = list(dict.fromkeys(values.tolist() if hasattr(values, "tolist") else values))
    return sorted(uniq, key=lambda v: (str(type(v)), str(v)))


def donor_label_assignments(
    donors1: Sequence,
    donors2: Sequence,
    n_permutations: int,
    seed: Optional[int],
) -> Tuple[List[Tuple], Dict]:
    """Choose the donor relabellings for the donor-preserving label null.

    Each relabelling assigns ``len(donors1)`` of the pooled donors to
    condition 1 and the rest to condition 2.  The observed assignment is
    never used, because it would put the observed signal into the null.  With
    equal donor counts an assignment and its swap describe the same split, so
    only one of the two is used (the one with the first pooled donor in
    condition 1), and the observed assignment's swap is excluded too.

    If no more than ``n_permutations`` distinct assignments exist, all are
    used; otherwise ``n_permutations`` are drawn without replacement with
    ``np.random.default_rng(seed)``.

    Returns
    -------
    assignments : list of tuple
        The condition-1 donors of each relabelling, in the order fitted.
    info : dict
        ``n_possible`` (distinct non-observed assignments), ``enumerated``.
    """
    donors1 = _sorted_unique(donors1)
    donors2 = _sorted_unique(donors2)
    overlap = set(donors1) & set(donors2)
    if overlap:
        raise ValueError(
            "The donor-preserving label null needs every donor in exactly one condition; "
            f"{len(overlap)} donor(s) occur in both: {sorted(map(str, overlap))[:5]}."
        )
    n1, n2 = len(donors1), len(donors2)
    pooled = _sorted_unique(list(donors1) + list(donors2))
    n = n1 + n2
    equal = n1 == n2
    n_total = math.comb(n, n1)
    n_possible = (n_total // 2 if equal else n_total) - 1
    if n_possible < 1:
        raise ValueError(
            f"The donor-preserving label null needs at least one assignment other than the "
            f"observed one; {n1} vs {n2} donors allow none."
        )

    observed = frozenset(donors1)
    excluded = {observed}
    if equal:
        excluded.add(frozenset(donors2))
    first = pooled[0]

    def canonical(group1):
        g = frozenset(group1)
        if equal and first not in g:
            g = frozenset(pooled) - g
        return g

    def as_tuple(g):
        return tuple(d for d in pooled if d in g)

    rng = np.random.default_rng(seed)
    if n_total <= _MAX_ENUMERATE:
        candidates = []
        for combo in itertools.combinations(pooled, n1):
            if equal and first not in combo:
                continue
            g = frozenset(combo)
            if g in excluded:
                continue
            candidates.append(as_tuple(g))
        assert len(candidates) == n_possible, (len(candidates), n_possible)
        if n_possible <= n_permutations:
            return candidates, dict(n_possible=n_possible, enumerated=True)
        pick = np.sort(rng.choice(n_possible, size=n_permutations, replace=False))
        return [candidates[i] for i in pick], dict(n_possible=n_possible, enumerated=False)

    # Too many to list: draw at random and reject repeats.  n_possible is far
    # above n_permutations here, so rejections are rare.
    seen = set(excluded)
    chosen = []
    pooled_arr = np.array(pooled, dtype=object)
    while len(chosen) < n_permutations:
        g = canonical(pooled_arr[rng.permutation(n)[:n1]].tolist())
        if g in seen:
            continue
        seen.add(g)
        chosen.append(as_tuple(g))
    return chosen, dict(n_possible=n_possible, enumerated=False)


def cell_label_assignments(
    n1: int, n2: int, n_permutations: int, seed: Optional[int]
) -> List[np.ndarray]:
    """Draw ``n_permutations`` cell relabellings at fixed condition sizes.

    Cells are indexed in the order condition 1, then condition 2.  Each
    relabelling is the index array of the ``n1`` cells assigned to condition
    1, drawn with ``np.random.default_rng(seed)``: uniformly from all
    ``C(n1 + n2, n1)`` assignments, independently of each other.
    """
    rng = np.random.default_rng(seed)
    n = n1 + n2
    return [np.sort(rng.permutation(n)[:n1]) for _ in range(n_permutations)]


def _length_scale_ratios(X_all, n1, masks, ls_factor, param_scheme):
    """Yield every relabelling's smallest estimated length scale and its reference.

    The scales considered are those ``param_scheme`` estimates: condition 1's,
    condition 2's, or both.  The reference is the smaller of the two observed
    conditions' scales under every scheme.  Comparing with one condition's own
    scale would flag ordinary data: when that condition is more spread out than
    the other, relabelling legitimately mixes denser cells into it.
    """
    from ..differential.differential_expression import _auto_ls

    use1 = param_scheme != "condition2"
    use2 = param_scheme != "condition1"

    def scales(in1):
        with np.errstate(divide="ignore"):
            return _auto_ls(X_all[in1], ls_factor), _auto_ls(X_all[~in1], ls_factor)

    in1 = np.zeros(len(X_all), dtype=bool)
    in1[:n1] = True
    observed = scales(in1)
    for ls, used in zip(observed, (use1, use2)):
        if used and not (np.isfinite(ls) and ls > 0):
            raise ValueError(
                f"The length scale estimated for the observed contrast is {ls}; "
                "cells of the same condition probably have identical coordinates. "
                "Set the length scale explicitly (GPSettings(ls=...)) or remove the "
                "duplicates."
            )
    reference = min(ls for ls in observed if np.isfinite(ls) and ls > 0)
    for in1 in masks:
        used = [ls for ls, u in zip(scales(in1), (use1, use2)) if u]
        yield (min(used) if np.isfinite(used).all() else float("nan")), reference


def _check_length_scales(X_all, n1, masks, ls_factor, param_scheme) -> None:
    """Refuse relabellings whose estimated length scale collapses.

    The automatic length scale is a geometric mean of nearest-neighbour
    distances.  Cells with identical coordinates in different conditions do not
    affect it in the observed contrast, but a relabelling can put them in the
    same condition, where a single zero distance makes the length scale zero.
    Every relabelling is checked before the first refit.
    """
    if param_scheme == "pooled":
        return  # estimated from the union of the cells: labels do not enter
    warned = False
    ratios = _length_scale_ratios(X_all, n1, masks, ls_factor, param_scheme)
    for k, (ls, reference) in enumerate(ratios):
        if not ls >= _LS_REFUSE_BELOW * reference:
            raise ValueError(
                f"Relabelling {k + 1}/{len(masks)} of the label null gives an "
                f"estimated length scale of {ls:.4g}, against at least "
                f"{reference:.4g} in either observed condition. Cells with "
                "identical or nearly identical coordinates in the two conditions "
                "probably fall into the same condition after relabelling, which "
                "collapses nearest-neighbour distances. Set the length scale "
                "explicitly (GPSettings(ls=...)), so that the observed contrast and "
                "every relabelling share it, or remove the duplicates."
            )
        if ls < _LS_WARN_BELOW * reference and not warned:
            warned = True
            logger.warning(
                f"Label null: relabelling {k + 1}/{len(masks)} gives an estimated "
                f"length scale of {ls:.4g}, against at least {reference:.4g} in "
                "either observed condition. Check for cells with nearly identical "
                "coordinates, or set GPSettings(ls=...)."
            )


def compute_label_null(
    *,
    X1: np.ndarray,
    X2: np.ndarray,
    expr1: np.ndarray,
    expr2: np.ndarray,
    X_predict: np.ndarray,
    landmarks: Optional[np.ndarray],
    n_permutations: int,
    seed: Optional[int],
    model_kwargs: dict,
    fit_kwargs: dict,
    donors1: Optional[np.ndarray] = None,
    donors2: Optional[np.ndarray] = None,
    progress: bool = False,
) -> Tuple[np.ndarray, Dict]:
    """Refit under condition relabellings and pool every gene's Mahalanobis distance.

    Everything that does not depend on the labels is held at the observed
    run's value: the evaluation cells ``X_predict``, the ``landmarks``, and
    every model and fit setting.  What depends on the labels (the condition
    fits, and the length scale whenever ``param_scheme`` estimates it) is
    recomputed exactly as for the observed contrast.

    Parameters
    ----------
    X1, X2, expr1, expr2 : np.ndarray
        Cell states and expression (real genes only) of the two conditions.
    X_predict : np.ndarray
        Cells at which the observed run evaluated the fold change.
    landmarks : np.ndarray or None
        The observed run's landmarks (``None`` for an exact GP).
    n_permutations : int
        Number of relabellings ``K``.  In the donor-preserving mode, capped at
        the number of distinct relabellings.
    seed : int or None
        Seed for drawing the relabellings.
    model_kwargs, fit_kwargs : dict
        Passed to :class:`~kompot.differential.DifferentialExpression` and its
        ``fit`` exactly as for the observed run.
    donors1, donors2 : np.ndarray, optional
        Donor of every cell in ``X1`` / ``X2``.  When given, whole donors are
        relabelled instead of single cells.

    Returns
    -------
    null_mahalanobis : np.ndarray
        ``K * n_genes`` distances, relabelling by relabelling.
    info : dict
        The unit, the number of relabellings, the seed and the time they took
        (and, for donors, the relabellings themselves).
    """
    from ..differential import DifferentialExpression

    n1, n2 = len(X1), len(X2)
    by_donor = donors1 is not None
    info = {"unit": "donors" if by_donor else "cells",
            "n_permutations_requested": int(n_permutations),
            "permutation_seed": seed}

    if by_donor:
        D_all = np.concatenate([np.asarray(donors1, dtype=str), np.asarray(donors2, dtype=str)])
        groups, ainfo = donor_label_assignments(
            np.unique(donors1), np.unique(donors2), n_permutations, seed
        )
        n_d1, n_d2 = len(np.unique(donors1)), len(np.unique(donors2))
        if min(n_d1, n_d2) < MIN_DONORS_PER_CONDITION:
            logger.warning(
                f"Donor-preserving label null with {n_d1} vs {n_d2} donors: only "
                f"{ainfo['n_possible']} distinct relabellings exist. Below "
                f"{MIN_DONORS_PER_CONDITION} donors per condition this null is coarse."
            )
        if len(groups) < n_permutations:
            logger.info(
                f"Label null: {len(groups)} distinct donor relabellings exist "
                f"(fewer than the {n_permutations} requested); using all of them."
            )
        masks = [np.isin(D_all, np.asarray(g, dtype=str)) for g in groups]
        info.update(
            n_possible=int(ainfo["n_possible"]),
            enumerated=bool(ainfo["enumerated"]),
            n_donors_condition1=int(n_d1),
            n_donors_condition2=int(n_d2),
            assignments_condition1=[[str(d) for d in g] for g in groups],
        )
    else:
        masks = []
        for idx in cell_label_assignments(n1, n2, n_permutations, seed):
            m = np.zeros(n1 + n2, dtype=bool)
            m[idx] = True
            masks.append(m)

    X_all = np.vstack([X1, X2])
    E_all = np.vstack([expr1, expr2])
    n_genes = E_all.shape[1]

    if fit_kwargs.get("ls") is None:
        _check_length_scales(
            X_all, n1, masks, fit_kwargs["ls_factor"], fit_kwargs["param_scheme"]
        )

    null = np.empty(len(masks) * n_genes, dtype=float)
    t0 = time.time()
    for k, in1 in enumerate(masks):
        logger.info(
            f"Label null: relabelling {k + 1}/{len(masks)} "
            f"({int(in1.sum()):,} vs {int((~in1).sum()):,} cells)"
        )
        model = DifferentialExpression(**model_kwargs)
        model.fit(
            X_all[in1],
            E_all[in1],
            X_all[~in1],
            E_all[~in1],
            landmarks=landmarks,
            **fit_kwargs,
        )
        res = model.predict(X_predict, compute_mahalanobis=True, progress=progress)
        null[k * n_genes : (k + 1) * n_genes] = np.asarray(
            res["mahalanobis_distances"], dtype=float
        )
        del model, res
    elapsed = time.time() - t0

    info.update(n_permutations=len(masks), n_null=int(null.size), seconds=float(elapsed))
    logger.info(
        f"Label null: {len(masks)} relabellings ({info['unit']}) x {n_genes:,} genes = "
        f"{null.size:,} null distances in {elapsed:.1f} s"
    )
    return null, info
