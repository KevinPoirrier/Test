"""Illustrative falsifiability sweep for the experimental target T = 6.552.

This script is a small, self-contained re-implementation. It is not the
author's original experiment. Its table is whatever this protocol produces
on this machine, and those numbers may differ from the author's report.

Question
--------
Is a single target, T = 6.552, privileged as the regularization setting of
a small MLP, on two public scikit-learn datasets?

Mapping
-------
The author's summary says T was mapped to a regularization strength. It does
not give the formula. This demo uses one explicit choice::

    alpha = exp(-T)

``alpha`` is the L2 penalty of ``sklearn.neural_network.MLPClassifier``.
Larger T is a weaker penalty. At T = 0, alpha = 1. At T = 6.552, alpha is
about 0.001427.

The L_n schedule in ``lphi.py`` is a design sequence toward 6.552. It is
printed for context. It is not the grid this sweep evaluates, and ``govern``
is not used to choose alpha.

Protocol
--------
* Datasets: ``load_digits`` and ``load_breast_cancer``.
* Grid: 0, 2, 4, 6, 6.552, 7, 8. Seeds: 0 through 9.
* Each seed draws one stratified train/test split. Every T is fit on that
  same split, so seed-wise log-loss differences are paired.
* Features are standardized with ``StandardScaler`` fit on the training
  split only.
* Score: test log-loss (natural logarithm), then the mean over seeds.
* Comparison: two-sided exact sign-flip test of the paired differences
  between T = 6.552 and each other grid point. Holm (1979) adjusts those
  p-values within the dataset. The best T is the lowest mean log-loss
  (first grid index breaks a tie). The p-value reported for that T is its
  Holm-adjusted p-value inside this family, because the best T is chosen
  after seeing the whole grid.
"""

from __future__ import annotations

import os

# Ask native libraries for one thread before NumPy is imported, so a repeat
# run on the same build is less sensitive to thread scheduling.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import math
import platform
import time
import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from lphi import L_PHI, govern, l_n

# Pre-specified illustrative protocol. These knobs are part of the demo,
# not a claim about the author's original settings.
HYPOTHESIS_T: float = L_PHI
T_GRID: tuple[float, ...] = (0.0, 2.0, 4.0, 6.0, 6.552, 7.0, 8.0)
SEEDS: tuple[int, ...] = tuple(range(10))
SIGNIFICANCE_LEVEL: float = 0.05
SOLVER: str = "lbfgs"


@dataclass(frozen=True)
class Task:
    """One dataset and the MLP budget used for it."""

    name: str
    hidden_layer_sizes: tuple[int, ...]
    train_size: int
    max_iter: int
    note: str


TASKS: tuple[Task, ...] = (
    Task(
        name="digits",
        hidden_layer_sizes=(32,),
        train_size=800,
        max_iter=50,
        note=(
            "load_digits, 8x8 images. Stratified training draw of 800 rows "
            "per seed; the complement is the test set. "
            "MLPClassifier hidden_layer_sizes=(32,), solver='lbfgs'."
        ),
    ),
    Task(
        name="breast_cancer",
        hidden_layer_sizes=(30, 16),
        train_size=100,
        max_iter=500,
        note=(
            "load_breast_cancer. Stratified training draw of 100 rows per "
            "seed, the training-set size in the author's report. Hidden "
            "widths (30, 16) echo the reported 30-16-2 MLP. The solver, "
            "iteration cap, seed count, T grid, and alpha = exp(-T) mapping "
            "belong to this illustrative script."
        ),
    ),
)


def alpha_from_t(t: float) -> float:
    """Map a candidate target T to an MLP L2 penalty: ``alpha = exp(-T)``."""
    return float(math.exp(-float(t)))


def paired_signflip_pvalue(differences: np.ndarray) -> float:
    """Two-sided exact sign-flip p-value for the mean of paired differences.

    Under the null, each paired difference is symmetric about zero, so every
    assignment of signs is equally likely. The statistic is the absolute sum
    of the signed differences. With ``n <= 16`` all ``2**n`` assignments are
    enumerated. The observed assignment is included, so the p-value is at
    least ``2**(1-n)`` unless every difference is zero, in which case it is 1.
    """
    diffs = np.asarray(differences, dtype=float)
    if diffs.ndim != 1 or diffs.size == 0:
        raise ValueError("differences must be a non-empty 1-d array")
    if not np.all(np.isfinite(diffs)):
        raise ValueError("differences must be finite")
    n = int(diffs.size)
    if n > 16:
        raise ValueError("exact sign-flip enumeration supports at most 16 pairs")
    bits = (np.arange(1 << n)[:, None] >> np.arange(n)[None, :]) & 1
    signs = 1.0 - 2.0 * bits.astype(float)
    stats = np.abs(signs @ diffs)
    # Index 0 is the all-positive assignment, i.e. the observed differences.
    observed = float(stats[0])
    tolerance = 1e-9 * max(1.0, observed)
    return float(np.mean(stats >= observed - tolerance))


def holm_adjust(p_values: list[float] | tuple[float, ...]) -> list[float]:
    """Return Holm-Bonferroni adjusted p-values, in the input order.

    For p-values sorted so that ``p_(1) <= ... <= p_(m)``, the adjusted
    values are::

        p_tilde_(k) = min(1, max_{j <= k} (m - j + 1) * p_(j))

    See Holm, S. (1979), Scandinavian Journal of Statistics, 6(2), 65-70.
    """
    values = [float(p) for p in p_values]
    for p in values:
        if not math.isfinite(p) or not 0.0 <= p <= 1.0:
            raise ValueError("p-values must be finite and in [0, 1]")
    m = len(values)
    order = sorted(range(m), key=lambda i: (values[i], i))
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        scaled = min(1.0, (m - rank) * values[idx])
        running = max(running, scaled)
        adjusted[idx] = running
    return adjusted


def summarize_losses(
    losses: np.ndarray,
    t_grid: tuple[float, ...] = T_GRID,
    reference: float = HYPOTHESIS_T,
) -> dict:
    """Summarize a ``(n_seeds, n_T)`` log-loss matrix.

    ``reference`` must occur in ``t_grid``. The best T is the lowest mean
    (the earliest grid index wins a tie). Raw and Holm p-values compare the
    reference column with each other column. The Holm family is exactly
    those comparisons.
    """
    table = np.asarray(losses, dtype=float)
    if table.ndim != 2:
        raise ValueError("losses must have shape (n_seeds, n_T)")
    if table.shape[1] != len(t_grid):
        raise ValueError("losses columns must match t_grid")
    if table.shape[0] < 1 or not np.all(np.isfinite(table)):
        raise ValueError("losses must contain at least one finite row")
    try:
        ref_i = t_grid.index(reference)
    except ValueError as exc:
        raise ValueError("reference T is not in t_grid") from exc

    means = table.mean(axis=0)
    if table.shape[0] > 1:
        stds = table.std(axis=0, ddof=1)
    else:
        stds = np.zeros(table.shape[1], dtype=float)
    best_i = int(np.argmin(means))

    raw: list[float | None] = [None] * len(t_grid)
    other_p: list[float] = []
    other_idx: list[int] = []
    for j in range(len(t_grid)):
        if j == ref_i:
            continue
        p_value = paired_signflip_pvalue(table[:, ref_i] - table[:, j])
        raw[j] = p_value
        other_p.append(p_value)
        other_idx.append(j)
    holm_values = holm_adjust(other_p)
    holm: list[float | None] = [None] * len(t_grid)
    for j, p_adj in zip(other_idx, holm_values):
        holm[j] = p_adj

    deltas = table[:, ref_i] - table[:, best_i]
    return {
        "means": means,
        "stds": stds,
        "best_index": best_i,
        "best_t": float(t_grid[best_i]),
        "reference_index": ref_i,
        "raw_p": raw,
        "holm_p": holm,
        "deltas_vs_best": deltas,
        "mean_delta_vs_best": float(deltas.mean()),
    }


def _load_task(task: Task) -> tuple[np.ndarray, np.ndarray]:
    if task.name == "digits":
        bunch = load_digits()
    elif task.name == "breast_cancer":
        bunch = load_breast_cancer()
    else:
        raise KeyError(task.name)
    return np.asarray(bunch.data, dtype=float), np.asarray(bunch.target)


def evaluate_task(task: Task, seeds: tuple[int, ...] = SEEDS) -> dict:
    """Fit the T grid on ``task`` and return losses plus fit metadata."""
    x_all, y_all = _load_task(task)
    n_samples = int(y_all.shape[0])
    if not 1 <= task.train_size < n_samples:
        raise ValueError(f"{task.name}: train_size must leave a non-empty test set")
    n_classes = int(np.unique(y_all).size)
    losses = np.empty((len(seeds), len(T_GRID)), dtype=float)
    n_capped_by_t = np.zeros(len(T_GRID), dtype=int)
    n_fits = 0
    for row, seed in enumerate(seeds):
        x_train, x_test, y_train, y_test = train_test_split(
            x_all,
            y_all,
            train_size=task.train_size,
            stratify=y_all,
            random_state=seed,
        )
        if np.unique(y_train).size < n_classes:
            raise RuntimeError(f"{task.name} seed {seed} dropped a class from training")
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train)
        x_test = scaler.transform(x_test)
        for col, t_value in enumerate(T_GRID):
            clf = MLPClassifier(
                hidden_layer_sizes=task.hidden_layer_sizes,
                activation="relu",
                solver=SOLVER,
                alpha=alpha_from_t(t_value),
                max_iter=task.max_iter,
                tol=1e-4,
                random_state=seed,
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                clf.fit(x_train, y_train)
            n_fits += 1
            if any(issubclass(item.category, ConvergenceWarning) for item in caught):
                n_capped_by_t[col] += 1
            probabilities = clf.predict_proba(x_test)
            losses[row, col] = log_loss(y_test, probabilities, labels=clf.classes_)
    return {
        "task": task,
        "n_samples": n_samples,
        "n_features": int(x_all.shape[1]),
        "n_classes": n_classes,
        "n_test": n_samples - task.train_size,
        "losses": losses,
        "n_fits": n_fits,
        "n_capped_by_t": n_capped_by_t,
        "summary": summarize_losses(losses),
    }


def _fmt_p(p_value: float | None) -> str:
    if p_value is None:
        return "--"
    return f"{p_value:.6f}"


def _with_cap_note(text: str, n_capped_at_best: int, n_seeds: int) -> str:
    if not n_capped_at_best:
        return text
    return text + (
        f" {n_capped_at_best}/{n_seeds} fits at this best T stopped at "
        "max_iter, so that mean is not a fully converged value."
    )


def _decision(summary: dict, n_capped_at_best: int, n_seeds: int) -> str:
    best_t = summary["best_t"]
    mean_delta = summary["mean_delta_vs_best"]
    if summary["best_index"] == summary["reference_index"]:
        return _with_cap_note(
            (
                "T = 6.552 has the lowest mean test log-loss on this grid "
                f"(tie-break: earliest grid index). Mean delta against itself is "
                f"{mean_delta:+.6f}. That is a description of this grid, not a "
                "confirmation that 6.552 is a universal constant."
            ),
            n_capped_at_best,
            n_seeds,
        )
    holm_p = summary["holm_p"][summary["best_index"]]
    assert holm_p is not None
    if mean_delta < -1e-12:
        raise RuntimeError("best T does not have the lowest mean log-loss")
    endpoint = best_t in (T_GRID[0], T_GRID[-1])
    edge = (
        " The best T is an endpoint of the grid, so the sweep does not locate "
        "an interior optimum."
        if endpoint
        else ""
    )
    if holm_p < SIGNIFICANCE_LEVEL:
        outcome = (
            f"At level {SIGNIFICANCE_LEVEL}, the Holm-adjusted sign-flip test "
            f"rejects equal mean test log-loss: on these runs T = 6.552 is "
            f"worse than T = {best_t:.3f} (mean delta {mean_delta:+.6f}, "
            f"Holm p = {holm_p:.6f})."
        )
    else:
        outcome = (
            f"At level {SIGNIFICANCE_LEVEL}, the Holm-adjusted sign-flip test "
            f"does not reject equal mean test log-loss between T = 6.552 and "
            f"T = {best_t:.3f} (mean delta {mean_delta:+.6f}, "
            f"Holm p = {holm_p:.6f}). A non-rejection is inconclusive."
        )
    return _with_cap_note(outcome + edge, n_capped_at_best, n_seeds)


def render_report(results: list[dict], elapsed_s: float) -> str:
    """Render the human-readable report for a finished sweep."""
    import sklearn

    lines: list[str] = []
    add = lines.append
    add("QIANet falsifiability demo — illustrative re-implementation")
    add("This is NOT the original private experiment. Numbers below are")
    add("produced by this script and may differ from the author's report.")
    add("T = 6.552 is an experimental target under test, not an established constant.")
    add("")
    add("Environment")
    add(f"  Python {platform.python_version()}")
    add(f"  numpy {np.__version__}")
    add(f"  scikit-learn {sklearn.__version__}")
    add("")
    add("Governor schedule (context only; this is not the sweep)")
    add("  L_n = 6.552 * (1 - 0.9^n)")
    for n in (0, 1, 5, 10, 20, 50):
        add(f"  n={n:3d}   L_n={l_n(n):.6f}")
    add(
        "  govern(0, target=6.552, rate=0.1) = "
        f"{govern(0.0):.6f}   (one steer; not a prediction)"
    )
    add("")
    add("Sweep protocol")
    add("  alpha = exp(-T)     larger T -> weaker MLP L2 penalty")
    add(f"  T grid = {', '.join(f'{t:.3f}' for t in T_GRID)}")
    add(f"  seeds = {', '.join(str(s) for s in SEEDS)}")
    add(f"  solver = {SOLVER}, activation = relu, tol = 1e-4")
    add("  score = mean test log-loss (natural log), features standardized on the train split")
    add("  test = two-sided exact sign-flip on paired seed-wise differences")
    add("  Holm family, within each dataset: T = 6.552 against each other grid point")
    add("  positive delta => T = 6.552 has higher (worse) log-loss than the compared T")
    add(f"  with {len(SEEDS)} seeds, an exact sign-flip p-value is a multiple of 1/{1 << len(SEEDS)}")
    add("")

    headers = ("T", "alpha", "mean_log_loss", "std", "delta", "raw_p", "holm_p")
    for result in results:
        task: Task = result["task"]
        summary = result["summary"]
        ref_mean = float(summary["means"][summary["reference_index"]])
        add(f"Dataset: {task.name}")
        add(f"  {task.note}")
        add(
            f"  n_samples={result['n_samples']}  n_features={result['n_features']}  "
            f"n_classes={result['n_classes']}  n_train={task.train_size}  "
            f"n_test={result['n_test']}  max_iter={task.max_iter}"
        )
        capped = result["n_capped_by_t"]
        cap_by_t = ", ".join(
            f"{t_value:.3f}:{int(count)}" for t_value, count in zip(T_GRID, capped)
        )
        add(
            f"  fits hitting max_iter by T: {cap_by_t}  "
            f"(total {int(capped.sum())}/{result['n_fits']})"
        )
        rows: list[tuple[str, ...]] = []
        for j, t_value in enumerate(T_GRID):
            rows.append(
                (
                    f"{t_value:.3f}",
                    f"{alpha_from_t(t_value):.6f}",
                    f"{summary['means'][j]:.6f}",
                    f"{summary['stds'][j]:.6f}",
                    f"{ref_mean - float(summary['means'][j]):+.6f}",
                    _fmt_p(summary["raw_p"][j]),
                    _fmt_p(summary["holm_p"][j]),
                )
            )
        add(_format_table(headers, rows))
        deltas = summary["deltas_vs_best"]
        delta_text = ", ".join(f"{d:+.4f}" for d in deltas)
        add(
            f"  best T = {summary['best_t']:.3f}   "
            f"mean delta log-loss (6.552 - best) = {summary['mean_delta_vs_best']:+.6f}"
        )
        add(f"  per-seed delta (6.552 - best): {delta_text}")
        add(
            "  "
            + _decision(
                summary,
                int(capped[summary["best_index"]]),
                len(SEEDS),
            )
        )
        add("")

    add(
        "Reading the table: delta = mean log-loss at T = 6.552 minus the row's "
        "mean. Positive delta means 6.552 is worse. raw_p and holm_p are "
        "two-sided tests of that paired difference. The reference row has no p-value."
    )
    add(
        "This run does not establish a universal constant, and it does not "
        "replace the author's reported experiment. Keep the table, including "
        "a null or a negative result."
    )
    add(f"Elapsed: {elapsed_s:.1f} s")
    return "\n".join(lines)


def _format_table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    body = [headers, *rows]
    widths = [max(len(row[col]) for row in body) for col in range(len(headers))]
    lines = []
    for index, row in enumerate(body):
        cells = []
        for col, (cell, width) in enumerate(zip(row, widths)):
            cells.append(cell.ljust(width) if col == 0 else cell.rjust(width))
        lines.append("  " + "  ".join(cells))
        if index == 0:
            lines.append("  " + "  ".join("-" * width for width in widths))
    return "\n".join(lines)


def main() -> None:
    if HYPOTHESIS_T not in T_GRID:
        raise RuntimeError("the hypothesis T must sit on the sweep grid")
    if not 1 <= len(SEEDS) <= 16:
        raise RuntimeError("seed count must be in 1..16 for the exact sign-flip test")
    started = time.perf_counter()
    results = [evaluate_task(task) for task in TASKS]
    report = render_report(results, time.perf_counter() - started)
    print(report)


if __name__ == "__main__":
    main()
