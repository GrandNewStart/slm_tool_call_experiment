"""Statistical analysis for RQ1/RQ2/RQ3. Fixed before any test-set result was inspected (2026-12-24).

Cases built from the same anchor are correlated (each anchor request is crossed over 6 N x density cells),
so the anchor is the unit of inference everywhere:

- Primary paired comparison (`paired_clustered`): for each model and each arm vs. the reference arm A,
  the mean paired difference in exact match on the same cases, a 95% anchor-cluster bootstrap CI, and a
  p-value from an anchor-level sign-flip randomization test (the clustered analogue of McNemar: under
  H0 the two arms' outcomes are exchangeable within an anchor). Holm correction over all rows.
- `paired_mcnemar`: exact McNemar on case pairs, ignoring clustering. Kept only as a sensitivity check;
  its p-values are anti-conservative.
- Clustered logistic model (`gee_model`): GEE (binomial, exchangeable working correlation, clusters =
  anchor), main effects plus design x factor two-way interactions:
      y ~ arm * (log2 N + density + task + tier) + C(t) + hd_active
  `hd_active` (history-dependent request with T > 1) is in the model because T is assigned per anchor and
  history-dependent items sit only at T > 1, so T alone would absorb their effect.
- N* (RQ2, `crossover_n`): per (model, task) and split arm vs. A, fit empirical-logit lines in log2 N to the
  three N cells, report the slope difference (split - A) with a cluster-bootstrap CI, the direction, the
  crossing point if the split arm overtakes A, and the bootstrap probability of overtaking within the
  tested range.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests


def _keys(by, keys) -> dict:
    return dict(zip(by, keys if isinstance(keys, tuple) else (keys,)))


# ----------------------------------------------------------------------------- paired comparisons

def paired_clustered(df: pd.DataFrame, arms: list[str] | None = None, ref: str = "A", metric: str = "exact_match",
                     by: list[str] = ("model",), n_boot: int = 4000, n_perm: int = 10000,
                     seed: int = 0) -> pd.DataFrame:
    """Each arm vs. `ref` on the same cases: mean difference (arm - ref), anchor-cluster bootstrap CI,
    anchor-level sign-flip randomization p-value, Holm-corrected over all rows."""
    rng = np.random.default_rng(seed)
    rows = []
    for keys, g in df.groupby(list(by)):
        # Episodes are identified by (model, case); include model in the index whenever it is not a
        # grouping key, or a pooled comparison would keep only one model's outcome per case.
        ids = ["anchor"] + (["model"] if "model" in g and "model" not in by else []) + ["case_id"]
        wide = g.pivot_table(index=ids, columns="arm", values=metric, aggfunc="first")
        for arm in arms or sorted(a for a in g["arm"].unique() if a != ref):
            if arm not in wide or ref not in wide or arm == ref:
                continue
            pair = wide[[ref, arm]].dropna().astype(float)
            diff = (pair[arm] - pair[ref]).groupby(level="anchor")
            s, n = diff.sum().to_numpy(), diff.size().to_numpy()   # per-anchor sum of differences, case count
            est = s.sum() / n.sum()
            idx = rng.integers(0, len(s), size=(n_boot, len(s)))
            boot = s[idx].sum(1) / n[idx].sum(1)
            flips = rng.choice([-1.0, 1.0], size=(n_perm, len(s)))
            null = (flips * s).sum(1) / n.sum()
            p = (1 + np.sum(np.abs(null) >= abs(est) - 1e-12)) / (n_perm + 1)
            rows.append({**_keys(by, keys), "arm": arm, "ref": ref, "anchors": len(s), "n_pairs": int(n.sum()),
                         "acc_ref": pair[ref].mean(), "acc_arm": pair[arm].mean(), "diff": est,
                         "ci_low": float(np.percentile(boot, 2.5)), "ci_high": float(np.percentile(boot, 97.5)),
                         "p_value": float(p)})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = multipletests(out["p_value"], method="holm")[1]
    return out


def paired_mcnemar(df: pd.DataFrame, arms: list[str] | None = None, metric: str = "exact_match",
                   by: list[str] = ("model",)) -> pd.DataFrame:
    """Unclustered exact McNemar (sensitivity check only; see module docstring)."""
    rows = []
    arms = arms or sorted(df["arm"].unique())
    for keys, g in df.groupby(list(by)):
        wide = g.pivot_table(index="case_id", columns="arm", values=metric, aggfunc="first")
        for a, b in itertools.combinations(arms, 2):
            if a not in wide or b not in wide:
                continue
            pair = wide[[a, b]].dropna().astype(bool)
            n01 = int((~pair[a] & pair[b]).sum())  # a wrong, b right
            n10 = int((pair[a] & ~pair[b]).sum())
            res = mcnemar([[0, n10], [n01, 0]], exact=True)
            rows.append({**_keys(by, keys), "arm_a": a, "arm_b": b,
                         "n_pairs": len(pair), "acc_a": pair[a].mean(), "acc_b": pair[b].mean(),
                         "a_only": n10, "b_only": n01, "p_value": res.pvalue})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = multipletests(out["p_value"], method="holm")[1]
    return out


# ----------------------------------------------------------------------------- regression

def gee_model(df: pd.DataFrame, reference_arm: str = "A"):
    d = df.copy()
    d["y"] = d["exact_match"].astype(int)
    d["log2n"] = np.log2(d["n"])
    d["hd_active"] = (d["history_dependent"].fillna(False).astype(bool) & (d["t"] > 1)).astype(int)
    factors = ["log2n", "C(density)", "C(task_type)"]
    if "tier" in d and d["tier"].nunique() > 1:
        factors.append("C(tier)")
    formula = f"y ~ C(arm, Treatment('{reference_arm}')) * ({' + '.join(factors)}) + C(t) + hd_active"
    model = smf.gee(formula, groups="anchor", data=d, family=sm.families.Binomial(),
                    cov_struct=sm.cov_struct.Exchangeable())
    # The default 60 iterations stop short on the development data; 300 converges without warnings.
    # Callers should still check for an IterationLimitWarning and, if one appears, report it.
    return model.fit(maxiter=300)


# ----------------------------------------------------------------------------- N* crossover

def _logit_line(k: np.ndarray, m: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """Weighted least-squares line through the empirical logits of the N cells (0.5 continuity correction,
    so cells at 0% or 100% do not cause separation). k, m: correct and total per cell; x: log2 N per cell.
    Returns (intercept, slope) in log2 N."""
    keep = m > 0
    k, m, x = k[keep], m[keep], x[keep]
    if len(x) < 2:
        return float("nan"), float("nan")
    p = (k + 0.5) / (m + 1.0)
    y = np.log(p / (1 - p))
    w = (m + 1.0) * p * (1 - p)
    xm, ym = np.average(x, weights=w), np.average(y, weights=w)
    slope = np.sum(w * (x - xm) * (y - ym)) / np.sum(w * (x - xm) ** 2)
    return float(ym - slope * xm), float(slope)


def _cross(ref_km, split_km, x, lo: float, hi: float) -> tuple[float, float, bool]:
    """(slope difference split - ref, crossing N or nan, split overtakes ref within [lo, hi])."""
    a0, a1 = _logit_line(*ref_km, x)
    b0, b1 = _logit_line(*split_km, x)
    d_slope, d_int = b1 - a1, b0 - a0
    if not np.isfinite(d_slope) or abs(d_slope) < 1e-9:
        return d_slope, float("nan"), False
    z = -d_int / d_slope
    n_star = float(2.0 ** z) if abs(z) < 60 else float("nan")
    # Overtaking means split is behind at the low end of the range and ahead at the high end.
    gap_lo, gap_hi = d_int + d_slope * math.log2(lo), d_int + d_slope * math.log2(hi)
    return d_slope, n_star, bool(gap_lo < 0 <= gap_hi)


def _anchor_counts(g: pd.DataFrame, anchors: list, ns: list) -> tuple[np.ndarray, np.ndarray]:
    """Per-anchor correct (k) and total (m) counts, shape (anchors, N cells)."""
    t = g.groupby(["anchor", "n"])["exact_match"].agg(["sum", "count"])
    k = t["sum"].unstack("n").reindex(index=anchors, columns=ns).fillna(0).to_numpy(float)
    m = t["count"].unstack("n").reindex(index=anchors, columns=ns).fillna(0).to_numpy(float)
    return k, m


def crossover_n(df: pd.DataFrame, split_arm: str = "B", ref_arm: str = "A", by: list[str] = ("model", "task_type"),
                n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ns = sorted(df["n"].unique())
    x = np.log2(np.array(ns, float))
    lo, hi = float(ns[0]), float(ns[-1])
    rows = []
    for keys, g in df[df["arm"].isin([split_arm, ref_arm])].groupby(list(by)):
        ref, split = g[g["arm"] == ref_arm], g[g["arm"] == split_arm]
        if ref.empty or split.empty:
            continue
        anchors = sorted(set(ref["anchor"]) & set(split["anchor"]))
        rk, rm = _anchor_counts(ref, anchors, ns)
        sk, sm_ = _anchor_counts(split, anchors, ns)
        d_slope, n_star, overtakes = _cross((rk.sum(0), rm.sum(0)), (sk.sum(0), sm_.sum(0)), x, lo, hi)
        slopes, over = [], 0
        for _ in range(n_boot):
            pick = rng.integers(0, len(anchors), size=len(anchors))
            bs, _, bo = _cross((rk[pick].sum(0), rm[pick].sum(0)), (sk[pick].sum(0), sm_[pick].sum(0)), x, lo, hi)
            slopes.append(bs)
            over += bo
        slopes = np.array([v for v in slopes if np.isfinite(v)])
        rows.append({**_keys(by, keys), "split_arm": split_arm, "ref_arm": ref_arm,
                     "em_ref": ref["exact_match"].mean(), "em_split": split["exact_match"].mean(),
                     "d_slope": d_slope,
                     "d_slope_ci_low": float(np.percentile(slopes, 2.5)) if len(slopes) else float("nan"),
                     "d_slope_ci_high": float(np.percentile(slopes, 97.5)) if len(slopes) else float("nan"),
                     "direction": "split gains with N" if d_slope > 0 else "split loses with N",
                     "n_star": n_star if overtakes else float("nan"),
                     "overtakes_in_range": overtakes,
                     "p_overtake_in_range": over / n_boot})
    return pd.DataFrame(rows)
