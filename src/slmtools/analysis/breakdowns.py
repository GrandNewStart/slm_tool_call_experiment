"""Pre-specified breakdowns for RQ3 (fixed 2026-12-24, before test results were inspected).

- `arg_repair_breakdown`: argument-repair cases split by whether a needed value is only in history
  (`hd_active` = history_dependent and T > 1) and by T == 1 vs. T > 1. At T == 1 the stateless validator
  and B_hist see the same information, so any gap to A there cannot come from missing history. For split
  arms the final outcome is decomposed by the router draft:
    override       router draft exactly right, final wrong (the validator broke it, e.g. re-applied a
                   relative change the router had already applied: "double derivation");
    failed_repair  router draft wrong, final wrong;
    repaired       router draft wrong, final right.
- `lure_breakdown`: abstention cases where the router abstained. How often the lure (the anchor tool) is
  among the validator's candidates (C retrieves the BM25 top 3; B always sees every schema) and how often
  the final answer calls it (induced false positive on the lure).
- `position_breakdown`: lost-in-the-middle check. The anchor tool's position in the shown tool list is
  randomized by the seeded shuffle, so exact match can be compared across thirds of the list (start /
  middle / end) without confounding. Pre-specified statistic: for each arm and N, exact match in the
  middle third minus exact match in the outer thirds, with a 95% anchor-cluster bootstrap CI. The
  dilution argument predicts a negative value for A that grows with N.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def arg_repair_breakdown(df: pd.DataFrame, by: list[str] = ("model", "arm")) -> pd.DataFrame:
    d = df[df["task_type"] == "arg_repair"].copy()
    d["hd_active"] = d["history_dependent"].fillna(False).astype(bool) & (d["t"] > 1)
    d["t_group"] = d["t"].map(lambda t: "T=1" if t == 1 else "T>1")
    em = d["exact_match"].astype(bool)
    if "router_exact" in d:
        r = d["router_exact"]
        has_router = r.notna()
        rx = r.fillna(False).astype(bool)
        d["override"] = (has_router & rx & ~em).where(has_router)
        d["failed_repair"] = (has_router & ~rx & ~em).where(has_router)
        d["repaired"] = (has_router & ~rx & em).where(has_router)
    keys = list(by) + ["hd_active", "t_group"]
    agg = {"episodes": ("exact_match", "size"), "exact_match": ("exact_match", "mean")}
    for c in ("router_exact", "override", "failed_repair", "repaired"):
        if c in d:
            agg[c] = (c, "mean")
    return d.groupby(keys, dropna=False).agg(**agg).reset_index()


def lure_breakdown(df: pd.DataFrame, by: list[str] = ("model", "arm")) -> pd.DataFrame:
    d = df[(df["task_type"] == "abstention") & df["router_abstained"].fillna(False).astype(bool)].copy()
    if d.empty:
        return pd.DataFrame()
    d["lure_in_candidates"] = d["lure_in_candidates"].astype("float")
    return (d.groupby(list(by))
            .agg(episodes=("exact_match", "size"),
                 lure_in_candidates=("lure_in_candidates", "mean"),
                 induced_false_positive=("is_call", "mean"),
                 called_lure=("called_lure", "mean"))
            .reset_index())


def _third(pos: float) -> str:
    return "start" if pos < 1 / 3 else ("middle" if pos <= 2 / 3 else "end")


def position_breakdown(df: pd.DataFrame, by: list[str] = ("arm", "n"), n_boot: int = 4000,
                       seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = df[df["anchor_pos"].notna()].copy()
    d["third"] = d["anchor_pos"].map(_third)
    d["mid"] = d["third"] == "middle"
    d["em"] = d["exact_match"].astype(float)
    rows = []
    for keys, g in d.groupby(list(by)):
        # Per-anchor sums so the bootstrap resamples anchors, not cases.
        a = g.groupby(["anchor", "mid"])["em"].agg(["sum", "count"]).unstack("mid", fill_value=0)
        ks_m, ns_m = a[("sum", True)].to_numpy(), a[("count", True)].to_numpy()
        ks_o, ns_o = a[("sum", False)].to_numpy(), a[("count", False)].to_numpy()
        if ns_m.sum() == 0 or ns_o.sum() == 0:
            continue
        est = ks_m.sum() / ns_m.sum() - ks_o.sum() / ns_o.sum()
        idx = rng.integers(0, len(a), size=(n_boot, len(a)))
        with np.errstate(invalid="ignore", divide="ignore"):
            boot = ks_m[idx].sum(1) / ns_m[idx].sum(1) - ks_o[idx].sum(1) / ns_o[idx].sum(1)
        boot = boot[np.isfinite(boot)]
        thirds = g.groupby("third")["em"].mean()
        rows.append({**dict(zip(by, keys if isinstance(keys, tuple) else (keys,))),
                     "episodes": len(g), "em_start": thirds.get("start"), "em_middle": thirds.get("middle"),
                     "em_end": thirds.get("end"), "middle_minus_outer": est,
                     "ci_low": float(np.percentile(boot, 2.5)), "ci_high": float(np.percentile(boot, 97.5))})
    return pd.DataFrame(rows)
