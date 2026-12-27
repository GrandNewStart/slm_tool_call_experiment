"""Paper figures (PDF) and LaTeX tables from scored episodes.

Usage: uv run python -m slmtools.analysis.figures results/scored_episodes.csv --out paper_assets
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from slmtools.analysis.breakdowns import arg_repair_breakdown, lure_breakdown, position_breakdown  # noqa: E402
from slmtools.analysis.stats import crossover_n, paired_clustered, paired_mcnemar  # noqa: E402
from slmtools.eval_harness import aggregate  # noqa: E402

# Fixed arm order and colors so every figure reads the same way.
# Test-set arms first; C_k0 / C_k2_v0 appear only in development runs.
ARMS = ["A", "B", "C_k2", "B_v0", "B_hist", "C_hist", "B_oracle", "C_oracle", "C_k0", "C_k2_v0"]
MAIN_ARMS = ["A", "B", "C_k2"]          # the three designs (RQ1/RQ2 figures)
SPLIT_ARMS = ["B", "C_k2"]
LABELS = {"A": "A: Monolithic", "B": "B: Stateless full", "C_k2": "C: Lazy (k=2)", "B_v0": "B, v0 prompt",
          "B_hist": "B + history", "C_hist": "C + history", "B_oracle": "B, oracle router", "C_oracle": "C, oracle router",
          "C_k0": "C: Lazy (k=0)", "C_k2_v0": "C, v0 prompt"}
COLORS = {"A": "#4C566A", "B": "#2E6FBA", "C_k2": "#B5462F", "B_v0": "#7FA7D9", "B_hist": "#2E8B57", "C_hist": "#C77DBA",
          "B_oracle": "#1B3F73", "C_oracle": "#7A2A1E", "C_k0": "#D08A2E", "C_k2_v0": "#E3A07F"}
TASKS = ["single", "near_miss", "arg_repair", "abstention"]


def fig_em_vs_n_by_task(df: pd.DataFrame, out: Path) -> None:
    """RQ2: exact match vs. N for the three designs, one row per model, one column per task type."""
    agg = aggregate(df[df["arm"].isin(MAIN_ARMS)], ["model", "task_type", "arm", "n"])
    models = sorted(agg["model"].unique())
    tasks = [t for t in TASKS if t in set(agg["task_type"])]
    fig, axes = plt.subplots(len(models), len(tasks), figsize=(1.9 * len(tasks), 1.6 * len(models)),
                             sharex=True, sharey=True, squeeze=False)
    for i, m in enumerate(models):
        for j, t in enumerate(tasks):
            ax = axes[i][j]
            for arm in MAIN_ARMS:
                s = agg[(agg.model == m) & (agg.task_type == t) & (agg.arm == arm)].sort_values("n")
                if len(s):
                    ax.plot(s["n"], s["exact_match"], marker="o", ms=2.5, lw=1.3, color=COLORS[arm], label=LABELS[arm])
            ax.set_xscale("log", base=2)
            ax.set_xticks([10, 25, 50], ["10", "25", "50"])
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.3, lw=0.5)
            ax.tick_params(labelsize=6)
            if i == 0:
                ax.set_title(t, fontsize=7)
            if j == 0:
                ax.set_ylabel(m, fontsize=6)
    axes[0][0].legend(fontsize=5, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_em_vs_n_by_task.pdf")
    plt.close(fig)


def fig_em_vs_n(df: pd.DataFrame, out: Path) -> None:
    agg = aggregate(df[df["arm"].isin(MAIN_ARMS)], ["model", "density", "arm", "n"])
    models, dens = sorted(agg["model"].unique()), ["low", "high"]
    fig, axes = plt.subplots(len(models), 2, figsize=(7, 2.4 * len(models)), sharex=True, sharey=True, squeeze=False)
    for i, m in enumerate(models):
        for j, d in enumerate(dens):
            ax = axes[i][j]
            for arm in MAIN_ARMS:
                s = agg[(agg.model == m) & (agg.density == d) & (agg.arm == arm)].sort_values("n")
                if len(s):
                    ax.plot(s["n"], s["exact_match"], marker="o", ms=3, lw=1.5, color=COLORS[arm], label=LABELS[arm])
            ax.set_xscale("log", base=2)
            ax.set_xticks([10, 25, 50], ["10", "25", "50"])
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.3, lw=0.5)
            ax.set_title(f"{m} · {d} density", fontsize=8)
            if j == 0:
                ax.set_ylabel("Exact match")
            if i == len(models) - 1:
                ax.set_xlabel("Tool count N")
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_em_vs_n.pdf")
    plt.close(fig)


def fig_pareto(df: pd.DataFrame, out: Path) -> None:
    agg = aggregate(df, ["model", "arm"])
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    for arm in [a for a in ARMS if a in set(agg["arm"])]:
        s = agg[agg.arm == arm]
        ax.scatter(s["latency_p95_ms"], s["exact_match"], s=12 + s["prompt_tokens_mean"] / 200, color=COLORS[arm],
                   label=LABELS[arm], alpha=0.85)
    ax.set_xlabel("p95 end-to-end latency (ms)")
    ax.set_ylabel("Exact match")
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_pareto.pdf")
    plt.close(fig)


def tables(df: pd.DataFrame, out: Path) -> None:
    cols = ["exact_match", "tool_selection_acc", "schema_compliance", "wrong_tool", "arg_value_mismatch",
            "false_positive_call", "false_negative_call", "latency_p50_ms", "latency_p95_ms", "prompt_tokens_mean"]
    summary = aggregate(df, ["model", "arm"])
    summary[["model", "arm"] + cols].to_latex(out / "tab_main.tex", index=False, float_format="%.3f")
    deltas = [c for c in ("cross_tool_recovery_rate", "repair_rate", "harmful_override_rate",
                          "abstention_recovery_rate", "induced_false_positive_rate", "skip_mode_exact_match")
              if c in summary]
    summary[summary.arm != "A"][["model", "arm"] + deltas].to_latex(out / "tab_router_validator.tex", index=False,
                                                                    float_format="%.3f")
    # Primary inference: anchor-clustered; unclustered McNemar only as a sensitivity check.
    paired = paired_clustered(df)
    paired.to_latex(out / "tab_paired.tex", index=False, float_format="%.3f")
    paired.to_csv(out / "tab_paired.csv", index=False)
    paired_mcnemar(df).to_csv(out / "tab_mcnemar_unclustered.csv", index=False)
    cross = [crossover_n(df, split_arm=a) for a in SPLIT_ARMS if a in set(df["arm"]) and "A" in set(df["arm"])]
    if cross:
        cross = pd.concat(cross)
        cross.to_latex(out / "tab_crossover.tex", index=False, float_format="%.2f")
        cross.to_csv(out / "tab_crossover.csv", index=False)
    arg_repair_breakdown(df).to_csv(out / "tab_arg_repair_breakdown.csv", index=False)
    if "anchor_pos" in df:
        position_breakdown(df).to_csv(out / "tab_position.csv", index=False)
    lure = lure_breakdown(df)
    if len(lure):
        lure.to_csv(out / "tab_lure.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scored", type=Path)
    ap.add_argument("--out", type=Path, default=Path("paper_assets"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.scored)
    fig_em_vs_n(df, args.out)
    fig_em_vs_n_by_task(df, args.out)
    fig_pareto(df, args.out)
    tables(df, args.out)
    print(f"wrote figures and tables to {args.out}")


if __name__ == "__main__":
    main()
