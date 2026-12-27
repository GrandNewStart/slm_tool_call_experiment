"""Figure 2 of the KCSE paper: exact match vs. N per task type, A/B/C, all models pooled (corrected test set).

Usage: uv run python scripts/make_paper_figure.py [results/test_scored/scored_episodes.csv]
Writes paper_assets/kcse/fig_em_n.pdf. Korean labels use Gulim (from Microsoft Word on macOS) if present.
"""
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GULIM = Path("/Applications/Microsoft Word.app/Contents/Resources/DFonts/gulim.ttc")
TASKS = [("single", "단일"), ("near_miss", "근접 오답"), ("arg_repair", "인자 교정"), ("abstention", "기권")]
STYLE = {"A": ("#4C566A", "o", "A"), "B": ("#2E6FBA", "s", "B"), "C_k2": ("#B5462F", "^", "C")}


def main() -> None:
    scored = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/test_scored/scored_episodes.csv"
    if GULIM.exists():
        fm.fontManager.addfont(str(GULIM))
        plt.rcParams["font.family"] = fm.FontProperties(fname=str(GULIM)).get_name()
    plt.rcParams.update({"font.size": 7, "axes.unicode_minus": False, "pdf.fonttype": 42})
    c = pd.read_csv(scored, low_memory=False)
    g = c[c.arm.isin(STYLE)].groupby(["task_type", "arm", "n"]).exact_match.mean().reset_index()
    fig, axes = plt.subplots(1, 4, figsize=(3.45, 1.45), sharey=True)
    for ax, (task, label) in zip(axes, TASKS):
        for arm, (color, marker, name) in STYLE.items():
            s = g[(g.task_type == task) & (g.arm == arm)].sort_values("n")
            ax.plot(s.n, s.exact_match, color=color, marker=marker, ms=2.5, lw=1, label=name)
        ax.set_xscale("log", base=2)
        ax.set_xticks([10, 25, 50], ["10", "25", "50"])
        ax.minorticks_off()
        ax.set_title(label, fontsize=7, pad=2)
        ax.set_ylim(0.4, 1.0)
        ax.grid(alpha=0.3, lw=0.4)
        ax.tick_params(labelsize=6, length=2, pad=1)
    axes[0].set_ylabel("완전 일치", fontsize=7)
    fig.text(0.55, 0.01, "도구 수 N", ha="center", fontsize=7)
    axes[3].legend(fontsize=6, frameon=False, loc="lower left", handlelength=1.2, borderpad=0.1)
    fig.subplots_adjust(left=0.12, right=0.99, bottom=0.2, top=0.88, wspace=0.12)
    out = ROOT / "paper_assets/kcse/fig_em_n.pdf"
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
