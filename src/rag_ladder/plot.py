"""Chart of one or more runs: `python -m rag_ladder.plot out.png results/a results/b`."""

from __future__ import annotations

import json
import random
import statistics as st
import sys
from pathlib import Path

from rag_ladder.evaluate import SYSTEMS, Row, is_refusal, load_rows

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
STYLES = (("#257de0", "o"), ("#d9730d", "D"))  # one per run; the shape repeats the color


def interval(values: list[float]) -> tuple[float, float, float]:
    """Mean and its 95% bootstrap interval."""
    rng = random.Random(0)
    boot = sorted(st.mean(rng.choices(values, k=len(values))) for _ in range(4000))
    return st.mean(values), boot[100], boot[3899]


def facts(rows: list[Row]) -> list[float]:
    return [r["fact_recall"] for r in rows if r["fact_recall"] is not None]


def correct(rows: list[Row]) -> list[float]:
    return [float(r["correct"]) for r in rows]


def refused(rows: list[Row]) -> list[float]:
    return [float(is_refusal(r["answer"])) for r in rows if not is_refusal(r["gold"])]


PANELS = (
    ("Gold facts found, %", facts),
    ("Correct answers, %", correct),
    ("Refused, answer exists, %", refused),
)


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out, folders = Path(sys.argv[1]), [Path(a) for a in sys.argv[2:]]
    if not 1 <= len(folders) <= len(STYLES):
        sys.exit(f"usage: python -m rag_ladder.plot out.png RUN [RUN], up to {len(STYLES)} runs")
    runs = [load_rows(f / "rows.jsonl") for f in folders]
    names = [json.loads((f / "config.json").read_text())["model"] for f in folders]
    systems = [s for s in SYSTEMS if any(r["system"] == s for rows in runs for r in rows)]
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9.5, "text.color": INK})
    height = 1.3 + 0.55 * len(systems)
    fig, axes = plt.subplots(1, 4, figsize=(12, height), sharey=True, dpi=150)
    offsets = [0.0] if len(runs) == 1 else [0.19, -0.19]

    most_tokens = 0.0
    for rows, name, (color, marker), offset in zip(runs, names, STYLES, offsets, strict=False):
        for i, s in enumerate(systems):
            y = len(systems) - i + offset
            g = [r for r in rows if r["system"] == s]
            if not g:
                continue
            for ax, (_, metric) in zip(axes, PANELS, strict=False):
                if metric is facts and s == "closed_book":
                    continue
                mean, low, high = (100 * v for v in interval(metric(g)))
                ax.plot([low, high], [y, y], color=color, lw=2, solid_capstyle="round")
                ax.plot(mean, y, marker, color=color, ms=7, mec="white", mew=1.2)
                ax.text(high + 3, y, f"{mean:.0f}", va="center")
            tokens = st.mean(r["tokens"] for r in g)
            most_tokens = max(most_tokens, tokens)
            axes[3].barh(y, tokens, height=0.3, color=color)
            axes[3].text(tokens + 300, y, f"{tokens:,.0f}", va="center")
        axes[0].plot([], [], marker, color=color, ms=7, label=name)

    if "closed_book" in systems:
        y = len(systems) - systems.index("closed_book")
        axes[0].text(2, y, "no search", va="center", color=MUTED)
    titles = [title for title, _ in PANELS] + ["Tokens per question"]
    for ax, title in zip(axes, titles, strict=True):
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color=INK)
        ax.set_xlim(0, 100)
        ax.set_yticks(range(len(systems), 0, -1), systems)
        ax.set_ylim(0.4, len(systems) + 0.6)
        ax.tick_params(length=0, colors=MUTED, labelsize=8.5)
        ax.tick_params(axis="y", colors=INK, labelsize=9.5)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[3].set_xlim(0, most_tokens * 1.3)
    axes[3].xaxis.set_major_locator(plt.MaxNLocator(4))
    if len(runs) > 1:
        fig.legend(loc="lower right", ncols=len(runs), frameon=False, fontsize=9)
    n = len({r["qid"] for rows in runs for r in rows})
    fig.text(0.01, 0.02, f"{n} questions; lines are 95% intervals", color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=1.5)
    fig.savefig(out)


if __name__ == "__main__":
    main()
