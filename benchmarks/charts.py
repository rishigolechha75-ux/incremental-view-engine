"""Draw docs/*.png from the saved reports.

    python -m benchmarks.charts
"""

from __future__ import annotations

import json
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .common import REPORTS

DOCS = REPORTS.parent / "docs"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
ENGINE, DUCK = "#257de0", "#f47230"


def style(ax, title: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=12)
    ax.tick_params(colors=MUTED, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_axisbelow(True)


def latency(report: dict) -> None:
    queries = report["queries"].values()
    sizes = list(report["median_changed_rows"])
    x = [report["median_changed_rows"][s] for s in sizes]
    y = [statistics.geometric_mean(q["maintain_ms"][s] for q in queries) for s in sizes]
    duck = statistics.geometric_mean(q["duckdb_1_thread_ms"] for q in queries)
    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=160)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.plot(x, y, color=ENGINE, linewidth=2, marker="o", markersize=8, label="Maintain the view")
    ax.plot(x, [duck] * len(x), color=DUCK, linewidth=2, label="DuckDB reruns the query (1 thread)")
    ax.set(xscale="log", yscale="log")
    ax.minorticks_off()
    ax.set_xlabel("rows changed in one transaction", color=MUTED)
    ax.set_ylabel("milliseconds", color=MUTED)
    for i in (0, len(x) - 1):
        offset = (34, -4) if i == 0 else (0, -20)
        ax.annotate(f"{y[i]:.2g} ms", (x[i], y[i]), textcoords="offset points",
                    xytext=offset, ha="center", color=INK, fontsize=9)
    ax.annotate(f"{duck:.2g} ms", (x[0], duck), textcoords="offset points", xytext=(0, 7),
                ha="center", color=INK, fontsize=9)
    ax.legend(frameon=False, labelcolor=INK, loc="upper left", bbox_to_anchor=(0.0, 0.95))
    style(ax, f"Geometric mean over 22 TPC-H queries, scale factor {report['scale_factor']}")
    fig.tight_layout()
    fig.savefig(DOCS / "latency.png")


def per_query(report: dict, size: str) -> None:
    pairs = sorted(
        (q["speedup_vs_duckdb_1_thread"][size], f"Q{n}") for n, q in report["queries"].items()
    )
    fig, ax = plt.subplots(figsize=(8, 5.6), dpi=160)
    bars = ax.barh([n for _, n in pairs], [s for s, _ in pairs], color=ENGINE, height=0.68)
    ax.bar_label(bars, [f"{s:.1f}x" for s, _ in pairs], padding=4, color=INK, fontsize=8)
    ax.set_xticks([])
    changed = report["median_changed_rows"][size]
    style(ax, f"Speedup over DuckDB rerunning the query, {changed:,} rows changed")
    ax.spines["bottom"].set_visible(False)
    ax.margins(y=0.01)
    fig.tight_layout()
    fig.savefig(DOCS / "per_query.png")


def main() -> None:
    DOCS.mkdir(exist_ok=True)
    report = json.loads((REPORTS / "tpch_sf0.1.json").read_text())
    latency(report)
    per_query(report, "100")


if __name__ == "__main__":
    main()
