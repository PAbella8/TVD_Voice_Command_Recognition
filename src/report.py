"""Collect ``outputs/*/metrics.json`` into a results table and a comparison chart.

    python -m src.report --output-dir outputs --assets-dir assets

Writes ``assets/results.md`` (Markdown table to paste into the README) and
``assets/results.png`` (test accuracy per experiment, colored by model family).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .config import DEFAULT_OUTPUT_DIR  # noqa: E402
from .experiments import EXPERIMENTS, FAMILIES  # noqa: E402

# Categorical slots 1-4 of the reference palette, in fixed order (one per family).
FAMILY_COLORS = dict(zip(FAMILIES, ["#257de0", "#f47230", "#00b894", "#f2a600"]))
INK, INK_SECONDARY, GRID = "#191919", "#666666", "#e7e7e7"


def load_results(output_dir: Path) -> list[dict]:
    rows = []
    for name in EXPERIMENTS:  # catalogue order, not alphabetical
        path = output_dir / name / "metrics.json"
        if path.exists():
            rows.append(json.loads(path.read_text()))
    return rows


def markdown_table(rows: list[dict]) -> str:
    lines = [
        "| Experiment | Family | Description | Test accuracy | Macro-F1 | Parameters | Train time |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        params = r.get("trainable_parameters", r["parameters"])
        params_txt = f"{params / 1e6:.2f} M" if params >= 1e5 else f"{params / 1e3:.0f} k"
        if "trainable_parameters" in r:
            params_txt += " trainable"
        lines.append(
            f"| `{r['experiment']}` | {r['family']} | {r['description']} "
            f"| {100 * r['test_accuracy']:.2f}% | {100 * r['test_macro_f1']:.2f}% "
            f"| {params_txt} | {r['train_time_s'] / 60:.0f} min |"
        )
    return "\n".join(lines) + "\n"


def bar_chart(rows: list[dict], path: Path) -> None:
    rows = sorted(rows, key=lambda r: r["test_accuracy"])
    names = [r["experiment"] for r in rows]
    acc = [100 * r["test_accuracy"] for r in rows]
    colors = [FAMILY_COLORS[r["family"]] for r in rows]

    fig, ax = plt.subplots(figsize=(9, 0.42 * len(rows) + 1.4))
    bars = ax.barh(names, acc, height=0.62, color=colors, edgecolor="white", linewidth=2)
    lo = max(0.0, (min(acc) // 10) * 10 - 10)
    ax.set_xlim(lo, 100)
    for bar, value in zip(bars, acc):  # direct labels: identity never relies on color alone
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2, f"{value:.1f}%",
                va="center", fontsize=9, color=INK)
    ax.set_xlabel("Test accuracy (%), speaker-independent test split", color=INK_SECONDARY)
    ax.tick_params(colors=INK_SECONDARY)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    present = [f for f in FAMILIES if any(r["family"] == f for r in rows)]
    ax.legend(handles=[Patch(color=FAMILY_COLORS[f], label=f) for f in present],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(present), frameon=False,
              labelcolor=INK_SECONDARY, handlelength=1.2, columnspacing=1.4, borderaxespad=0.2)
    ax.set_title("Keyword spotting on Speech Commands (31 classes)", color=INK, loc="left",
                 pad=30)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--assets-dir", type=Path, default=Path("assets"))
    args = parser.parse_args(argv)

    rows = load_results(args.output_dir)
    if not rows:
        raise SystemExit(f"No metrics.json found under {args.output_dir}")
    args.assets_dir.mkdir(parents=True, exist_ok=True)
    table = markdown_table(rows)
    (args.assets_dir / "results.md").write_text(table)
    bar_chart(rows, args.assets_dir / "results.png")
    print(table)


if __name__ == "__main__":
    main()
