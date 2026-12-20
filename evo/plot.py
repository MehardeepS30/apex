"""Plot training runs from their log.csv files.

    python -m evo.plot runs/a runs/b --labels "no hidden layer" "16 hidden" --out docs/training.png

Two panels share the generation axis: best fitness, and the best car's lap
time once it finishes. Each run is one line in a fixed colour order.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT_DIM = "#666666"
GRID = "#e6e6e6"


def read_log(run: Path) -> dict[str, list[float]]:
    with open(run / "log.csv") as handle:
        rows = list(csv.DictReader(handle))
    return {key: [float(row[key]) for row in rows] for key in rows[0]}


def plot_runs(runs: list[Path], labels: list[str], out: Path, title: str = "") -> None:
    if len(runs) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} runs per chart")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    for ax, key, ylabel in (
        (axes[0], "best_fitness", "Best fitness"),
        (axes[1], "best_lap_s", "Best car's lap time (s)"),
    ):
        for run, label, color in zip(runs, labels, SERIES):
            log = read_log(run)
            ax.plot(log["generation"], log[key], color=color, linewidth=2, label=label)
        ax.set_xlabel("Generation", color=TEXT_DIM)
        ax.set_ylabel(ylabel, color=TEXT_DIM)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=TEXT_DIM)
    axes[0].axhline(1.0, color=TEXT_DIM, linewidth=1, linestyle=(0, (4, 4)))
    axes[0].annotate(
        "above this line the car finished", (1.0, 1.0), xycoords=("axes fraction", "data"),
        xytext=(-4, -14), textcoords="offset points", ha="right", color=TEXT_DIM, fontsize=9,
    )
    axes[1].set_ylim(bottom=10)
    axes[1].set_title("Lower is faster; gaps mean no car finished yet", color=TEXT_DIM, fontsize=9, loc="left")
    handles, names = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.legend(handles, names, loc="upper center", ncol=len(names), frameon=False, labelcolor=TEXT, bbox_to_anchor=(0.5, 0.97))
    if title:
        fig.suptitle(title, color=TEXT, x=0.01, ha="left", y=1.02, fontsize=12)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_generalisation(runs: list[Path], labels: list[str], out: Path, baseline: float | None = None, title: str = "") -> None:
    """Random-track runs: held-out test finish rate, and the curriculum's difficulty, per generation."""
    if len(runs) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} runs per chart")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    for run, label, color in zip(runs, labels, SERIES):
        log = read_log(run)
        checked = [(g, t) for g, t in zip(log["generation"], log["test_finish_rate"]) if t == t]
        axes[0].plot([g for g, _ in checked], [100 * t for _, t in checked], color=color, linewidth=2, marker="o", markersize=5, label=label)
        axes[1].plot(log["generation"], log["difficulty"], color=color, linewidth=2, label=label)
    if baseline is not None:
        axes[0].axhline(100 * baseline, color=TEXT_DIM, linewidth=1, linestyle=(0, (4, 4)))
        axes[0].annotate(
            f"Stage 2 car, trained on one track: {baseline:.0%}", (1.0, 100 * baseline), xycoords=("axes fraction", "data"),
            xytext=(-4, -14), textcoords="offset points", ha="right", color=TEXT_DIM, fontsize=9,
        )
    axes[0].set_ylabel("Finished, of 50 unseen tracks (%)", color=TEXT_DIM)
    axes[0].set_ylim(0, 102)
    axes[1].set_ylabel("Training track difficulty", color=TEXT_DIM)
    axes[1].set_ylim(-0.02, 1.3)
    for ax in axes:
        ax.set_xlabel("Generation", color=TEXT_DIM)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=TEXT_DIM)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=len(names), frameon=False, labelcolor=TEXT, bbox_to_anchor=(0.5, 0.97))
    if title:
        fig.suptitle(title, color=TEXT, x=0.01, ha="left", y=1.02, fontsize=12)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot training logs")
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--labels", nargs="+", default=None)
    parser.add_argument("--out", type=Path, default=Path("docs/training.png"))
    parser.add_argument("--title", default="")
    parser.add_argument("--random", action="store_true", help="plot random-track runs (held-out finish rate)")
    parser.add_argument("--baseline", type=float, default=None, help="a finish rate to draw as a dashed line")
    args = parser.parse_args()
    labels = args.labels or [run.name for run in args.runs]
    if args.random:
        plot_generalisation(args.runs, labels, args.out, args.baseline, args.title)
    else:
        plot_runs(args.runs, labels, args.out, args.title)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
