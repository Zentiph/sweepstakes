"""Plot the results of `run_experiments.py`.

Reads each experiment's per-game CSVs from `data/results/<experiment>/`,
groups the rows by agent and by the experiment's x axis, and saves one PNG per
metric, `overview.png` (win rate above cleared, sharing the x axis), and
`aggregate.csv` (every plotted mean and standard error) to
`data/figures/<experiment>/`:

- `difficulty` is drawn as grouped bars, one group per board.
- `stack_scaled` is drawn as lines over max stack (k).

Error bars show one standard error (for win rate, the binomial one). Every
chart title names the games per point and the settings shared by all points.

Examples (from the repository root):

    python resources/plot_results.py               # both experiments
    python resources/plot_results.py difficulty    # just one
"""

import argparse
import csv
import math
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

import matplotlib

matplotlib.use("Agg")  # write files only, no window
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

AGENT_ORDER = ("random", "rule_based", "csp", "probabilistic")
"""Legend order, weakest to strongest. Unknown agents go after these."""

RULE_COLUMNS = ("width", "height", "mines", "max_stack", "radius")
"""The columns that describe a board setup."""


@dataclass(frozen=True)
class Theme:
    """How the charts look."""

    rc: dict[str, Any]
    """matplotlib settings applied before drawing."""
    agents: dict[str, tuple[str, str]]
    """Each agent's (line and edge, fill) colors, so it looks the same on
    every chart."""
    fallback: tuple[str, str]
    """Colors for agents missing from `agents`."""
    accent: str
    """Color for chart titles (the metric's name)."""


_BG = "#010101"
_FG = "#efefef"
_MUTED = "#8a8a8a"

THEMES = {
    # the presentation palette: each theme color as (primary, dark secondary)
    "presentation": Theme(
        rc={
            "figure.facecolor": _BG,
            "axes.facecolor": _BG,
            "savefig.facecolor": _BG,
            "axes.edgecolor": _MUTED,
            "axes.labelcolor": _FG,
            "text.color": _FG,
            "xtick.color": _FG,
            "ytick.color": _FG,
            "grid.color": "#263345",
            "grid.alpha": 1.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.facecolor": _BG,
            "legend.edgecolor": "#263345",
            "legend.framealpha": 1.0,
            "errorbar.capsize": 3,
            "lines.linewidth": 2,
        },
        agents={
            "random": (_MUTED, "#2a2a2a"),
            "rule_based": ("#FFB570", "#573D25"),
            "csp": ("#97D077", "#384D2B"),
            "probabilistic": ("#7EA6E0", "#263345"),
        },
        fallback=(_FG, "#333333"),
        accent="#FFD966",
    ),
    # matplotlib's own look
    "default": Theme(
        rc={},
        agents={
            "random": ("tab:blue", "tab:blue"),
            "rule_based": ("tab:orange", "tab:orange"),
            "csp": ("tab:green", "tab:green"),
            "probabilistic": ("tab:red", "tab:red"),
        },
        fallback=("tab:gray", "tab:gray"),
        accent="black",
    ),
}
"""The themes `--theme` can pick."""

theme = THEMES["presentation"]
"""The theme in use, set from `--theme`."""


@dataclass(frozen=True)
class Metric:
    """A chart: what to plot from each game, and how to show it."""

    key: str
    title: str
    ylabel: str
    value: Callable[[dict[str, str]], float | None]
    scale: float = 1.0
    log: bool = False
    binomial: bool = False
    pooled: Callable[[dict[str, str]], tuple[float, float]] | None = None
    """If set, (successes, trials) per game: the chart shows the rate over
    every trial in the group, not a mean of per-game rates."""


def _float(column: str) -> Callable[[dict[str, str]], float | None]:
    """Read a column as a float, or None if the cell is empty."""

    def read(row: dict[str, str]) -> float | None:
        text = row[column]
        return float(text) if text != "" else None

    return read


def _guesses_per_cleared(row: dict[str, str]) -> float | None:
    """Guesses per 100 safe cells revealed, so longer games aren't penalized."""
    cleared = int(row["safe_cells_revealed"])
    return 100 * int(row["guesses"]) / cleared if cleared else None


def _guess_outcomes(row: dict[str, str]) -> tuple[float, float]:
    """(guesses that hit no mine, guesses).

    Deductions are sound, so a lost game ended on exactly one failed guess
    and every other guess survived.
    """
    guesses = int(row["guesses"])
    failed = 1 if row["status"] == "lost" and guesses else 0
    return guesses - failed, guesses


METRICS = (
    Metric(
        "win_rate",
        "Win rate",
        "Win rate (%)",
        _float("won"),
        scale=100,
        binomial=True,
    ),
    Metric(
        "cleared",
        "Safe cells cleared",
        "Cleared (% of safe cells)",
        _float("cleared_fraction"),
        scale=100,
    ),
    Metric("guesses", "Guesses per game", "Guesses", _float("guesses")),
    Metric(
        "guesses_per_cleared",
        "Guesses per 100 safe cells cleared",
        "Guesses / 100 cleared",
        _guesses_per_cleared,
    ),
    Metric(
        "guess_success",
        "Guess success rate (guesses that hit no mine)",
        "Safe guesses (%)",
        lambda row: None,
        scale=100,
        pooled=_guess_outcomes,
    ),
    Metric(
        "time_per_reveal",
        "Time per reveal",
        "Time per reveal (ms, log scale)",
        _float("time_per_reveal_seconds"),
        scale=1000,
        log=True,
    ),
    Metric(
        "nodes",
        "Search nodes per game",
        "Nodes (log scale)",
        _float("nodes"),
        log=True,
    ),
    Metric(
        "backtracks",
        "Backtracks per game",
        "Backtracks (log scale)",
        _float("backtracks"),
        log=True,
    ),
)
"""Every chart, in order."""

OVERVIEW = ("win_rate", "cleared")
"""The metrics stacked in `overview.png`: wins, and how close the losses got."""


EXPERIMENTS = {"difficulty": "board", "stack_scaled": "max_stack"}
"""Each experiment `run_experiments.py` makes, and the column for its x axis."""


def main() -> None:
    global theme
    args = parse_args()
    theme = THEMES[args.theme]
    plt.style.use(theme.rc)
    for experiment in args.experiments:
        folder = args.results / experiment
        if not folder.is_dir():
            print(f"Skipping {experiment}: {folder} doesn't exist yet")
            continue
        plot_experiment(
            folder, EXPERIMENTS[experiment], args.out / experiment, args.dpi
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot the results of run_experiments.py."
    )
    parser.add_argument(
        "experiments",
        nargs="*",
        metavar="EXPERIMENT",
        help=f"experiments to plot (default: {', '.join(EXPERIMENTS)})",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("data/results"),
        help="folder run_experiments.py saved to (default: data/results)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/figures"),
        help="folder for the charts (default: data/figures)",
    )
    parser.add_argument(
        "--dpi", type=int, default=200, help="image resolution (default: 200)"
    )
    parser.add_argument(
        "--theme",
        choices=THEMES,
        default="presentation",
        help="chart colors: the dark presentation palette, or matplotlib's "
        + "default look (default: presentation)",
    )
    args = parser.parse_args()
    unknown = [e for e in args.experiments if e not in EXPERIMENTS]
    if unknown:
        parser.error(
            f"unknown experiment(s): {', '.join(unknown)} "
            + f"(choose from {', '.join(EXPERIMENTS)})"
        )
    args.experiments = args.experiments or list(EXPERIMENTS)
    return args


def plot_experiment(folder: Path, x: str, out: Path, dpi: int) -> None:
    """Plot every metric for one experiment's per-game CSVs."""
    rows = load_rows([folder])
    if not rows:
        print(f"Skipping {folder}: no per-game CSVs")
        return
    for row in rows:
        row["board"] = board_label(row)

    xs = sorted({row[x] for row in rows}, key=sort_key(x, rows))
    labels = [tick_label(value, x, rows) for value in xs]
    agents = sorted(
        {row["agent"] for row in rows},
        key=lambda a: (
            AGENT_ORDER.index(a) if a in AGENT_ORDER else len(AGENT_ORDER),
            a,
        ),
    )
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[row[x], row["agent"]].append(row)

    out.mkdir(parents=True, exist_ok=True)
    subtitle = describe(rows, x, groups)
    aggregate: list[dict[str, object]] = []
    overview: list[tuple[Metric, Stats]] = []
    for metric in METRICS:
        stats = {key: summarize(group, metric) for key, group in groups.items()}
        if metric.key in OVERVIEW:
            overview.append((metric, stats))
        if all(s is None for s in stats.values()):
            continue  # e.g. nodes when no searching agent was compared
        for (value, agent), s in stats.items():
            if s is not None:
                aggregate.append(
                    {
                        "metric": metric.key,
                        x: value,
                        "agent": agent,
                        "games": s[2],
                        "mean": s[0],
                        "stderr": s[1],
                    }
                )
        path = out / f"{metric.key}.png"
        plot(metric, stats, xs, labels, agents, x, subtitle, path, dpi)
        print(f"Saved {path}")

    path = out / "overview.png"
    plot_overview(overview, xs, labels, agents, x, subtitle, path, dpi)
    print(f"Saved {path}")
    write_aggregate(out / "aggregate.csv", aggregate, x)
    print(f"Saved {out / 'aggregate.csv'}")


def load_rows(inputs: Iterable[Path]) -> list[dict[str, str]]:
    """Read every per-game row from the given files and folders."""
    files: list[Path] = []
    for path in inputs:
        if path.is_dir():
            files += sorted(path.glob("*.csv"))
        elif path.exists():
            files.append(path)
        else:
            raise SystemExit(f"{path} doesn't exist.")

    rows: list[dict[str, str]] = []
    for file in files:
        if file.stem.endswith("_summary"):
            continue
        with file.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if "won" not in (reader.fieldnames or []):
                print(f"Skipping {file}: not a per-game CSV")
                continue
            rows += list(reader)
        print(f"Read {file}")
    return rows


def board_label(row: dict[str, str]) -> str:
    """A short label for a row's board setup."""
    label = f"{row['width']}x{row['height']}, {row['mines']} mines"
    return (
        label if row["max_stack"] == "1" else f"{label}, k={row['max_stack']}"
    )


def sort_key(
    x: str, rows: list[dict[str, str]]
) -> Callable[[str], tuple[float, ...]]:
    """Sort numbers numerically, and boards from smallest to largest."""
    if x == "board":
        size = {
            row["board"]: tuple(
                float(row[c]) for c in ("width", "height", "mines")
            )
            for row in rows
        }
        return lambda value: (size[value][0] * size[value][1], *size[value])
    return lambda value: (float(value),)


def tick_label(value: str, x: str, rows: list[dict[str, str]]) -> str:
    """The x value, plus its mine count when that changes along the x axis."""
    if x == "board":
        return value
    mines = {row["mines"] for row in rows if row[x] == value}
    every = {row["mines"] for row in rows}
    if len(mines) == 1 and len(every) > 1:
        return f"{value}\n({mines.pop()} mines)"
    return value


def summarize(
    group: list[dict[str, str]], metric: Metric
) -> tuple[float, float, int] | None:
    """The scaled mean, its standard error, and the number of values."""
    if metric.pooled is not None:
        outcomes = [metric.pooled(row) for row in group]
        successes = sum(s for s, _ in outcomes)
        trials = sum(t for _, t in outcomes)
        if not trials:
            return None
        rate = successes / trials
        stderr = math.sqrt(rate * (1 - rate) / trials)
        return rate * metric.scale, stderr * metric.scale, len(group)
    values = [v for v in map(metric.value, group) if v is not None]
    if not values:
        return None
    n = len(values)
    mean = fmean(values)
    if metric.binomial:
        stderr = math.sqrt(mean * (1 - mean) / n)
    else:
        stderr = stdev(values) / math.sqrt(n) if n > 1 else 0.0
    return mean * metric.scale, stderr * metric.scale, n


def describe(
    rows: list[dict[str, str]],
    x: str,
    groups: dict[tuple[str, str], list[dict[str, str]]],
) -> str:
    """Name the games per point and the board settings every row shares."""
    games = sorted({len(group) for group in groups.values()})
    count = (
        f"N = {games[0]} games per point"
        if len(games) == 1
        else f"N = {games[0]}-{games[-1]} games per point"
    )
    shared = []
    names = {
        "width": "width",
        "height": "height",
        "mines": "mines",
        "max_stack": "k",
        "radius": "radius",
    }
    for column in RULE_COLUMNS:
        values = {row[column] for row in rows}
        if column != x and len(values) == 1:
            shared.append(f"{names[column]} {values.pop()}")
    return ", ".join([count, *shared])


Stats = dict[tuple[str, str], tuple[float, float, int] | None]
"""Each (x value, agent) pair's scaled mean, standard error, and count."""


def plot(
    metric: Metric,
    stats: Stats,
    xs: list[str],
    labels: list[str],
    agents: list[str],
    x: str,
    subtitle: str,
    path: Path,
    dpi: int,
) -> None:
    """Save one metric's chart."""
    fig, ax = plt.subplots(figsize=(8, 4.8))
    draw(ax, metric, stats, xs, labels, agents, x)
    fig.suptitle(metric.title, fontsize=13, color=theme.accent)
    ax.set_title(subtitle, fontsize=9.5)
    bottom_legend(fig, ax)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def plot_overview(
    panels: list[tuple[Metric, Stats]],
    xs: list[str],
    labels: list[str],
    agents: list[str],
    x: str,
    subtitle: str,
    path: Path,
    dpi: int,
) -> None:
    """Save several metrics stacked in one figure, sharing the x axis."""
    fig, axes = plt.subplots(
        len(panels), 1, figsize=(8, 3.4 * len(panels)), sharex=True
    )
    for ax, (metric, stats) in zip(axes, panels, strict=True):
        draw(ax, metric, stats, xs, labels, agents, x)
        ax.set_title(metric.title, fontsize=12, color=theme.accent)
    for ax in axes[:-1]:
        ax.set_xlabel("")
    fig.suptitle(subtitle, fontsize=11)
    bottom_legend(fig, axes[-1])
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def bottom_legend(fig: Figure, ax: Axes) -> None:
    """Lay out the figure with the legend in one row under the charts, where
    it can't cover any data."""
    handles, names = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        names,
        loc="lower center",
        ncol=len(names),
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.06 * 4.8 / fig.get_figheight(), 1, 1))


def draw(
    ax: Axes,
    metric: Metric,
    stats: Stats,
    xs: list[str],
    labels: list[str],
    agents: list[str],
    x: str,
) -> None:
    """Draw one metric: lines over a numeric x, or grouped bars per board."""
    shown = [a for a in agents if any(stats.get((v, a)) for v in xs)]

    marks: list[tuple[float, float, str, str]] = []
    if x == "board":
        width = 0.8 / max(len(shown), 1)
        for i, agent in enumerate(shown):
            edge, fill = theme.agents.get(agent, theme.fallback)
            points = [stats.get((v, agent)) for v in xs]
            positions = [
                j + (i - (len(shown) - 1) / 2) * width for j in range(len(xs))
            ]
            ax.bar(
                positions,
                [p[0] if p else 0 for p in points],
                width * 0.9,
                yerr=[p[1] if p else 0 for p in points],
                capsize=3,
                label=agent,
                color=fill,
                edgecolor=edge,
                linewidth=1.5,
                error_kw={"ecolor": edge, "elinewidth": 1.2},
            )
            marks += [
                (pos, p[0] + p[1], edge, value_label(p[0], metric))
                for pos, p in zip(positions, points, strict=True)
                if p is not None
            ]
        ax.set_xticks(range(len(xs)), xs)
        ax.set_xlabel("Board")
    else:
        for agent in shown:
            edge, fill = theme.agents.get(agent, theme.fallback)
            line = [
                (float(v), stat)
                for v in xs
                if (stat := stats.get((v, agent))) is not None
            ]
            ax.errorbar(
                [v for v, _ in line],
                [stat[0] for _, stat in line],
                yerr=[stat[1] for _, stat in line],
                marker="o",
                markersize=7,
                markerfacecolor=fill,
                markeredgecolor=edge,
                markeredgewidth=1.5,
                color=edge,
                capsize=3,
                label=agent,
            )
            marks += [
                (v, stat[0], edge, value_label(stat[0], metric))
                for v, stat in line
                if stat[0] != 0  # zeros sit on the axis; skip the clutter
            ]
        ax.set_xticks([float(v) for v in xs], labels)
        ax.set_xlabel({"max_stack": "Max mines per tile (k)"}.get(x, x))

    if metric.log:
        ax.set_yscale("log")
    elif metric.scale == 100:
        ax.set_ylim(0, 105)
    ax.set_ylabel(metric.ylabel)
    ax.grid(True, which="major", axis="y")
    ax.set_axisbelow(True)
    if x == "board":
        label_bars(ax, marks)
    else:
        label_lines(ax, marks)


LABEL_SIZE = 7.5
"""Font size of the value labels, in points."""


def value_label(value: float, metric: Metric) -> str:
    """A short label for a plotted value."""
    if metric.scale == 100:  # a percentage
        return f"{value:.0f}%" if value >= 10 else f"{value:.1f}%"
    for limit, suffix in ((1e6, "M"), (1e3, "k")):
        if value >= limit:
            return f"{value / limit:.3g}{suffix}"
    if value >= 100:
        return f"{value:.0f}"
    return f"{value:.1f}" if value >= 10 else f"{value:.2f}"


def label_bars(ax: Axes, marks: list[tuple[float, float, str, str]]) -> None:
    """Label each bar just above its error bar."""
    for x, top, color, text in marks:
        ax.annotate(
            text,
            (x, top),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=color,
            fontsize=LABEL_SIZE,
        )


def label_lines(ax: Axes, marks: list[tuple[float, float, str, str]]) -> None:
    """Label each point beside its marker, nudging apart labels that would
    overlap where lines run close together."""
    if not marks:
        return
    ax.get_ylim()  # settle the axis limits before measuring
    points_per_pixel = 72 / ax.figure.dpi
    gap = LABEL_SIZE * 1.3
    last = max(x for x, _, _, _ in marks)
    background = theme.rc.get("axes.facecolor", "white")

    by_x: dict[float, list[tuple[float, float, str, str]]] = defaultdict(list)
    for mark in marks:
        by_x[mark[0]].append(mark)
    for x, group in by_x.items():
        heights = [
            ax.transData.transform((x, y))[1] * points_per_pixel
            for _, y, _, _ in group
        ]
        order = sorted(range(len(group)), key=lambda i: heights[i])
        placed = [heights[i] for i in order]
        for i in range(1, len(placed)):
            placed[i] = max(placed[i], placed[i - 1] + gap)
        shift = fmean(
            p - heights[i] for p, i in zip(placed, order, strict=True)
        )
        # labels right of the point, except at the last x (left, to stay inside)
        dx, ha = (-9, "right") if x == last else (9, "left")
        for i, height in zip(order, placed, strict=True):
            _, y, color, text = group[i]
            ax.annotate(
                text,
                (x, y),
                xytext=(dx, height - shift - heights[i]),
                textcoords="offset points",
                ha=ha,
                va="center",
                color=color,
                fontsize=LABEL_SIZE,
                bbox={
                    "boxstyle": "round,pad=0.15",
                    "facecolor": background,
                    "edgecolor": "none",
                    "alpha": 0.8,
                },
            )


def write_aggregate(path: Path, rows: list[dict[str, object]], x: str) -> None:
    """Save every plotted number."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, ["metric", x, "agent", "games", "mean", "stderr"]
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
