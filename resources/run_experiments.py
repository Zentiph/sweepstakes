"""Run the comparison experiments and save them as CSV.

Every configuration has all four agents play the same seeded boards, exactly
like `python -m sweepstakes --mode compare`, and writes two files to
`<out>/<experiment>/`:

- `<name>.csv`: one row per agent per game.
- `<name>_summary.csv`: one row per agent (mean, median, and best per metric).

Configurations already saved with the same agents and game count are
skipped, so an interrupted run picks up where it left off. A saved run with a
different game count (like a quick timing run) is replaced. Pass `--force` to
run everything again.

Examples (from the repository root):

    python resources/run_experiments.py --list
    python resources/run_experiments.py --games 20               # quick trial
    python resources/run_experiments.py                          # everything
"""

import argparse
import csv
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from sweepstakes.agents import AGENTS
from sweepstakes.cli import print_comparison
from sweepstakes.experiments import (
    compare_agents,
    summarize,
    write_records_csv,
    write_summary_csv,
)
from sweepstakes.types import GameRecord, Rules


@dataclass(frozen=True)
class Config:
    """One board setup to compare the agents on."""

    name: str
    width: int
    height: int
    mines: int
    max_stack: int
    games: int
    radius: int = 1

    @property
    def rules(self) -> Rules:
        return Rules(self.width, self.height, self.mines, self.max_stack)

    def describe(self) -> str:
        return (
            f"{self.width}x{self.height}, {self.mines} mines, "
            + f"max stack {self.max_stack}, {self.games} games"
        )


EXPERIMENTS: dict[str, list[Config]] = {
    # scale the mines with max_stack, so the number of mined cells doesn't
    # shrink as k grows; 10 more per step keeps the strong agents off 0% wins
    "stack_scaled": [
        Config(f"k{k}", 16, 16, mines, k, games=200)
        for k, mines in zip((1, 2, 3, 4), (40, 50, 60, 70), strict=True)
    ],
    # the standard difficulties at k = 1
    "difficulty": [
        Config("beginner", 9, 9, 10, 1, games=500),
        Config("intermediate", 16, 16, 40, 1, games=300),
        Config("expert", 30, 16, 99, 1, games=200),
    ],
}
"""Every experiment and its configurations, in the order they run."""


def main() -> None:
    args = parse_args()
    if args.list:
        for experiment, configs in EXPERIMENTS.items():
            print(experiment)
            for config in configs:
                print(f"  {config.name}: {config.describe()}")
        return

    names = args.experiments or list(EXPERIMENTS)
    agent_names = args.agents or list(AGENTS)
    start = time.perf_counter()
    try:
        for experiment in names:
            for config in EXPERIMENTS[experiment]:
                if args.games is not None:
                    config = Config(**{**config.__dict__, "games": args.games})
                run_config(experiment, config, agent_names, args)
    except KeyboardInterrupt:
        print("\nStopped. Finished configurations were saved; rerun to resume.")
        sys.exit(1)
    print(f"\nAll done in {format_duration(time.perf_counter() - start)}.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the comparison experiments."
    )
    parser.add_argument(
        "experiments",
        nargs="*",
        metavar="EXPERIMENT",
        help=f"experiments to run (default: all of {', '.join(EXPERIMENTS)})",
    )
    parser.add_argument(
        "--list", action="store_true", help="list the experiments and exit"
    )
    parser.add_argument(
        "--games", type=int, help="override every configuration's game count"
    )
    parser.add_argument(
        "--agents",
        nargs="+",
        choices=list(AGENTS),
        metavar="NAME",
        help="agents to compare (default: all)",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="first board seed (default: 0)"
    )
    parser.add_argument(
        "--agent-seed",
        type=int,
        default=0,
        help="first agent seed (default: 0)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/results"),
        help="output folder (default: data/results)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="rerun configurations whose files already exist",
    )
    args = parser.parse_args()
    unknown = [name for name in args.experiments if name not in EXPERIMENTS]
    if unknown:
        parser.error(
            f"unknown experiment(s): {', '.join(unknown)} "
            + f"(choose from {', '.join(EXPERIMENTS)})"
        )
    if args.games is not None and args.games < 1:
        parser.error("--games must be at least 1")
    if args.agents is not None and len(set(args.agents)) < 2:
        parser.error("--agents needs at least 2 different agents")
    return args


def run_config(
    experiment: str,
    config: Config,
    agent_names: list[str],
    args: argparse.Namespace,
) -> None:
    folder = args.out / experiment
    records_path = folder / f"{config.name}.csv"
    summary_path = folder / f"{config.name}_summary.csv"
    label = f"{experiment}/{config.name} ({config.describe()})"
    unique_names = list(dict.fromkeys(agent_names))
    if (
        not args.force
        and records_path.exists()
        and already_saved(summary_path, config.games, unique_names)
    ):
        print(f"Skipping {label}: already saved")
        return

    print(f"\nRunning {label}")
    agents = [AGENTS[name] for name in unique_names]
    boards: list[list[GameRecord]] = []
    start = time.perf_counter()
    for records in compare_agents(
        config.rules,
        agents,
        config.games,
        args.seed,
        args.agent_seed,
        config.radius,
    ):
        boards.append(records)
        elapsed = time.perf_counter() - start
        remaining = elapsed / len(boards) * (config.games - len(boards))
        print(
            f"\r  {len(boards)}/{config.games} games, "
            + f"{format_duration(elapsed)} elapsed, "
            + f"~{format_duration(remaining)} left   ",
            end="",
            flush=True,
        )
    print()

    summaries = [
        summarize([records[i] for records in boards])
        for i in range(len(agents))
    ]
    print_comparison(summaries)

    folder.mkdir(parents=True, exist_ok=True)
    write_records_csv(records_path, boards, config.rules, config.radius)
    write_summary_csv(summary_path, summaries)
    print(f"\n  Saved {records_path} and {summary_path.name}")


def already_saved(summary_path: Path, games: int, agents: list[str]) -> bool:
    """Whether a saved summary has exactly these agents and game count.

    A run with a different game count (like a quick timing run) or different
    agents is replaced rather than skipped.
    """
    if not summary_path.exists():
        return False
    with summary_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return [row["agent"] for row in rows] == agents and all(
        row["games"] == str(games) for row in rows
    )


def format_duration(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


if __name__ == "__main__":
    main()
