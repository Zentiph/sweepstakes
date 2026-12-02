"""Test the agents against the game."""

import csv
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np

from .agents import Agent
from .agents.csp import SearchStats
from .game import Game
from .types import (
    HIDDEN_CLUE,
    Action,
    ActionKind,
    FlagResult,
    GameRecord,
    GameStatus,
    RevealResult,
    Rules,
)

StepHook = Callable[[Game, Action | None], None]
"""
Called with the game after each action is applied, or with None for the action
after the opening reveal. May call `game.abort()` to stop the game early.
"""

MAX_FAILS = 20
"""
How many invalid actions an agent is allowed to make before force-ending a game.
"""

VALID_REVEALS = frozenset(
    {RevealResult.SUCCESS, RevealResult.WON, RevealResult.LOST}
)
"""Reveal results that count as a valid move."""


def apply_action(game: Game, action: Action) -> bool:
    """Apply an agent's action to a game.

    Args:
        game (Game): The game to apply the action to.
        action (Action): The action to apply.

    Returns:
        bool: True if the action was valid, False otherwise.
    """
    if action.kind == ActionKind.REVEAL:
        return game.reveal(action.row, action.col) in VALID_REVEALS

    # ActionKind.FLAG
    # disallow agents to cycle flags
    if action.flags is None:
        return False
    return (
        game.flag(action.row, action.col, flags=action.flags)
        == FlagResult.SUCCESS
    )


def play_game(
    game: Game,
    agent: Agent,
    agent_seed: int,
    *,
    on_step: StepHook | None = None,
) -> GameRecord:
    """Make an agent play a game of minesweeper.

    The first chosen cell is always the middle cell, calculated from
    `game.rules.height // 2` and `game.rules.width // 2`.

    The game is aborted if the agent makes `MAX_FAILS` invalid actions, or
    runs out of its action budget (`height * width * (max_mines_per_tile + 2)`).

    Args:
        game (Game): The game to play.
        agent (Agent): The agent to play with.
        agent_seed (int): The seed to use for the agent.
        on_step (StepHook | None, optional): A hook to call after each step. See `StepHook`. Defaults to None.

    Returns:
        GameRecord: The game record. Its search nodes and backtracks come from
            the agent's `stats`, if it has a `SearchStats` there.
    """
    assert game.status == GameStatus.NOT_STARTED

    agent.reset(agent_seed)
    game.reveal(game.rules.height // 2, game.rules.width // 2)
    if on_step:
        on_step(game, None)

    max_alloted_actions = (
        game.rules.height
        * game.rules.width
        * (game.rules.max_mines_per_tile + 2)
    )
    failed_actions = 0

    actions = 0
    reveals = 0
    guesses = 0
    total_time = 0.0

    while not game.game_over:
        obs = game.observe()

        start_time = perf_counter()
        action = agent.act(obs)
        action_time = perf_counter() - start_time

        actions += 1
        if actions >= max_alloted_actions:
            break

        valid = apply_action(game, action)
        if on_step:
            on_step(game, action)

        if not valid:
            failed_actions += 1
            if failed_actions >= MAX_FAILS:
                break
        elif action.kind == ActionKind.REVEAL:
            # only update metrics data on successful reveals
            # agents shouldn't be making invalid reveals
            # unless they're buggy, and flags are unnecessary to track
            # for performance and are simply present for visualization
            reveals += 1
            guesses += action.is_guess
            total_time += action_time

    # agents that search keep their work in `stats`, reset per game
    stats = getattr(agent, "stats", None)
    search = stats if isinstance(stats, SearchStats) else None

    # if the game was cancelled due to alternate failure
    # (too many reveals, too many mistakes, etc.)
    if not game.game_over:
        game.abort()

    return GameRecord(
        status=game.status,
        safe_cells_revealed=int(
            np.count_nonzero(game.observe().clues != HIDDEN_CLUE)
        ),
        # should never return None, but -1 as fallback to be safe
        total_safe_cells=game.safe_cells if game.safe_cells is not None else -1,
        reveals=reveals,
        guesses=guesses,
        time_seconds=total_time,
        seed=game.seed,
        agent_name=agent.name,
        agent_seed=agent_seed,
        nodes=search.nodes if search else None,
        backtracks=search.backtracks if search else None,
    )


def compare_agents(
    rules: Rules,
    agents: Sequence[type[Agent]],
    games: int,
    seed: int,
    agent_seed: int,
    safe_zone_radius: int = 1,
    *,
    on_game: Callable[[Game, GameRecord], None] | None = None,
) -> Iterator[list[GameRecord]]:
    """Have each agent play the same boards, one board at a time.

    Game `i` uses board seed `seed + i` and agent seed `agent_seed + i` for
    every agent. Every agent opens on the center cell, so they all play the
    same board.

    Args:
        rules (Rules): The rules for every game.
        agents (Sequence[type[Agent]]): The agents to compare.
        games (int): How many boards to play.
        seed (int): The board seed of the first game.
        agent_seed (int): The agent seed of the first game.
        safe_zone_radius (int, optional): The safe zone radius. Defaults to 1.
        on_game (Callable[[Game, GameRecord], None] | None, optional): Called
            with each finished game and its record, e.g. to show the board.
            Defaults to None.

    Yields:
        list[GameRecord]: The records for one board, in the order of `agents`.
    """
    for i in range(games):
        records = []
        for agent_cls in agents:
            game = Game(rules, seed + i, safe_zone_radius)
            record = play_game(game, agent_cls(), agent_seed + i)
            if on_game:
                on_game(game, record)
            records.append(record)
        yield records


@dataclass(frozen=True, slots=True)
class Stat:
    """Summary statistics for one metric over a set of games."""

    mean: float
    """The mean value."""
    median: float
    """The median value."""
    best: float | None
    """The best value, or None if no value is better than another."""


@dataclass(frozen=True, slots=True)
class AgentSummary:
    """An agent's results over a set of games."""

    agent_name: str
    """The agent's name in the registry."""
    games: int
    """How many games were played."""
    wins: int
    """How many games were won."""
    aborted: int
    """How many games were aborted (by hitting an action limit)."""
    cleared: Stat
    """The fraction of safe cells revealed, from 0 to 1. Higher is better."""
    guesses: Stat
    """Guesses per game. Lower is better."""
    reveals: Stat
    """Valid reveals per game. Neither higher nor lower is better."""
    time_per_game: Stat
    """Seconds spent choosing reveals per game. Lower is better."""
    time_per_reveal: Stat | None
    """
    Seconds spent choosing each reveal, from the games with at least one
    reveal. Lower is better. None if no game had a reveal.
    """
    nodes: Stat | None
    """
    Backtracking search nodes per game. Lower is better. None if the agent
    doesn't search.
    """
    backtracks: Stat | None
    """
    Search backtracks per game. Lower is better. None if the agent doesn't
    search.
    """

    @property
    def win_rate(self) -> float:
        """The fraction of games won, from 0 to 1."""
        return self.wins / self.games


def summarize(records: Sequence[GameRecord]) -> AgentSummary:
    """Summarize one agent's records.

    Args:
        records (Sequence[GameRecord]): The agent's records. Must be non-empty
        and all from the same agent.

    Raises:
        ValueError: If there are no records, or they're from several agents.

    Returns:
        AgentSummary: The summary.
    """
    if not records:
        raise ValueError("Cannot summarize zero records")
    names = {record.agent_name for record in records}
    if len(names) > 1:
        raise ValueError("Records must all be from the same agent")

    per_reveal = [r.time_seconds / r.reveals for r in records if r.reveals > 0]
    nodes = [r.nodes for r in records if r.nodes is not None]
    backtracks = [r.backtracks for r in records if r.backtracks is not None]
    return AgentSummary(
        agent_name=records[0].agent_name,
        games=len(records),
        wins=sum(r.status == GameStatus.WON for r in records),
        aborted=sum(r.status == GameStatus.ABORTED for r in records),
        cleared=_stat(
            [
                r.safe_cells_revealed / max(r.total_safe_cells, 1)
                for r in records
            ],
            best=max,
        ),
        guesses=_stat([r.guesses for r in records], best=min),
        reveals=_stat([r.reveals for r in records], best=None),
        time_per_game=_stat([r.time_seconds for r in records], best=min),
        time_per_reveal=_stat(per_reveal, best=min) if per_reveal else None,
        nodes=_stat(nodes, best=min) if nodes else None,
        backtracks=_stat(backtracks, best=min) if backtracks else None,
    )


def _stat(
    values: Sequence[float],
    *,
    best: Callable[[Sequence[float]], float] | None,
) -> Stat:
    """Compute the mean, median, and best of non-empty values."""
    return Stat(
        mean=float(mean(values)),
        median=float(median(values)),
        best=float(best(values)) if best else None,
    )


RECORD_COLUMNS = (
    "game",
    "board_seed",
    "agent_seed",
    "agent",
    "status",
    "won",
    "safe_cells_revealed",
    "total_safe_cells",
    "cleared_fraction",
    "reveals",
    "guesses",
    "time_seconds",
    "time_per_reveal_seconds",
    "nodes",
    "backtracks",
    "width",
    "height",
    "mines",
    "max_stack",
    "radius",
)
"""The columns of `write_records_csv`, one row per agent per game."""

SUMMARY_METRICS = (
    "cleared",
    "guesses",
    "reveals",
    "time_per_game",
    "time_per_reveal",
    "nodes",
    "backtracks",
)
"""The `AgentSummary` stats written by `write_summary_csv`, in order."""

SUMMARY_COLUMNS = (
    "agent",
    "games",
    "wins",
    "win_rate",
    "aborted",
    *(
        f"{metric}_{part}"
        for metric in SUMMARY_METRICS
        for part in ("mean", "median", "best")
    ),
)
"""The columns of `write_summary_csv`, one row per agent."""


def write_records_csv(
    path: Path,
    boards: Sequence[Sequence[GameRecord]],
    rules: Rules,
    safe_zone_radius: int,
) -> None:
    """Write every game's records as CSV, one row per agent per game.

    Values that don't apply (search work for agents that don't search, time
    per reveal for games without reveals) are left empty.

    Args:
        path (Path): The file to write, replaced if it exists.
        boards (Sequence[Sequence[GameRecord]]): The records for each board,
            as `compare_agents` yields them. Games are numbered from 1.
        rules (Rules): The rules every game was played with.
        safe_zone_radius (int): The safe zone radius every game used.

    Raises:
        OSError: If the file can't be written.
    """
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(RECORD_COLUMNS)
        for game, records in enumerate(boards, start=1):
            for r in records:
                writer.writerow(
                    [
                        game,
                        r.seed,
                        r.agent_seed,
                        r.agent_name,
                        r.status.name.lower(),
                        int(r.status == GameStatus.WON),
                        r.safe_cells_revealed,
                        r.total_safe_cells,
                        r.safe_cells_revealed / max(r.total_safe_cells, 1),
                        r.reveals,
                        r.guesses,
                        r.time_seconds,
                        r.time_seconds / r.reveals if r.reveals else "",
                        _blank_if_none(r.nodes),
                        _blank_if_none(r.backtracks),
                        rules.width,
                        rules.height,
                        rules.total_mines,
                        rules.max_mines_per_tile,
                        safe_zone_radius,
                    ]
                )


def write_summary_csv(path: Path, summaries: Sequence[AgentSummary]) -> None:
    """Write each agent's summary as CSV, one row per agent.

    Each metric gets `_mean`, `_median`, and `_best` columns. Values that
    don't apply are left empty, like the best reveals or the search work of
    agents that don't search.

    Args:
        path (Path): The file to write, replaced if it exists.
        summaries (Sequence[AgentSummary]): The summaries to write.

    Raises:
        OSError: If the file can't be written.
    """
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(SUMMARY_COLUMNS)
        for s in summaries:
            row: list[object] = [
                s.agent_name,
                s.games,
                s.wins,
                s.win_rate,
                s.aborted,
            ]
            for metric in SUMMARY_METRICS:
                stat: Stat | None = getattr(s, metric)
                if stat is None:
                    row += ["", "", ""]
                else:
                    row += [stat.mean, stat.median, _blank_if_none(stat.best)]
            writer.writerow(row)


def _blank_if_none(value: object) -> object:
    """Turn None into an empty CSV cell."""
    return "" if value is None else value
