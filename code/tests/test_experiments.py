"""Tests for running agents against games."""

from collections.abc import Callable

import numpy as np
import pytest

from sweepstakes.agents import AGENTS
from sweepstakes.experiments import (
    MAX_FAILS,
    apply_action,
    RECORD_COLUMNS,
    SUMMARY_COLUMNS,
    compare_agents,
    play_game,
    summarize,
    write_records_csv,
    write_summary_csv,
)
from sweepstakes.game import Board, Game
from sweepstakes.types import (
    HIDDEN_CLUE,
    Action,
    ActionKind,
    GameRecord,
    GameStatus,
    Observation,
    Rules,
)

RULES = Rules(width=9, height=9, total_mines=10, max_mines_per_tile=1)
SEED = 4
CENTER = (4, 4)


class ScriptedAgent:
    """An agent that asks a function for each action."""

    name = "scripted"

    def __init__(self, choose: Callable[[Observation], Action]) -> None:
        self.choose = choose
        self.reset_seed: int | None = None
        self.calls = 0

    def reset(self, seed: int) -> None:
        self.reset_seed = seed

    def act(self, obs: Observation) -> Action:
        self.calls += 1
        return self.choose(obs)


@pytest.fixture
def board() -> Board:
    # the board play_game builds, since it always opens on the center
    return Board(RULES, SEED, CENTER)


def hidden(
    obs: Observation, mines: bool, board: Board
) -> list[tuple[int, int]]:
    """Get the hidden cells that are (or aren't) mines."""
    cells = np.argwhere(
        (obs.clues == HIDDEN_CLUE) & ((board.counts > 0) == mines)
    )
    return [(int(row), int(col)) for row, col in cells]


def test_apply_action_reveal(board: Board):
    game = Game(RULES, SEED)
    game.reveal(*CENTER)
    safe = hidden(game.observe(), False, board)[0]

    assert apply_action(game, Action(ActionKind.REVEAL, *safe))
    assert not apply_action(game, Action(ActionKind.REVEAL, *safe))
    assert not apply_action(game, Action(ActionKind.REVEAL, -1, 0))


@pytest.mark.parametrize(
    ("flags", "valid"), [(None, False), (0, True), (1, True), (2, False)]
)
def test_apply_action_flag(board: Board, flags: int | None, valid: bool):
    game = Game(RULES, SEED)
    game.reveal(*CENTER)
    cell = hidden(game.observe(), True, board)[0]

    assert apply_action(game, Action(ActionKind.FLAG, *cell, flags)) == valid
    # cycling is refused without touching the flags
    expected = flags if valid else 0
    assert game.observe().flags[cell] == expected


def test_apply_action_reveal_mine_is_valid(board: Board):
    game = Game(RULES, SEED)
    game.reveal(*CENTER)
    mine = hidden(game.observe(), True, board)[0]

    assert apply_action(game, Action(ActionKind.REVEAL, *mine))
    assert game.status == GameStatus.LOST


def test_play_game_reveals_safe_cells_to_win(board: Board):
    def choose(obs: Observation) -> Action:
        row, col = hidden(obs, False, board)[0]
        # mark every other reveal as a guess
        return Action(
            ActionKind.REVEAL, row, col, is_guess=agent.calls % 2 == 0
        )

    agent = ScriptedAgent(choose)
    record = play_game(Game(RULES, SEED), agent, 7)

    assert record.status == GameStatus.WON
    assert record.reveals == agent.calls
    assert record.guesses == agent.calls // 2
    assert record.safe_cells_revealed == board.safe_cells
    assert record.total_safe_cells == board.safe_cells
    assert record.time_seconds >= 0


def test_play_game_records_its_inputs():
    agent = ScriptedAgent(lambda obs: Action(ActionKind.REVEAL, -1, -1))
    record = play_game(Game(RULES, SEED), agent, 7)

    assert agent.reset_seed == 7
    assert record.seed == SEED
    assert record.agent_name == "scripted"
    assert record.agent_seed == 7


def test_play_game_counts_losing_reveal(board: Board):
    agent = ScriptedAgent(
        lambda obs: Action(ActionKind.REVEAL, *hidden(obs, True, board)[0])
    )
    record = play_game(Game(RULES, SEED), agent, 0)

    assert record.status == GameStatus.LOST
    assert record.reveals == 1
    assert record.guesses == 0


def test_play_game_does_not_count_flags_as_reveals(board: Board):
    def choose(obs: Observation) -> Action:
        unflagged_mines = [
            cell for cell in hidden(obs, True, board) if obs.flags[cell] == 0
        ]
        if unflagged_mines:
            return Action(ActionKind.FLAG, *unflagged_mines[0], flags=1)
        return Action(ActionKind.REVEAL, *hidden(obs, False, board)[0])

    agent = ScriptedAgent(choose)
    record = play_game(Game(RULES, SEED), agent, 0)

    assert record.status == GameStatus.WON
    assert record.reveals == agent.calls - RULES.total_mines


@pytest.mark.parametrize(
    "action",
    [
        Action(ActionKind.REVEAL, -1, -1),
        Action(ActionKind.REVEAL, *CENTER),
        # agents can't cycle flags
        Action(ActionKind.FLAG, 0, 5, flags=None),
    ],
)
def test_play_game_aborts_after_max_fails(action: Action):
    agent = ScriptedAgent(lambda obs: action)
    record = play_game(Game(RULES, SEED), agent, 0)

    assert record.status == GameStatus.ABORTED
    assert agent.calls == MAX_FAILS
    assert record.reveals == 0


def test_play_game_aborts_when_out_of_actions(board: Board):
    # toggling a flag is always valid, so only the budget can stop it
    def choose(obs: Observation) -> Action:
        cell = hidden(obs, True, board)[0]
        return Action(ActionKind.FLAG, *cell, flags=1 - int(obs.flags[cell]))

    agent = ScriptedAgent(choose)
    record = play_game(Game(RULES, SEED), agent, 0)

    assert record.status == GameStatus.ABORTED
    assert agent.calls == RULES.height * RULES.width * (
        RULES.max_mines_per_tile + 2
    )


def test_play_game_hook_sees_each_step_after_it_is_applied(board: Board):
    steps: list[tuple[Action | None, bool]] = []

    def on_step(game: Game, action: Action | None) -> None:
        cell = CENTER if action is None else (action.row, action.col)
        revealed = game.observe().clues[cell] != HIDDEN_CLUE
        steps.append((action, bool(revealed)))

    agent = ScriptedAgent(
        lambda obs: Action(ActionKind.REVEAL, *hidden(obs, False, board)[0])
    )
    record = play_game(Game(RULES, SEED), agent, 0, on_step=on_step)

    assert steps[0] == (None, True)
    assert len(steps) == agent.calls + 1
    assert all(revealed for _, revealed in steps)
    assert record.status == GameStatus.WON


def test_play_game_hook_can_abort(board: Board):
    def on_step(game: Game, action: Action | None) -> None:
        if action is not None:
            game.abort()

    agent = ScriptedAgent(
        lambda obs: Action(ActionKind.REVEAL, *hidden(obs, False, board)[0])
    )
    record = play_game(Game(RULES, SEED), agent, 0, on_step=on_step)

    assert record.status == GameStatus.ABORTED
    assert agent.calls == 1
    assert record.reveals == 1


def test_play_game_requires_a_new_game():
    game = Game(RULES, SEED)
    game.reveal(*CENTER)

    with pytest.raises(AssertionError):
        play_game(
            game, ScriptedAgent(lambda obs: Action(ActionKind.REVEAL, 0, 0)), 0
        )


def test_compare_agents_plays_the_same_boards_for_each_agent():
    agents = [AGENTS["random"], AGENTS["csp"]]
    boards = list(compare_agents(RULES, agents, 3, seed=10, agent_seed=20))

    assert len(boards) == 3
    for i, records in enumerate(boards):
        assert [r.agent_name for r in records] == ["random", "csp"]
        assert {r.seed for r in records} == {10 + i}
        assert {r.agent_seed for r in records} == {20 + i}
        # same board, so the same number of safe cells
        assert len({r.total_safe_cells for r in records}) == 1


def test_compare_agents_matches_play_game():
    (records,) = compare_agents(RULES, [AGENTS["csp"]], 1, SEED, 3)

    expected = play_game(Game(RULES, SEED), AGENTS["csp"](), 3)
    assert records[0].status == expected.status
    assert records[0].safe_cells_revealed == expected.safe_cells_revealed
    assert records[0].guesses == expected.guesses


def record(
    status: GameStatus = GameStatus.LOST,
    *,
    revealed: int = 5,
    reveals: int = 4,
    guesses: int = 1,
    time: float = 1.0,
    name: str = "a",
    nodes: int | None = None,
    backtracks: int | None = None,
) -> GameRecord:
    """Make a record with only the fields the summary reads."""
    return GameRecord(
        status=status,
        safe_cells_revealed=revealed,
        total_safe_cells=10,
        reveals=reveals,
        guesses=guesses,
        time_seconds=time,
        seed=0,
        agent_name=name,
        agent_seed=0,
        nodes=nodes,
        backtracks=backtracks,
    )


def test_summarize():
    summary = summarize(
        [
            record(GameStatus.WON, revealed=10, guesses=0, time=2.0),
            record(revealed=2, guesses=3, time=4.0),
            record(GameStatus.ABORTED, revealed=6, guesses=5, time=0.5),
        ]
    )

    assert summary.agent_name == "a"
    assert (summary.games, summary.wins, summary.aborted) == (3, 1, 1)
    assert summary.win_rate == pytest.approx(1 / 3)
    assert summary.cleared.mean == pytest.approx(0.6)
    assert summary.cleared.median == pytest.approx(0.6)
    assert summary.cleared.best == pytest.approx(1.0)
    assert summary.guesses.mean == pytest.approx(8 / 3)
    assert summary.guesses.median == 3
    assert summary.guesses.best == 0
    assert summary.reveals.best is None
    assert summary.time_per_game.best == 0.5
    assert summary.time_per_reveal is not None
    assert summary.time_per_reveal.best == pytest.approx(0.125)


def test_summarize_skips_games_without_reveals_for_time_per_reveal():
    summary = summarize([record(reveals=0, time=0.0), record(time=2.0)])

    assert summary.time_per_reveal is not None
    assert summary.time_per_reveal.mean == pytest.approx(0.5)
    assert summarize([record(reveals=0)]).time_per_reveal is None


@pytest.mark.parametrize("records", [[], [record(name="a"), record(name="b")]])
def test_summarize_rejects_bad_records(records: list[GameRecord]):
    with pytest.raises(ValueError):
        summarize(records)


def test_play_game_records_search_work_for_searching_agents():
    agent = AGENTS["csp"]()
    # a dense board leaves frontiers that need real search
    result = play_game(Game(Rules(9, 9, 30, 1), 2), agent, 0)

    assert result.nodes is not None and result.nodes > 0
    assert result.backtracks is not None
    assert (result.nodes, result.backtracks) == (
        agent.stats.nodes,
        agent.stats.backtracks,
    )


def test_play_game_has_no_search_work_for_other_agents():
    result = play_game(Game(RULES, SEED), AGENTS["random"](), 0)

    assert result.nodes is None
    assert result.backtracks is None


def test_play_game_search_work_is_per_game():
    agent = AGENTS["probabilistic"]()
    first = play_game(Game(RULES, SEED), agent, 0)
    again = play_game(Game(RULES, SEED), agent, 0)

    assert first.nodes == again.nodes
    assert first.backtracks == again.backtracks


def test_summarize_search_work():
    summary = summarize(
        [
            record(nodes=10, backtracks=4),
            record(nodes=30, backtracks=0),
            record(nodes=2, backtracks=1),
        ]
    )

    assert summary.nodes is not None and summary.backtracks is not None
    assert summary.nodes.mean == pytest.approx(14)
    assert (summary.nodes.median, summary.nodes.best) == (10, 2)
    assert (summary.backtracks.median, summary.backtracks.best) == (1, 0)


def test_summarize_without_search_work():
    summary = summarize([record(), record()])

    assert summary.nodes is None
    assert summary.backtracks is None


def test_compare_agents_on_game_sees_each_finished_game():
    seen: list[tuple[GameStatus, GameRecord]] = []
    agents = [AGENTS["random"], AGENTS["csp"]]
    boards = list(
        compare_agents(
            RULES,
            agents,
            2,
            seed=0,
            agent_seed=0,
            on_game=lambda game, rec: seen.append((game.status, rec)),
        )
    )

    assert [rec for _, rec in seen] == [r for recs in boards for r in recs]
    assert all(status == rec.status for status, rec in seen)


def test_write_records_csv(tmp_path):
    boards = [
        [record(GameStatus.WON, revealed=10, name="a", nodes=7, backtracks=2)],
        [record(reveals=0, time=0.0, name="a")],
    ]
    path = tmp_path / "games.csv"
    write_records_csv(path, boards, RULES, 1)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(RECORD_COLUMNS)
    first = dict(zip(RECORD_COLUMNS, lines[1].split(","), strict=True))
    assert first["game"] == "1"
    assert (first["status"], first["won"]) == ("won", "1")
    assert float(first["cleared_fraction"]) == 1.0
    assert float(first["time_per_reveal_seconds"]) == 0.25
    assert (first["nodes"], first["backtracks"]) == ("7", "2")
    assert (first["width"], first["max_stack"], first["radius"]) == (
        "9",
        "1",
        "1",
    )
    second = dict(zip(RECORD_COLUMNS, lines[2].split(","), strict=True))
    assert second["game"] == "2"
    assert second["won"] == "0"
    assert second["time_per_reveal_seconds"] == ""
    assert second["nodes"] == ""


def test_write_summary_csv(tmp_path):
    summaries = [
        summarize(
            [record(nodes=4, backtracks=1), record(nodes=8, backtracks=3)]
        ),
        summarize([record(name="b")]),
    ]
    path = tmp_path / "summary.csv"
    write_summary_csv(path, summaries)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(SUMMARY_COLUMNS)
    a = dict(zip(SUMMARY_COLUMNS, lines[1].split(","), strict=True))
    assert (a["agent"], a["games"], a["wins"]) == ("a", "2", "0")
    assert float(a["nodes_mean"]) == 6.0
    assert float(a["nodes_best"]) == 4.0
    assert a["reveals_best"] == ""
    b = dict(zip(SUMMARY_COLUMNS, lines[2].split(","), strict=True))
    assert b["nodes_mean"] == b["backtracks_best"] == ""
