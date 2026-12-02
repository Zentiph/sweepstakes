"""Tests for the command line interface."""

import csv
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from sweepstakes import __main__
from sweepstakes.agents import AGENTS
from sweepstakes.cli import (
    COMMAND_ERROR,
    FLAG_ERRORS,
    HELP,
    MINE_KEY,
    PARSE_ERROR,
    REVEAL_ERRORS,
    apply_command,
    ask_choice,
    csv_paths,
    describe_action,
    parse_agent_names,
    tile_blocks,
    parse_args,
    pause,
    run,
    use_color,
)
from sweepstakes.game import Board, Game
from sweepstakes.types import (
    Action,
    ActionKind,
    FlagResult,
    GameStatus,
    RevealResult,
    Rules,
)

BOARD = ["--width", "9", "--height", "9", "--mines", "10", "--max-stack", "1"]
# a 3x3 board where revealing the center is an instant win
TINY = ["--width", "3", "--height", "3", "--mines", "8", "--max-stack", "1"]
TINY_GAME = [*TINY, "--seed", "0", "--radius", "0"]
WATCH_GAME = [*BOARD, "--seed", "4", "--radius", "1", "--agent", "random"]


def feed(monkeypatch: pytest.MonkeyPatch, *lines: str) -> Iterator[str]:
    """Answer `input()` prompts with the given lines, then end of input."""
    answers = iter(lines)

    def fake_input(prompt: str = "") -> str:
        try:
            return next(answers)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", fake_input)
    return answers


def test_parse_args_defaults_to_asking_everything():
    args = parse_args([])

    assert args.mode is None
    assert args.width is None
    assert args.seed is None
    assert args.agent is None
    assert args.delay is None
    assert not args.step


def test_parse_args_reads_presets():
    args = parse_args(
        ["--mode", "watch", *BOARD, "--seed", "4", "--radius", "1"]
        + ["--agent", "random", "--agent-seed", "2", "--delay", "0.5"]
    )

    assert args.mode == "watch"
    assert (args.width, args.height, args.mines, args.max_stack) == (
        9,
        9,
        10,
        1,
    )
    assert (args.seed, args.radius) == (4, 1)
    assert (args.agent, args.agent_seed, args.delay) == ("random", 2, 0.5)


@pytest.mark.parametrize(
    "argv",
    [
        ["--width", "0"],
        ["--mines", "-1"],
        ["--seed", "-1"],
        ["--agent-seed", "-1"],
        ["--radius", "-1"],
        ["--delay", "-1"],
        ["--delay", "1", "--step"],
        ["--mode", "fly"],
        ["--agent", "nobody"],
        # presets that can never make a game
        ["--width", "1", "--height", "1", "--mines", "2", "--max-stack", "1"],
        ["--width", "1", "--height", "1", "--mines", "1", "--max-stack", "1"],
        [*BOARD, "--mines", "80", "--radius", "1"],
    ],
)
def test_parse_args_rejects_bad_presets(argv: list[str]):
    with pytest.raises(SystemExit):
        parse_args(argv)


def test_ask_choice_matches_case_insensitively(monkeypatch: pytest.MonkeyPatch):
    feed(monkeypatch, "nope", "RANDOM")

    assert ask_choice("Agent: ", ["Random"]) == "Random"


def test_describe_action():
    game = Game(Rules(9, 9, 10, 1), 0)
    game.reveal(4, 4)

    assert describe_action(game, None) == "reveal (4, 4) [opening]"
    assert (
        describe_action(game, Action(ActionKind.REVEAL, 3, 4, is_guess=True))
        == "reveal (3, 4) [guess]"
    )
    assert (
        describe_action(game, Action(ActionKind.REVEAL, 3, 4))
        == "reveal (3, 4)"
    )
    assert (
        describe_action(game, Action(ActionKind.FLAG, 1, 2, flags=1))
        == "flag (1, 2) to 1"
    )


def test_run_watch_with_presets_needs_no_input(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    feed(monkeypatch, "n")
    run(
        ["--mode", "watch", *BOARD, "--seed", "4", "--radius", "1"]
        + ["--agent", "random", "--agent-seed", "4", "--delay", "0"]
    )

    out = capsys.readouterr().out
    assert "reveal (4, 4) [opening]" in out
    assert "Result: lost" in out
    assert "Reveals: 7" in out


def test_run_rejects_negative_seed_prompt(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    answers = feed(monkeypatch, "-1", "0", "1", "q")
    run(["--mode", "play", *BOARD])

    assert "Invalid input" in capsys.readouterr().out
    assert next(answers, None) is None


def test_run_reasks_rules_when_preset_radius_does_not_fit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    # 3x3 board with 1 mine leaves no room around a radius 1 safe zone
    answers = feed(monkeypatch, "3", "3", "1", "1", "9", "9", "10", "1", "q")
    run(["--mode", "play", "--seed", "0", "--radius", "1"])

    out = capsys.readouterr().out
    assert "Not enough room" in out
    assert out.count("Selected rules") == 2
    assert next(answers, None) is None


def test_run_watch_abort_then_quit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    feed(monkeypatch, "w", "", "a", "w", "q")
    run(
        [*BOARD, "--seed", "4", "--radius", "1"]
        + ["--agent", "random"]
        + ["--agent-seed", "4", "--step"]
    )

    out = capsys.readouterr().out
    assert out.count("Result: aborted") == 2
    assert "Play again" not in out


WATCH_PRESETS = ["--mode", "watch", *WATCH_GAME, "--agent-seed", "4"]
WATCH_PRESETS += ["--delay", "1"]


def test_run_watch_ctrl_c_during_pause_asks_to_play_again(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    # with every option preset, a new game would otherwise start on its own
    monkeypatch.setattr("sweepstakes.cli.sleep", interrupt)
    answers = feed(monkeypatch, "n")
    run(WATCH_PRESETS)

    out = capsys.readouterr().out
    assert out.count("Result: aborted") == 1
    assert next(answers, None) is None


def test_run_watch_ctrl_c_while_agent_thinks_asks_to_play_again(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setattr(AGENTS["random"], "act", interrupt)
    answers = feed(monkeypatch, "y", "n")
    monkeypatch.setattr("sweepstakes.cli.sleep", lambda _: None)
    run(WATCH_PRESETS)

    assert capsys.readouterr().out.count("Game aborted.") == 2
    assert next(answers, None) is None


def test_registry_names_match_agents():
    for name, agent_cls in AGENTS.items():
        assert agent_cls.name == name


@pytest.fixture
def started() -> Game:
    game = Game(Rules(9, 9, 10, 1), 4)
    game.reveal(4, 4)
    return game


@pytest.mark.parametrize(
    ("line", "error"),
    [
        ("r 8 1", None),
        ("R 8 1", None),
        ("  r   8   1  ", None),
        ("f 0 5", None),
        ("f 0 5 1", None),
        ("r 4 4", REVEAL_ERRORS[RevealResult.ALREADY_REVEALED]),
        ("r 9 0", REVEAL_ERRORS[RevealResult.OFF_BOARD]),
        ("f 0 5 2", FLAG_ERRORS[FlagResult.INVALID_FLAG_COUNT]),
        ("f -1 0", FLAG_ERRORS[FlagResult.OFF_BOARD]),
        ("", COMMAND_ERROR),
        ("x 0 0", COMMAND_ERROR),
        ("r 0", COMMAND_ERROR),
        ("r 0 0 0", COMMAND_ERROR),
        ("f 0 0 0 0", COMMAND_ERROR),
        ("r a b", COMMAND_ERROR),
    ],
)
def test_apply_command(started: Game, line: str, error: str | None):
    assert apply_command(started, line) == error


def test_apply_command_flag_before_first_reveal():
    game = Game(Rules(9, 9, 10, 1), 4)

    assert (
        apply_command(game, "f 0 0")
        == FLAG_ERRORS[FlagResult.BOARD_NOT_GENERATED]
    )


def test_apply_command_flag_cycles(started: Game):
    apply_command(started, "f 0 5")

    assert started.observe().flags[0, 5] == 1


@pytest.mark.parametrize(("line", "stop"), [("", ""), ("x", ""), ("a", "a")])
def test_pause_waits_for_enter(
    monkeypatch: pytest.MonkeyPatch, started: Game, line: str, stop: str
):
    feed(monkeypatch, line)

    assert pause(started, None) == stop
    assert started.game_over == (stop == "a")


def test_pause_quit_aborts(monkeypatch: pytest.MonkeyPatch, started: Game):
    feed(monkeypatch, "Q")

    assert pause(started, None) == "q"
    assert started.status == GameStatus.ABORTED


def interrupt(*args: object) -> str:
    raise KeyboardInterrupt


def test_pause_ctrl_c_at_enter_prompt_aborts(
    monkeypatch: pytest.MonkeyPatch, started: Game
):
    monkeypatch.setattr("builtins.input", interrupt)

    assert pause(started, None) == "i"
    assert started.status == GameStatus.ABORTED


def test_pause_sleeps_for_delay(monkeypatch: pytest.MonkeyPatch, started: Game):
    slept: list[float] = []
    monkeypatch.setattr("sweepstakes.cli.sleep", slept.append)

    assert pause(started, 0.25) == ""
    assert slept == [0.25]
    assert not started.game_over


def test_pause_ctrl_c_during_sleep_aborts(
    monkeypatch: pytest.MonkeyPatch, started: Game
):
    monkeypatch.setattr("sweepstakes.cli.sleep", interrupt)

    assert pause(started, 1) == "i"
    assert started.status == GameStatus.ABORTED


def test_run_play_win(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    answers = feed(monkeypatch, "h", "zzz", "r 1 1", "n")
    run(["--mode", "play", *TINY_GAME])

    out = capsys.readouterr().out
    assert out.count(HELP) == 2  # at the start, and for h
    assert COMMAND_ERROR in out
    assert "You won!" in out
    assert MINE_KEY not in out
    assert next(answers, None) is None


def test_parse_args_color_defaults_to_auto():
    assert parse_args([]).color == "auto"


def test_use_color_choices(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("sweepstakes.cli.supports_color", lambda: True)

    assert use_color("always")
    assert not use_color("never")
    assert use_color("auto")


@pytest.mark.parametrize(
    ("choice", "colored"), [("always", True), ("never", False)]
)
def test_run_color_option(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    choice: str,
    colored: bool,
):
    feed(monkeypatch, "r 1 1", "n")
    run(["--mode", "play", "--color", choice, *TINY_GAME])

    assert ("\033[" in capsys.readouterr().out) == colored


def test_run_color_auto_is_off_when_captured(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    feed(monkeypatch, "r 1 1", "n")
    run(["--mode", "play", *TINY_GAME])

    assert "\033[" not in capsys.readouterr().out


def test_run_play_loss_shows_mines(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    board = Board(Rules(9, 9, 10, 1), 4, (4, 4))
    mine_row, mine_col = (int(i) for i in np.argwhere(board.counts > 0)[0])
    feed(monkeypatch, "r 4 4", f"r {mine_row} {mine_col}", "n")
    run(["--mode", "play", *BOARD, "--seed", "4", "--radius", "1"])

    out = capsys.readouterr().out
    assert "You lost!" in out
    assert MINE_KEY in out
    assert " X" in out


def test_run_play_again_starts_a_new_game(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    answers = feed(monkeypatch, "r 1 1", "y", "r 1 1", "N")
    run(["--mode", "play", *TINY_GAME])

    assert capsys.readouterr().out.count("You won!") == 2
    assert next(answers, None) is None


def test_run_play_abort_starts_a_new_game(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    answers = feed(monkeypatch, "a", "q")
    run(["--mode", "play", *TINY_GAME])

    out = capsys.readouterr().out
    assert "Game aborted." in out
    assert out.count("Selected rules") == 2
    assert next(answers, None) is None


def test_run_asks_mode_until_valid(monkeypatch: pytest.MonkeyPatch, capsys):
    answers = feed(monkeypatch, "x", "Q")
    run([])

    assert PARSE_ERROR in capsys.readouterr().out
    assert next(answers, None) is None


def test_run_mode_prompt_starts_each_game(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    answers = feed(monkeypatch, "p", "r 1 1", "y", "q")
    run(TINY_GAME)

    assert "You won!" in capsys.readouterr().out
    assert next(answers, None) is None


def test_run_end_of_input_exits_cleanly(monkeypatch: pytest.MonkeyPatch):
    feed(monkeypatch)

    run(["--mode", "play"])


def test_run_ctrl_c_exits_cleanly(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("builtins.input", interrupt)

    run([])


def test_run_reasks_invalid_rules(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    answers = feed(
        monkeypatch,
        *[
            "abc",
            "0",
            "1",
            "1",
            "5",
            "1",
        ],  # not a number, too small, too many mines
        *["3", "3", "8", "1"],
        *["0", "0"],  # seed and radius
        "q",
    )
    run(["--mode", "play"])

    out = capsys.readouterr().out
    assert out.count(PARSE_ERROR) == 2
    assert "Total mines must be" in out
    assert out.count("Selected rules") == 1
    assert next(answers, None) is None


def test_run_reasks_prompted_radius_that_does_not_fit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    answers = feed(monkeypatch, "0", "1", "0", "0", "q")
    run(["--mode", "play", *TINY[:4], "--mines", "1", "--max-stack", "1"])

    out = capsys.readouterr().out
    assert "Not enough room" in out
    assert out.count("Selected rules") == 1
    assert next(answers, None) is None


def test_run_watch_prompts_for_agent_and_pacing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    answers = feed(
        monkeypatch,
        *["nope", "Random"],  # agent
        "4",  # agent seed
        *["x", "-1", ""],  # pacing: blank steps with Enter
        *["", "q"],  # one step, then quit
    )
    run(["--mode", "watch", *BOARD, "--seed", "4", "--radius", "1"])

    out = capsys.readouterr().out
    assert f"Agents: {', '.join(sorted(AGENTS))}" in out
    assert out.count(PARSE_ERROR) == 3
    assert out.count("[guess]") == 1
    assert "Result: aborted" in out
    assert next(answers, None) is None


def test_run_watch_play_again(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    answers = feed(monkeypatch, "y", "n")
    run(["--mode", "watch", *WATCH_GAME, "--agent-seed", "4", "--delay", "0"])

    assert capsys.readouterr().out.count("Result: lost") == 2
    assert next(answers, None) is None


def test_run_watch_win_hides_mine_key(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    feed(monkeypatch, "n")
    run(
        ["--mode", "watch", *TINY_GAME, "--agent", "random"]
        + ["--agent-seed", "0", "--delay", "0"]
    )

    out = capsys.readouterr().out
    assert "Result: won" in out
    assert "Cleared: 1/1 safe cells" in out
    assert MINE_KEY not in out


def test_main_reads_command_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setattr("sys.argv", ["sweepstakes", "-h"])

    with pytest.raises(SystemExit) as exit_info:
        __main__.main()

    assert exit_info.value.code == 0
    assert "--mode" in capsys.readouterr().out


def test_run_watch_prompted_delay(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    slept: list[float] = []
    monkeypatch.setattr("sweepstakes.cli.sleep", slept.append)
    answers = feed(monkeypatch, "0.5", "n")
    run(["--mode", "watch", *WATCH_GAME, "--agent-seed", "4"])

    assert "Result: lost" in capsys.readouterr().out
    assert slept and set(slept) == {0.5}
    assert next(answers, None) is None


COMPARE = ["--mode", "compare", *BOARD, "--seed", "0", "--radius", "1"]
COMPARE_PRESETS = [*COMPARE, "--agents", "random", "csp", "--games", "3"]
COMPARE_PRESETS += ["--agent-seed", "0", "--no-csv", "--no-show-boards"]


def test_parse_args_reads_compare_presets():
    args = parse_args(COMPARE_PRESETS)

    assert args.mode == "compare"
    assert args.agents == ["random", "csp"]
    assert args.games == 3


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        (["csp", "random"], ["csp", "random"]),
        (["csp", "csp", "random", "csp"], ["csp", "random"]),
        (["csp", "all"], list(AGENTS)),
        (["csp", "csp"], None),
        (["csp"], None),
        ([], None),
    ],
)
def test_parse_agent_names(names: list[str], expected: list[str] | None):
    assert parse_agent_names(names) == expected


@pytest.mark.parametrize(
    "argv",
    [
        ["--agents", "csp"],
        ["--agents", "csp", "csp"],
        ["--agents", "nobody", "csp"],
        ["--games", "0"],
    ],
)
def test_parse_args_rejects_bad_compare_presets(argv: list[str]):
    with pytest.raises(SystemExit):
        parse_args(argv)


def test_run_compare_with_presets_needs_no_input(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    answers = feed(monkeypatch, "n")
    run(COMPARE_PRESETS)

    out = capsys.readouterr().out
    assert "Played 3/3 games" in out
    assert "board seeds 0-2, agent seeds 0-2" in out
    for title in ("Wins", "Safe cells cleared", "Guesses per game"):
        assert title in out
    assert "best (max)" in out
    assert "best (min)" in out
    assert "Warning" not in out
    # random doesn't search, so its search rows are blank
    nodes_table = out.split("Search nodes per game")[1].split("\n\n")[0]
    assert "Backtracks per game" in out
    assert any(
        line.split() == ["random", "-", "-", "-"]
        for line in nodes_table.splitlines()
    )
    assert any(
        line.split()[0] == "csp" and line.split()[1] != "-"
        for line in nodes_table.splitlines()[2:]
    )
    assert next(answers, None) is None


def test_run_compare_prompts_for_agents_games_and_seed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    answers = feed(
        monkeypatch, "csp", "csp nobody", "all", "0", "2", "5", "", "", "n"
    )
    run(COMPARE)

    out = capsys.readouterr().out
    assert out.count(PARSE_ERROR) == 3
    assert "agent seeds 5-6" in out
    for name in AGENTS:
        assert f"  {name}" in out
    assert next(answers, None) is None


def test_run_compare_mode_prompt(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    answers = feed(monkeypatch, "c", "n")
    run(COMPARE_PRESETS[2:])

    assert "Played 3/3 games" in capsys.readouterr().out
    assert next(answers, None) is None


def test_run_compare_ctrl_c_shows_results_so_far(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    games_started = 0
    real_reset = AGENTS["csp"].reset

    def reset_then_interrupt(self: object, seed: int) -> None:
        nonlocal games_started
        games_started += 1
        if games_started > 2:
            raise KeyboardInterrupt
        real_reset(self, seed)  # type: ignore[arg-type]

    monkeypatch.setattr(AGENTS["csp"], "reset", reset_then_interrupt)
    answers = feed(monkeypatch, "n")
    run(
        [
            *COMPARE,
            "--agents",
            "random",
            "csp",
            "--games",
            "5",
            "--agent-seed",
            "0",
            "--no-show-boards",
            "--no-csv",
        ]
    )

    out = capsys.readouterr().out
    assert "Comparison stopped after 2/5 games." in out
    assert "board seeds 0-1" in out
    assert "Wins" in out
    assert next(answers, None) is None


def test_run_compare_ctrl_c_before_any_game(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setattr(AGENTS["random"], "act", interrupt)
    answers = feed(monkeypatch, "n")
    run(COMPARE_PRESETS)

    out = capsys.readouterr().out
    assert "stopped after 0/3 games" in out
    assert "nothing to compare" in out
    assert "Wins" not in out
    assert next(answers, None) is None


@pytest.mark.parametrize(
    ("argv", "warning"),
    [
        (
            [*COMPARE_PRESETS, "--agent", "csp", "--step", "--color", "never"],
            "Warning: compare mode ignores --color, --agent, --step.",
        ),
        (
            [*WATCH_PRESETS, "--agents", "all", "--games", "2"],
            "Warning: watch mode ignores --agents, --games.",
        ),
        (
            ["--mode", "play", *TINY_GAME, "--agent-seed", "1", "--delay", "0"],
            "Warning: play mode ignores --agent-seed, --delay.",
        ),
    ],
)
def test_run_warns_about_unused_options(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    warning: str,
):
    monkeypatch.setattr("sweepstakes.cli.sleep", lambda _: None)
    feed(monkeypatch, "r 1 1", "n")
    run(argv)

    assert capsys.readouterr().out.count(warning) == 1


def test_run_warns_once_per_mode(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    answers = feed(monkeypatch, "p", "r 1 1", "y", "p", "r 1 1", "y", "q")
    run([*TINY_GAME, "--games", "2"])

    assert capsys.readouterr().out.count("Warning") == 1
    assert next(answers, None) is None


def test_run_watch_summary_shows_search_work(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    feed(monkeypatch, "n")
    run(
        ["--mode", "watch", *BOARD, "--seed", "4", "--radius", "1"]
        + ["--agent", "csp", "--agent-seed", "4", "--delay", "0"]
    )

    out = capsys.readouterr().out
    assert "Search nodes: " in out
    assert "Backtracks: " in out


def test_run_watch_summary_hides_search_work_for_non_searchers(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    feed(monkeypatch, "n")
    run(WATCH_PRESETS[:-2] + ["--delay", "0"])

    out = capsys.readouterr().out
    assert "Result:" in out
    assert "Search nodes" not in out


SHOW_BOARDS = [*COMPARE_PRESETS[:-1], "--show-boards", "--color", "never"]


def test_run_compare_show_boards(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setenv("COLUMNS", "200")
    answers = feed(monkeypatch, "n")
    run(SHOW_BOARDS)

    out = capsys.readouterr().out
    assert out.count(MINE_KEY) == 1
    assert "Game 1/3 (board seed 0, agent seed 0)" in out
    assert "Game 3/3 (board seed 2, agent seed 2)" in out
    assert "Played" not in out
    # the two boards share rows, so each title line holds both agents
    titles = [line for line in out.splitlines() if line.startswith("random: ")]
    assert len(titles) == 3
    assert all("    csp: " in line for line in titles)
    assert "Warning" not in out
    assert "\x1b[" not in out
    assert next(answers, None) is None


def test_run_compare_show_boards_prompt(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    answers = feed(monkeypatch, "y", "n")
    run(COMPARE_PRESETS[:-1])

    assert "Game 3/3" in capsys.readouterr().out
    assert next(answers, None) is None


def test_run_compare_show_boards_colors_boards(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    feed(monkeypatch, "n")
    run([*SHOW_BOARDS[:-1], "always"])

    assert "\x1b[" in capsys.readouterr().out


def test_run_compare_warns_about_color_without_boards(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    feed(monkeypatch, "n")
    run([*COMPARE_PRESETS, "--color", "always"])

    out = capsys.readouterr().out
    assert "Warning: compare mode ignores --color." in out
    assert "\x1b[" not in out


def test_run_play_warns_about_show_boards(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    feed(monkeypatch, "r 1 1", "n")
    run(["--mode", "play", *TINY_GAME, "--show-boards"])

    out = capsys.readouterr().out
    assert "Warning: play mode ignores --show-boards/--no-show-boards." in out


def block(name: str, width: int, height: int = 2) -> list[str]:
    """A block of `height` lines, each `width` wide, filled with `name`."""
    return [name * width] * height


@pytest.mark.parametrize(
    ("columns", "count", "per_row"),
    [
        (200, 2, 2),
        (200, 4, 4),
        (40, 4, 4),
        (30, 4, 2),  # 3 fit, but 4 go 2 by 2
        (10, 3, 1),  # too narrow for even one still shows one per row
        (30, 3, 3),
    ],
)
def test_tile_blocks_fits_the_terminal(
    monkeypatch: pytest.MonkeyPatch, columns: int, count: int, per_row: int
):
    monkeypatch.setenv("COLUMNS", str(columns))
    names = "abcd"[:count]
    grid = tile_blocks([block(name, 6) for name in names])

    first_line = grid.splitlines()[0]
    assert first_line.split() == [n * 6 for n in names[:per_row]]


def test_tile_blocks_pads_by_visible_width(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("COLUMNS", "200")
    styled = "\x1b[1mab\x1b[0m"
    grid = tile_blocks([[styled, "abcd"], ["x"]])

    first, second = grid.splitlines()
    # the styled line is padded to 4 visible characters, then the gap
    assert first == styled + "  " + "    " + "x"
    assert second == "abcd"


def test_tile_blocks_empty():
    assert tile_blocks([]) == ""


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


CSV_RUN = [*COMPARE_PRESETS[:-2], "--no-show-boards"]  # without --no-csv


def test_run_compare_saves_csv(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
):
    answers = feed(monkeypatch, "n")
    run([*CSV_RUN, "--csv", str(tmp_path / "results.csv")])

    out = capsys.readouterr().out
    assert f"Saved every game to {tmp_path / 'results.csv'}" in out
    assert f"Saved the summary to {tmp_path / 'results_summary.csv'}" in out
    assert next(answers, None) is None

    rows = read_csv(tmp_path / "results.csv")
    assert [(r["game"], r["agent"]) for r in rows] == [
        ("1", "random"),
        ("1", "csp"),
        ("2", "random"),
        ("2", "csp"),
        ("3", "random"),
        ("3", "csp"),
    ]
    assert [r["board_seed"] for r in rows[::2]] == ["0", "1", "2"]
    assert {r["nodes"] for r in rows if r["agent"] == "random"} == {""}
    assert all(r["nodes"] != "" for r in rows if r["agent"] == "csp")
    assert {(r["width"], r["mines"], r["radius"]) for r in rows} == {
        ("9", "10", "1")
    }

    summary = read_csv(tmp_path / "results_summary.csv")
    assert [r["agent"] for r in summary] == ["random", "csp"]
    assert all(r["games"] == "3" for r in summary)
    assert summary[0]["nodes_mean"] == ""
    assert summary[1]["nodes_mean"] != ""
    assert summary[1]["reveals_best"] == ""


def test_run_compare_csv_never_replaces_files(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
):
    (tmp_path / "results.csv").write_text("keep me")
    feed(monkeypatch, "n")
    run([*CSV_RUN, "--csv", str(tmp_path / "results.csv")])

    assert (tmp_path / "results.csv").read_text() == "keep me"
    assert len(read_csv(tmp_path / "results-2.csv")) == 6
    assert (tmp_path / "results-2_summary.csv").exists()


def test_run_compare_prompts_for_csv_path(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
):
    bad = tmp_path / "missing" / "dir" / "out"
    answers = feed(monkeypatch, str(bad), str(tmp_path / "out"), "n")
    run(CSV_RUN)

    out = capsys.readouterr().out
    assert "Couldn't save the results" in out
    assert (tmp_path / "out.csv").exists()
    assert (tmp_path / "out_summary.csv").exists()
    assert next(answers, None) is None


def test_run_compare_blank_csv_prompt_skips(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
):
    monkeypatch.chdir(tmp_path)
    answers = feed(monkeypatch, "  ", "n")
    run(CSV_RUN)

    assert "Saved" not in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []
    assert next(answers, None) is None


def test_run_compare_bad_preset_csv_path_does_not_loop(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
):
    answers = feed(monkeypatch, "n")
    run([*CSV_RUN, "--csv", str(tmp_path / "missing" / "out.csv")])

    assert "Couldn't save the results" in capsys.readouterr().out
    assert next(answers, None) is None


def test_run_compare_saves_games_finished_before_ctrl_c(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
):
    games_started = 0
    real_reset = AGENTS["csp"].reset

    def reset_then_interrupt(self: object, seed: int) -> None:
        nonlocal games_started
        games_started += 1
        if games_started > 2:
            raise KeyboardInterrupt
        real_reset(self, seed)  # type: ignore[arg-type]

    monkeypatch.setattr(AGENTS["csp"], "reset", reset_then_interrupt)
    feed(monkeypatch, "n")
    run([*CSV_RUN, "--csv", str(tmp_path / "partial.csv")])

    assert len(read_csv(tmp_path / "partial.csv")) == 4  # 2 games x 2 agents


def test_csv_paths(tmp_path: Path):
    assert csv_paths(tmp_path / "a.csv") == (
        tmp_path / "a.csv",
        tmp_path / "a_summary.csv",
    )
    assert csv_paths(tmp_path / "a") == (
        tmp_path / "a.csv",
        tmp_path / "a_summary.csv",
    )
    assert csv_paths(tmp_path / "a.tsv")[1] == tmp_path / "a_summary.tsv"

    # a taken summary name also moves the records
    (tmp_path / "a_summary.csv").touch()
    assert csv_paths(tmp_path / "a.csv") == (
        tmp_path / "a-2.csv",
        tmp_path / "a-2_summary.csv",
    )


@pytest.mark.parametrize(
    ("argv", "warning"),
    [
        (
            ["--mode", "play", *TINY_GAME, "--csv", "x.csv"],
            "Warning: play mode ignores --csv.",
        ),
        (
            ["--mode", "play", *TINY_GAME, "--no-csv"],
            "Warning: play mode ignores --no-csv.",
        ),
    ],
)
def test_run_play_warns_about_csv(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    warning: str,
):
    feed(monkeypatch, "r 1 1", "n")
    run(argv)

    assert warning in capsys.readouterr().out


def test_parse_args_rejects_csv_and_no_csv():
    with pytest.raises(SystemExit):
        parse_args(["--csv", "x.csv", "--no-csv"])
