"""A CLI for playing, watching, and comparing sweepstakes agents."""

import argparse
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from time import sleep

from .agents import AGENTS, Agent
from .ansi import supports_color, visible_width
from .experiments import (
    AgentSummary,
    Stat,
    compare_agents,
    play_game,
    summarize,
    write_records_csv,
    write_summary_csv,
)
from .game import Game
from .types import (
    Action,
    ActionKind,
    FlagResult,
    GameRecord,
    GameStatus,
    RevealResult,
    Rules,
)

__all__ = ["run"]

PARSE_ERROR = "Invalid input. Please try again."
"""Shown when a prompt's answer can't be used."""

COMMAND_ERROR = "Commands: r row col | f row col [count] | h | a | q"
"""Shown when a play mode command can't be parsed."""

STEP_PROMPT = "[Enter] next step | a: abort | q: quit "
"""The prompt between steps when watching with Enter."""

HELP = """Commands:
r row col: Reveal a cell
f row col: Cycle a cell's flags
f row col count: Set a cell's flags
h: Show this help
a: Abort this game and start a new one
q: Quit

Key:
n  = clue: n mines in the neighboring cells
.  = clue of 0
#  = hidden cell
Fn = cell with n flags"""
"""The play mode commands and board key, shown at the start and on `h`."""

MINE_KEY = """Mine key:
X  = exploded mine
*n = mine with n stacks"""
"""The key for the mines shown after a loss."""

REVEAL_ERRORS = {
    RevealResult.OFF_BOARD: "That cell is off the board.",
    RevealResult.ALREADY_REVEALED: "That cell is already revealed.",
    RevealResult.FLAGGED: "That cell is flagged. Unflag it first.",
    RevealResult.GAME_OVER: "The game is over.",
}
"""The message for each invalid reveal result."""

FLAG_ERRORS = {
    FlagResult.INVALID_FLAG_COUNT: "Invalid flag count for this board.",
    FlagResult.BOARD_NOT_GENERATED: "Reveal a cell before placing flags.",
    FlagResult.OFF_BOARD: "That cell is off the board.",
    FlagResult.ALREADY_REVEALED: "That cell is already revealed.",
    FlagResult.GAME_OVER: "The game is over.",
}
"""The message for each invalid flag result."""

MIN_COMPARED = 2
"""The fewest agents a comparison can have."""

MODE_OPTIONS = {
    "color": ("--color", {"play", "watch", "compare"}),
    "agent": ("--agent", {"watch"}),
    "agent_seed": ("--agent-seed", {"watch", "compare"}),
    "delay": ("--delay", {"watch"}),
    "step": ("--step", {"watch"}),
    "agents": ("--agents", {"compare"}),
    "games": ("--games", {"compare"}),
    "show_boards": ("--show-boards/--no-show-boards", {"compare"}),
    "csv": ("--csv", {"compare"}),
    "no_csv": ("--no-csv", {"compare"}),
}
"""
Each mode-specific option's destination, mapped to its flag and the modes
that use it. Options left out are used by every mode.
"""

BOARD_GAP = 4
"""Spaces between boards shown side by side."""


def run(argv: Sequence[str] | None = None) -> None:
    """Run the CLI, setting up and playing, watching, or comparing until quit.

    Args:
        argv (Sequence[str] | None, optional): The command line arguments.
        Defaults to None, which reads `sys.argv`.
    """
    args = parse_args(argv)
    color = use_color(args.color)
    warned_modes: set[str] = set()

    try:
        while True:
            mode = args.mode or ask_mode()
            if mode == "quit":
                break
            if mode not in warned_modes:
                warned_modes.add(mode)
                warn_unused(args, mode)

            game = ask_setup(args)
            if mode == "watch":
                keep_going = watch(game, args, color=color)
            elif mode == "compare":
                keep_going = compare(game, args, color=color)
            else:
                print(f"\n{HELP}\n")
                keep_going = play(game, color=color)
            if not keep_going:
                break
            print()
    except (EOFError, KeyboardInterrupt):
        # end of input or Ctrl-C during any prompt
        print()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line options.

    Every option is optional. Any option given skips its prompt, for every
    game in the session.

    Args:
        argv (Sequence[str] | None, optional): The arguments to parse.
        Defaults to None, which reads `sys.argv`.

    Returns:
        argparse.Namespace: The parsed options, None for any left out.
    """
    parser = argparse.ArgumentParser(
        prog="python -m sweepstakes",
        description="Play Minesweeper, watch an agent play it, or compare "
        + "agents over many games. Options skip their prompts; anything "
        + "left out is asked for. Options the chosen mode doesn't use are "
        + "ignored with a warning.",
    )
    parser.add_argument("--mode", choices=["play", "watch", "compare"])
    parser.add_argument(
        "--color",
        choices=["auto", "always", "never"],
        default="auto",
        help="color the board with ANSI escapes "
        + "(default: auto, if the terminal supports it)",
    )

    board = parser.add_argument_group("board")
    board.add_argument("--width", type=at_least(1))
    board.add_argument("--height", type=at_least(1))
    board.add_argument("--mines", type=at_least(0), help="total mines")
    board.add_argument(
        "--max-stack", type=at_least(1), help="max mines per tile"
    )
    board.add_argument(
        "--seed",
        type=at_least(0),
        help="board seed (the first game's, when comparing)",
    )
    board.add_argument("--radius", type=at_least(0), help="safe zone radius")

    watch = parser.add_argument_group("watch mode")
    watch.add_argument("--agent", choices=sorted(AGENTS))
    watch.add_argument(
        "--agent-seed",
        type=at_least(0),
        help="agent seed (the first game's, when comparing)",
    )
    pacing = watch.add_mutually_exclusive_group()
    pacing.add_argument(
        "--delay",
        type=non_negative_float,
        metavar="SECONDS",
        help="pause between steps",
    )
    pacing.add_argument(
        "--step", action="store_true", help="press Enter between steps"
    )

    compare = parser.add_argument_group("compare mode")
    compare.add_argument(
        "--agents",
        nargs="+",
        choices=[*sorted(AGENTS), "all"],
        metavar="NAME",
        help=f"{MIN_COMPARED} or more different agents to compare, or 'all' "
        + f"(choices: {', '.join(sorted(AGENTS))})",
    )
    compare.add_argument(
        "--games", type=at_least(1), help="games for each agent to play"
    )
    compare.add_argument(
        "--show-boards",
        action=argparse.BooleanOptionalAction,
        help="show every agent's final board after each game",
    )
    saving = compare.add_mutually_exclusive_group()
    saving.add_argument(
        "--csv",
        metavar="PATH",
        help="save every game to PATH and each agent's summary to "
        + "PATH_summary.csv (a number is added to the names instead of "
        + "replacing files)",
    )
    saving.add_argument(
        "--no-csv", action="store_true", help="don't save the results"
    )

    args = parser.parse_args(argv)
    if args.agents is not None:
        args.agents = parse_agent_names(args.agents)
        if args.agents is None:
            parser.error(
                f"--agents needs at least {MIN_COMPARED} different agents"
            )
    check_presets(parser, args)
    return args


def parse_agent_names(names: Sequence[str]) -> list[str] | None:
    """Turn agent names into a list of different registry names.

    Args:
        names (Sequence[str]): Registry names, or "all" for every agent.
        Duplicates are dropped.

    Returns:
        list[str] | None: The names in order, or None if there are fewer
            than `MIN_COMPARED` different agents.
    """
    if "all" in names:
        return list(AGENTS)
    unique = list(dict.fromkeys(names))
    if len(unique) < MIN_COMPARED:
        return None
    return unique


def warn_unused(args: argparse.Namespace, mode: str) -> None:
    """Print a warning for each given option that the mode ignores.

    Args:
        args (argparse.Namespace): The command line options.
        mode (str): "play", "watch", or "compare".
    """
    unused = [
        flag
        for dest, (flag, modes) in MODE_OPTIONS.items()
        if is_given(args, dest)
        and (
            mode not in modes
            # comparing only draws boards when showing them
            or (
                dest == "color"
                and mode == "compare"
                and args.show_boards is False
            )
        )
    ]
    if unused:
        print(f"Warning: {mode} mode ignores {', '.join(unused)}.")


def is_given(args: argparse.Namespace, dest: str) -> bool:
    """Whether an option was given on the command line.

    Args:
        args (argparse.Namespace): The command line options.
        dest (str): The option's destination.

    Returns:
        bool: True if the option differs from its default.
    """
    value = getattr(args, dest)
    if dest == "color":
        return bool(value != "auto")
    return value is not None and value is not False


def check_presets(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    """Exit with an error if the preset board options can never make a game.

    Without this, the prompts for the remaining options would loop forever.

    Args:
        parser (argparse.ArgumentParser): The parser to report errors with.
        args (argparse.Namespace): The parsed options.
    """
    values = (args.width, args.height, args.mines, args.max_stack)
    if None in values:
        return  # the prompted values can still fix the rules

    try:
        rules = Rules(*values)
        # a prompted radius can always be 0
        Game(rules, 0, args.radius if args.radius is not None else 0)
    except ValueError as e:
        parser.error(str(e))


def at_least(minimum: int) -> Callable[[str], int]:
    """Make an argparse type that parses an int of at least `minimum`.

    Args:
        minimum (int): The smallest allowed value.

    Returns:
        Callable[[str], int]: The argparse type.
    """

    def parse(text: str) -> int:
        """Parse the int, rejecting values below `minimum`."""
        value = int(text)
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}")
        return value

    return parse


def non_negative_float(text: str) -> float:
    """Parse a non-negative float for argparse.

    Args:
        text (str): The text to parse.

    Returns:
        float: The parsed float.
    """
    value = float(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return value


def use_color(choice: str) -> bool:
    """Decide whether to color the board from the --color option.

    Args:
        choice (str): "always", "never", or "auto" to check the terminal.

    Returns:
        bool: True to color the board, False otherwise.
    """
    if choice == "auto":
        return supports_color()
    return choice == "always"


def ask_mode() -> str:
    """Ask whether to play, watch, compare, or quit.

    Returns:
        str: "play", "watch", "compare", or "quit".
    """
    choice = ask_choice(
        "Play, watch, or compare? [p/w/c, q to quit] ", ["p", "w", "c", "q"]
    )
    return {"p": "play", "w": "watch", "c": "compare", "q": "quit"}[choice]


def ask_setup(args: argparse.Namespace) -> Game:
    """Block the current thread until the rules and a valid game are created.

    Args:
        args (argparse.Namespace): The command line options.

    Returns:
        Game: The created game.
    """
    while True:
        rules = ask_rules(args)
        print("\nSelected rules:", rules, end="\n\n")

        while True:
            game = ask_game(rules, args)
            if game is not None:
                return game
            if args.radius is not None:
                break  # the preset radius doesn't fit, so change the rules


def ask_rules(args: argparse.Namespace) -> Rules:
    """Block the current thread until a valid set of rules is created.

    Args:
        args (argparse.Namespace): The command line options.

    Returns:
        Rules: The created rules.
    """
    while True:
        width = preset_or_ask(args.width, "Board width: ", lambda x: x > 0)
        height = preset_or_ask(args.height, "Board height: ", lambda x: x > 0)
        total_mines = preset_or_ask(
            args.mines, "Total mines: ", lambda x: x >= 0
        )
        max_mines_per_tile = preset_or_ask(
            args.max_stack, "Max mines per tile: ", lambda x: x > 0
        )

        try:
            return Rules(width, height, total_mines, max_mines_per_tile)
        except ValueError as e:
            print(e)


def ask_game(rules: Rules, args: argparse.Namespace) -> Game | None:
    """Ask for the seed and safe zone radius, and create a game.

    Args:
        rules (Rules): The rules to use.
        args (argparse.Namespace): The command line options.

    Returns:
        Game | None: The created game, or None if the rules don't fit.
    """
    seed = preset_or_ask(args.seed, "Seed: ", lambda x: x >= 0)
    safe_zone_radius = preset_or_ask(
        args.radius, "Safe zone radius: ", lambda x: x >= 0
    )

    try:
        return Game(rules, seed, safe_zone_radius)
    except ValueError as e:
        print(e)
        return None


def play(game: Game, *, color: bool = False) -> bool:
    """Read commands and apply them until the game ends.

    Args:
        game (Game): The game to play.
        color (bool, optional): Whether to color the board. Defaults to False.

    Returns:
        bool: False if the player quit, True otherwise.
    """
    print_view(game, color=color)
    while not game.game_over:
        line = input("\n> ")
        command = line.strip().lower()
        if command == "q":
            return False
        if command == "a":
            game.abort()
            continue
        if command in ("h", "help"):
            print(HELP)
            continue

        error = apply_command(game, line)
        if error is None:
            print_view(game, color=color)
        else:
            print(error)

    if game.status == GameStatus.WON:
        print("You won!")
    elif game.status == GameStatus.LOST:
        print("You lost!")
        print(f"\n{MINE_KEY}")
    else:
        print("Game aborted.")
        return True

    return ask_play_again()


def print_view(game: Game, *, color: bool = False) -> None:
    """Print the player's view of the game and the mine counter.

    Args:
        game (Game): The game to print.
        color (bool, optional): Whether to color the board. Defaults to False.
    """
    print(game.format(color=color))
    print(f"Mines remaining: {game.mines_remaining}")


def apply_command(game: Game, line: str) -> str | None:
    """Parse a command and apply it to the game.

    Args:
        game (Game): The game to apply the command to.
        line (str): The command, as `r row col` or `f row col [count]`.

    Returns:
        str | None: The error message, or None if the command was applied.
    """
    action, *raw_args = line.lower().split() or [""]
    try:
        args = [int(arg) for arg in raw_args]
    except ValueError:
        return COMMAND_ERROR

    if action == "r" and len(args) == 2:
        return REVEAL_ERRORS.get(game.reveal(args[0], args[1]))
    if action == "f" and len(args) == 2:
        return FLAG_ERRORS.get(game.flag(args[0], args[1]))
    if action == "f" and len(args) == 3:
        return FLAG_ERRORS.get(game.flag(args[0], args[1], flags=args[2]))
    return COMMAND_ERROR


def watch(game: Game, args: argparse.Namespace, *, color: bool = False) -> bool:
    """Have an agent play a game, printing each of its steps.

    The viewer can stop the game partway through: with `a` (start a new game)
    or `q` (quit) when stepping with Enter, or with Ctrl-C at any point, which
    aborts the game and asks whether to play again.

    Args:
        game (Game): The game for the agent to play.
        args (argparse.Namespace): The command line options.
        color (bool, optional): Whether to color the board. Defaults to False.

    Returns:
        bool: False if the viewer quit, True otherwise.
    """
    agent_cls = AGENTS[args.agent] if args.agent else ask_agent()
    agent_seed = preset_or_ask(
        args.agent_seed, "Agent seed: ", lambda x: x >= 0
    )
    delay = ask_delay(args)
    viewer_stop = ""

    def on_step(game: Game, action: Action | None) -> None:
        """Print the step, then pause, noting if the viewer stopped."""
        nonlocal viewer_stop
        print(f"\n{describe_action(game, action)}")
        print_view(game, color=color)
        if not game.game_over:
            viewer_stop = pause(game, delay)

    try:
        record = play_game(game, agent_cls(), agent_seed, on_step=on_step)
    except KeyboardInterrupt:
        # Ctrl-C while the agent was thinking, so there's no record to show
        game.abort()
        print("\nGame aborted.")
        return ask_play_again()

    print_summary(record)
    if viewer_stop in ("a", "q"):
        # like play mode: abort starts a new game, quit ends the session
        return viewer_stop == "a"
    return ask_play_again()


def ask_agent() -> type[Agent]:
    """Block the current thread until an agent is chosen from the registry.

    Returns:
        type[Agent]: The chosen agent class.
    """
    names = sorted(AGENTS)
    print("Agents:", ", ".join(names))
    return AGENTS[ask_choice("Agent: ", names)]


def ask_delay(args: argparse.Namespace) -> float | None:
    """Block the current thread until a step pacing is chosen.

    Args:
        args (argparse.Namespace): The command line options.

    Returns:
        float | None: The seconds between steps, or None to wait for Enter.
    """
    if args.step:
        return None
    if args.delay is not None:
        return float(args.delay)

    while True:
        line = input("Seconds between steps (blank to step with Enter): ")
        if not line.strip():
            return None
        try:
            delay = float(line)
            if delay >= 0:
                return delay
        except ValueError:
            pass
        print(PARSE_ERROR)


def pause(game: Game, delay: float | None) -> str:
    """Wait between watched steps, aborting the game if the viewer asks.

    Args:
        game (Game): The game being watched.
        delay (float | None): The seconds to wait, or None to wait for Enter.

    Returns:
        str: "q" if the viewer quit, "a" if they aborted, "i" if they
            pressed Ctrl-C (which also aborts), "" otherwise.
    """
    try:
        if delay is not None:
            sleep(delay)
            return ""
        command = input(STEP_PROMPT).strip().lower()
    except KeyboardInterrupt:
        print()
        command = "i"

    if command not in ("a", "q", "i"):
        return ""
    game.abort()
    return command


def describe_action(game: Game, action: Action | None) -> str:
    """Describe an agent's action.

    Args:
        game (Game): The game the action was taken in.
        action (Action | None): The action, or None for the opening reveal.

    Returns:
        str: The description, e.g. `reveal (3, 4) [guess]`.
    """
    if action is None:
        return f"reveal {game.initial_guess} [opening]"
    if action.kind == ActionKind.FLAG:
        return f"flag ({action.row}, {action.col}) to {action.flags}"
    guess = " [guess]" if action.is_guess else ""
    return f"reveal ({action.row}, {action.col}){guess}"


def print_summary(record: GameRecord) -> None:
    """Print a short summary of a watched game.

    Args:
        record (GameRecord): The record of the game.
    """
    print(
        f"\nResult: {record.status.name.lower()}",
        f"Cleared: {record.safe_cells_revealed}/{record.total_safe_cells}"
        + " safe cells",
        f"Reveals: {record.reveals}",
        f"Guesses: {record.guesses}",
        sep="\n",
    )
    if record.nodes is not None:
        print(f"Search nodes: {record.nodes:,}")
    if record.backtracks is not None:
        print(f"Backtracks: {record.backtracks:,}")
    if record.status == GameStatus.LOST:
        print(f"\n{MINE_KEY}")


def compare(
    game: Game, args: argparse.Namespace, *, color: bool = False
) -> bool:
    """Have several agents play the same boards, then compare their results.

    Game `i` uses board seed `game.seed + i` and agent seed `agent_seed + i`.
    Ctrl-C stops the comparison early and shows the results so far.

    Args:
        game (Game): A game with the rules, first seed, and safe zone radius.
        args (argparse.Namespace): The command line options.
        color (bool, optional): Whether to color the boards, if shown.
        Defaults to False.

    Returns:
        bool: False if the viewer quit, True otherwise.
    """
    names = args.agents or ask_agent_names()
    games = preset_or_ask(args.games, "Games: ", lambda x: x > 0)
    agent_seed = preset_or_ask(
        args.agent_seed, "First agent seed: ", lambda x: x >= 0
    )
    show_boards = args.show_boards
    if show_boards is None:
        show_boards = ask_yes_no("Show each game's boards? [y/N] ")

    records: dict[str, list[GameRecord]] = {name: [] for name in names}
    boards: list[list[str]] = []
    played = 0

    def collect_board(finished: Game, record: GameRecord) -> None:
        """Keep the agent's final board, titled with how it went."""
        title = (
            f"{record.agent_name}: {record.status.name.lower()}, "
            + f"{record.safe_cells_revealed}/{record.total_safe_cells}, "
            + f"{record.guesses} guess{'' if record.guesses == 1 else 'es'}"
        )
        boards.append([title, *finished.format(color=color).splitlines()])

    print(f"\nComparing {', '.join(names)} on {games} games (Ctrl-C to stop)")
    if show_boards:
        print(f"\n{MINE_KEY}")
    try:
        for board_records in compare_agents(
            game.rules,
            [AGENTS[name] for name in names],
            games,
            game.seed,
            agent_seed,
            game.safe_zone_radius,
            on_game=collect_board if show_boards else None,
        ):
            for name, record in zip(names, board_records, strict=True):
                records[name].append(record)
            played += 1
            if show_boards:
                print(
                    f"\nGame {played}/{games} (board seed "
                    + f"{game.seed + played - 1}, agent seed "
                    + f"{agent_seed + played - 1})\n"
                )
                print(tile_blocks(boards))
                boards.clear()
            else:
                print(f"\rPlayed {played}/{games} games", end="", flush=True)
        if not show_boards:
            print()
    except KeyboardInterrupt:
        print(f"\nComparison stopped after {played}/{games} games.")

    if played == 0:
        print("No games finished, so there's nothing to compare.")
    else:
        print(
            f"\n{game.rules.width}x{game.rules.height}, "
            + f"{game.rules.total_mines} mines, "
            + f"max {game.rules.max_mines_per_tile} per tile, "
            + f"radius {game.safe_zone_radius}, "
            + f"board seeds {game.seed}-{game.seed + played - 1}, "
            + f"agent seeds {agent_seed}-{agent_seed + played - 1}"
        )
        summaries = [summarize(records[name]) for name in names]
        print_comparison(summaries)
        save_comparison(
            args,
            game,
            list(zip(*(records[name] for name in names), strict=True)),
            summaries,
        )
    return ask_play_again()


def save_comparison(
    args: argparse.Namespace,
    game: Game,
    boards: Sequence[Sequence[GameRecord]],
    summaries: Sequence[AgentSummary],
) -> None:
    """Save the comparison as CSV, if asked to.

    Uses `--csv`, skips with `--no-csv`, and asks for a path otherwise (blank
    to skip). A prompted path that can't be written is asked for again.

    Args:
        args (argparse.Namespace): The command line options.
        game (Game): The game with the rules and safe zone radius used.
        boards (Sequence[Sequence[GameRecord]]): The records for each board.
        summaries (Sequence[AgentSummary]): Each agent's summary.
    """
    if args.no_csv:
        return
    while True:
        if args.csv is not None:
            text = args.csv
        else:
            text = input("\nSave results as CSV (file path, blank to skip): ")
        if not text.strip():
            return

        records_path, summary_path = csv_paths(Path(text.strip()))
        try:
            write_records_csv(
                records_path, boards, game.rules, game.safe_zone_radius
            )
            write_summary_csv(summary_path, summaries)
        except OSError as e:
            print(f"Couldn't save the results: {e}")
            if args.csv is not None:
                return  # a preset path won't change, so don't loop
            continue

        print(f"Saved every game to {records_path}")
        print(f"Saved the summary to {summary_path}")
        return


def csv_paths(path: Path) -> tuple[Path, Path]:
    """Choose the records and summary paths for a CSV path, replacing nothing.

    The summary goes next to the records, with `_summary` added to the name.
    If either file exists, `-2`, `-3`, ... is added to both names until
    neither does. A path without a suffix gets `.csv`.

    Args:
        path (Path): The path asked for.

    Returns:
        tuple[Path, Path]: The records and summary paths.
    """
    suffix = path.suffix or ".csv"
    stem = path.with_suffix("") if path.suffix else path
    number = 1
    while True:
        tag = "" if number == 1 else f"-{number}"
        records = stem.with_name(f"{stem.name}{tag}{suffix}")
        summary = stem.with_name(f"{stem.name}{tag}_summary{suffix}")
        if not records.exists() and not summary.exists():
            return records, summary
        number += 1


def tile_blocks(blocks: Sequence[Sequence[str]]) -> str:
    """Lay out blocks of lines in a grid that fits the terminal.

    As many blocks go in a row as fit, except that 4 blocks that don't all fit
    go 2 by 2 rather than 3 and 1.

    Args:
        blocks (Sequence[Sequence[str]]): The blocks, each a list of lines
            that may contain ANSI style escapes.

    Returns:
        str: The grid.
    """
    if not blocks:
        return ""
    width = max(visible_width(line) for block in blocks for line in block)
    terminal = shutil.get_terminal_size().columns
    fit = max(1, (terminal + BOARD_GAP) // (width + BOARD_GAP))
    per_row = min(fit, len(blocks))
    if len(blocks) == 4 and per_row == 3:
        per_row = 2

    rows = []
    for start in range(0, len(blocks), per_row):
        group = blocks[start : start + per_row]
        height = max(len(block) for block in group)
        for i in range(height):
            cells = [block[i] if i < len(block) else "" for block in group]
            padded = [
                cell + " " * (width - visible_width(cell)) for cell in cells
            ]
            rows.append((" " * BOARD_GAP).join(padded).rstrip())
        rows.append("")
    return "\n".join(rows[:-1])


def ask_agent_names() -> list[str]:
    """Block the current thread until enough different agents are chosen.

    Returns:
        list[str]: The chosen registry names, in the order given.
    """
    names = sorted(AGENTS)
    print("Agents:", ", ".join(names))
    prompt = f"Agents to compare ({MIN_COMPARED}+, space-separated, or 'all'): "
    while True:
        chosen = input(prompt).lower().replace(",", " ").split()
        if all(name in AGENTS or name == "all" for name in chosen):
            parsed = parse_agent_names(chosen)
            if parsed is not None:
                return parsed
        print(PARSE_ERROR)


MetricSpec = tuple[
    str, str, Callable[[AgentSummary], Stat | None], Callable[[float], str]
]
"""A compared metric's title, best kind, stat getter, and value formatter."""

METRICS: list[MetricSpec] = [
    ("Safe cells cleared", "max", lambda s: s.cleared, lambda v: f"{v:.1%}"),
    ("Guesses per game", "min", lambda s: s.guesses, lambda v: f"{v:.2f}"),
    ("Reveals per game", "", lambda s: s.reveals, lambda v: f"{v:.2f}"),
    (
        "Time per game",
        "min",
        lambda s: s.time_per_game,
        lambda v: f"{v * 1000:.2f}ms",
    ),
    (
        "Time per reveal",
        "min",
        lambda s: s.time_per_reveal,
        lambda v: f"{v * 1000:.3f}ms",
    ),
    ("Search nodes per game", "min", lambda s: s.nodes, lambda v: f"{v:,.1f}"),
    (
        "Backtracks per game",
        "min",
        lambda s: s.backtracks,
        lambda v: f"{v:,.1f}",
    ),
]
"""The metrics shown when comparing agents, after the wins."""


def print_comparison(summaries: Sequence[AgentSummary]) -> None:
    """Print a table of each agent's results for each metric.

    Args:
        summaries (Sequence[AgentSummary]): The summaries, one per agent.
    """
    name_width = max(len("agent"), *(len(s.agent_name) for s in summaries))

    def row(name: str, *values: str) -> str:
        """Format a row: the name left-aligned, the values right-aligned."""
        return (
            "  "
            + name.ljust(name_width)
            + "".join(value.rjust(12) for value in values)
        )

    print("\nWins")
    print(row("agent", "wins", "rate", "aborted"))
    for s in summaries:
        print(
            row(
                s.agent_name,
                f"{s.wins}/{s.games}",
                f"{s.win_rate:.1%}",
                str(s.aborted),
            )
        )

    for title, best_kind, get_stat, fmt in METRICS:
        print(f"\n{title}")
        best_header = f"best ({best_kind})" if best_kind else "best"
        print(row("agent", "mean", "median", best_header))
        for s in summaries:
            stat = get_stat(s)
            if stat is None:
                print(row(s.agent_name, "-", "-", "-"))
                continue
            best = "-" if stat.best is None else fmt(stat.best)
            print(row(s.agent_name, fmt(stat.mean), fmt(stat.median), best))


def ask_yes_no(prompt: str) -> bool:
    """Ask a yes or no question, where blank means no.

    Args:
        prompt (str): The question.

    Returns:
        bool: True for yes, False otherwise.
    """
    return input(prompt).strip().lower() in ("y", "yes")


def ask_play_again() -> bool:
    """Ask whether to start another game.

    Returns:
        bool: True to play again, False to quit.
    """
    return input("\nPlay again? [Y/n] ").strip().lower() in ("", "y", "yes")


def ask_choice(prompt: str, choices: list[str]) -> str:
    """Block the current thread until the input is one of the choices.

    The input is matched case-insensitively.

    Args:
        prompt (str): The prompt to ask.
        choices (list[str]): The allowed inputs.

    Returns:
        str: The chosen input, as written in `choices`.
    """
    by_lowercase = {choice.lower(): choice for choice in choices}
    while True:
        choice = input(prompt).strip().lower()
        if choice in by_lowercase:
            return by_lowercase[choice]
        print(PARSE_ERROR)


def ask_until_int_and(
    prompt: str, *, predicate: Callable[[int], bool] | None, error: str = ""
) -> int:
    """Block the current thread until the input from the prompt is a valid int.

    Args:
        prompt (str): The prompt to ask.
        predicate (Callable[[int], bool] | None): The predicate to check the input against.
        error (str, optional): The error message to print on failure. Defaults to "".

    Returns:
        int: The converted int.
    """
    while True:
        try:
            value = int(input(prompt))
            if not predicate:
                return value
            if predicate(value):
                return value
        except ValueError:
            pass

        if error:
            print(error)


def preset_or_ask(
    preset: int | None, prompt: str, predicate: Callable[[int], bool]
) -> int:
    """Use a preset value, or ask for one if there is none.

    Args:
        preset (int | None): The preset value from the command line.
        prompt (str): The prompt to ask.
        predicate (Callable[[int], bool]): The predicate to check the input against.

    Returns:
        int: The preset or asked value.
    """
    if preset is not None:
        return preset
    return ask_until_int_and(prompt, predicate=predicate, error=PARSE_ERROR)
