# Sweepstakes

Comparing AI agents on Minesweeper and its variants.

## Abstract

Minesweeper is a single-player puzzle that combines constraint satisfaction with decision-making under uncertainty. Each revealed number constrains its unrevealed neighbors. Sometimes those constraints determine which cells are safe, and sometimes a guess is unavoidable. Sweepstakes builds and compares AI agents that play Minesweeper on both the standard game and its variants, such as mine stacking, where a single tile can hold up to a determined number of mines and clues count total mines rather than mined tiles.

The project compares three approaches of increasing sophistication:

- **Rule-based baseline:** local deduction rules, with random guessing when no rule applies.
- **CSP agent:** backtracking search with forward checking and constraint propagation over the board's frontier.
- **Probabilistic CSP agent:** exact per-cell mine probabilities from enumerated configurations, with Monte Carlo sampling for large frontiers.

Agents are evaluated on large sets of seeded boards across difficulty levels and variants. They are compared on win rate, percentage of the board cleared, forced guesses per game, nodes/backtracks explored, and time per move.

## Developer

- Gavin Borne ([@Zentiph](https://github.com/Zentiph))

## Repository Structure

```
sweepstakes/
├── code/          # Game engine, agents, experiments, and visualizer
├── resources/     # References, notes, slides, and experiment scripts (see resources/README.md)
├── mypy.ini       # Type checker settings
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.10+

### Installation

```bash
git clone https://github.com/Zentiph/sweepstakes.git
cd sweepstakes
python -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e code
```

### Usage

```bash
python -m sweepstakes
```

The CLI has three modes:

| Mode      | What it does                                                                                       |
| --------- | -------------------------------------------------------------------------------------------------- |
| `play`    | Play a game yourself.                                                                              |
| `watch`   | Watch one agent play a game, step by step.                                                         |
| `compare` | Have 2 or more agents play the same set of boards, then compare their stats and optionally save them as CSV. |

With no options, the CLI asks for the mode, then the board, then anything the mode needs. Every prompt can be skipped with a command line option (see [Command line options](#command-line-options)), so a fully specified run needs no input at all. After each game or comparison, the CLI asks whether to go again. Ctrl-C or end of input at a prompt quits.

#### Board setup

Every mode asks for the same board settings:

- **Width, height, and total mines.**
- **Max mines per tile:** how many mines can stack on one tile. Use 1 for standard Minesweeper. Clues count total mines, not mined tiles.
- **Seed:** a non-negative board seed. The same rules, seed, and first reveal always give the same board.
- **Safe zone radius:** the first reveal is always safe, along with every cell within this many cells of it. Boards whose mines don't fit around a safe zone are rejected and asked for again.

#### Playing

| Command           | Effect                                                    |
| ----------------- | --------------------------------------------------------- |
| `r row col`       | Reveal a cell. Revealing a 0 also reveals its neighbors.  |
| `f row col`       | Cycle a cell's flags from 0 up to the max mines per tile. |
| `f row col count` | Set a cell's flag count.                                  |
| `h`               | Show the commands and key.                                |
| `a`               | Abort the game and start a new one.                       |
| `q`               | Quit.                                                     |

Rows and columns start at 0, numbered along the board's edges. The mine counter is total mines minus flags placed, so it goes negative when cells are over-flagged.

| Symbol | Meaning                                         |
| ------ | ----------------------------------------------- |
| `n`    | Clue: `n` mines in the neighboring cells        |
| `.`    | Clue of 0                                       |
| `#`    | Hidden cell                                     |
| `Fn`   | Cell with `n` flags                             |
| `X`    | The mine that was revealed (shown after a loss) |
| `*n`   | Mine with `n` stacks (shown after a loss)       |

#### Watching

Watching also asks for:

- an agent (see [Agents](#agents)),
- an agent seed, for the agent's random choices,
- the pacing: seconds to pause between steps, or blank to step with Enter.

Agents always open on the center cell. Each step prints the action, such as `reveal (3, 4) [guess]`, then the board. To stop partway through, type `a` (abort and start a new game) or `q` (quit) at the Enter prompt, or press Ctrl-C at any point to abort and be asked whether to play again.

When the game ends, a summary shows the result, the safe cells cleared, reveals, and guesses, plus search nodes and backtracks for agents that search. An agent is aborted after 20 invalid actions, or after `width * height * (max_stack + 2)` actions in total.

#### Comparing

Comparing also asks for:

- the agents: 2 or more different names separated by spaces, or `all`,
- the number of games,
- the first agent seed,
- whether to show each game's boards.

The board seed you gave is the first game's. Game `i` (counting from 0) uses board seed `seed + i` and agent seed `agent_seed + i` for every agent. Since agents all open on the center cell, they all play exactly the same boards.

While the games run, a progress counter is shown. With boards shown, each game instead prints every agent's final board side by side, titled with its result, cells cleared, and guesses. As many boards go in a row as fit the terminal, and 4 boards that don't fit in one row go 2 by 2. Press Ctrl-C to stop early and compare the games that finished.

The results show each agent's wins, win rate, and aborted games, then the mean, median, and best game for each metric:

| Metric                                                                        | Best is                                      |
| ----------------------------------------------------------------------------- | -------------------------------------------- |
| Safe cells cleared (% of the board's safe cells)                              | Highest                                      |
| Guesses per game                                                              | Lowest                                       |
| Reveals per game                                                              | No best (more reveals isn't better or worse) |
| Time per game (time spent choosing reveals)                                   | Lowest                                       |
| Time per reveal (from the games with at least one reveal)                     | Lowest                                       |
| Search nodes per game (variable assignments tried by the backtracking search) | Lowest                                       |
| Backtracks per game (search assignments undone because they led nowhere)      | Lowest                                       |

Search nodes and backtracks only apply to the agents that search (`csp` and `probabilistic`), and show as `-` for the rest. They count the exact backtracking search, including searches stopped by the node limit, but not the random paths `probabilistic` samples for components too large to search.

##### Saving results as CSV

After the results, comparing asks for a file path to save them to (blank to skip), even after stopping early. Two files are saved, both ready to open in a spreadsheet:

- **`PATH`**: one row per agent per game. Columns: `game`, `board_seed`, `agent_seed`, `agent`, `status`, `won` (1 or 0), `safe_cells_revealed`, `total_safe_cells`, `cleared_fraction`, `reveals`, `guesses`, `time_seconds`, `time_per_reveal_seconds`, `nodes`, `backtracks`, and the rules (`width`, `height`, `mines`, `max_stack`, `radius`). This file is the place to start for pivot tables and charts. Every row carries its rules, so files from different board setups can be stacked into one sheet.
- **`PATH_summary.csv`**: one row per agent. Columns: `agent`, `games`, `wins`, `win_rate`, `aborted`, then a mean, median, and best column for each metric above (`cleared_mean`, `cleared_median`, `cleared_best`, `guesses_mean`, ...).

Cells that don't apply, such as `nodes` for agents that don't search, are left empty. A path without an extension gets `.csv`. Existing files are never replaced: if either name is taken, `-2`, `-3`, and so on are added to both names.

#### Agents

| Name            | Agent                                                                                                                                                                                                                        |
| --------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `random`        | Reveals a random hidden, unflagged cell every turn. The performance floor for other agents.                                                                                                                                  |
| `rule_based`    | Deduces from one clue at a time, and guesses randomly when no rule applies.                                                                                                                                                  |
| `csp`           | Finds every cell that is forced across all boards consistent with the clues and the mine count (backtracking with forward checking), and guesses randomly otherwise.                                                         |
| `probabilistic` | Deduces like `csp`, but guesses the cell with the highest exact chance of being safe, weighting boards by how likely the generator is to make them. Components too large to enumerate are estimated by Monte Carlo sampling. |

#### Command line options

Each option skips its prompt, for every game in the session. Anything left out is still asked for. Run `python -m sweepstakes -h` for the full list.

| Option                                          | Sets                                                     | Used by               |
| ----------------------------------------------- | -------------------------------------------------------- | --------------------- |
| `--mode {play,watch,compare}`                   | The mode                                                 | All                   |
| `--width N`, `--height N`, `--mines N`          | The board size and total mines                           | All                   |
| `--max-stack N`                                 | Max mines per tile (1 for standard Minesweeper)          | All                   |
| `--seed N`                                      | The board seed (the first game's, when comparing)        | All                   |
| `--radius N`                                    | The safe zone radius                                     | All                   |
| `--color {auto,always,never}`                   | Board colors (default `auto`; see below)                 | Play, watch, compare* |
| `--agent NAME`                                  | The agent to watch                                       | Watch                 |
| `--agent-seed N`                                | The agent seed (the first game's, when comparing)        | Watch, compare        |
| `--delay SECONDS` or `--step`                   | Pause between steps, or step with Enter                  | Watch                 |
| `--agents NAME [NAME ...]` or `--agents all`    | The agents to compare (2 or more different names)        | Compare               |
| `--games N`                                     | The number of games each agent plays                     | Compare               |
| `--show-boards` or `--no-show-boards`           | Whether to show each game's boards                       | Compare               |
| `--csv PATH` or `--no-csv`                      | Where to save the results as CSV, or not to save them    | Compare               |

\* Only when the boards are shown.

Rules for options:

- **Unused options are ignored with a warning.** For example, `--delay` when comparing prints `Warning: compare mode ignores --delay.`, so one command line can hold the options for several modes.
- **Invalid options are rejected at startup.** This covers values out of range, unknown agent names, fewer than 2 different agents, both options of an either/or pair (`--delay`/`--step`, `--csv`/`--no-csv`), and board options that can never make a game, such as more mines than fit.
- **Presets apply to every game in the session.** With every option given, playing again repeats the same game (or the same comparison). With `--csv`, each repeat saves to a new numbered file.

`--color` controls ANSI colors on the board. The default, `auto`, colors it only when the output is a terminal that supports it (and `NO_COLOR` is unset). Clues 1-8 use the classic Minesweeper colors (7 is purple, since black disappears on dark terminals). Clues past 8 repeat those colors: bold for 9-16, bold and underlined for 17-24, and reversed from 25 on. Flags are light red, and the mine that blew up is highlighted red (blinking, where the terminal supports it).

#### Examples

Play a standard beginner board, asking only for the seed:

```bash
python -m sweepstakes --mode play --width 9 --height 9 --mines 10 --max-stack 1 --radius 1
```

Watch the probabilistic agent on a stacked board, half a second per step:

```bash
python -m sweepstakes --mode watch --width 16 --height 16 --mines 70 --max-stack 3 \
    --seed 48 --radius 1 --agent probabilistic --agent-seed 48 --delay 0.5
```

Compare every agent on 100 expert boards and save the results:

```bash
python -m sweepstakes --mode compare --width 30 --height 16 --mines 99 --max-stack 1 \
    --seed 0 --radius 1 --agents all --games 100 --agent-seed 0 --no-show-boards \
    --csv expert.csv
```

Compare two agents game by game, with their final boards side by side:

```bash
python -m sweepstakes --mode compare --width 16 --height 16 --mines 40 --max-stack 1 \
    --seed 0 --radius 1 --agents csp probabilistic --games 5 --agent-seed 0 \
    --show-boards --no-csv
```

### Development

Install the development tools instead of `requirements.txt`:

```bash
pip install -r requirements-dev.txt
pip install -e code
```

Run the tests, type checker, and formatter from `code/`. mypy reads its settings from `mypy.ini` at the repository root, so it also works from the root, as editors run it:

```bash
cd code
pytest
mypy .
ruff format .
```

## License

MIT. See [LICENSE](./LICENSE).