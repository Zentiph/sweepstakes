"""
The core shared types for Minesweeper games.
"""

from dataclasses import dataclass
from enum import Enum, auto

import numpy as np

__all__ = [
    "HIDDEN_CLUE",
    "Action",
    "ActionKind",
    "FlagResult",
    "GameRecord",
    "GameStatus",
    "Observation",
    "RevealResult",
    "Rules",
]

HIDDEN_CLUE = -1
"""The value of a clue that is hidden."""


@dataclass(frozen=True, slots=True)
class Rules:
    """The rules of a Minesweeper game.

    Raises:
        ValueError: If a dimension or max_mines_per_tile is below 1, or the
        mines can't fit on the board.
    """

    width: int
    """The number of columns."""
    height: int
    """The number of rows."""
    total_mines: int
    """The number of mines on the board, counting each stacked mine."""
    max_mines_per_tile: int
    """How many mines can stack on one tile. 1 for standard Minesweeper."""

    def __post_init__(self) -> None:
        if self.width < 1 or self.height < 1:
            raise ValueError("Dimensions must be at least 1.")

        if self.max_mines_per_tile < 1:
            raise ValueError("Max mines per tile must be at least 1.")

        if (
            self.total_mines < 0
            or self.total_mines
            > self.width * self.height * self.max_mines_per_tile
        ):
            raise ValueError(
                "Total mines must be between 0 and "
                + "width * height * max_mines_per_tile."
            )


class GameStatus(Enum):
    """The status of a Minesweeper game."""

    NOT_STARTED = auto()
    """No cell has been revealed yet, so the board isn't generated."""
    IN_PROGRESS = auto()
    """The board is generated and the game is still going."""
    WON = auto()
    """Every safe cell was revealed."""
    LOST = auto()
    """A mine was revealed."""
    ABORTED = auto()
    """The game was stopped before it was won or lost."""


@dataclass(frozen=True, slots=True)
class Observation:
    """Everything a player is allowed to know about a game."""

    rules: Rules
    """The rules of the game."""
    clues: np.ndarray
    """Read-only clue per cell, or HIDDEN_CLUE for unrevealed cells."""
    flags: np.ndarray
    """Read-only flag count per cell."""
    mines_remaining: int
    """Total mines minus flags placed. Negative when over-flagged."""
    status: GameStatus
    """The status of the game."""


class ActionKind(Enum):
    """A kind of action that can be taken in a game."""

    REVEAL = auto()
    """Reveal a cell."""
    FLAG = auto()
    """Set a cell's flag count."""


@dataclass(frozen=True, slots=True)
class Action:
    """An action that can be taken in a game."""

    kind: ActionKind
    """What the action does."""
    row: int
    """The row of the cell to act on."""
    col: int
    """The column of the cell to act on."""
    flags: int | None = None
    """The number of flags placed if kind is FLAG. Otherwise None."""
    is_guess: bool = False
    """Whether the action is a guess (could not be determined through logic)."""


class RevealResult(Enum):
    """The result of revealing a cell."""

    # valid action results
    SUCCESS = auto()
    """The cell was safe and the game goes on."""
    WON = auto()
    """The cell was safe, and it was the last safe cell."""
    LOST = auto()
    """The cell held a mine."""

    # invalid action results
    OFF_BOARD = auto()
    """The cell is outside the board."""
    ALREADY_REVEALED = auto()
    """The cell was already revealed."""
    FLAGGED = auto()
    """The cell is flagged, so it can't be revealed."""
    GAME_OVER = auto()
    """The game is already over."""


class FlagResult(Enum):
    """The result of flagging a cell."""

    # valid action results
    SUCCESS = auto()
    """The flags were placed."""

    # invalid action results
    INVALID_FLAG_COUNT = auto()
    """The flag count is negative or above `max_mines_per_tile`."""
    BOARD_NOT_GENERATED = auto()
    """No cell has been revealed yet, so there is no board to flag."""
    OFF_BOARD = auto()
    """The cell is outside the board."""
    ALREADY_REVEALED = auto()
    """The cell was already revealed."""
    GAME_OVER = auto()
    """The game is already over."""


@dataclass(frozen=True, slots=True)
class GameRecord:
    """A record of a Minesweeper game played by an agent."""

    status: GameStatus
    """ABORTED if the agent hit an action limit or a viewer stopped it."""
    safe_cells_revealed: int
    """How many safe cells were revealed, including the opening reveal."""
    total_safe_cells: int
    """-1 if the board was never generated."""
    reveals: int
    """Valid reveals made by the agent, not counting the opening reveal."""
    guesses: int
    """How many of the valid reveals were guesses."""
    time_seconds: float
    """Time the agent spent choosing its valid reveals."""
    seed: int
    """The board seed."""
    agent_name: str
    """The agent's name in the registry."""
    agent_seed: int
    """The seed the agent was reset with."""
    nodes: int | None = None
    """
    Backtracking search nodes (variable assignments tried) over the whole
    game, or None if the agent doesn't search.
    """
    backtracks: int | None = None
    """
    Search assignments undone over the whole game, or None if the agent
    doesn't search.
    """
