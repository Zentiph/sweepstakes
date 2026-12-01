"""A shared knowledge model for agents."""

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from ..game import get_neighbors
from ..types import HIDDEN_CLUE, Observation, Rules

__all__ = ["UNKNOWN", "Cell", "Component", "Constraint", "Knowledge"]

UNKNOWN = -1
"""Marker in the determined grid for a cell whose mine count isn't known."""

Cell = tuple[int, int]
"""A (row, col) board position."""


def neighbor_sums(grid: np.ndarray) -> np.ndarray:
    """Sum each cell's 8 neighbors in an integer grid (off-board counts as 0).

    Args:
        grid (np.ndarray): The 2D grid to sum over.

    Returns:
        np.ndarray: The neighbor sums, the same shape as `grid`.
    """
    height, width = grid.shape
    padded = np.pad(grid, 1)
    total = np.zeros((height, width), dtype=int)
    for row_offset in (0, 1, 2):
        for col_offset in (0, 1, 2):
            if row_offset == 1 and col_offset == 1:
                continue  # skip the cell itself
            total += padded[
                row_offset : row_offset + height,
                col_offset : col_offset + width,
            ]
    return total


@dataclass(frozen=True, slots=True)
class Constraint:
    """The mines in `cells` must add up to exactly `remaining`."""

    cells: tuple[tuple[int, int], ...]  # undetermined hidden neighbors
    remaining: int  # mines still unaccounted for among them
    source: Cell


@dataclass(frozen=True, slots=True)
class Component:
    """A group of frontier cells whose constraints only involve each other.

    Components can be solved independently, since no constraint links a cell in
    one component to a cell in another.
    """

    cells: tuple[Cell, ...]
    constraints: tuple[Constraint, ...]


class Knowledge:
    """What an agent has proven about the board, plus the constraints it derives
    from the latest observation.

    Typical use inside an agent's `act`::

        self.knowledge.update(obs)
        for constraint in self.knowledge.constraints:
            # ...
        self.knowledge.determine((row, col), count)
    """

    __slots__ = ("__determined", "__obs", "__rules")

    def __init__(self, rules: Rules) -> None:
        """
        What an agent has proven about the board, plus the constraints it derives
        from the latest observation.

        Starts with nothing known.

        Args:
            rules (Rules): The rules of the game being played.
        """
        self.__rules = rules
        self.__determined = np.full(
            (rules.height, rules.width), UNKNOWN, dtype=int
        )
        self.__obs: Observation | None = None

    @property
    def rules(self) -> Rules:
        """The rules of the game being played."""
        return self.__rules

    @property
    def determined(self) -> np.ndarray:
        """A read-only copy of the determined grid (``UNKNOWN`` or a count)."""
        view = self.__determined.copy()
        view.flags.writeable = False
        return view

    @property
    def observation(self) -> Observation:
        """The latest observation passed to ``update``."""
        if self.__obs is None:
            raise RuntimeError("update() must be called before reading state")
        return self.__obs

    @property
    def undetermined_hidden(self) -> list[Cell]:
        """All hidden cells whose mine count isn't known yet."""
        mask = (self.observation.clues == HIDDEN_CLUE) & (
            self.__determined == UNKNOWN
        )
        return Knowledge.__cells_of(mask)

    @property
    def known_safe_hidden(self) -> list[Cell]:
        """Hidden cells proven safe (ready to reveal)."""
        mask = (self.observation.clues == HIDDEN_CLUE) & (
            self.__determined == 0
        )
        return Knowledge.__cells_of(mask)

    @property
    def mines_left(self) -> int:
        """Mines not yet accounted for by determined cells.

        Computed from the agent's own knowledge, not from flags, so it doesn't
        depend on what the agent chose to display.
        """
        known = int(self.__determined[self.__determined > 0].sum())
        return self.__rules.total_mines - known

    @property
    def constraints(self) -> list[Constraint]:
        """One constraint per informative revealed clue.

        Clues whose hidden neighbors are all determined carry no new information
        and are skipped. Duplicate constraints (same cells and remaining) are
        dropped.

        Raises:
            ValueError: If a clue is impossible to satisfy given what is
                determined, which means the agent's reasoning was wrong.
        """
        clues = self.observation.clues
        revealed = clues != HIDDEN_CLUE

        # whole-board counts first (vectorized), so the Python loop below only
        # visits the frontier instead of every revealed clue.
        # revealed cells are always determined as 0 (see update), so summing
        # the positive determined values counts only hidden neighbors' mines
        undetermined = ~revealed & (self.__determined == UNKNOWN)
        n_undetermined = neighbor_sums(undetermined.astype(int))
        known_mines = neighbor_sums(np.maximum(self.__determined, 0))
        remaining = clues - known_mines

        # every revealed clue is still checked, including fully resolved ones
        capacity = n_undetermined * self.__rules.max_mines_per_tile
        impossible = revealed & ((remaining < 0) | (remaining > capacity))
        if impossible.any():
            row, col = (int(v) for v in np.argwhere(impossible)[0])
            raise ValueError(
                f"Clue at {(row, col)} can't be satisfied: needs "
                + f"{int(remaining[row, col])} more mines among "
                + f"{int(n_undetermined[row, col])} cells"
            )

        result = []
        seen = set()

        # clues with no undetermined neighbors are fully resolved: skipped
        for source in Knowledge.__cells_of(revealed & (n_undetermined > 0)):
            cells = tuple(
                sorted(
                    neighbor
                    for neighbor in get_neighbors(source, clues)
                    if undetermined[neighbor]
                )
            )
            key = (cells, int(remaining[source]))
            if key in seen:
                continue
            seen.add(key)
            result.append(Constraint(cells, key[1], source))

        return result

    def update(self, obs: Observation) -> None:
        """Absorb a new observation.

        Every revealed cell is safe, so it becomes determined `0`.

        Args:
            obs (Observation): The current view of the game.

        Raises:
            ValueError: If a cell the agent proved was a mine is now revealed,
                which means the agent's own reasoning was wrong.
        """
        revealed: np.ndarray = obs.clues != HIDDEN_CLUE
        contradicted = revealed & (self.__determined > 0)
        if contradicted.any():
            cells = [
                tuple(int(v) for v in c) for c in np.argwhere(contradicted)
            ]
            raise ValueError(f"Cells proven to be mines were revealed: {cells}")

        self.__determined[revealed] = 0
        self.__obs = obs

    def determine(self, cell: Cell, count: int) -> bool:
        """Record that `cell` holds exactly `count` mines.

        Args:
            cell (Cell): The cell.
            count (int): Its mine count, from 0 to `max_mines_per_tile`.

        Returns:
            bool: True if this was new information, or False if it was already
                known.

        Raises:
            ValueError: If `cell`'s coordinates are negative.
            ValueError: If `count` is out of range, or contradicts what was
                already determined (a sign of a reasoning bug).
        """
        if cell[0] < 0 or cell[1] < 0:
            raise ValueError(f"Coordinates out of range for cell {cell}")
        if not 0 <= count <= self.__rules.max_mines_per_tile:
            raise ValueError(f"Mine count {count} out of range for {cell}")

        current = int(self.__determined[cell])
        if current == count:
            return False
        if current != UNKNOWN:
            raise ValueError(
                f"Cell {cell} already determined as {current}, not {count}"
            )

        self.__determined[cell] = count
        return True

    def is_determined(self, cell: Cell) -> bool:
        """Whether the cell's mine count is known.

        Args:
            cell (Cell): The cell.

        Returns:
            Whether the cell's mine count is known.

        Raises:
            ValueError: If `cell`'s coordinates are negative.
        """
        if cell[0] < 0 or cell[1] < 0:
            raise ValueError(f"Coordinates out of range for cell {cell}")
        return bool(self.__determined[cell] != UNKNOWN)

    def frontier(self, constraints: Iterable[Constraint]) -> set[Cell]:
        """Get any undetermined hidden cells that appear in at least one
        constraint.

        Cells determined after the constraints were built are left out, so
        older constraints can still be passed in safely.

        Args:
            constraints (Iterable[Constraint]): The constraints to check.

        Returns:
            set[Cell]: The frontier.
        """
        return {
            cell
            for c in constraints
            for cell in c.cells
            if not self.is_determined(cell)
        }

    def outside(self, constraints: Iterable[Constraint]) -> list[Cell]:
        """Get any undetermined hidden cells that no constraint mentions.

        Args:
            constraints (Iterable[Constraint]): The constraints to check.

        Returns:
            list[Cell]: Cells outside the frontier.
        """
        frontier = self.frontier(constraints)
        return [c for c in self.undetermined_hidden if c not in frontier]

    @staticmethod
    def components(constraints: list[Constraint]) -> list[Component]:
        """
        Split constraints into independent groups.

        Two cells are connected if some constraint mentions both. This is a BFS
        over cells, the same idea as the engine's flood fill.

        Args:
            constraints (list[Constraint]): The constraints to split.

        Returns:
            list[Component]: One component per connected group, largest first.
        """
        by_cell = Knowledge.__constraints_by_cell(constraints)

        visited_cells: set[Cell] = set()
        components: list[Component] = []

        for start in by_cell:
            if start not in visited_cells:
                components.append(
                    Knowledge.__collect_component(
                        start, constraints, by_cell, visited_cells
                    )
                )

        components.sort(key=lambda comp: len(comp.cells), reverse=True)
        return components

    @staticmethod
    def __constraints_by_cell(
        constraints: list[Constraint],
    ) -> dict[Cell, list[int]]:
        """Map each cell to the indices of the constraints that mention it.

        Cells keep the order they are first mentioned in.
        """
        by_cell: dict[Cell, list[int]] = {}
        for index, constraint in enumerate(constraints):
            for cell in constraint.cells:
                by_cell.setdefault(cell, []).append(index)
        return by_cell

    @staticmethod
    def __collect_component(
        start: Cell,
        constraints: list[Constraint],
        by_cell: dict[Cell, list[int]],
        visited_cells: set[Cell],
    ) -> Component:
        """BFS from `start` to gather its connected cells and constraints.

        Adds every cell it reaches to `visited_cells`.
        """
        visited_cells.add(start)
        cells = {start}
        constraint_ids: set[int] = set()
        queue = deque([start])

        while queue:
            cell = queue.popleft()
            new_ids = [i for i in by_cell[cell] if i not in constraint_ids]
            constraint_ids.update(new_ids)
            for index in new_ids:
                new_cells = [
                    other
                    for other in constraints[index].cells
                    if other not in visited_cells
                ]
                visited_cells.update(new_cells)
                cells.update(new_cells)
                queue.extend(new_cells)

        return Component(
            cells=tuple(sorted(cells)),
            constraints=tuple(constraints[i] for i in sorted(constraint_ids)),
        )

    @staticmethod
    def __cells_of(mask: np.ndarray) -> list[Cell]:
        """(row, col) of every True cell in a boolean grid, as plain ints."""
        return [(int(r), int(c)) for r, c in np.argwhere(mask)]
