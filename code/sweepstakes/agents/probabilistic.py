"""An agent that guesses the cell least likely to hold a mine.

Deduction works exactly as in the CSP agent. This module adds a model of how
likely each consistent board is, so that when nothing is certain, the agent can
reveal the cell with the lowest chance of holding a mine.

Solutions have different weights because the board generator chooses
`total_mines` slots uniformly out of `cells * max_stack` slots. A cell holding
`x` mines out of its `max_stack` slots can arise in `C(max_stack, x)` ways, so a
full board's likelihood is proportional to the product of `C(max_stack, x)` over
every cell. That splits into two parts:
* Frontier: A component solution contributes `prod(C(max_stack, x_i))` over its
  cells.
* Outside cells: The `k` mines left for the `N` outside cells can fill any `k`
  of their `N * max_stack` slots, which is `C(N * max_stack, k)` ways.

With `max_stack = 1`, every `C(1, x)` is 1, which is classic Minesweeper, where
every frontier solution is equally likely, and only the outside term changes the
weights.

Weights are exact python ints (they can get very large) and are only divided at
the very end, into exact fractions.

Components too large to enumerate (over the CSP agent's node limit) are
estimated with Monte Carlo sampling instead: each sample walks one random path
down the same forward-checked search tree, choosing uniformly among the values
that pass the check. A path that reaches a solution counts with its weight times
the product of the number of choices along the way (the inverse of the chance
of taking that path), and a dead end counts as 0. That makes each component's
summed weights an unbiased estimate of the exact sums (Knuth's estimator), up
to a factor shared by every term, which cancels when dividing. Sampled
estimates are only used to choose a guess, never to determine a cell.
"""

from dataclasses import dataclass, field
from fractions import Fraction
from math import comb

import numpy as np

from ..types import Action, ActionKind
from .csp import Backtracker, ComponentResult, CSPAgent, SearchStats
from .knowledge import Cell, Component, Knowledge

__all__ = [
    "ProbabilisticAgent",
    "WeightedResult",
    "safe_probabilities",
    "sample_component",
]


@dataclass(slots=True)
class WeightedResult(ComponentResult):
    """A component's solutions, plus their total likelihood weights.

    Each solution's weight is `prod(C(max_stack, x_i))` over its cells, times a
    multiplier (1 for enumerated solutions, the importance weight for sampled
    ones).
    """

    max_stack: int = 1
    """The most mines a cell can hold."""
    weights: dict[int, int] = field(default_factory=dict)
    """For each mine total, the summed weight of the solutions with it."""
    safe_weights: dict[int, list[int]] = field(default_factory=dict)
    """For each mine total, the summed weight of the solutions with it in which
    each cell (in `cells` order) holds no mines."""

    def record(self, solution: tuple[int, ...]) -> None:
        """Note an enumerated solution's values and weight.

        Args:
            solution (tuple[int, ...]): A solution, in `cells` order.
        """
        ComponentResult.record(self, solution)
        self.add_weighted(solution, 1)

    def add_weighted(self, solution: tuple[int, ...], multiplier: int) -> None:
        """Add a solution's weight, scaled by a multiplier.

        Only the weights change, so sampled solutions never feed deduction.

        Args:
            solution (tuple[int, ...]): A solution, in `cells` order.
            multiplier (int): How many times to count the solution.
        """
        weight = multiplier
        if self.max_stack > 1:  # C(1, x) is always 1
            for value in solution:
                weight *= comb(self.max_stack, value)

        total = sum(solution)
        self.weights[total] = self.weights.get(total, 0) + weight
        safe = self.safe_weights.setdefault(total, [0] * len(solution))
        for i, value in enumerate(solution):
            if value == 0:
                safe[i] += weight


class ProbabilisticAgent(CSPAgent):
    """Deduces like the CSP agent, and guesses the cell most likely safe.

    Ties between equally safe cells are broken randomly with the seeded RNG.
    """

    name = "probabilistic"

    def __init__(self, node_limit: int = 200_000, samples: int = 2_000) -> None:
        """Deduces like the CSP agent, and guesses the cell most likely safe.

        Args:
            node_limit (int, optional): The most nodes to search in one
                component before sampling it instead. Defaults to 200_000.
            samples (int, optional): The random paths to sample for each
                component over the node limit. Defaults to 2_000.
        """
        super().__init__(node_limit)
        self.__samples = samples
        # this turn's sampled results, reused while a component is unchanged
        self.__sampled: dict[Component, WeightedResult] = {}

    def reset(self, seed: int) -> None:
        """Forget everything and reseed the RNG.

        Args:
            seed (int): The seed for this agent's sampling and tie-breaking.
        """
        super().reset(seed)
        self.__sampled = {}

    def cell_safety(self, knowledge: Knowledge) -> dict[Cell, Fraction]:
        """Get the chance that each undetermined hidden cell holds no mines.

        Args:
            knowledge (Knowledge): The knowledge, updated with the current
                observation.

        Returns:
            dict[Cell, Fraction]: Each undetermined hidden cell's chance of
                being safe, or an empty dict if no board fits the knowledge
                (which can happen when every sample of a component dead-ends).
        """
        assert self._rng is not None
        max_stack = knowledge.rules.max_mines_per_tile
        constraints = knowledge.constraints

        previous = self.__sampled
        self.__sampled = {}
        results: list[WeightedResult] = []
        for component, result in self._solve(knowledge, constraints):
            if result is None:
                sampled = previous.get(component)
                if sampled is None:
                    sampled = sample_component(
                        component, max_stack, self._rng, self.__samples
                    )
                self.__sampled[component] = sampled
                result = sampled
            assert isinstance(result, WeightedResult)
            results.append(result)

        return safe_probabilities(
            results,
            knowledge.outside(constraints),
            knowledge.mines_left,
            max_stack,
        )

    def _guess(self, knowledge: Knowledge) -> Action:
        """Reveal the undetermined hidden cell most likely to be safe.

        Falls back to the CSP agent's uniform guess if no board fits.

        Args:
            knowledge (Knowledge): The knowledge, already updated this turn.

        Returns:
            Action: The reveal, marked as a guess.
        """
        assert self._rng is not None
        safety = self.cell_safety(knowledge)
        if not safety:
            return super()._guess(knowledge)

        best = max(safety.values())
        candidates = sorted(cell for cell, p in safety.items() if p == best)
        row, col = candidates[int(self._rng.integers(len(candidates)))]
        return Action(ActionKind.REVEAL, row, col, is_guess=True)

    def _new_result(
        self, component: Component, max_stack: int
    ) -> WeightedResult:
        """Make an empty weighted result, so enumeration records weights.

        Args:
            component (Component): The component about to be searched.
            max_stack (int): The most mines a cell can hold.

        Returns:
            WeightedResult: The empty result.
        """
        return WeightedResult(component.cells, max_stack=max_stack)


def safe_probabilities(
    results: list[WeightedResult],
    outside: list[Cell],
    mines_left: int,
    max_stack: int,
) -> dict[Cell, Fraction]:
    """Combine component weights into each cell's exact chance of being safe.

    A full board picks one mine total per component, and leaves the rest to the
    outside cells. Its weight is the product of the components' weights for
    those totals, times the ways to place the rest in the outside slots.

    Args:
        results (list[WeightedResult]): Every component's weights.
        outside (list[Cell]): The undetermined hidden cells no constraint
            mentions.
        mines_left (int): The mines not accounted for by determined cells.
        max_stack (int): The most mines a cell can hold.

    Returns:
        dict[Cell, Fraction]: The chance each component cell and outside cell
            is safe, or an empty dict if no board fits.
    """
    slots = len(outside) * max_stack
    totals = [result.weights for result in results]

    # prefix[i] combines components before i, suffix[i] those from i on
    prefix = [{0: 1}]
    for weights in totals:
        prefix.append(_convolve(prefix[-1], weights))
    suffix = [{0: 1}]
    for weights in reversed(totals):
        suffix.append(_convolve(suffix[-1], weights))
    suffix.reverse()

    everything = prefix[-1]
    boards = sum(
        ways * _placements(mines_left - total, slots)
        for total, ways in everything.items()
    )
    if boards == 0:
        return {}

    safety: dict[Cell, Fraction] = {}
    for i, result in enumerate(results):
        others = _convolve(prefix[i], suffix[i + 1])
        # weight of the rest of the board, for each total this component takes
        rest = {
            total: sum(
                ways * _placements(mines_left - total - other, slots)
                for other, ways in others.items()
            )
            for total in result.weights
        }
        for index, cell in enumerate(result.cells):
            safe = sum(
                result.safe_weights[total][index] * rest[total]
                for total in result.weights
            )
            safety[cell] = Fraction(safe, boards)

    if outside:
        # one outside cell is empty when the rest fit in the other slots
        safe = sum(
            ways * _placements(mines_left - total, slots - max_stack)
            for total, ways in everything.items()
        )
        for cell in outside:
            safety[cell] = Fraction(safe, boards)

    return safety


def sample_component(
    component: Component,
    max_stack: int,
    rng: np.random.Generator,
    samples: int,
) -> WeightedResult:
    """Estimate a component's weights by sampling random search paths.

    See the module docstring for why the estimate is unbiased.

    Args:
        component (Component): The component to sample.
        max_stack (int): The most mines a cell can hold.
        rng (np.random.Generator): The random source.
        samples (int): The number of paths to sample.

    Returns:
        WeightedResult: The estimated weights, scaled by `samples`. Empty if
            every path dead-ended.
    """
    result = WeightedResult(component.cells, max_stack=max_stack)
    search = Backtracker(
        component, max_stack, lambda _: None, SearchStats(), node_limit=0
    )
    for _ in range(samples):
        path = _random_path(search, rng)
        if path is not None:
            solution, choices = path
            result.add_weighted(solution, choices)
    return result


def _random_path(
    search: Backtracker, rng: np.random.Generator
) -> tuple[tuple[int, ...], int] | None:
    """Walk one random path down the search tree, leaving it as it was.

    Returns the solution reached and the product of the number of choices at
    each step, or None at a dead end.
    """
    choices = 1
    for depth in range(len(search.order)):
        options = []
        for value in range(search.upper_bound(depth) + 1):
            search.shift(depth, value, 1)
            if search.feasible(depth):
                options.append(value)
            search.shift(depth, value, -1)

        if not options:
            _unwind(search, depth)
            return None

        value = options[int(rng.integers(len(options)))]
        choices *= len(options)
        search.shift(depth, value, 1)
        search.tried[depth] = value
        search.values[search.position[search.order[depth]]] = value

    solution = tuple(search.values)
    _unwind(search, len(search.order))
    return solution, choices


def _unwind(search: Backtracker, depth: int) -> None:
    """Unassign every depth above `depth`."""
    for d in range(depth):
        search.shift(d, search.tried[d], -1)
        search.tried[d] = -1


def _convolve(a: dict[int, int], b: dict[int, int]) -> dict[int, int]:
    """Combine two total -> weight maps into one for the sum of the totals."""
    out: dict[int, int] = {}
    for total_a, ways_a in a.items():
        for total_b, ways_b in b.items():
            total = total_a + total_b
            out[total] = out.get(total, 0) + ways_a * ways_b
    return out


def _placements(mines: int, slots: int) -> int:
    """Ways to put `mines` mines in `slots` slots (0 if they don't fit)."""
    return comb(slots, mines) if 0 <= mines <= slots else 0
