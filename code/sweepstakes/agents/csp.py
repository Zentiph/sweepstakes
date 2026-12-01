"""A constraint satisfaction agent that reasons over every clue at once."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import product

import numpy as np

from ..types import HIDDEN_CLUE, Action, ActionKind, Observation
from .knowledge import Cell, Component, Constraint, Knowledge

__all__ = [
    "CSPAgent",
    "SearchLimitExceeded",
    "SearchStats",
    "enumerate_solutions",
    "propagate",
]


@dataclass(slots=True)
class SearchStats:
    """Work done by the backtracking search.

    `nodes` and `backtracks` count search work actually done: components reused
    unchanged from the previous turn add nothing.
    """

    nodes: int = 0
    """Variable assignments tried."""
    backtracks: int = 0
    """Assignments undone because they led nowhere."""
    skipped_components: int = 0
    """Components too large to fully search, counted once per turn."""


class SearchLimitExceeded(Exception):
    """Raised when a single component takes more nodes than allowed."""


@dataclass(slots=True)
class ComponentResult:
    """For each mine total the component can hold, the value each cell took
    across the solutions with that total.
    """

    cells: tuple[Cell, ...]
    """The component's cells."""
    by_total: dict[int, list[set[int]]] = field(default_factory=dict)
    """For each mine total, the values each cell took (in `cells` order)
    across the solutions with that total."""

    def record(self, solution: tuple[int, ...]) -> None:
        """Note each cell's value under the solution's mine total.

        Args:
            solution (tuple[int, ...]): A solution, in `cells` order.
        """
        seen = self.by_total.setdefault(
            sum(solution), [set() for _ in solution]
        )
        for i, value in enumerate(solution):
            seen[i].add(value)


class CSPAgent:
    """Finds every cell whose value is the same in all consistent boards.

    Each turn:
    1. Propagate single-constraint rules (cheap, settles the easy cells).
    2. Split the frontier into independent components.
    3. Enumerate every solution of each component with backtracking.
    4. Combine components with the global mine count, and keep only the
       solutions that can be part of a full, valid board.
    5. Any cell with a single possible value is determined.

    When nothing is determined, it guesses randomly, exactly like the rule-based
    agent, so differences between them come only from deduction.

    Subclasses can change how it guesses by overriding `_guess`, and what each
    component records by overriding `_new_result`.
    """

    name = "csp"

    def __init__(self, node_limit: int = 200_000) -> None:
        """Finds every cell whose value is the same in all consistent boards.

        Args:
            node_limit (int, optional): The most nodes to search in one
                component before giving up on it. Defaults to 200_000.
        """
        self.__node_limit = node_limit
        self._rng: np.random.Generator | None = None
        self.__knowledge: Knowledge | None = None
        self.__queue = deque[Action]()
        # last turn's search result per component (None if it was skipped)
        self.__cache: dict[Component, ComponentResult | None] = {}
        self.stats = SearchStats()

    def act(self, obs: Observation) -> Action:
        """Return the next action, deducing or guessing as needed.

        Args:
            obs (Observation): The current view of the game.

        Returns:
            Action: The next action.
        """
        if self._rng is None:
            raise RuntimeError(
                "Agent must be reset with reset() before calling act()"
            )

        if self.__knowledge is None:
            self.__knowledge = Knowledge(obs.rules)

        knowledge = self.__knowledge
        knowledge.update(obs)

        action = self.__next_queued(obs)
        if action is not None:
            return action

        propagate(knowledge)
        if self.__search(knowledge):
            propagate(knowledge)  # new facts can unlock simple rules again
        self.__plan(knowledge, obs)

        action = self.__next_queued(obs)
        if action is not None:
            return action

        return self._guess(knowledge)

    def reset(self, seed: int) -> None:
        """Forget everything and reseed the guessing RNG.

        Args:
            seed (int): The seed for this agent's random guesses.
        """
        self._rng = np.random.default_rng(seed)
        self.__knowledge = None
        self.__queue.clear()
        self.__cache = {}
        self.stats = SearchStats()

    def _guess(self, knowledge: Knowledge) -> Action:
        """Reveal a uniformly random undetermined hidden cell.

        Called when nothing is left to deduce. Override to guess differently.

        Args:
            knowledge (Knowledge): The knowledge, already updated this turn.

        Returns:
            Action: The reveal, marked as a guess.

        Raises:
            RuntimeError: If no hidden cell is left undetermined.
        """
        assert self._rng is not None
        candidates = knowledge.undetermined_hidden
        if not candidates:
            raise RuntimeError("Nothing left to deduce or guess")
        row, col = candidates[int(self._rng.integers(len(candidates)))]
        return Action(ActionKind.REVEAL, row, col, is_guess=True)

    def _new_result(
        self, component: Component, max_stack: int
    ) -> ComponentResult:
        """Make the empty result that records a component's solutions.

        Override to record more about each solution.

        Args:
            component (Component): The component about to be searched.
            max_stack (int): The most mines a cell can hold.

        Returns:
            ComponentResult: The empty result.
        """
        return ComponentResult(component.cells)

    def _solve(
        self, knowledge: Knowledge, constraints: list[Constraint]
    ) -> list[tuple[Component, ComponentResult | None]]:
        """Enumerate the solutions of every component of the constraints.

        A component's solutions depend only on the component itself, so one
        unchanged since the previous call reuses that call's result.

        Args:
            knowledge (Knowledge): The knowledge the constraints came from.
            constraints (list[Constraint]): The constraints to solve.

        Returns:
            list[tuple[Component, ComponentResult | None]]: Each component,
                largest first, with its result, or None if it went over the
                node limit.
        """
        max_stack = knowledge.rules.max_mines_per_tile
        previous = self.__cache
        self.__cache = {}
        solved: list[tuple[Component, ComponentResult | None]] = []

        for component in Knowledge.components(constraints):
            result: ComponentResult | None
            if component in previous:
                result = previous[component]
            else:
                result = self._new_result(component, max_stack)
                try:
                    enumerate_solutions(
                        component,
                        max_stack,
                        result.record,
                        self.stats,
                        self.__node_limit,
                    )
                except SearchLimitExceeded:
                    result = None  # too big to search: learn nothing from it
            self.__cache[component] = result
            solved.append((component, result))

        return solved

    def __next_queued(self, obs: Observation) -> Action | None:
        """Pop the next action whose cell is still hidden."""
        while self.__queue:
            action = self.__queue.popleft()
            if obs.clues[action.row, action.col] == HIDDEN_CLUE:
                return action
        return None

    def __search(self, knowledge: Knowledge) -> bool:
        """Determine every cell forced across all consistent boards.

        Args:
            knowledge (Knowledge): The knowledge to work with.

        Returns:
            bool: True if anything new was determined.
        """
        constraints = knowledge.constraints
        if not constraints:
            return self.__settle_outside(
                knowledge, [], knowledge.outside([]), knowledge.mines_left
            )

        solved = self._solve(knowledge, constraints)
        results = [result for _, result in solved if result is not None]
        self.stats.skipped_components += len(solved) - len(results)

        # a skipped component's mine total is unknown, so the global mine count
        # can't be applied exactly on this turn
        skipped = len(results) < len(solved)
        outside = knowledge.outside(constraints)
        return self.__settle(knowledge, results, outside, skipped)

    def __settle_outside(
        self,
        knowledge: Knowledge,
        totals: list[set[int]],
        outside: list[Cell],
        mines_left: int,
    ) -> bool:
        """Outside cells are forced when every valid board leaves them either no
        mines or completely full.
        """
        if not outside:
            return False

        max_stack = knowledge.rules.max_mines_per_tile
        capacity = len(outside) * max_stack
        leftovers = {mines_left - s for s in _reachable_sums(totals)}
        leftovers = {m for m in leftovers if 0 <= m <= capacity}

        if leftovers == {0}:
            value = 0
        elif leftovers == {capacity}:
            value = max_stack
        elif len(outside) == 1 and len(leftovers) == 1:
            # a lone outside cell must hold whatever is left over, which
            # can be a partial stack when mines stack
            value = next(iter(leftovers))
        else:
            return False

        learned = False
        for cell in outside:
            learned |= knowledge.determine(cell, value)
        return learned

    def __settle(
        self,
        knowledge: Knowledge,
        results: list[ComponentResult],
        outside: list[Cell],
        skipped: bool,
    ) -> bool:
        """Apply the global mine count, then determine forced cells."""
        # read once, before anything below determines new mines
        # the component totals already include those mines, so re-rendering
        # mines_left() mid-way would subtract them twice
        mines_left = knowledge.mines_left
        outside_capacity = len(outside) * knowledge.rules.max_mines_per_tile
        totals = [set(r.by_total) for r in results]

        learned = False
        for i, result in enumerate(results):
            if skipped:
                valid = set(result.by_total)
            else:
                others = _reachable_sums(totals[:i] + totals[i + 1 :])
                valid = {
                    t
                    for t in result.by_total
                    if any(
                        0 <= mines_left - t - o <= outside_capacity
                        for o in others
                    )
                }

            for cell_index, cell in enumerate(result.cells):
                possible = set().union(
                    *(result.by_total[t][cell_index] for t in valid)
                )
                if len(possible) == 1:
                    learned |= knowledge.determine(cell, possible.pop())

        if not skipped:
            learned |= self.__settle_outside(
                knowledge, totals, outside, mines_left
            )
        return learned

    def __plan(self, knowledge: Knowledge, obs: Observation) -> None:
        """Queue flags for known mines (for display) and reveals for safe cells."""
        determined = knowledge.determined
        for row, col in np.argwhere(determined > 0):
            count = int(determined[row, col])
            if obs.flags[row, col] != count:
                self.__queue.append(
                    Action(ActionKind.FLAG, int(row), int(col), flags=count)
                )
        for row, col in knowledge.known_safe_hidden:
            self.__queue.append(Action(ActionKind.REVEAL, row, col))



def propagate(knowledge: Knowledge) -> bool:
    """Apply single-constraint rules until nothing changes.

    This is the rule-based agent's reasoning, used here as a cheap first pass,
    since whatever it settles doesn't need to be searched.

    Args:
        knowledge (Knowledge): The knowledge to update in place.

    Returns:
        bool: True if anything new was determined.
    """
    max_stack = knowledge.rules.max_mines_per_tile
    learned = False

    changed = True
    while changed:
        changed = False
        for constraint in knowledge.constraints:
            if constraint.remaining == 0:
                value = 0
            elif constraint.remaining == len(constraint.cells) * max_stack:
                value = max_stack
            elif len(constraint.cells) == 1:
                value = constraint.remaining
            else:
                continue

            for cell in constraint.cells:
                changed |= knowledge.determine(cell, value)

        learned |= changed

    return learned


def enumerate_solutions(
    component: Component,
    max_stack: int,
    on_solution: Callable[[tuple[int, ...]], None],
    stats: SearchStats,
    node_limit: int,
) -> None:
    """Find every assignment of mine counts that satisfies the component.

    Uses backtracking with forward checking: after each assignment, every
    constraint touching that cell is checked against two bounds, and the search
    backs up as soon as either fails.

    * too many: `assigned_sum > remaining`
    * too few: `assigned_sum + unassigned * max_stack < remaining`

    Args:
        component (Component): The cells and constraints to solve.
        max_stack (int): The most mines a cell can hold.
        on_solution (Callable[[tuple[int, ...]], None]): Called with each
            solution, as a tuple of counts in the same order as
            `component.cells`.
        stats (SearchStats): The stats counters to update.
        node_limit (int): The most assignments to try before giving up.

    Raises:
        SearchLimitExceeded: If the node limit is reached.
    """
    Backtracker(component, max_stack, on_solution, stats, node_limit).run()


def variable_order(component: Component) -> list[Cell]:
    """Order cells so each one shares constraints with those before it.

    Starting from the cell in the most constraints and growing outward (BFS),
    constraints fill up early, so forward checking can prune high in the search
    tree instead of near the leaves.

    Args:
        component (Component): The component whose cells to order.

    Returns:
        list[Cell]: Every cell of the component, in search order.
    """
    neighbors: dict[Cell, set[Cell]] = {cell: set() for cell in component.cells}
    count = dict.fromkeys(component.cells, 0)
    for constraint in component.constraints:
        for cell in constraint.cells:
            count[cell] += 1
            neighbors[cell].update(constraint.cells)

    start = max(component.cells, key=lambda cell: count[cell])
    order = []
    seen = {start}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        order.append(cell)
        # most constrained neighbors first
        for other in sorted(neighbors[cell] - seen, key=lambda c: -count[c]):
            seen.add(other)
            queue.append(other)
        if not queue:
            # only happens for unconnected input: keep every cell searchable
            rest = [c for c in component.cells if c not in seen]
            if rest:
                seen.add(rest[0])
                queue.append(rest[0])
    return order


class Backtracker:
    """The state of one `enumerate_solutions` search.

    Depth-first search with an explicit stack instead of recursion, so a
    component can have any number of cells (recursion would hit Python's limit
    around 1000). Values are tried 0..upper at each depth, deepest first.

    Variables are indexed by depth (their place in `order`), and constraints by
    their index in the component.

    Attributes:
        order (list[Cell]): The cells in search order (see `variable_order`).
        position (dict[Cell, int]): Each cell's index in `component.cells`.
        max_stack (int): The most mines a cell can hold.
        on_solution (Callable[[tuple[int, ...]], None]): Called with each
            solution.
        stats (SearchStats): The stats counters to update.
        node_limit (int): The most nodes this search may try.
        start_nodes (int): `stats.nodes` when the search began.
        touching (list[list[int]]): For each depth, the constraints that
            mention its cell.
        remaining (list[int]): Each constraint's required mine total.
        assigned_sum (list[int]): Each constraint's mines assigned so far.
        unassigned (list[int]): Each constraint's cells not yet assigned.
        values (list[int]): The current assignment, in `component.cells` order.
        uppers (list[int]): Each depth's largest value to try.
        tried (list[int]): Each depth's assigned value, or -1 for none.
    """

    def __init__(
        self,
        component: Component,
        max_stack: int,
        on_solution: Callable[[tuple[int, ...]], None],
        stats: SearchStats,
        node_limit: int,
    ) -> None:
        """Set up a search over a component.

        Args:
            component (Component): The cells and constraints to solve.
            max_stack (int): The most mines a cell can hold.
            on_solution (Callable[[tuple[int, ...]], None]): Called with each
                solution, as a tuple of counts in `component.cells` order.
            stats (SearchStats): The stats counters to update.
            node_limit (int): The most assignments to try before giving up.
        """
        self.order = variable_order(component)
        self.position = {cell: i for i, cell in enumerate(component.cells)}
        self.max_stack = max_stack
        self.on_solution = on_solution
        self.stats = stats
        self.node_limit = node_limit
        self.start_nodes = stats.nodes

        # for each variable (in search order), which constraints mention it
        depth_of = {cell: depth for depth, cell in enumerate(self.order)}
        constraints = component.constraints
        self.touching: list[list[int]] = [[] for _ in self.order]
        for c_index, constraint in enumerate(constraints):
            for cell in constraint.cells:
                self.touching[depth_of[cell]].append(c_index)

        self.remaining = [c.remaining for c in constraints]
        self.assigned_sum = [0] * len(constraints)
        self.unassigned = [len(c.cells) for c in constraints]

        # indexed by component.cells order
        self.values = [0] * len(component.cells)
        # indexed by depth: each depth's upper bound and assigned value
        self.uppers = [0] * len(self.order)
        self.tried = [-1] * len(self.order)  # -1 for none

    def run(self) -> None:
        """Search every assignment, reporting each solution.

        Raises:
            SearchLimitExceeded: If the node limit is reached.
        """
        if not self.order:
            self.on_solution(())
            return

        self.uppers[0] = self.upper_bound(0)
        depth = 0
        while depth >= 0:
            depth = self.step(depth)

    def step(self, depth: int) -> int:
        """Try the next value at a depth.

        Args:
            depth (int): The depth to advance.

        Returns:
            int: The depth to continue at (-1 when the search is done).

        Raises:
            SearchLimitExceeded: If the node limit is reached.
        """
        tried = self.tried
        if tried[depth] >= 0:
            self.shift(depth, tried[depth], -1)  # undo the previous value
        value = tried[depth] + 1
        if value > self.uppers[depth]:
            tried[depth] = -1
            return depth - 1  # every value tried: back up

        tried[depth] = value
        self.stats.nodes += 1
        if self.stats.nodes - self.start_nodes > self.node_limit:
            raise SearchLimitExceeded

        self.shift(depth, value, 1)
        if not self.feasible(depth):
            self.stats.backtracks += 1
            return depth  # undone at the start of the next step

        self.values[self.position[self.order[depth]]] = value
        if depth + 1 == len(self.order):
            self.on_solution(tuple(self.values))
            return depth

        self.uppers[depth + 1] = self.upper_bound(depth + 1)
        return depth + 1

    def upper_bound(self, depth: int) -> int:
        """Get the largest value a depth's constraints still allow.

        Args:
            depth (int): The depth to check.

        Returns:
            int: The upper bound, below 0 if no value fits.
        """
        upper = self.max_stack
        for c in self.touching[depth]:
            upper = min(upper, self.remaining[c] - self.assigned_sum[c])
        return upper

    def shift(self, depth: int, value: int, sign: int) -> None:
        """Add or remove a depth's value in its constraints' counts.

        Args:
            depth (int): The depth of the variable.
            value (int): The value to add or remove.
            sign (int): 1 to assign, -1 to unassign.
        """
        for c in self.touching[depth]:
            self.assigned_sum[c] += sign * value
            self.unassigned[c] -= sign

    def feasible(self, depth: int) -> bool:
        """Forward check: can each constraint at a depth still be met?

        Args:
            depth (int): The depth whose constraints to check.

        Returns:
            bool: True if every constraint can still reach its total.
        """
        max_stack = self.max_stack
        return all(
            self.assigned_sum[c] + self.unassigned[c] * max_stack
            >= self.remaining[c]
            for c in self.touching[depth]
        )


def _reachable_sums(totals: list[set[int]]) -> set[int]:
    """Every total reachable by picking one value from each set.

    Like a knapsack, the reachable sums are built up one component at a time.
    """
    sums = {0}
    for options in totals:
        sums = {s + t for s, t in product(sums, options)}
    return sums
