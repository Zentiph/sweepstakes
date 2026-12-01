"""Tests for the CSP agent and its search."""

from itertools import product

import numpy as np
import pytest

from sweepstakes.agents import AGENTS
from sweepstakes.agents.csp import (
    CSPAgent,
    SearchLimitExceeded,
    SearchStats,
    enumerate_solutions,
    propagate,
    variable_order,
)
from sweepstakes.agents.knowledge import (
    UNKNOWN,
    Component,
    Constraint,
    Knowledge,
)
from sweepstakes.agents.rule_based import RuleBasedAgent
from sweepstakes.experiments import apply_action, play_game
from sweepstakes.game import Game, get_neighbors
from sweepstakes.types import (
    HIDDEN_CLUE,
    Action,
    ActionKind,
    GameStatus,
    Observation,
    Rules,
)

H = HIDDEN_CLUE


def observe(
    clues: list[list[int]], *, total_mines: int = 1, max_stack: int = 1
) -> Observation:
    """Make an observation from a grid of clues (H for hidden)."""
    grid = np.array(clues, dtype=int)
    height, width = grid.shape
    return Observation(
        rules=Rules(width, height, total_mines, max_stack),
        clues=grid,
        flags=np.zeros_like(grid),
        mines_remaining=total_mines,
        status=GameStatus.IN_PROGRESS,
    )


def ready(seed: int = 0, **kwargs: int) -> CSPAgent:
    agent = CSPAgent(**kwargs)
    agent.reset(seed)
    return agent


def flag(row: int, col: int, count: int) -> Action:
    return Action(ActionKind.FLAG, row, col, flags=count)


def reveal(row: int, col: int) -> Action:
    return Action(ActionKind.REVEAL, row, col)


def chain(length: int, remaining: int = 1) -> Component:
    """A strip of cells, each constraint covering a cell and its neighbors."""
    cells = tuple((0, i) for i in range(length))
    constraints = tuple(
        Constraint(cells[max(0, i - 1) : i + 2], remaining, (1, i))
        for i in range(length)
    )
    return Component(cells, constraints)


def solve(component: Component, max_stack: int = 1, limit: int = 10**6):
    solutions: list[tuple[int, ...]] = []
    stats = SearchStats()
    enumerate_solutions(component, max_stack, solutions.append, stats, limit)
    return solutions, stats


def test_registered():
    assert AGENTS["csp"] is CSPAgent


def test_act_before_reset_raises():
    with pytest.raises(RuntimeError, match="reset"):
        CSPAgent().act(observe([[H, 1]]))


# --- propagate ---


def test_propagate_applies_single_clue_rules():
    knowledge = Knowledge(Rules(5, 1, 1, 1))
    knowledge.update(observe([[H, 1, H, 1, 0]]))

    assert propagate(knowledge)
    assert knowledge.determined.tolist() == [[0, 0, 1, 0, 0]]
    assert not propagate(knowledge)  # nothing left to learn


# --- variable order ---


def test_variable_order_covers_every_cell_once():
    component = chain(6)
    order = variable_order(component)

    assert sorted(order) == list(component.cells)


def test_variable_order_starts_at_the_most_constrained_cell():
    shared = (0, 1)
    component = Component(
        cells=((0, 0), shared, (0, 2)),
        constraints=(
            Constraint(((0, 0), shared), 1, (1, 0)),
            Constraint((shared, (0, 2)), 1, (1, 2)),
        ),
    )

    assert variable_order(component)[0] == shared


# --- enumerate_solutions ---


def test_enumerates_every_solution():
    component = Component(
        cells=((0, 0), (0, 1), (0, 2)),
        constraints=(Constraint(((0, 0), (0, 1), (0, 2)), 1, (1, 1)),),
    )
    solutions, stats = solve(component)

    assert sorted(solutions) == [(0, 0, 1), (0, 1, 0), (1, 0, 0)]
    assert stats.nodes > 0


def test_enumerates_stacked_solutions():
    component = Component(
        cells=((0, 0), (0, 1)),
        constraints=(Constraint(((0, 0), (0, 1)), 3, (1, 0)),),
    )
    solutions, _ = solve(component, max_stack=2)

    assert sorted(solutions) == [(1, 2), (2, 1)]


def test_solutions_match_brute_force_on_chains():
    for length in range(1, 8):
        for remaining in range(3):
            component = chain(length, remaining)
            expected = [
                values
                for values in product(range(3), repeat=length)
                if all(
                    sum(values[component.cells.index(cell)] for cell in c.cells)
                    == c.remaining
                    for c in component.constraints
                )
            ]
            solutions, _ = solve(component, max_stack=2)

            assert sorted(solutions) == expected


def test_impossible_component_has_no_solutions():
    component = Component(
        cells=((0, 0),), constraints=(Constraint(((0, 0),), 2, (0, 1)),)
    )
    solutions, stats = solve(component)

    assert solutions == []
    assert stats.backtracks == stats.nodes == 2  # 0 and 1 both fail


def test_counts_backtracks():
    _, stats = solve(chain(5))

    assert stats.backtracks > 0


def test_node_limit_raises():
    with pytest.raises(SearchLimitExceeded):
        solve(chain(30, remaining=1), limit=10)


def test_node_limit_is_per_call():
    stats = SearchStats(nodes=10**6)  # earlier work doesn't count
    enumerate_solutions(chain(4), 1, lambda _: None, stats, 100)

    assert stats.nodes > 10**6


def test_long_components_do_not_hit_the_recursion_limit():
    solutions, _ = solve(chain(3000))

    # a mine every third cell; only one phase fits both ends
    assert solutions == [tuple(int(i % 3 == 1) for i in range(3000))]


# --- agent deductions ---


def test_deduces_across_clues():
    # 1-2-1 pattern: the rule-based agent is stuck here
    obs = observe([[H, H, H], [1, 2, 1]], total_mines=2)

    rule_based = RuleBasedAgent()
    rule_based.reset(0)

    assert ready().act(obs) == flag(0, 0, 1)
    assert rule_based.act(obs).is_guess


def test_uses_the_global_mine_count():
    # the 1 needs the only mine in a 50/50, so the cells no clue touches
    # must be empty
    obs = observe([[H, 1, H, H, H]], total_mines=1)
    agent = ready()

    # the 50/50 itself can't be solved, so nothing else is queued
    assert agent.act(obs) == reveal(0, 3)
    assert agent.act(obs) == reveal(0, 4)


def test_fills_every_outside_cell_when_mines_fit_exactly():
    obs = observe([[H, H], [H, H]], total_mines=4)
    agent = ready()

    assert [agent.act(obs) for _ in range(4)] == [
        flag(0, 0, 1),
        flag(0, 1, 1),
        flag(1, 0, 1),
        flag(1, 1, 1),
    ]


def test_single_outside_cell_holds_a_partial_stack():
    # after the clues settle, (0, 0) is the only cell no clue touches, and
    # exactly 1 of the 2 mines is left for it (up to 3 could stack)
    obs = observe(
        [[H, H, 1, 0, 0], [H, H, 1, 0, 0], [1, 1, 1, 0, 0], [0, 0, 0, 0, 0]],
        total_mines=2,
        max_stack=3,
    )

    assert ready().act(obs) == flag(0, 0, 1)


def test_guesses_only_when_stuck():
    action = ready().act(observe([[H, 1, H]]))

    assert action.is_guess
    assert (action.row, action.col) in {(0, 0), (0, 2)}


def test_guesses_are_seeded():
    obs = observe([[H, H, H, 1, H, H, H]], total_mines=3)

    assert [ready(s).act(obs) for s in range(8)] == [
        ready(s).act(obs) for s in range(8)
    ]


# --- skipped components and caching ---


def test_skips_components_over_the_node_limit():
    agent = ready(node_limit=1)
    action = agent.act(observe([[H, H, H], [1, 2, 1]], total_mines=2))

    assert action.is_guess
    assert agent.stats.skipped_components == 1


def test_unchanged_components_are_not_searched_again():
    obs = observe([[H, 1, H, H, H, 1, H]], total_mines=2)
    agent = ready()
    agent.act(obs)
    nodes = agent.stats.nodes

    agent.act(obs)  # same board: same components
    assert nodes > 0
    assert agent.stats.nodes == nodes


def test_skipped_components_stay_skipped_when_unchanged():
    obs = observe([[H, H, H], [1, 2, 1]], total_mines=2)
    agent = ready(node_limit=1)
    agent.act(obs)
    agent.act(obs)

    assert agent.stats.skipped_components == 2  # counted each turn


def test_reset_clears_stats_and_cache():
    obs = observe([[H, 1, H, H, H, 1, H]], total_mines=2)
    agent = ready()
    agent.act(obs)
    agent.reset(0)

    assert agent.stats.nodes == 0
    agent.act(obs)
    assert agent.stats.nodes > 0  # searched again, not reused


# --- against brute force ---


def forced_cells(obs: Observation) -> dict[tuple[int, int], int]:
    """Cells with the same count in every board consistent with obs."""
    clues = obs.clues
    hidden = [(int(r), int(c)) for r, c in np.argwhere(clues == H)]
    index = {cell: i for i, cell in enumerate(hidden)}
    checks = []
    for r, c in np.argwhere(clues != H):
        cell = (int(r), int(c))
        nbrs = [index[n] for n in get_neighbors(cell, clues) if n in index]
        checks.append((nbrs, int(clues[cell])))
    seen: list[set[int]] = [set() for _ in hidden]
    stack = obs.rules.max_mines_per_tile
    for values in product(range(stack + 1), repeat=len(hidden)):
        if sum(values) != obs.rules.total_mines:
            continue
        if all(sum(values[i] for i in nbrs) == clue for nbrs, clue in checks):
            for i, value in enumerate(values):
                seen[i].add(value)
    return {hidden[i]: s.pop() for i, s in enumerate(seen) if len(s) == 1}


def test_deduces_exactly_the_forced_cells_on_small_boards():
    rng = np.random.default_rng(1)
    boards = 0
    for trial in range(1500):
        w, h = int(rng.integers(3, 6)), int(rng.integers(3, 6))
        stack = int(rng.integers(1, 4))
        mines = int(rng.integers(1, w * h // 2 + 1))
        try:
            game = Game(Rules(w, h, mines, stack), trial, 0)
        except ValueError:
            continue
        game.reveal(int(rng.integers(0, h)), int(rng.integers(0, w)))
        obs = game.observe()
        if game.game_over or int((obs.clues == H).sum()) > 9:
            continue

        agent = ready()
        agent.act(obs)
        # private, but it holds everything the agent deduced this turn
        knowledge = agent._CSPAgent__knowledge  # type: ignore[attr-defined]
        determined = knowledge.determined
        deduced = {
            (int(r), int(c)): int(determined[r, c])
            for r, c in np.argwhere((determined != UNKNOWN) & (obs.clues == H))
        }

        assert deduced == forced_cells(obs), (trial, obs.clues.tolist())
        boards += 1

    assert boards > 300


# --- whole games ---


@pytest.mark.parametrize(
    "rules",
    [Rules(9, 9, 10, 1), Rules(16, 16, 40, 1), Rules(12, 12, 40, 3)],
)
def test_whole_games_are_sound_and_valid(rules: Rules):
    for seed in range(15):
        game = Game(rules, seed, 1)
        agent = ready(seed)
        game.reveal(rules.height // 2, rules.width // 2)
        last = None
        while not game.game_over:
            last = agent.act(game.observe())
            assert apply_action(game, last)

        # deduced moves are never wrong: any loss comes from a guess
        if game.status == GameStatus.LOST:
            assert last is not None and last.is_guess


def test_beats_the_rule_based_agent():
    rules = Rules(16, 16, 40, 1)

    def wins(cls: type) -> int:
        return sum(
            play_game(Game(rules, seed, 1), cls(), seed).status
            == GameStatus.WON
            for seed in range(30)
        )

    assert wins(CSPAgent) > wins(RuleBasedAgent)
