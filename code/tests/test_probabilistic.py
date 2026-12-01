"""Tests for the probabilistic agent."""

from fractions import Fraction
from itertools import product
from math import comb, prod

import numpy as np
import pytest

from sweepstakes.agents import AGENTS
from sweepstakes.agents.csp import CSPAgent, SearchStats, enumerate_solutions
from sweepstakes.agents.knowledge import Component, Constraint, Knowledge
from sweepstakes.agents.probabilistic import (
    ProbabilisticAgent,
    WeightedResult,
    safe_probabilities,
    sample_component,
)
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


def ready(seed: int = 0, **kwargs: int) -> ProbabilisticAgent:
    agent = ProbabilisticAgent(**kwargs)
    agent.reset(seed)
    return agent


def knowing(obs: Observation) -> Knowledge:
    knowledge = Knowledge(obs.rules)
    knowledge.update(obs)
    return knowledge


def exact_safety(obs: Observation) -> dict[tuple[int, int], Fraction]:
    """Each undetermined hidden cell's chance of being safe, by enumeration."""
    knowledge = knowing(obs)
    constraints = knowledge.constraints
    max_stack = obs.rules.max_mines_per_tile
    results = []
    for component in Knowledge.components(constraints):
        result = WeightedResult(component.cells, max_stack=max_stack)
        enumerate_solutions(
            component, max_stack, result.record, SearchStats(), 10**9
        )
        results.append(result)
    return safe_probabilities(
        results,
        knowledge.outside(constraints),
        knowledge.mines_left,
        max_stack,
    )


def brute_safety(obs: Observation) -> dict[tuple[int, int], Fraction]:
    """Each hidden cell's chance of being safe, over every weighted board."""
    clues = obs.clues
    hidden = [(int(r), int(c)) for r, c in np.argwhere(clues == H)]
    index = {cell: i for i, cell in enumerate(hidden)}
    checks = []
    for r, c in np.argwhere(clues != H):
        cell = (int(r), int(c))
        nbrs = [index[n] for n in get_neighbors(cell, clues) if n in index]
        checks.append((nbrs, int(clues[cell])))

    stack = obs.rules.max_mines_per_tile
    boards = 0
    safe = [0] * len(hidden)
    for values in product(range(stack + 1), repeat=len(hidden)):
        if sum(values) != obs.rules.total_mines:
            continue
        if all(sum(values[i] for i in nbrs) == clue for nbrs, clue in checks):
            weight = prod(comb(stack, v) for v in values)
            boards += weight
            for i, value in enumerate(values):
                if value == 0:
                    safe[i] += weight
    return {cell: Fraction(safe[i], boards) for i, cell in enumerate(hidden)}


def chain(length: int, remaining: int = 1) -> Component:
    """A strip of cells, each constraint covering a cell and its neighbors."""
    cells = tuple((0, i) for i in range(length))
    constraints = tuple(
        Constraint(cells[max(0, i - 1) : i + 2], remaining, (1, i))
        for i in range(length)
    )
    return Component(cells, constraints)


def test_registered():
    assert AGENTS["probabilistic"] is ProbabilisticAgent
    assert issubclass(ProbabilisticAgent, CSPAgent)


# --- weighted results ---


def test_weights_count_ways_to_fill_stacks():
    result = WeightedResult(((0, 0), (0, 1)), max_stack=3)
    result.record((2, 0))  # C(3, 2) * C(3, 0) = 3
    result.record((1, 1))  # C(3, 1) * C(3, 1) = 9

    assert result.weights == {2: 12}
    assert result.safe_weights == {2: [0, 3]}
    assert result.by_total == {2: [{1, 2}, {0, 1}]}  # still feeds deduction


def test_weights_are_counts_without_stacking():
    result = WeightedResult(((0, 0), (0, 1)), max_stack=1)
    result.record((1, 0))
    result.record((0, 1))

    assert result.weights == {1: 2}
    assert result.safe_weights == {1: [1, 1]}


def test_add_weighted_leaves_deduction_alone():
    result = WeightedResult(((0, 0),), max_stack=2)
    result.add_weighted((1,), 5)

    assert result.weights == {1: 10}
    assert result.by_total == {}


# --- exact probabilities ---


def test_fifty_fifty_with_empty_outside():
    safety = exact_safety(observe([[H, 1, H, H, H]], total_mines=1))

    assert safety == {
        (0, 0): Fraction(1, 2),
        (0, 2): Fraction(1, 2),
        (0, 3): 1,
        (0, 4): 1,
    }


def test_outside_cells_share_the_leftover_mines():
    # one mine in the 50/50, the other somewhere in 3 outside cells
    safety = exact_safety(observe([[H, 1, H, H, H, H]], total_mines=2))

    assert safety[(0, 0)] == Fraction(1, 2)
    assert safety[(0, 3)] == Fraction(2, 3)


def test_stacked_solutions_are_weighted():
    # (0,2), (1,1), (2,0) weigh 1, 4, 1: a split pair is 4 times as likely
    safety = exact_safety(observe([[H, 2, H]], total_mines=2, max_stack=2))

    assert safety == {(0, 0): Fraction(1, 6), (0, 2): Fraction(1, 6)}


def test_outside_weight_shifts_frontier_odds():
    # the two 1s are met by the middle cell alone (1 mine) or both ends (2)
    obs = observe([[H, 1, H, 1, H, H, H, H]], total_mines=2)
    safety = exact_safety(obs)

    # middle alone leaves 1 mine for 3 outside cells (3 ways), both ends
    # leave 0 (1 way): the middle holds the mine 3 times out of 4
    assert safety[(0, 2)] == Fraction(1, 4)
    assert safety[(0, 0)] == Fraction(3, 4)


def test_no_fitting_board_gives_nothing():
    result = WeightedResult(((0, 0),), max_stack=1)
    result.record((1,))

    assert safe_probabilities([result], [], mines_left=0, max_stack=1) == {}


def test_exact_matches_brute_force_on_small_boards():
    rng = np.random.default_rng(3)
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
        if game.game_over or int((obs.clues == H).sum()) > 8:
            continue

        assert exact_safety(obs) == brute_safety(obs), obs.clues.tolist()
        boards += 1

    assert boards > 200


# --- sampling ---


def test_sampling_is_exact_when_every_path_branches_equally():
    # each path picks the first cell freely, then the second is forced
    component = Component(
        cells=((0, 0), (0, 1)),
        constraints=(Constraint(((0, 0), (0, 1)), 1, (1, 0)),),
    )
    result = sample_component(component, 1, np.random.default_rng(0), 100)

    assert result.weights == {1: 200}  # 2 solutions, scaled by 100 samples
    assert sum(result.safe_weights[1]) == 200


def test_sampling_estimates_converge_to_exact():
    component = chain(12)
    exact = WeightedResult(component.cells)
    enumerate_solutions(component, 1, exact.record, SearchStats(), 10**9)
    samples = 4000
    sampled = sample_component(component, 1, np.random.default_rng(1), samples)

    for total, weight in exact.weights.items():
        assert sampled.weights.get(total, 0) / samples == pytest.approx(
            weight, rel=0.15
        )


def test_sampling_an_impossible_component_finds_nothing():
    component = Component(
        cells=((0, 0),), constraints=(Constraint(((0, 0),), 2, (0, 1)),)
    )
    result = sample_component(component, 1, np.random.default_rng(0), 50)

    assert result.weights == {}


def test_sampling_leaves_the_search_reusable():
    component = chain(6)
    first = sample_component(component, 1, np.random.default_rng(5), 300)
    second = sample_component(component, 1, np.random.default_rng(5), 300)

    assert first.weights == second.weights


# --- agent ---


def test_guesses_the_safest_cell():
    # the 50/50 is safe 1/2 of the time, each outside cell 2/3
    obs = observe([[H, 1, H, H, H, H]], total_mines=2)
    action = ready().act(obs)

    assert action.is_guess
    assert (action.row, action.col) in {(0, 3), (0, 4), (0, 5)}


def test_ties_are_broken_by_the_seed():
    obs = observe([[H, 1, H, H, H, H]], total_mines=2)
    guesses = [ready(seed).act(obs) for seed in range(12)]

    assert guesses == [ready(seed).act(obs) for seed in range(12)]
    assert len(set(guesses)) > 1


def test_still_deduces_like_the_csp_agent():
    obs = observe([[H, H, H], [1, 2, 1]], total_mines=2)

    assert ready().act(obs) == Action(ActionKind.FLAG, 0, 0, flags=1)


def test_cell_safety_covers_every_undetermined_cell():
    obs = observe([[H, 1, H, H, H, H]], total_mines=2)
    agent = ready()
    knowledge = knowing(obs)

    safety = agent.cell_safety(knowledge)
    assert set(safety) == set(knowledge.undetermined_hidden)
    assert safety == exact_safety(obs)


def test_samples_components_over_the_node_limit():
    obs = observe([[H, 1, H, H, H, H]], total_mines=2)
    agent = ready(node_limit=1)
    action = agent.act(obs)

    assert agent.stats.skipped_components == 1
    assert (action.row, action.col) in {(0, 3), (0, 4), (0, 5)}


def test_reset_forgets_sampled_components():
    obs = observe([[H, 1, H, H, H, H]], total_mines=2)
    agent = ready(seed=3, node_limit=1)
    first = agent.act(obs)
    agent.reset(3)

    assert agent.act(obs) == first


# --- whole games ---


@pytest.mark.parametrize(
    "rules",
    [Rules(9, 9, 10, 1), Rules(16, 16, 40, 1), Rules(9, 9, 20, 2)],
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

        if game.status == GameStatus.LOST:
            assert last is not None and last.is_guess


def test_beats_the_csp_agent_on_stacked_boards():
    rules = Rules(9, 9, 20, 2)

    def wins(cls: type) -> int:
        return sum(
            play_game(Game(rules, seed, 1), cls(), seed).status
            == GameStatus.WON
            for seed in range(30)
        )

    assert wins(ProbabilisticAgent) > wins(CSPAgent)  # 18 vs 9 when written
