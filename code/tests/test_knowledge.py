"""Tests for the shared agent knowledge model."""

import numpy as np
import pytest

from sweepstakes.agents.knowledge import (
    UNKNOWN,
    Component,
    Constraint,
    Knowledge,
)
from sweepstakes.game import Game
from sweepstakes.types import HIDDEN_CLUE, GameStatus, Observation, Rules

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


def knowing(obs: Observation) -> Knowledge:
    """Make knowledge that has absorbed `obs`."""
    knowledge = Knowledge(obs.rules)
    knowledge.update(obs)
    return knowledge


def constraint(
    cells: list[tuple[int, int]], remaining: int, source: tuple[int, int]
) -> Constraint:
    return Constraint(tuple(cells), remaining, source)


# --- state before and after update ---


def test_starts_with_nothing_determined():
    rules = Rules(width=3, height=2, total_mines=1, max_mines_per_tile=1)
    knowledge = Knowledge(rules)

    assert knowledge.rules == rules
    assert (knowledge.determined == UNKNOWN).all()
    assert knowledge.determined.shape == (2, 3)
    assert knowledge.mines_left == 1


@pytest.mark.parametrize(
    "read",
    [
        lambda k: k.observation,
        lambda k: k.undetermined_hidden,
        lambda k: k.known_safe_hidden,
        lambda k: k.constraints,
    ],
)
def test_reading_observed_state_before_update_raises(read):
    rules = Rules(width=2, height=1, total_mines=1, max_mines_per_tile=1)

    with pytest.raises(RuntimeError, match="update"):
        read(Knowledge(rules))


def test_determined_is_a_read_only_copy():
    knowledge = knowing(observe([[H, 1]]))
    view = knowledge.determined

    with pytest.raises(ValueError):
        view[0, 0] = 1
    knowledge.determine((0, 0), 1)
    assert view[0, 0] == UNKNOWN  # earlier copies don't change


def test_update_marks_revealed_cells_safe():
    knowledge = knowing(observe([[H, 1, 0]]))

    assert knowledge.determined.tolist() == [[UNKNOWN, 0, 0]]
    assert knowledge.undetermined_hidden == [(0, 0)]


def test_update_keeps_the_latest_observation():
    knowledge = knowing(observe([[H, H, H]]))
    later = observe([[H, 1, H]])
    knowledge.update(later)

    assert knowledge.observation is later
    assert knowledge.undetermined_hidden == [(0, 0), (0, 2)]


def test_update_rejects_revealing_a_proven_mine():
    knowledge = knowing(observe([[H, H, 1]]))
    knowledge.determine((0, 0), 1)

    with pytest.raises(ValueError, match=r"\(0, 0\)"):
        knowledge.update(observe([[0, H, 1]]))


def test_update_allows_revealing_a_proven_safe_cell():
    knowledge = knowing(observe([[H, H, 1]]))
    knowledge.determine((0, 0), 0)
    knowledge.update(observe([[0, 1, 1]]))

    assert knowledge.determined[0, 0] == 0


# --- determine ---


def test_determine_records_new_information():
    knowledge = knowing(observe([[H, 1]]))

    assert knowledge.determine((0, 0), 1)
    assert knowledge.is_determined((0, 0))
    assert knowledge.determined[0, 0] == 1


def test_determine_repeat_is_not_new():
    knowledge = knowing(observe([[H, 1]]))
    knowledge.determine((0, 0), 1)

    assert not knowledge.determine((0, 0), 1)


def test_determine_revealed_cell_as_safe_is_not_new():
    knowledge = knowing(observe([[H, 1]]))

    assert not knowledge.determine((0, 1), 0)


def test_determine_rejects_contradictions():
    knowledge = knowing(observe([[H, 1]]))
    knowledge.determine((0, 0), 1)

    with pytest.raises(ValueError, match="already determined"):
        knowledge.determine((0, 0), 0)


@pytest.mark.parametrize("count", [-1, 3])
def test_determine_rejects_out_of_range_counts(count: int):
    knowledge = knowing(observe([[H, 1]], max_stack=2))

    with pytest.raises(ValueError, match="out of range"):
        knowledge.determine((0, 0), count)
    assert not knowledge.is_determined((0, 0))


def test_is_determined():
    knowledge = knowing(observe([[H, H, 1]]))

    assert knowledge.is_determined((0, 2))
    assert not knowledge.is_determined((0, 0))


# --- derived views ---


def test_mines_left_counts_stacked_mines():
    knowledge = knowing(observe([[H, H, H, 0]], total_mines=5, max_stack=3))
    knowledge.determine((0, 0), 3)
    knowledge.determine((0, 1), 0)

    assert knowledge.mines_left == 2


def test_known_safe_hidden_lists_proven_safe_unrevealed_cells():
    knowledge = knowing(observe([[H, H, H, 0]]))
    knowledge.determine((0, 2), 0)
    knowledge.determine((0, 0), 1)

    assert knowledge.known_safe_hidden == [(0, 2)]
    assert knowledge.undetermined_hidden == [(0, 1)]


# --- constraints ---


def test_constraint_from_a_clue():
    knowledge = knowing(observe([[H, 1, H]]))

    assert knowledge.constraints == [constraint([(0, 0), (0, 2)], 1, (0, 1))]


def test_constraints_subtract_determined_mines():
    knowledge = knowing(observe([[H, 1, H]]))
    knowledge.determine((0, 0), 1)

    assert knowledge.constraints == [constraint([(0, 2)], 0, (0, 1))]


def test_constraints_skip_fully_determined_clues():
    knowledge = knowing(observe([[H, 1, H]]))
    knowledge.determine((0, 0), 1)
    knowledge.determine((0, 2), 0)

    assert knowledge.constraints == []


def test_constraints_skip_clues_with_no_hidden_neighbors():
    knowledge = knowing(observe([[0, 0]], total_mines=0))

    assert knowledge.constraints == []


def test_constraints_drop_duplicates_keeping_the_first_source():
    knowledge = knowing(observe([[H, H], [1, 1]]))

    assert knowledge.constraints == [
        constraint([(0, 0), (0, 1)], 1, (1, 0)),
    ]


def test_constraints_keep_same_cells_with_different_remaining():
    # contradictory clues, but knowledge doesn't cross-check them
    knowledge = knowing(observe([[H, H], [1, 2]], total_mines=2))

    assert knowledge.constraints == [
        constraint([(0, 0), (0, 1)], 1, (1, 0)),
        constraint([(0, 0), (0, 1)], 2, (1, 1)),
    ]


def test_constraints_are_in_row_major_source_order():
    knowledge = knowing(observe([[H, 1, H, 1, H]], total_mines=2))

    assert [c.source for c in knowledge.constraints] == [(0, 1), (0, 3)]


def test_constraints_allow_stacked_mines():
    knowledge = knowing(observe([[H, 2]], total_mines=2, max_stack=2))

    assert knowledge.constraints == [constraint([(0, 0)], 2, (0, 1))]


def test_constraints_reject_too_many_mines_for_the_cells():
    knowledge = knowing(observe([[H, 2]], total_mines=1))

    with pytest.raises(ValueError, match=r"needs 2 more mines among 1 cells"):
        _ = knowledge.constraints


def test_constraints_reject_too_many_determined_mines():
    knowledge = knowing(observe([[H, 0, H]]))
    knowledge.determine((0, 0), 1)

    with pytest.raises(ValueError, match=r"\(0, 1\).*needs -1"):
        _ = knowledge.constraints


def test_constraints_from_a_real_game_are_consistent():
    rules = Rules(width=9, height=9, total_mines=10, max_mines_per_tile=1)
    game = Game(rules, 4, 1)
    game.reveal(4, 4)
    knowledge = knowing(game.observe())

    hidden = set(knowledge.undetermined_hidden)
    for c in knowledge.constraints:
        assert set(c.cells) <= hidden
        assert 0 <= c.remaining <= len(c.cells)


# --- frontier and outside ---


def test_frontier_and_outside_split_undetermined_cells():
    knowledge = knowing(observe([[H, 1, H, H, H]]))
    constraints = knowledge.constraints

    assert knowledge.frontier(constraints) == {(0, 0), (0, 2)}
    assert knowledge.outside(constraints) == [(0, 3), (0, 4)]


def test_frontier_skips_cells_determined_after_the_constraints():
    knowledge = knowing(observe([[H, 1, H, H]]))
    constraints = knowledge.constraints
    knowledge.determine((0, 0), 1)

    assert knowledge.frontier(constraints) == {(0, 2)}
    assert knowledge.outside(constraints) == [(0, 3)]


def test_frontier_of_no_constraints_is_empty():
    knowledge = knowing(observe([[H, H]]))

    assert knowledge.frontier([]) == set()
    assert knowledge.outside([]) == [(0, 0), (0, 1)]


# --- components ---


def test_components_of_no_constraints():
    assert Knowledge.components([]) == []


def test_components_split_independent_constraints_largest_first():
    small = constraint([(0, 0)], 1, (0, 1))
    big = constraint([(5, 5), (5, 6), (5, 7)], 1, (4, 6))

    assert Knowledge.components([small, big]) == [
        Component(cells=big.cells, constraints=(big,)),
        Component(cells=small.cells, constraints=(small,)),
    ]


def test_components_merge_chained_constraints():
    a = constraint([(0, 0), (0, 1)], 1, (1, 0))
    unrelated = constraint([(9, 9)], 0, (8, 8))
    b = constraint([(0, 1), (0, 2)], 1, (1, 1))
    c = constraint([(0, 2), (0, 3)], 1, (1, 2))

    components = Knowledge.components([c, unrelated, a, b])

    assert components[0] == Component(
        cells=((0, 0), (0, 1), (0, 2), (0, 3)),
        constraints=(c, a, b),  # in input order
    )
    assert components[1] == Component(
        cells=((9, 9),), constraints=(unrelated,)
    )


def test_components_ties_keep_discovery_order():
    first = constraint([(3, 3)], 1, (2, 2))
    second = constraint([(0, 0)], 1, (0, 1))

    components = Knowledge.components([first, second])

    assert [comp.constraints for comp in components] == [(first,), (second,)]


def test_components_cover_every_constraint_once():
    knowledge = knowing(
        observe([[H, 1, H, H, H, 1, H], [H, 1, H, H, H, 1, H]], total_mines=2)
    )
    constraints = knowledge.constraints
    components = Knowledge.components(constraints)

    gathered = [c for comp in components for c in comp.constraints]
    assert sorted(gathered, key=lambda c: c.source) == sorted(
        constraints, key=lambda c: c.source
    )
    assert len(components) == 2
