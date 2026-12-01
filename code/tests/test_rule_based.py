"""Tests for the rule-based baseline agent."""

import numpy as np
import pytest

from sweepstakes.agents import AGENTS
from sweepstakes.agents.rule_based import RuleBasedAgent
from sweepstakes.experiments import apply_action, play_game
from sweepstakes.game import Game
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
    clues: list[list[int]],
    *,
    total_mines: int = 1,
    max_stack: int = 1,
    flags: list[list[int]] | None = None,
) -> Observation:
    """Make an observation from a grid of clues (H for hidden)."""
    grid = np.array(clues, dtype=int)
    height, width = grid.shape
    return Observation(
        rules=Rules(width, height, total_mines, max_stack),
        clues=grid,
        flags=(
            np.array(flags, dtype=int)
            if flags is not None
            else np.zeros_like(grid)
        ),
        mines_remaining=total_mines,
        status=GameStatus.IN_PROGRESS,
    )


def ready(seed: int = 0) -> RuleBasedAgent:
    agent = RuleBasedAgent()
    agent.reset(seed)
    return agent


def flag(row: int, col: int, count: int) -> Action:
    return Action(ActionKind.FLAG, row, col, flags=count)


def reveal(row: int, col: int) -> Action:
    return Action(ActionKind.REVEAL, row, col)


def test_registered():
    assert AGENTS["rule_based"] is RuleBasedAgent


def test_act_before_reset_raises():
    with pytest.raises(RuntimeError, match="reset"):
        RuleBasedAgent().act(observe([[H, 1]]))


# --- rules ---


def test_full_stack_rule_flags_the_mine():
    # the 1 has a single hidden neighbor, so it must be the mine
    assert ready().act(observe([[H, 1, 0]])) == flag(0, 0, 1)


def test_full_stack_rule_with_stacking():
    obs = observe([[H, 6, H]], total_mines=6, max_stack=3)
    agent = ready()

    assert agent.act(obs) == flag(0, 0, 3)
    assert agent.act(obs) == flag(0, 2, 3)


def test_safe_rule_reveals_after_the_mine_is_known():
    # (0, 2) is the mine from the right-hand 1, so the left-hand 1 is
    # satisfied and (0, 0) is safe
    obs = observe([[H, 1, H, 1, 0]])
    agent = ready()

    assert agent.act(obs) == flag(0, 2, 1)
    assert agent.act(obs) == reveal(0, 0)


def test_single_cell_rule_finds_partial_stacks():
    # neither 0 nor a full stack of 3, but the only hidden neighbor
    obs = observe([[H, 2, 0]], total_mines=2, max_stack=3)

    assert ready().act(obs) == flag(0, 0, 2)


def test_single_cell_rule_chains_into_the_safe_rule():
    # the 2 at (1, 0) only touches (0, 0), pinning it at 2 mines, which
    # satisfies the 2 at (0, 1), so its other hidden neighbors are safe
    obs = observe([[H, 2, H], [2, 2, H]], total_mines=2, max_stack=3)
    agent = ready()

    assert agent.act(obs) == flag(0, 0, 2)
    assert agent.act(obs) == reveal(0, 2)
    assert agent.act(obs) == reveal(1, 2)


def test_flags_come_before_reveals():
    obs = observe([[H, 1, H, 1, 0]])
    agent = ready()
    kinds = [agent.act(obs).kind for _ in range(2)]

    assert kinds == [ActionKind.FLAG, ActionKind.REVEAL]


def test_skips_flags_already_placed():
    obs = observe([[H, 1, H, 1, 0]], flags=[[0, 0, 1, 0, 0]])

    assert ready().act(obs) == reveal(0, 0)


# --- guessing ---


def test_guesses_only_when_stuck():
    action = ready().act(observe([[H, 1, H]]))

    assert action.kind == ActionKind.REVEAL
    assert action.is_guess
    assert (action.row, action.col) in {(0, 0), (0, 2)}


def test_deduced_reveals_are_not_guesses():
    agent = ready()
    obs = observe([[H, 1, H, 1, 0]])
    agent.act(obs)

    assert not agent.act(obs).is_guess


def test_guesses_are_seeded():
    obs = observe([[H, H, H, 1, H, H, H]], total_mines=1)
    first = [ready(seed).act(obs) for seed in range(10)]
    again = [ready(seed).act(obs) for seed in range(10)]

    assert first == again
    assert len(set(first)) > 1  # different seeds can guess differently


def test_guess_with_nothing_left_raises():
    # every hidden cell is determined, but it's a mine: nothing to reveal
    obs = observe([[H, 1, 0]], flags=[[1, 0, 0]])

    with pytest.raises(RuntimeError, match="Nothing left"):
        ready().act(obs)


# --- queue and reset ---


def test_skips_queued_reveals_opened_by_flood_fill():
    agent = ready()
    # a 0 next to two hidden cells marks both safe
    assert agent.act(observe([[H, H, 0, H, H]])) == reveal(0, 1)

    # revealing (0, 1) also opened (0, 3), so that queued reveal is dropped
    after = observe([[H, 1, 0, 0, 0]])
    assert agent.act(after) == flag(0, 0, 1)


def test_reset_forgets_the_previous_game():
    agent = ready()
    agent.act(observe([[H, 1, 0]]))
    agent.reset(0)

    # a different board shape would clash with the old knowledge
    assert agent.act(observe([[1, 1], [1, H]])) == flag(1, 1, 1)


# --- whole games ---


def drive(rules: Rules, seed: int) -> tuple[GameStatus, list[Action], bool]:
    """Play a game with the agent, recording its actions and validity."""
    game = Game(rules, seed, 1)
    agent = ready(seed)
    game.reveal(rules.height // 2, rules.width // 2)
    actions = []
    all_valid = True
    while not game.game_over and len(actions) < 1000:
        action = agent.act(game.observe())
        actions.append(action)
        all_valid &= apply_action(game, action)
    return game.status, actions, all_valid


@pytest.mark.parametrize(
    "rules",
    [Rules(9, 9, 10, 1), Rules(16, 16, 40, 1), Rules(9, 9, 10, 3)],
)
def test_whole_games_only_make_valid_actions(rules: Rules):
    for seed in range(20):
        status, actions, all_valid = drive(rules, seed)

        assert status in {GameStatus.WON, GameStatus.LOST}
        assert all_valid
        # each flag is placed once
        flags = [(a.row, a.col) for a in actions if a.kind == ActionKind.FLAG]
        assert len(flags) == len(set(flags))


@pytest.mark.parametrize("max_stack", [1, 2, 3])
def test_wins_most_easy_games(max_stack: int):
    rules = Rules(9, 9, 10, max_stack)
    wins = sum(
        play_game(Game(rules, seed, 1), RuleBasedAgent(), seed).status
        == GameStatus.WON
        for seed in range(50)
    )

    assert wins >= 30
