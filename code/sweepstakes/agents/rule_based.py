"""A baseline agent that uses single-clue deduction rules."""

from collections import deque

import numpy as np

from ..types import HIDDEN_CLUE, Action, ActionKind, Observation
from .knowledge import Knowledge

__all__ = ["RuleBasedAgent"]


class RuleBasedAgent:
    """Deduces from one clue at a time, and guesses randomly when stuck.

    For each constraint (a clue minus its already-determined neighbors):
    * `remaining == 0`: every undetermined neighbor is safe.
    * `remaining == cells * max_mines_per_tile`: every undetermined neighbor
      holds a full stack.
    * one undetermined neighbor: it holds exactly `remaining` mines. With
      stacked mines this covers counts the first two rules miss, e.g. a 2 next
      to a single hidden cell when up to 3 mines can stack.

    The rules are applied repeatedly until a full pass learns nothing new, since
    each new fact can make another clue's rule apply.
    """

    name = "rule_based"

    def __init__(self) -> None:
        """Deduces from one clue at a time, and guesses randomly when stuck."""
        self.__rng: np.random.Generator | None = None
        self.__knowledge: Knowledge | None = None
        self.__queue = deque[Action]()

    def act(self, obs: Observation) -> Action:
        """Return the next queued action, deducing or guessing as needed.

        Args:
            obs (Observation): The current view of the game.

        Returns:
            Action: The next action.
        """
        if self.__rng is None:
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

        self.__deduce(knowledge)
        self.__plan(knowledge, obs)

        action = self.__next_queued(obs)
        if action is not None:
            return action

        return self.__guess(knowledge)

    def reset(self, seed: int) -> None:
        """Forget everything and reseed the guessing RNG.

        Args:
            seed (int): The seed for this agent's random guesses.
        """
        self.__rng = np.random.default_rng(seed)
        self.__knowledge = None  # created on first act()
        self.__queue.clear()

    def __next_queued(self, obs: Observation) -> Action | None:
        """Pop the next action that is still valid.

        A queued reveal can go stale if an earlier reveal's flood fill already
        opened the cell. Those are skipped instead of sent, since the harness
        counts them as invalid moves.
        """
        while self.__queue:
            action = self.__queue.popleft()
            if obs.clues[action.row, action.col] == HIDDEN_CLUE:
                return action
        return None

    def __deduce(self, knowledge: Knowledge) -> None:
        """Apply the rules until a full pass changes nothing."""
        max_stack = knowledge.rules.max_mines_per_tile

        changed = True
        while changed:
            changed = False
            # rebuilt each pass, so newly determined cells are subtracted out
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

    def __plan(self, knowledge: Knowledge, obs: Observation) -> None:
        """Queue flags for known mines (for display) and reveals for safe cells."""
        determined = knowledge.determined

        # flags first, so a viewer sees the reasoning before the reveals
        for row, col in np.argwhere(determined > 0):
            count = int(determined[row, col])
            if obs.flags[row, col] != count:
                self.__queue.append(
                    Action(ActionKind.FLAG, int(row), int(col), flags=count)
                )

        for row, col in knowledge.known_safe_hidden:
            self.__queue.append(Action(ActionKind.REVEAL, row, col))

    def __guess(self, knowledge: Knowledge) -> Action:
        """Reveal a uniformly random undetermined hidden cell.

        Raises:
            RuntimeError: If there is nothing left to deduce, indicating a logic
                bug.
        """
        assert self.__rng is not None

        candidates = knowledge.undetermined_hidden
        if not candidates:
            raise RuntimeError("Nothing left to deduce or guess")

        row, col = candidates[int(self.__rng.integers(len(candidates)))]
        return Action(ActionKind.REVEAL, row, col, is_guess=True)
