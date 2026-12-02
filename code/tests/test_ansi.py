"""Tests for ANSI color support."""

import io
import re

import pytest

from sweepstakes import ansi
from sweepstakes.ansi import (
    CLUE_COLORS,
    EXPLODED_STYLE,
    FLAG_STYLE,
    clue_style,
    stylize,
    supports_color,
)

ANSI_ESCAPE = re.compile(r"\033\[[0-9;]*m")


def strip_ansi(text: str) -> str:
    return ANSI_ESCAPE.sub("", text)


class FakeTerminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_clue_style_no_style_below_one():
    assert clue_style(0) == ""
    assert clue_style(-1) == ""


@pytest.mark.parametrize("clue", range(1, 9))
def test_clue_style_first_lap_is_plain_color(clue: int):
    assert clue_style(clue) == f"38;5;{CLUE_COLORS[clue - 1]}"


def test_clue_colors_are_distinct():
    assert len(set(CLUE_COLORS)) == 8


@pytest.mark.parametrize(
    ("clue", "base", "extra"),
    [(9, 1, "1"), (16, 8, "1"), (17, 1, "1;4"), (24, 8, "1;4"), (25, 1, "1;7")],
)
def test_clue_style_laps_repeat_with_emphasis(clue: int, base: int, extra: str):
    assert clue_style(clue) == f"{extra};{clue_style(base)}"


def test_clue_style_caps_emphasis_after_last_lap():
    assert clue_style(64) == f"1;7;{clue_style(8)}"


def test_flag_and_exploded_styles_differ_from_clue_three():
    assert FLAG_STYLE != clue_style(3)
    assert EXPLODED_STYLE != clue_style(3)
    assert "5" in EXPLODED_STYLE.split(";")  # blink


def test_stylize_wraps_and_resets():
    assert stylize("3", "31") == "\033[31m3\033[0m"


def test_stylize_empty_style_is_unchanged():
    assert stylize("#", "") == "#"


def test_supports_color_false_for_non_terminal(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("NO_COLOR", raising=False)
    assert not supports_color(io.StringIO())


def test_supports_color_true_for_terminal(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("TERM", raising=False)
    monkeypatch.setattr(ansi.sys, "platform", "linux")

    assert supports_color(FakeTerminal())


def test_supports_color_default_checks_current_stdout(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("TERM", raising=False)
    monkeypatch.setattr(ansi.sys, "platform", "linux")

    monkeypatch.setattr(ansi.sys, "stdout", FakeTerminal())
    assert supports_color()
    monkeypatch.setattr(ansi.sys, "stdout", io.StringIO())
    assert not supports_color()


def test_supports_color_false_without_stdout(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ansi.sys, "stdout", None)

    assert not supports_color()


def test_supports_color_honors_no_color(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("NO_COLOR", "1")
    assert not supports_color(FakeTerminal())


def test_supports_color_false_for_dumb_terminal(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "dumb")
    assert not supports_color(FakeTerminal())


def test_supports_color_false_for_closed_stream(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("NO_COLOR", raising=False)
    stream = io.StringIO()
    stream.close()
    assert not supports_color(stream)


def test_supports_color_uses_windows_console_check(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("TERM", raising=False)
    monkeypatch.setattr(ansi.sys, "platform", "win32")
    monkeypatch.setattr(ansi, "_enable_windows_ansi", lambda: False)

    assert not supports_color(FakeTerminal())


def test_visible_width_ignores_styles():
    from sweepstakes.ansi import stylize, visible_width

    assert visible_width("abc") == 3
    assert visible_width(stylize("abc", "1;31") + "d") == 4
