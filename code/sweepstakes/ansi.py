"""ANSI color support for rendering boards in a terminal."""

import os
import re
import sys
from typing import TextIO

__all__ = [
    "EXPLODED_STYLE",
    "FLAG_STYLE",
    "clue_style",
    "stylize",
    "supports_color",
    "visible_width",
]

_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")
"""Matches the SGR escapes `stylize` adds."""

CLUE_COLORS = (
    33,  # 1 blue
    34,  # 2 green
    196,  # 3 red
    20,  # 4 dark blue
    124,  # 5 dark red
    37,  # 6 teal
    129,  # 7 purple (classic is black, which vanishes on dark terminals)
    244,  # 8 gray
)
"""256-color foregrounds for clues 1-8, after classic Minesweeper."""

LAP_STYLES = ("", "1", "1;4", "1;7")
"""Extra SGR styles for each repeat of `CLUE_COLORS` past 8.

1-8 plain, 9-16 bold, 17-24 bold + underline, 25+ reverse video.
"""

FLAG_STYLE = "1;38;5;203"
"""Bold light red, set apart from the red of a 3."""

EXPLODED_STYLE = "1;5;97;48;5;196"
"""Blinking bold white on red. Terminals without blink just show the color."""


def clue_style(clue: int) -> str:
    """Get the SGR parameters to color a clue.

    Clues past 8 (only possible with stacked mines) cycle the 1-8 colors,
    adding emphasis on each lap.

    Args:
        clue (int): The clue value.

    Returns:
        str: The SGR parameters, or "" for no style (clues below 1).
    """
    if clue < 1:
        return ""

    lap, index = divmod(clue - 1, len(CLUE_COLORS))
    color = f"38;5;{CLUE_COLORS[index]}"
    extra = LAP_STYLES[min(lap, len(LAP_STYLES) - 1)]
    return f"{extra};{color}" if extra else color


def visible_width(text: str) -> int:
    """Get the width of text on screen, ignoring ANSI style escapes.

    Args:
        text (str): The text, possibly styled.

    Returns:
        int: The number of visible characters.
    """
    return len(_ANSI_ESCAPE.sub("", text))


def stylize(text: str, style: str) -> str:
    """Wrap text in an ANSI style, resetting afterwards.

    Args:
        text (str): The text to style.
        style (str): The SGR parameters, e.g. "1;31". "" leaves text as is.

    Returns:
        str: The styled text.
    """
    if not style:
        return text
    return f"\033[{style}m{text}\033[0m"


def supports_color(stream: TextIO | None = None) -> bool:
    """Check whether a stream is a terminal that can show ANSI colors.

    Honors the NO_COLOR convention (https://no-color.org). On Windows, this also
    turns on the console's ANSI processing if it can.

    Args:
        stream (TextIO | None, optional): The stream to check. Defaults to
        None, which checks `sys.stdout`.

    Returns:
        bool: True if colors should be shown, False otherwise.
    """
    # defaults are evaluated once at import, so that would keep checking the
    # original stdout even after it's swapped out (redirected, wrapped, etc)
    # Looking it up here checks whatever stdout is at call time
    if stream is None:
        stream = sys.stdout
    if stream is None:
        return False

    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("TERM") == "dumb":
        return False
    try:
        if not stream.isatty():
            return False
    except (AttributeError, ValueError):  # no isatty, or a closed stream
        return False

    if sys.platform == "win32":
        return _enable_windows_ansi()
    return True


def _enable_windows_ansi() -> bool:
    """Turn on ANSI escape processing for the Windows console.

    Returns:
        bool: True if the console processes ANSI escapes, False otherwise.
    """
    if sys.platform != "win32":  # for type checkers on other platforms
        return True

    import ctypes
    from ctypes import wintypes

    std_output_handle = -11
    enable_virtual_terminal_processing = 0x0004

    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(std_output_handle)
        mode = wintypes.DWORD()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        if mode.value & enable_virtual_terminal_processing:
            return True
        return bool(
            kernel32.SetConsoleMode(
                handle, mode.value | enable_virtual_terminal_processing
            )
        )
    except (AttributeError, OSError):
        return False
