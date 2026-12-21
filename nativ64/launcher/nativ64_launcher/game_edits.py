"""In-game edits for the next Play (Saves page, Edit in game): values the runner applies once,
after a save has loaded, so the game writes the result into the save itself.

Today only cash (`NATIV64_EDIT_CASH`). The edits live in this launcher's memory and go to one
Play only: a started run takes them and they are cleared, so a later Play never repeats one.
"""

from __future__ import annotations

from dataclasses import dataclass

CASH_VAR = "NATIV64_EDIT_CASH"
# The runner's own limit (its cheats' CASH_MAX).
CASH_MAX = 1_000_000_000


def parse_cash(text: str) -> int | None:
    """A whole number of dollars, or None for an empty field. Spaces, commas and underscores
    between digits are allowed ("1,000,000"); anything else raises ValueError with a reason."""
    t = text.strip()
    if not t:
        return None
    digits = t.replace(",", "").replace("_", "").replace(" ", "")
    if t.startswith("-"):
        raise ValueError("Cash cannot be negative.")
    if not digits.isascii() or not digits.isdigit():
        raise ValueError("Cash is a whole number of dollars, like 250000 or 250,000.")
    value = int(digits)
    if value > CASH_MAX:
        raise ValueError(f"Cash can be at most {CASH_MAX:,}.")
    return value


@dataclass
class Edits:
    cash: int | None = None

    def env(self) -> list[tuple[str, str]]:
        return [(CASH_VAR, str(self.cash))] if self.cash is not None else []

    def any(self) -> bool:
        return bool(self.env())

    def clear(self) -> None:
        self.cash = None

    def summary(self) -> str:
        return f"Cash set to ${self.cash:,} after your save loads" if self.cash is not None else ""
