"""Small helpers for working with SQL text."""

from __future__ import annotations

import re

_DOLLAR_QUOTE = re.compile(r"\$[A-Za-z_][A-Za-z_0-9]*\$|\$\$")


class SqlSplitError(ValueError):
    """Raised when a script contains syntax the splitter does not support."""


def _closing_quote(script: str, start: int) -> int:
    """Return the index of the quote that closes the one at ``start``."""
    quote = script[start]
    i = start + 1
    while True:
        i = script.find(quote, i)
        if i == -1:
            raise SqlSplitError(f"unterminated {quote} quoted text")
        if script[i + 1 : i + 2] == quote:
            i += 2
            continue
        return i


def split_statements(script: str) -> list[str]:
    """Split a SQL script into single statements.

    Handles line comments, block comments, single-quoted strings and double-quoted
    identifiers. Comments are dropped. Dollar-quoted blocks are not supported on purpose
    (scripts stay simple) and raise ``SqlSplitError``.
    """
    statements: list[str] = []
    current: list[str] = []
    i = 0
    n = len(script)

    def flush() -> None:
        statement = "".join(current).strip()
        if statement:
            statements.append(statement)
        current.clear()

    while i < n:
        ch = script[i]
        pair = script[i : i + 2]
        if pair == "--":
            end = script.find("\n", i)
            i = n if end == -1 else end
        elif pair == "/*":
            end = script.find("*/", i + 2)
            if end == -1:
                raise SqlSplitError("unterminated block comment")
            current.append(" ")
            i = end + 2
        elif ch in {"'", '"'}:
            end = _closing_quote(script, i)
            current.append(script[i : end + 1])
            i = end + 1
        elif ch == "$" and _DOLLAR_QUOTE.match(script, i):
            raise SqlSplitError("dollar-quoted blocks are not supported")
        elif ch == ";":
            flush()
            i += 1
        else:
            current.append(ch)
            i += 1
    flush()
    return statements
