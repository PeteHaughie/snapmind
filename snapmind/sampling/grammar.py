# ─── SECTION: Grammar Constrained Decoding ──────────────
"""Character-level grammar interface and a pure-Python regex grammar.

``GrammarABC`` models an incremental constraint: ``advance(state, text)`` returns
the next state or ``None`` when *text* would leave the language, and
``is_complete(state)`` says whether generation may stop.  The bundled
``RegexGrammar`` compiles a practical regex subset to an epsilon-NFA so token
masks can be computed without external dependencies.
"""

from __future__ import annotations

import abc
from collections.abc import Callable
from typing import Any

from snapmind.core.registry import GRAMMAR

Predicate = Callable[[str], bool]
_Node = tuple[Any, ...]


# ANCHOR: GrammarABC
class GrammarABC(abc.ABC):
    """Incremental language constraint consumable token-by-token."""

    @abc.abstractmethod
    def initial_state(self) -> Any:
        """Return the starting grammar state."""

    @abc.abstractmethod
    def advance(self, state: Any, text: str) -> Any | None:
        """Consume *text* from *state*; return the next state or ``None`` if invalid."""

    @abc.abstractmethod
    def is_complete(self, state: Any) -> bool:
        """Return whether *state* is an accepting (complete) state."""


# ENDANCHOR: GrammarABC


def _literal_pred(target: str) -> Predicate:
    def pred(c: str) -> bool:
        return c == target

    return pred


def _range_pred(lo: str, hi: str) -> Predicate:
    def pred(c: str) -> bool:
        return lo <= c <= hi

    return pred


def _any_pred(matchers: tuple[Predicate, ...]) -> Predicate:
    def pred(c: str) -> bool:
        return any(m(c) for m in matchers)

    return pred


def _negate_pred(inner: Predicate) -> Predicate:
    def pred(c: str) -> bool:
        return not inner(c)

    return pred


def _escape_predicate(ch: str) -> Predicate:
    if ch == "d":
        return lambda c: c.isdigit()
    if ch == "D":
        return lambda c: not c.isdigit()
    if ch == "w":
        return lambda c: c.isalnum() or c == "_"
    if ch == "W":
        return lambda c: not (c.isalnum() or c == "_")
    if ch == "s":
        return lambda c: c.isspace()
    if ch == "S":
        return lambda c: not c.isspace()
    return _literal_pred(ch)


class _RegexParser:
    def __init__(self, pattern: str):
        self.pattern = pattern
        self.pos = 0

    def _peek(self) -> str | None:
        return self.pattern[self.pos] if self.pos < len(self.pattern) else None

    def parse(self) -> _Node:
        node = self._parse_alt()
        if self.pos != len(self.pattern):
            raise ValueError(f"unexpected character {self.pattern[self.pos]!r} at {self.pos} in regex")
        return node

    def _parse_alt(self) -> _Node:
        branches = [self._parse_concat()]
        while self._peek() == "|":
            self.pos += 1
            branches.append(self._parse_concat())
        if len(branches) == 1:
            return branches[0]
        return ("alt", branches)

    def _parse_concat(self) -> _Node:
        parts: list[_Node] = []
        while True:
            ch = self._peek()
            if ch is None or ch in ")|":
                break
            parts.append(self._parse_repeat())
        if not parts:
            return ("eps",)
        if len(parts) == 1:
            return parts[0]
        return ("concat", parts)

    def _parse_repeat(self) -> _Node:
        atom = self._parse_atom()
        while self._peek() in ("*", "+", "?"):
            quant = self.pattern[self.pos]
            self.pos += 1
            if quant == "*":
                atom = ("star", atom)
            elif quant == "+":
                atom = ("plus", atom)
            else:
                atom = ("opt", atom)
        return atom

    def _parse_atom(self) -> _Node:
        ch = self._peek()
        if ch is None:
            raise ValueError("unexpected end of regex")
        if ch == "(":
            self.pos += 1
            node = self._parse_alt()
            if self._peek() != ")":
                raise ValueError("unterminated group in regex")
            self.pos += 1
            return node
        if ch == "[":
            return self._parse_class()
        if ch == ".":
            self.pos += 1
            return ("lit", lambda c: c != "\n")
        if ch in ("^", "$"):
            self.pos += 1
            return ("eps",)
        if ch == "\\":
            self.pos += 1
            if self.pos >= len(self.pattern):
                raise ValueError("dangling escape in regex")
            esc = self.pattern[self.pos]
            self.pos += 1
            return ("lit", _escape_predicate(esc))
        if ch in ")*|":
            raise ValueError(f"unexpected character {ch!r} in regex")
        self.pos += 1
        return ("lit", _literal_pred(ch))

    def _parse_class(self) -> _Node:
        self.pos += 1  # consume [
        negate = False
        if self._peek() == "^":
            negate = True
            self.pos += 1
        matchers: list[Predicate] = []
        while True:
            ch = self._peek()
            if ch is None:
                raise ValueError("unterminated character class in regex")
            if ch == "]":
                self.pos += 1
                break
            if ch == "\\":
                self.pos += 1
                if self.pos >= len(self.pattern):
                    raise ValueError("dangling escape in character class")
                esc = self.pattern[self.pos]
                self.pos += 1
                matchers.append(_escape_predicate(esc))
                continue
            self.pos += 1
            if self._peek() == "-" and self.pos + 1 < len(self.pattern) and self.pattern[self.pos + 1] != "]":
                self.pos += 1  # consume -
                hi = self.pattern[self.pos]
                self.pos += 1
                matchers.append(_range_pred(ch, hi))
            else:
                matchers.append(_literal_pred(ch))
        if not matchers:
            raise ValueError("empty character class in regex")
        combined = _any_pred(tuple(matchers))
        if negate:
            return ("lit", _negate_pred(combined))
        return ("lit", combined)


class _NFA:
    def __init__(self) -> None:
        self.eps: list[list[int]] = []
        self.trans: list[list[tuple[Predicate, int]]] = []

    def new_state(self) -> int:
        self.eps.append([])
        self.trans.append([])
        return len(self.eps) - 1

    def add_eps(self, src: int, dst: int) -> None:
        self.eps[src].append(dst)

    def add_trans(self, src: int, pred: Predicate, dst: int) -> None:
        self.trans[src].append((pred, dst))

    def compile(self, node: _Node) -> tuple[int, int]:
        kind = node[0]
        if kind == "eps":
            start, end = self.new_state(), self.new_state()
            self.add_eps(start, end)
            return start, end
        if kind == "lit":
            start, end = self.new_state(), self.new_state()
            self.add_trans(start, node[1], end)
            return start, end
        if kind == "concat":
            start, end = self.new_state(), self.new_state()
            prev = start
            for part in node[1]:
                ps, pe = self.compile(part)
                self.add_eps(prev, ps)
                prev = pe
            self.add_eps(prev, end)
            return start, end
        if kind == "alt":
            start, end = self.new_state(), self.new_state()
            for part in node[1]:
                ps, pe = self.compile(part)
                self.add_eps(start, ps)
                self.add_eps(pe, end)
            return start, end
        if kind in ("star", "plus", "opt"):
            start, end = self.new_state(), self.new_state()
            ps, pe = self.compile(node[1])
            self.add_eps(start, ps)
            if kind in ("star", "opt"):
                self.add_eps(start, end)
            self.add_eps(pe, end)
            if kind in ("star", "plus"):
                self.add_eps(pe, ps)
            return start, end
        raise ValueError(f"unknown regex node {kind}")

    def closure(self, states: set[int] | frozenset[int]) -> frozenset[int]:
        seen = set(states)
        stack = list(states)
        while stack:
            s = stack.pop()
            for nxt in self.eps[s]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return frozenset(seen)

    def advance(self, state: frozenset[int], text: str) -> frozenset[int] | None:
        current = state
        for ch in text:
            nxt: set[int] = set()
            for s in current:
                for pred, target in self.trans[s]:
                    if pred(ch):
                        nxt.add(target)
            if not nxt:
                return None
            current = self.closure(nxt)
        return current


# ANCHOR: RegexGrammar
@GRAMMAR.register("regex")
class RegexGrammar(GrammarABC):
    """Regex constraint over full strings (Thompson NFA, no external deps).

    Supports literals, ``.``, ``[...]`` classes (ranges, negation), ``\\d \\w \\s``
    and inverses, grouping, ``|``, and ``* + ?`` quantifiers.  Matching is
    anchored to the full string; ``^`` and ``$`` are accepted and ignored.
    """

    def __init__(self, pattern: str):
        self.pattern = pattern
        self._nfa = _NFA()
        ast = _RegexParser(pattern).parse()
        start, accept = self._nfa.compile(ast)
        self._start = self._nfa.closure({start})
        self._accept = accept

    def initial_state(self) -> frozenset[int]:
        return self._start

    def advance(self, state: frozenset[int], text: str) -> frozenset[int] | None:
        return self._nfa.advance(state, text)

    def is_complete(self, state: frozenset[int]) -> bool:
        return self._accept in state


# ENDANCHOR: RegexGrammar


# ANCHOR: BooleanGrammar
@GRAMMAR.register("boolean")
class BooleanGrammar(RegexGrammar):
    """Literal ``true`` or ``false``."""

    def __init__(self):
        super().__init__("true|false")


# ENDANCHOR: BooleanGrammar
# ─── ENDSECTION: Grammar Constrained Decoding ───────────
