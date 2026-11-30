"""
Source retrieval and location mapping for the desugarer.

The source is the text the function's own code object was compiled from: its file, its first line, and the name it
was defined under. Neither a reassigned `__name__` nor a `__wrapped__` attribute redirects the lookup, so a wrapper
compiles as the wrapper it is.

Indented source (a method, a nested function) is parsed under a synthetic `if 1:` block instead of being
dedented: dedenting rewrites content inside multi-line string literals and breaks on continuation lines that
start at column zero, and it skews every reported column. Under the wrapper, node columns and line text index
the ORIGINAL source exactly; only line numbers carry a constant offset.
"""

import ast
import inspect
import tokenize
import types
from dataclasses import dataclass

from ..._errors import SourceLocation, SourceUnavailable, UnsupportedConstruct


@dataclass(frozen=True, slots=True)
class SourceUnit:
    fndef: ast.FunctionDef
    lines: list[str]
    start: int
    filename: str
    line_offset: int

    def location(self, node: ast.AST) -> SourceLocation:
        lineno = getattr(node, "lineno", 1 + self.line_offset) - self.line_offset
        col = getattr(node, "col_offset", 0)
        snippet = self.lines[lineno - 1] if 0 <= lineno - 1 < len(self.lines) else None
        return SourceLocation(self.filename, self.start + lineno - 1, _char_col(snippet, col), snippet)


def _char_col(line: str | None, byte_col: int) -> int:
    """AST column offsets count UTF-8 bytes; SourceLocation columns index characters of the line."""
    if line is None:
        return byte_col
    return len(line.encode("utf-8")[:byte_col].decode("utf-8", "replace"))


def load(fn: types.FunctionType) -> SourceUnit:
    code = fn.__code__
    filename = inspect.getsourcefile(fn) or "<unknown>"
    try:
        # Not `inspect.getsourcelines`, which follows `__wrapped__` to another function's text.
        source, index = inspect.findsource(fn)
    except (OSError, TypeError) as exc:
        raise _unavailable(code) from exc
    start = index + 1
    location = SourceLocation(filename, start, 0, source[index])
    if code.co_name == "<lambda>":
        raise UnsupportedConstruct("lambdas are not supported; define the kernel with `def`", location)
    if code.co_flags & (inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR):
        raise UnsupportedConstruct("async functions are not supported", location)
    # Generated code need not have a `def` of its own at its line: a class's `__annotate__` is at the class statement,
    # and the methods a dataclass generates name a file that is not theirs.
    try:
        lines = inspect.getblock(source[index:])
        indented = lines[0][:1] in (" ", "\t")
        body = ast.parse(("if 1:\n" if indented else "") + "".join(lines)).body
    except (SyntaxError, tokenize.TokenError) as exc:
        raise _unavailable(code) from exc
    match body:
        case [ast.FunctionDef() as fndef] | [ast.If(body=[ast.FunctionDef() as fndef])] if fndef.name == code.co_name:
            return SourceUnit(fndef, lines, start, filename, line_offset=int(indented))
        case _:
            raise _unavailable(code)


def _unavailable(code: types.CodeType) -> SourceUnavailable:
    return SourceUnavailable(
        f"cannot retrieve source for {code.co_qualname!r} at {code.co_filename!r}; "
        "a runtime-generated function needs its text registered in linecache under that filename"
    )
