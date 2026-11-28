"""SystemVerilog lexer + shared AST node types + safe integer expression evaluator.

Split out of the former monolithic ``core/sv_parser.py`` (the v0.8.0 "拆分最大单体"
item). This module owns the *lexical* layer: comment stripping, tokenization, the
``SVToken``/``SVPortAST``/``SVModuleAST`` dataclasses shared by every layer, and the
guarded integer-expression evaluator used to resolve bit widths and parameters.

Pure syntax — no subprocess, no filesystem, no slang dependency.
"""

from __future__ import annotations

import ast
import operator
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Shared AST node types (the contract between builtin and slang backends)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SVToken:
    kind: str
    value: str
    line: int


@dataclass(frozen=True)
class SVPortAST:
    name: str
    direction: str
    width_expr: str
    width: int
    line: int
    is_interface: bool = False
    interface_type: str = ""
    modport: str = ""


@dataclass(frozen=True)
class SVModuleAST:
    name: str
    file_path: str
    parameters: Dict[str, int]
    ports: Tuple[SVPortAST, ...]
    parser_backend: str = "builtin"


# ---------------------------------------------------------------------------
# Lexer
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
    (?P<WS>[ \t\r]+)
  | (?P<NL>\n)
  | (?P<SYSDOLLAR>\$[A-Za-z_][A-Za-z0-9_$]*)   # $clog2 / $bits / $signed ... as ONE token
  | (?P<IDENT>[A-Za-z_][A-Za-z0-9_$]*)
  | (?P<NUMBER>[0-9]+'[sS]?[bBdDhHoO][0-9a-fA-FxXzZ_]+|[0-9][0-9_]*)
  | (?P<SYM>[#()\[\],;=:\+\-\*/<>\{\}\.\?@!~&|\^\$])
    """,
    re.VERBOSE,
)


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.DOTALL)
    src = re.sub(r"//[^\n]*", "", src)
    src = re.sub(r"(?m)^[ \t]*`[^\n]*", "", src)
    return src


def sv_tokenize(src: str) -> List[SVToken]:
    cleaned = strip_comments(src)
    tokens: List[SVToken] = []
    line, pos, n = 1, 0, len(cleaned)
    while pos < n:
        m = _TOKEN_RE.match(cleaned, pos)
        if not m:
            pos += 1
            continue
        kind, val, pos = m.lastgroup, m.group(0), m.end()
        if kind == "NL":
            line += 1
        elif kind != "WS":
            tokens.append(SVToken(kind=str(kind), value=val, line=line))
    return tokens


# ---------------------------------------------------------------------------
# Safe integer expression evaluator (shared by both backends)
# ---------------------------------------------------------------------------

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Div: operator.floordiv,
    ast.Mod: operator.mod,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
}


def _parse_sv_literal(val: str) -> Optional[int]:
    val = val.replace("_", "")
    if "'" in val:
        radix_part = val.split("'", 1)[1].lstrip("sS")
        base_map = {"b": 2, "d": 10, "h": 16, "o": 8}
        if radix_part and radix_part[0].lower() in base_map and not re.search(r"[xXzZ?]", radix_part[1:]):
            return int(radix_part[1:], base_map[radix_part[0].lower()])
        return None
    return int(val, 10) if val.isdigit() else None


def eval_int_expr(expr: str, params: Dict[str, int]) -> Optional[int]:
    expr = expr.strip()
    if not expr:
        return None
    expr = re.sub(
        r"\$clog2\s*\(([^()]+)\)",
        lambda m: str(max(1, ((eval_int_expr(m.group(1), params) or 1) - 1).bit_length())),
        expr,
    )
    expr = re.sub(
        r"[0-9]+'[sS]?[bBdDhHoO][0-9a-fA-FxXzZ_]+",
        lambda m: str(_parse_sv_literal(m.group(0)) or 0),
        expr,
    )
    try:
        node = ast.parse(expr, mode="eval").body
    except SyntaxError:
        return None

    def _ev(nd: ast.AST) -> int:
        if isinstance(nd, ast.Constant) and isinstance(nd.value, int):
            return int(nd.value)
        if isinstance(nd, ast.Name) and nd.id in params:
            return params[nd.id]
        if isinstance(nd, ast.UnaryOp) and isinstance(nd.op, ast.USub):
            return -_ev(nd.operand)
        if isinstance(nd, ast.BinOp) and type(nd.op) in _SAFE_BINOPS:
            return _SAFE_BINOPS[type(nd.op)](_ev(nd.left), _ev(nd.right))
        raise ValueError("unsupported")

    try:
        return _ev(node)
    except Exception:
        return None
