"""Builtin recursive-descent SystemVerilog module/port parser (no external deps).

Split out of the former monolithic ``core/sv_parser.py``. This module owns the
*syntactic* layer: ``SVModuleParser`` turns a token stream into ``SVModuleAST`` /
``SVPortAST`` by recursive descent. It also hosts ``_enrich_from_builtin``, which
back-fills the interface type / modport information that the slang AST backend
drops — keeping builtin and slang complementary rather than either/or.

Pure Python; never spawns a subprocess.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .lexer import SVModuleAST, SVPortAST, SVToken, eval_int_expr, sv_tokenize


class SVModuleParser:
    _TYPES = {"wire", "reg", "logic", "bit", "signed", "unsigned", "int", "integer", "var", "tri"}
    _DIRS = {"input", "output", "inout"}

    def __init__(self, tokens: List[SVToken], file_path: str):
        self.tokens, self.file_path, self.i, self.n = tokens, file_path, 0, len(tokens)

    def _peek(self, off: int = 0) -> Optional[SVToken]:
        idx = self.i + off
        return self.tokens[idx] if 0 <= idx < self.n else None

    def _adv(self) -> SVToken:
        tok = self.tokens[self.i]
        self.i += 1
        return tok

    def _match(self, val: str) -> bool:
        if self._peek() and self._peek().value == val:
            self.i += 1
            return True
        return False

    def _read_balanced(self, open_s: str, close_s: str) -> List[SVToken]:
        out, depth = [], 0
        while self.i < self.n:
            tok = self._adv()
            if tok.value == open_s:
                depth += 1
                if depth > 1:
                    out.append(tok)
            elif tok.value == close_s:
                depth -= 1
                if depth == 0:
                    break
                out.append(tok)
            else:
                out.append(tok)
        return out

    def _split_top(self, toks: List[SVToken], sep: str = ",") -> List[List[SVToken]]:
        groups, cur, depth = [], [], 0
        for t in toks:
            if t.value in ("(", "[", "{"):
                depth += 1
            elif t.value in (")", "]", "}"):
                depth = max(0, depth - 1)
            if t.value == sep and depth == 0:
                if cur:
                    groups.append(cur)
                cur = []
            else:
                cur.append(t)
        if cur:
            groups.append(cur)
        return groups

    def _parse_params(self, toks: List[SVToken]) -> Dict[str, int]:
        params: Dict[str, int] = {}
        for item in self._split_top(toks):
            eq = next((i for i, t in enumerate(item) if t.value == "="), None)
            if eq and eq > 0:
                val = eval_int_expr(" ".join(t.value for t in item[eq + 1:]), params)
                if val is not None:
                    params[item[eq - 1].value] = val
        return params

    def _parse_range(self, toks: List[SVToken], start: int, params: Dict[str, int]) -> Tuple[str, int, int]:
        depth, end, inner = 0, start, []
        while end < len(toks):
            t = toks[end]
            if t.value == "[":
                depth += 1
                if depth > 1:
                    inner.append(t)
            elif t.value == "]":
                depth -= 1
                if depth == 0:
                    end += 1
                    break
                inner.append(t)
            else:
                inner.append(t)
            end += 1
        colon = next((i for i, t in enumerate(inner) if t.value == ":"), None)
        expr = "[" + "".join(t.value for t in inner) + "]"
        if colon is not None:
            msb = eval_int_expr(" ".join(t.value for t in inner[:colon]), params)
            lsb = eval_int_expr(" ".join(t.value for t in inner[colon + 1:]), params)
            w = abs(msb - lsb) + 1 if (msb is not None and lsb is not None) else 1
        else:
            w = 1
        return expr, w, end

    def _try_parse_interface_port(self, item: List[SVToken]) -> Optional[SVPortAST]:
        """Recognize SV interface/modport port declarations like `axi_lite_if.slave axi` or `interface.mp name`."""
        if not item:
            return None
        if any(t.value in self._DIRS for t in item):
            return None
        # Form 1: <iface_type> . <modport> <port_name>
        if len(item) >= 4 and item[0].kind == "IDENT" and item[1].value == "." and item[2].kind == "IDENT" and item[3].kind == "IDENT":
            return SVPortAST(
                name=item[3].value,
                direction="interface",
                width_expr="interface",
                width=0,
                line=item[3].line,
                is_interface=True,
                interface_type=item[0].value,
                modport=item[2].value,
            )
        # Form 2: <iface_type> <port_name> where iface_type looks like *_if or generic interface
        if len(item) == 2 and item[0].kind == "IDENT" and item[1].kind == "IDENT":
            tname = item[0].value
            if tname == "interface" or tname.lower().endswith("_if"):
                return SVPortAST(
                    name=item[1].value,
                    direction="interface",
                    width_expr="interface",
                    width=0,
                    line=item[1].line,
                    is_interface=True,
                    interface_type=tname,
                    modport="",
                )
        return None

    def _parse_ansi(self, toks: List[SVToken], params: Dict[str, int]) -> List[SVPortAST]:
        ports, cur_dir, cur_wexpr, cur_w = [], "input", "1", 1
        for item in self._split_top(toks):
            iface_port = self._try_parse_interface_port(item)
            if iface_port is not None:
                ports.append(iface_port)
                continue
            idx = 0
            while idx < len(item):
                v = item[idx].value
                if v in self._DIRS:
                    cur_dir, cur_wexpr, cur_w = v, "1", 1
                    idx += 1
                elif v in self._TYPES:
                    idx += 1
                elif v == "[":
                    cur_wexpr, cur_w, idx = self._parse_range(item, idx, params)
                elif v in getattr(self, "typedefs", {}):
                    # User typedef (struct packed / enum): resolve its real packed
                    # width instead of silently defaulting to 1. width_expr carries
                    # the typedef name so consumers can see the original type.
                    tw = self._resolve_typedef_width(v)
                    cur_wexpr, cur_w = v, (tw if tw is not None else 0)
                    idx += 1
                else:
                    break
            name_tok = None
            for t in item[idx:]:
                if t.value in ("=", "["):
                    break
                if t.kind == "IDENT":
                    name_tok = t
            if name_tok:
                ports.append(SVPortAST(name_tok.value, cur_dir, cur_wexpr, cur_w, name_tok.line))
        return ports

    def _parse_non_ansi(self, names: List[str], params: Dict[str, int]) -> List[SVPortAST]:
        declared: Dict[str, SVPortAST] = {}
        while self.i < self.n and self._peek().value != "endmodule":
            val = self._peek().value
            if val in ("parameter", "localparam"):
                self._adv()
                stmt = []
                while self.i < self.n and self._peek().value != ";":
                    stmt.append(self._adv())
                self._match(";")
                params.update(self._parse_params(stmt))
            elif val in self._DIRS:
                direction = self._adv().value
                stmt = []
                while self.i < self.n and self._peek().value != ";":
                    stmt.append(self._adv())
                self._match(";")
                idx, wexpr, w = 0, "1", 1
                while idx < len(stmt):
                    if stmt[idx].value in self._TYPES:
                        idx += 1
                    elif stmt[idx].value == "[":
                        wexpr, w, idx = self._parse_range(stmt, idx, params)
                    else:
                        break
                for grp in self._split_top(stmt[idx:]):
                    ident = next((t for t in grp if t.kind == "IDENT"), None)
                    if ident:
                        declared[ident.value] = SVPortAST(ident.value, direction, wexpr, w, ident.line)
            else:
                self._adv()
        return [declared[n] for n in names if n in declared]

    def parse_all(self) -> List[SVModuleAST]:
        mods: List[SVModuleAST] = []
        # Collect user typedefs first so ports typed with a `struct packed` / `enum`
        # typedef resolve to a real width instead of silently defaulting to 1
        # (a wrong value that can mislead width-sensitive consumers). Without this
        # a `req_t` port reported width=1, indistinguishable from a genuine 1-bit
        # signal — the W012-class silent degradation the roadmap targets.
        self.typedefs = self._collect_typedefs()
        while self.i < self.n:
            if self._adv().value != "module":
                continue
            nt = self._peek()
            if not nt or nt.kind != "IDENT":
                continue
            mod_name = self._adv().value
            params: Dict[str, int] = {}
            if self._match("#") and self._peek() and self._peek().value == "(":
                params = self._parse_params(self._read_balanced("(", ")"))
            ports: List[SVPortAST] = []
            if self._peek() and self._peek().value == "(":
                ptoks = self._read_balanced("(", ")")
                self._match(";")
                has_dir = any(t.value in self._DIRS for t in ptoks)
                has_iface = any(self._try_parse_interface_port(g) is not None for g in self._split_top(ptoks))
                if has_dir or has_iface:
                    ports = self._parse_ansi(ptoks, params)
                else:
                    names = [g[0].value for g in self._split_top(ptoks) if g and g[0].kind == "IDENT"]
                    ports = self._parse_non_ansi(names, params)
            else:
                self._match(";")
            while self.i < self.n and self._peek().value != "endmodule":
                self._adv()
            self._match("endmodule")
            mods.append(SVModuleAST(mod_name, self.file_path, params, tuple(ports), parser_backend="builtin"))
        return mods

    # ---------------------------------------------------------------- typedefs

    def _collect_typedefs(self) -> Dict[str, Dict[str, int]]:
        """Scan the whole token stream for `typedef struct packed {...} name;` and
        `typedef enum logic [N:0] {...} name;`, recording each type's packed width.

        width=0 means "typedef present but width not statically determinable"
        (e.g. enum without a packed range) — reported as unknown, NOT 1.
        """
        tds: Dict[str, Dict[str, int]] = {}
        i = 0
        toks = self.tokens
        n = len(toks)
        while i < n:
            if toks[i].value != "typedef":
                i += 1
                continue
            # typedef <kind> ... { members } name ;   OR   typedef <base> [N:0] name;
            j = i + 1
            if j < n and toks[j].value in ("struct", "enum"):
                kind = toks[j].value
                # advance to the opening brace of the member/enum list
                k = j + 1
                while k < n and toks[k].value != "{":
                    # packed dimension [N:0] on an enum: if present and resolvable,
                    # the enum's width is N-0+1 and we can skip the member scan.
                    k += 1
                if k >= n:
                    i += 1
                    continue
                # parse balanced braces
                depth = 0
                start = k
                while k < n:
                    if toks[k].value == "{":
                        depth += 1
                    elif toks[k].value == "}":
                        depth -= 1
                        if depth == 0:
                            break
                    k += 1
                members = toks[start + 1:k]
                # the typedef name follows the closing brace
                name = toks[k + 1].value if k + 1 < n else ""
                if kind == "struct":
                    tds[name] = {"kind": "struct", "width": self._packed_struct_width(members)}
                else:  # enum
                    tds[name] = {"kind": "enum", "width": self._enum_width(j, k, toks, n)}
                i = k + 1
                continue
            i += 1
        return tds

    def _packed_struct_width(self, member_toks: List[SVToken]) -> int:
        """Sum the packed widths of a struct's members; 0 if any is indeterminable."""
        total = 0
        params: Dict[str, int] = {}
        for item in self._split_top(member_toks, sep=";"):
            # each member: <type> [N:0] name (, name)* ;
            idx, found_range = 0, False
            while idx < len(item):
                if item[idx].value == "[":
                    _, w, idx = self._parse_range(item, idx, params)
                    total += w
                    found_range = True
                    continue
                idx += 1
            if not found_range:
                # a member with no packed range (e.g. `logic a`) is 1 bit
                total += 1
        return total

    def _enum_width(self, j: int, close_brace: int, toks: List[SVToken], n: int) -> int:
        """Enum width: from an explicit packed base range `[N:0]`, else 0 (unknown)."""
        # scan tokens between `enum` (j) and the base type's `{` for a [N:0]
        for k in range(j + 1, close_brace):
            if toks[k].value == "[":
                _, w, _ = self._parse_range(toks, k, {})
                return w
        return 0

    def _resolve_typedef_width(self, type_name: str) -> Optional[int]:
        td = self.typedefs.get(type_name)
        if td is None:
            return None
        w = td.get("width", 0)
        return w if w > 0 else 0


def parse_builtin(rtl_path: Path) -> List[SVModuleAST]:
    """Convenience wrapper: tokenize a file and run the builtin parser."""
    return SVModuleParser(sv_tokenize(rtl_path.read_text(encoding="utf-8")), str(rtl_path)).parse_all()


def _enrich_from_builtin(rtl_path: Path, slang_mods: List[SVModuleAST]) -> None:
    """用 builtin 解析结果补齐 slang 缺失的 interface 类型/modport。

    slang mods 是 frozen dataclass，因此直接改写其 ports tuple 里匹配端口的
    三个字段（新建 SVPortAST）。builtin 拿不到对应模块/端口时保持原值不动。
    """
    try:
        builtin_mods = parse_builtin(rtl_path)
    except Exception:
        return
    builtin_ports = {}
    for bm in builtin_mods:
        for bp in bm.ports:
            if bp.is_interface and bp.interface_type:
                builtin_ports.setdefault(bp.name, (bp.interface_type, bp.modport))

    enriched = []
    changed = False
    for sm in slang_mods:
        new_ports = list(sm.ports)
        for i, sp_ in enumerate(new_ports):
            # 任一字段缺失就补：slang 常能填 interface_type 但填不了 modport
            # （如 `bus_if.slave b` → interface_type=bus_if, modport 空）。
            # 旧条件 `not interface_type` 会因 slang 已填 type 而跳过，导致
            # modport 一直为空（实测踩过）。
            if sp_.is_interface and sp_.name in builtin_ports and (
                    not sp_.interface_type or not sp_.modport):
                itype, modp = builtin_ports[sp_.name]
                new_ports[i] = SVPortAST(
                    name=sp_.name, direction=sp_.direction, width_expr=sp_.width_expr,
                    width=sp_.width, line=sp_.line, is_interface=True,
                    interface_type=itype, modport=modp,
                )
                changed = True
        enriched.append(SVModuleAST(sm.name, sm.file_path, sm.parameters, tuple(new_ports), sm.parser_backend))
    if changed:
        # 原地替换（slang_mods 是调用方持有的 list，直接改写其元素）
        slang_mods[:] = enriched
