"""Verilog-2001 / SystemVerilog lexer, recursive-descent parser & optional slang AST backend.

Facade module (v0.8.0): the implementation was split into three focused layers —
  * ``core/lexer.py``          — tokenization + shared AST node types + expression eval
  * ``core/builtin_parser.py`` — recursive-descent parser + interface/modport enrichment
  * ``core/slang_backend.py``  — optional slang subprocess AST backend
This module re-exports the stable public API (``parse_sv_file``, ``SVModuleAST``,
``SVPortAST``, ``SVModuleParser``, ``sv_tokenize``, ...) so every existing import
site keeps working unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from .builtin_parser import SVModuleParser, _enrich_from_builtin, parse_builtin
from .lexer import SVModuleAST, SVPortAST, SVToken, eval_int_expr, sv_tokenize
from .slang_backend import find_slang, parse_with_slang

__all__ = [
    "SVToken",
    "SVPortAST",
    "SVModuleAST",
    "sv_tokenize",
    "eval_int_expr",
    "SVModuleParser",
    "parse_sv_file",
]


def parse_sv_file(
    rtl_path: Path,
    backend: str = "auto",
    diagnostics: Optional[List[str]] = None,
) -> List[SVModuleAST]:
    """Parse an RTL file using slang AST when available (backend='auto'/'slang'), else builtin parser.

    当 slang 不可用或解析失败而回退到 builtin 时，把原因追加到 `diagnostics`
    （若调用方提供该 list）。这样「slang 后端没生效」对调用方是可见信号，
    而不是静默回退——否则「可选 slang AST 后端」就是虚报。
    """
    if backend in ("auto", "slang"):
        slang_bin = find_slang()
        if slang_bin:
            slang_mods, slang_diags = parse_with_slang(rtl_path, slang_bin)
            if slang_mods:
                # 已知限制（实测）：slang 12.x 的 ast-json 不导出 InterfacePort
                # 的 interfaceDef/modport，只给 {name,kind,addr,isGeneric}。为
                # 不丢这些信息，用 builtin 解析的 interface 类型/modport 补齐
                # slang 结果里为空的 interface 端口。
                # parse_with_slang 返回 tuple，转成 list 以便原地补齐
                slang_list = list(slang_mods)
                _enrich_from_builtin(rtl_path, slang_list)
                if diagnostics is not None:
                    diagnostics.extend(slang_diags)
                return slang_list
            if diagnostics is not None:
                diagnostics.extend(slang_diags)
                diagnostics.append(
                    f"slang backend produced no modules for {rtl_path.name}; "
                    "falling back to builtin parser"
                )
        elif diagnostics is not None:
            diagnostics.append("slang not found on PATH; using builtin parser")
        if backend == "slang":
            raise RuntimeError("Requested parser backend 'slang' is unavailable or failed to parse.")
    return SVModuleParser(sv_tokenize(rtl_path.read_text(encoding="utf-8")), str(rtl_path)).parse_all()
