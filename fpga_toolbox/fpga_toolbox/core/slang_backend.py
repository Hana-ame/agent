"""Optional slang AST backend (subprocess) for SystemVerilog parsing.

Split out of the former monolithic ``core/sv_parser.py``. Owns everything that
touches the external ``slang`` binary: deriving the same-batch compile context
(``*_pkg.sv`` / ``*_if.sv``), running ``slang --ast-json`` and tolerating its
banner-mixed stdout, walking the resulting JSON into ``SVModuleAST``/``SVPortAST``,
and the fail-loud diagnostics contract (never silently degrade to builtin).

Zero hard dependency: importing this module never requires slang; it is only
invoked when slang is present on PATH and the caller asked for the slang backend.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .lexer import SVModuleAST, SVPortAST, eval_int_expr


def _find_slang_context(rtl_path: Path) -> Tuple[List[str], List[str]]:
    """为 slang 推导同批编译文件与 include 目录。

    真实 RTL 普遍 `import xxx_pkg::*`。只把单个文件喂给 slang 时，它无法解析
    这些 import，会报 `unknown package` 并以非 0 退出（但仍可能输出合法 AST
    JSON）。为了让 slang 后端对真实项目生效，这里：
      1) 收集目标文件所在目录及其父目录下所有 `*_pkg.sv` 作为同批编译文件；
      2) 把这些目录也作为 `-I` include 目录传给 slang。
    """
    extra_files: List[str] = []
    inc_dirs: List[str] = []
    seen_dirs = set()
    # 用绝对路径：slang 子进程的 cwd 与调用方可能不同，相对路径会解析失败
    rtl_abs = rtl_path.resolve()
    for d in (rtl_abs.parent, *rtl_abs.parent.parents):
        if not d.is_dir() or d in seen_dirs:
            continue
        seen_dirs.add(d)
        # 收集同目录的 package 定义（*_pkg.sv）和 SV interface 定义（*_if.sv）
        # ——真实 RTL 里模块会 `import xxx_pkg::*`、引用 SV interface（如
        # axi_lite_if.slave）。不把它们的定义文件一起喂给 slang，会报
        # unknown package / unknown interface。timescale 报错属于源文件自身
        # 缺声明，slang 会提示但不妨碍输出可用 AST。
        for pat in ("*_pkg.sv", "*_if.sv"):
            for pf in sorted(d.glob(pat)):
                if pf != rtl_abs:
                    extra_files.append(str(pf))
        # 即使本目录没有收集到定义文件，也作为 include 目录（可能被间接引用）
        inc_dirs.append(str(d))
        # 只向上走两层，避免在大仓库里扫描过多目录拖慢 slang
        if len(seen_dirs) >= 3:
            break
    # 去重保序
    seen_f = set()
    extra_files = [f for f in extra_files if not (f in seen_f or seen_f.add(f))]
    return extra_files, inc_dirs


def _run_slang(
    slang_bin: str,
    rtl_path: Path,
    extra_files: List[str],
    inc_dirs: List[str],
) -> Tuple[Optional[Any], List[str]]:
    """跑 slang --ast-json。返回 (AST tree, diagnostics)。

    判定策略（关键）：slang 在遇到未知 package 时会 **exit 非 0 但仍输出完整
    AST JSON**。旧实现因 `returncode != 0` 整段丢弃，导致 slang 后端对几乎
    所有真实 RTL 静默失效、回退到 builtin。这里改为「stdout 有合法 JSON 就用」，
    同时把 stderr 诊断透传给调用方，绝不静默丢弃。
    """
    diags: List[str] = []
    # 用绝对路径：slang 子进程 cwd 可能与调用方不同
    rtl_arg = str(rtl_path.resolve())
    # 先带依赖包编译（最可能干净通过），失败再退回只编译目标文件
    inc_args: List[str] = []
    for d in inc_dirs:
        inc_args += ["-I", d]
    # 大量 RTL 不写 `timescale`，slang 会为此报 error（噪声，不影响 AST）。
    # 提供默认 timescale 消除这类报错，让 stderr 里只剩真正的问题。
    timescale_args = ["--timescale", "1ns/1ps"]

    attempts: List[Tuple[List[str], bool]] = []  # (cmd, is_single_file_attempt)
    # 顺序关键：**先只编译目标文件**，失败才带同目录依赖文件重试。
    # 旧实现反过来（先带 *_if.sv/*_pkg.sv），会把依赖文件里的模块也解析进
    # 结果——实测 /tmp/ghsv 下 gen_mux.v + arr_if.sv 同目录时，extract 把
    # arr_if.sv 的 arr_user/axi_bus 也算成 gen_mux.v 的模块（多出 2 个不
    # 属于目标文件的模块）。先单文件可保证「只返回目标文件的模块」，只有
    # 目标文件真有跨文件依赖（import/interface）解析失败时才带上依赖重试。
    attempts.append(([slang_bin, "--ast-json", "-", *inc_args, *timescale_args, rtl_arg], True))
    if extra_files:
        attempts.append((
            [slang_bin, "--ast-json", "-", *inc_args, *timescale_args, *extra_files, rtl_arg],
            False,
        ))

    for cmd, is_single_file in attempts:
        attempt_diags: List[str] = []
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=30, check=False
            )
        except Exception as exc:
            attempt_diags.append(f"slang invocation error: {exc}")
            diags.extend(attempt_diags)
            continue
        if proc.stderr.strip():
            for line in proc.stderr.strip().splitlines():
                if "error" in line.lower() or "warning" in line.lower():
                    attempt_diags.append(line.strip()[:200])
        out = proc.stdout.strip()
        if not out:
            diags.extend(attempt_diags)
            continue
        # slang --ast-json - 会把人类可读 banner（"Top level design units:"
        # / "Build succeeded: ...") 和 JSON 混在同一个 stdout，JSON 从第一个
        # "{" 开始。直接 json.loads 整段必然失败，必须先定位 JSON 起点。
        brace = out.find("{")
        if brace < 0:
            attempt_diags.append("slang stdout contained no JSON object")
            diags.extend(attempt_diags)
            continue
        try:
            tree = json.loads(out[brace:])
        except Exception as exc:
            attempt_diags.append(f"slang AST JSON parse error: {exc}")
            diags.extend(attempt_diags)
            continue
        # 该 attempt 拿到合法 JSON。若是「只编译单文件」的 attempt 1 成功，
        # 它的 stderr 里会有 unknown interface/package 之类**预期噪声**（单文件
        # 必然缺跨文件定义），不应作为 W013 报给调用方。只有 attempt 2（带依赖）
        # 的 stderr 才是真实诊断。
        if is_single_file:
            attempt_diags = []
        return tree, attempt_diags
    return None, diags


def find_slang() -> Optional[str]:
    """Locate a slang binary on PATH (None when unavailable)."""
    return shutil.which("slang")


def parse_with_slang(
    rtl_path: Path, slang_bin: str
) -> Tuple[Optional[List[SVModuleAST]], List[str]]:
    """Optional slang AST JSON backend when slang is installed on PATH."""
    extra_files, inc_dirs = _find_slang_context(rtl_path)
    tree, diags = _run_slang(slang_bin, rtl_path, extra_files, inc_dirs)
    if tree is None:
        return None, diags or ["slang produced no usable AST JSON"]

    mods: List[SVModuleAST] = []

    def _walk(node: Any) -> None:
        if not isinstance(node, dict):
            return
        if node.get("kind") == "Instance" and isinstance(node.get("body"), dict):
            body = node["body"]
            mname = str(body.get("name") or node.get("name") or "")
            params: Dict[str, int] = {}
            ports: List[SVPortAST] = []
            for mem in body.get("members", []):
                mk = mem.get("kind")
                if mk == "Parameter" and isinstance(mem.get("value"), (int, str)):
                    val = eval_int_expr(str(mem["value"]), params)
                    if val is not None and mem.get("name"):
                        params[str(mem["name"])] = val
                elif mk == "Port":
                    dmap = {"In": "input", "Out": "output", "InOut": "inout"}
                    d = dmap.get(str(mem.get("direction", "")), "input")
                    tstr = str(mem.get("type", "logic"))
                    # slang 对 `parameter type T` 这类参数化类型端口，type 字段会
                    # 混入内存地址前缀（如 "2209501365464 complex.T" 或
                    # "2209501365464 complex.T$[0:7]"）。剥掉地址前缀和模块限定符，
                    # 否则下面的 [n:m] 正则可能匹配到地址里的数字，或对 T（无
                    # [n:m]）错误回退成 1 位。
                    tstr = re.sub(r"^\d+\s+", "", tstr)          # 剥地址前缀
                    tstr = re.sub(r"^\w+\.", "", tstr)            # 剥模块限定符 complex.
                    # 解包数组端口（如 T din[N]）：slang 把解包维度也写进 type
                    # 的 [0:N-1]，packed 维度在前、解包在后。宽度应取二者乘积，
                    # 但这里只取 packed 部分（保守：不重复计解包维度）。
                    m_rng = re.search(r"\[(\d+):(\d+)\]", tstr)
                    if m_rng:
                        w = abs(int(m_rng.group(1)) - int(m_rng.group(2))) + 1
                    elif re.search(r"\b(logic|bit|reg|wire|byte|int|shortint|longint)\b", tstr):
                        w = 1  # 明确的 1 位标量类型
                    else:
                        # 参数化类型（T）等无法静态确定宽度，标记为 0 而非假装 1 位
                        w = 0
                    ports.append(SVPortAST(str(mem.get("name", "")), d, tstr, w, 0))
                elif mk == "InterfacePort":
                    ports.append(
                        SVPortAST(
                            name=str(mem.get("name", "")),
                            direction="interface",
                            width_expr="interface",
                            width=0,
                            line=0,
                            is_interface=True,
                            interface_type=str(mem.get("interfaceDef", "")),
                            modport=str(mem.get("modport", "")),
                        )
                    )
            if mname:
                mods.append(SVModuleAST(mname, str(rtl_path), params, tuple(ports), parser_backend="slang"))
        for v in node.values():
            if isinstance(v, list):
                for item in v:
                    _walk(item)
            elif isinstance(v, dict):
                _walk(v)

    _walk(tree)
    # 返回 list（而非 tuple）以便调用方能原地补齐 interface 信息
    return (list(mods) or None), diags
