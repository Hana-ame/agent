# fpga_toolbox v1.16.0 — 融合版 AI Agent FPGA 验证工具箱

将 **`fpga_toolbox`** 的 AI Agent / MCP 控制面与 **`agent/verilog`** 沉淀出的硬件验证与反静默通过护栏融为一体：

- **控制面（零 EDA 强依赖，仅 PyYAML）**：15 个原子工具统一走 `ToolResult(ok / tool / data / diagnostics / error)` 信封，自动导出 MCP JSON Schema 与 CLI 子命令；并通过 MCP resource 暴露内嵌的诊断码表（wheel 安装后仍完整可用）。
- **验证与防假通过护栏**：支持 APB 协议分类、SV `interface/modport` 识别与可选 `slang` AST 后端、位域契约校验（兼容 `apb-regfile-spec/v2`）、三套静态反踩坑 Lint（时钟竞争 / AXI 握手 / 静默通过）、参数化变异测试（`try/finally` 强还原 + 残留拦截）、Verilator ≥ 5.040 封装与故障注入自审计。
- **参考靶场（`examples/axi_apb_ref/`）**：完整保留原 `agent/verilog` 的 AXI4-Lite ↔ APB 串行/并发桥、25 个 Verilator 测试套件、VIP/UVM-lite 与 `regfile_spec.json` 作为跨库集成回归基准。

## 24 个原子工具一览

| # | 工具 | 职责 |
|---|---|---|
| 1 | `index_repo` | 解析 RTL 仓库模块、例化关系与头文件索引 |
| 2 | `resolve_deps` | BFS 计算目标模块传递依赖闭包与 DAG 边 |
| 3 | `copy_sandbox` | 带防误删保护与 SHA-256 校验的沙箱隔离复制 |
| 4 | `extract_interfaces` | 抽取 AXI4-Lite / AXI4-Stream / APB / SV `interface` 与时钟复位（支持可选 `slang` AST） |
| 5 | `validate_contract` | 校验 YAML/JSON 边界契约与 `apb-regfile-spec/v2` 位域规则（E000–E014） |
| 6 | `emit_testbench` | 生成 SV wrapper / SVA / bind 与含写回读、反压压测的 cocotb 测试平台 |
| 7 | `normalize_sim_result` | 归一化 cocotb XML/JSON、SVA 日志与 Verilator 多套件日志（含逐套件身份核对） |
| 8 | `render_visual_report` | 渲染独立 SVG 拓扑 + HTML 规则审计看板，内置 HTML 标签与行数一致性自检 |
| 9 | `lint_tb` | 静态反踩坑检查：时钟沿竞争（C1–C2）、AXI 握手死锁（R1–R4）、静默通过（S1–S3） |
| 10 | `run_sim` | 封装 Verilator ≥ 5.040 + slang 仿真、`stdbuf` 日志保活与逐套件身份校验 |
| 11 | `run_mutation` | 参数化 RTL 变异测试，含 `try/finally` 强还原与残留变异拦截（E030） |
| 12 | `audit_harness` | 故障注入式自审计（A1–A4），证明验证护栏出错时不会静默通过 |
| 13 | `diagnose_waveform` | 波形诊断：复位窗口过滤的 first-X、协议死锁扫描（AXI/AXI4-Stream/APB/AHB-Lite）、`.vcd.gz`/FST 打通与紧凑 Markdown+ASCII 波形切片 |
| 14 | `suggest_mutations` | 从 RTL 结构自动生成变异规格（比较/算术/位运算/复位/FSM/分支），终结手写 `mutations.yaml`，可直接管道进 `run_mutation` |
| 15 | `coverage_gate` | 解析 Verilator `--coverage` 产物（`coverage.dat`/`.txt`/`*.cov`）并执行最低覆盖率门禁（line/toggle/branch/FSM），缺指标即 fail loud |
| 16 | `formal_verify` | 轻量化形式化验证（Yosys `sat`）：BMC / k-induction 证明 RTL 内 `assert`/SVA，反例/超时/零断言均 fail loud，零强依赖 |
| 17 | `trace_cone` | Cone-of-Influence 根因回溯：从异常波形信号反向追踪到 RTL 驱动 cell 与初级输入，把候选根因从「整个仓库」压缩到少数驱动块（Yosys RTLIL 依赖图，零强依赖） |
| 18 | `audit_assertions` | 断言篡改审计：对比参考版与当前版 TB，揪出被删除/改写/弱化（==→!=、丢边界）或禁用（$assertoff）的断言，防止 Agent 改弱测试「跑绿」而非修 RTL |
| 19 | `signoff_report` | Verification Sign-off Report / RTM：聚合覆盖率/变异/仿真/断言审计证据，生成「每条规格→证据」的可审计签核包，fail-closed GO/NO-GO |
| 20 | `gen_stimulus` | 受约束随机激励生成器：从 regfile_spec 生成遵守访问模式的 SV 随机序列（不写 RO/RSVD、遵守 write-mask、探测保留地址），同 seed 可复现 |
| 21 | `gen_golden_model` | 黄金参考模型 / Oracle：从规格（绝不读 RTL）合成参考模型与 scoreboard，双盲分离破解「Oracle 难题」，防把 RTL bug 当正确行为测绿 |
| 22 | `scaffold_spec` | 规格脚手架 + 校验：从最小寄存器列表构建完整 regfile_spec（自动字对齐 offset、按 fields 推导 reset），或校验已有 spec，偏移冲突/位域重叠/越界/非法访问均 fail loud |
| 23 | `check_protocol` | 协议模型检测器：Python 有界 BFS（Mini-TLC 等价）模型检测 protocol-editor 导出的 JSON，覆盖 HANDSHAKE_STABLE/RESP_TIMEOUT/RESET_SAFE/IMPLICATION 规则，反例含失败 cycle/信号 |
| 24 | `compare_qor` | 跨版本 QoR 回归对比：对比 baseline 与 current 报告，标记状态翻转/pass-rate 下降/新增失败检查/覆盖率或变异回归，fail-closed |

## 快速验证与测试

```bash
pip install pyyaml
python3 tests/test_regression.py
python3 tests/test_fusion_and_cross_repo.py
python3 -m fpga_toolbox audit_harness
python3 -m fpga_toolbox list
```

## MCP Server（v1.0.0）

把 15 个原子工具暴露给任意 MCP 客户端（Claude Desktop / Cursor / 自建 Agent）：

```bash
# Streamable HTTP（默认，带进度推送 + 超时强杀 + 并发配额）
fpga-toolbox-mcp --http --port 8765
#   POST /mcp   JSON-RPC（ndjson 流式返回）
#   GET  /healthz
# stdio（本地零网络）
fpga-toolbox-mcp --stdio
```

长跑工具传 `"_progress": true` 会推送 `notifications/progress`；每次调用有 `_timeout_sec` 硬预算（超时返回 `ERR_TIMEOUT`，绝不挂死服务）；并发上限 `--concurrency`（满载返回 `ERR_OVERLOADED`）。零第三方依赖。
