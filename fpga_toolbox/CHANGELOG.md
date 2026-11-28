# Changelog

All notable changes to `fpga_toolbox` and its companion verification workbench are documented in this file.

## [1.18.0] — SV 高级语法展开契约锁定（generate / struct / enum / modport）

### Added
- **`tests/test_sv_parser_contract.py` 新增 2 项 SV 高级语法展开契约测试**，锁定 Phase 3 roadmap「struct packed / enum / generate / interface modport 完整展开（减少 builtin 退化为 W012 的场景）」的当前行为：
  - `test_generate_block_parsed_without_regression`：`generate for` 块不得破坏 module/param/port 抽取（参数化位宽经 `N=4` 解析）。
  - `test_struct_enum_modport_full_expansion`：`struct packed` 端口 → packed 宽度（成员之和）、`enum [N:0]` 端口 → range 宽度、`interface.modport` 端口 → `interface_type` + `modport` 全部捕获（不再退化为 W012）。
  - 把当前已工作的高级语法展开行为**收束为契约**，后续任何 parser 改动若使其退化即测试失败。

### Changed
- 版本号 `1.17.0` → `1.18.0`（`pyproject.toml` + `fpga_toolbox.__version__`）。工具总数保持 24。

### Tests
- 全套 154 项通过（`tests/test_sv_parser_contract.py` 新增 2 项 SV 高级语法契约）。

## [1.17.0] — protocol-editor 导出 JSON 直通模型检测（round-trip 契约锁定）

### Added
- **editor → model-checker round-trip 契约测试**（2 项，并入 `tests/test_protocol_checker.py`）：证明 `check_protocol` 直接接受 `web_tools/protocol-editor.html` 导出的 JSON 形状（顶层 `protocol` 对象 + `signals`[name/dir/width/reset_val] + `rules`[IMPLICATION/RESET_SAFE/...]），无需手工重塑。锁死「TLA+ / Mini-TLC 模型纳入同一套契约校验流程」这一契约：编辑器导出 → `check_protocol` 模型检测 → `signoff_report` 证据链，任一环断开即测试失败。

### Changed
- 版本号 `1.16.0` → `1.17.0`（`pyproject.toml` + `fpga_toolbox.__version__`）。工具总数保持 24。

### Tests
- 全套 152 项通过（新增 2 项 editor round-trip：含 IMPLICATION/RESET_SAFE 规则的导出能检出违规；无规则导出零误报）。

## [1.16.0] — signoff_report 纳入 TLA+ / 协议模型检测门禁

### Added
- **`signoff_report` 新增 `protocol_json` 参数**，把 Phase 4「TLA+ 模型纳入同一套契约校验流程」真正接进签核链路：`check_protocol` 的结果现在作为签核的第 5 类证据。
  - **协议门禁**：`check_protocol` 失败会把原本 GO 的签核翻成 NO-GO（RTM 行 `protocol_model_check_ok=False`）。
  - **可选证据**：不传 `protocol_json` 时该门禁只是「未运行」，不阻塞签核——与 coverage/mutation/simulation/audit 这四类**必选**证据区分开。
  - RTM 每行新增 `protocol_model_check_ok` 字段；`evidence_summary` 新增 `protocol_model_check` 节点。

### Fixed
- **`protocol_ok` 把显式 `False` 当缺失**（`signoff_report.build_signoff`）。旧代码 `protocol.get("passed") or protocol.get("ok")` 在 `passed=False` 时回落为 None，导致「协议检测失败」被误判成「未运行」而非 FAIL。修复：`protocol_supplied` 时直接取 `passed`/`ok` 的显式布尔值，尊重 False。

### Tests
- 新增 3 项（并入 `tests/test_signoff_report.py`）：协议检测失败→NO-GO、通过→保持 GO、不传→可选不阻塞。全套 150 项通过。

## [1.15.0] — 拆分 waveform_diag.py（继续 0.7.x 拆分节奏）

### Changed
- **拆分 `waveform_diag.py`（704 行）为 parsing / diagnosis 两层**，延续 0.7.x 的拆分节奏，拆解当前最大单体：
  - `waveform_parse.py`（199 行）—— **解析层**：格式探测（VCD/.vcd.gz/FST）、透明 gzip 流式解压、可选 `fst2vcd` 转译、`parse_vcd` 文本流解析器（标量/向量/裸未知向量，含 `#time` 后同行打包的多变化）、`_is_unknown` 值解析助手。纯解析，零诊断逻辑。
  - `waveform_diag.py`（532 行）—— 诊断层：复位窗口 first-X、协议死锁扫描（AXI/AXI4-Stream/APB/AHB-Lite）、信号切片导出、`tool_diagnose_waveform` 入口；从 `waveform_parse` 导入解析符号。
  - 全部 147 项测试通过，无行为变更——纯结构性拆分。

### Note
- 上一轮曾尝试同类拆分但因常量/助手跨文件纠缠导致 13 项测试失败而回退；本轮先用脚本精确分析解析区（68–233 行）的自包含性、确认无诊断符号泄漏后才执行，并修正了拆分后 `_is_unknown`/`_signal_index` 的归属。

## [1.14.0] — 跨版本 QoR 回归对比（compare_qor）

### Added
- **新工具 `compare_qor`（第 24 个原子工具）**，落地 v1.0.0+ roadmap「跨版本 QoR 回归对比」：
  - 对比一份 **baseline**（如上个已知良好 commit）与 **current** 的 VerificationReport，逐项标记质量回归：
    - `Q001` overall_status 翻转（PASS→FAIL）；
    - `Q002` pass-rate 下降；
    - `Q003` 新增失败检查（baseline 通过、current 失败）；
    - `Q004`/`Q005` 覆盖率下降 / 低于下限；
    - `Q006`/`Q007` 变异得分下降 / 低于下限。
  - **fail-closed**：缺 current 产物即报错，绝不当作隐式通过——与全工具箱反静默通过契约一致。
  - `cov_floor` / `mut_floor` 可设下限门禁；`out_json` 落盘供 CI 消费。
  - 纯 Python，消费工具箱自己写的 JSON 产物。

### Changed
- 版本号 `1.13.0` → `1.14.0`（`pyproject.toml` + `fpga_toolbox.__version__`）。工具总数 23 → 24。

### Tests
- 新增 `tests/test_qor_compare.py`（7 项）：状态翻转、pass-rate 下降、覆盖率/变异下降、下限违规、无变化→NO-REGRESSION、缺产物报错、注册检查。全套 147 项通过。

## [1.13.0] — 协议模型检测器（check_protocol，TLA+ 纳入契约校验）

### Added
- **新工具 `check_protocol`（第 23 个原子工具）**，落地 Phase 4 roadmap「把 `web_tools/protocol-editor.html` 导出的 TLA+ 模型纳入同一套契约校验流程」：
  - 用 **Python 有界 BFS**（Mini-TLC 的等价实现）模型检测 protocol-editor 导出的 JSON 协议：遍历启用的规则，报告反例（含失败 cycle / 信号 / 值）。
  - 支持的规则类型：`HANDSHAKE_STABLE`（valid && !ready 期间 payload 不得变化）、`RESP_TIMEOUT`（请求握手后 max_cycles 内必须有响应）、`RESET_SAFE`（复位期间目标信号必须为 0）、`IMPLICATION`（前件高则后件必高）。
  - **fail-closed**：任何违规即失败并给出反例；纯 Python，无需仿真器 / 无需浏览器，可在 CI 里 headless 跑。
  - `depth` / `seed` / `samples` 可调；同 seed 可复现反例。
  - 这把 protocol-editor 的 TLA+/Mini-TLC 模型与工具箱的 `signoff_report` 证据链打通。

### Changed
- 版本号 `1.12.0` → `1.13.0`（`pyproject.toml` + `fpga_toolbox.__version__`）。工具总数 22 → 23。

### Tests
- 新增 `tests/test_protocol_checker.py`（6 项）：IMPLICATION 违规、RESET_SAFE 违规、干净协议通过（无误报）、signal/rule 计数、注册检查、缺文件报错。全套 140 项通过。

## [1.12.0] — 原生 SPI 协议识别（extract_interfaces）

### Added
- **`extract_interfaces` 新增 SPI 原生协议识别**，补齐 `SUPPORTED_BRIDGES` 里 `spi→apb` 桥接涉及的总线：
  - 四线 SPI：识别 `sclk` + `cs_n`（片选，低有效）+ `mosi` + `miso`（容忍 `_i`/`_o` 方向后缀）。
  - **诚实报告 role**：`mosi`/`miso` 的主出/从出语义依赖方向，无法从单根线方向推导，故报 `role: unknown` 而非误标。
  - 这是 `extract_interfaces` 支持的第 7 种原生总线协议（`axi4_lite` / `axi4_stream` / `apb` / `wishbone` / `spi` / `i2c` / `uart`）。

### Changed
- 版本号 `1.11.0` → `1.12.0`（`pyproject.toml` + `fpga_toolbox.__version__`）。工具总数保持 22。

### Tests
- 新增 1 项（并入 `tests/test_coi_trace.py`）：含 SPI 四线（`sclk`+`cs_n`+`mosi`+`miso`）的 RTL 识别为 `protocol=spi`、`missing_signals=[]`、`role` 诚实为 `unknown`。全套 134 项通过。

## [1.11.0] — 原生 I2C / UART 协议识别（extract_interfaces）

### Added
- **`extract_interfaces` 新增 I2C 与 UART 原生协议识别**，继续 Phase 3 roadmap「原生协议侧补齐 wishbone / i2c / uart 等常见 FPGA 外设总线」：
  - **I2C**（两线）：识别 `scl` + `sda`（容忍 `_i`/`_o`/`_io` 后缀）。
  - **UART**（两线）：识别 `txd`（模块输出）+ `rxd`（模块输入）。
  - **诚实报告 role**：两线协议无法从单个端口方向推导 master/slave（I2C 的 sda 是双向、UART 是点对点），故报 `role: unknown` 而非误标 —— 与反静默通过/不谎报的原则一致。
  - 这是 `extract_interfaces` 支持的第 5、6 种原生总线协议（`axi4_lite` / `axi4_stream` / `apb` / `wishbone` / `i2c` / `uart`）。

### Changed
- 版本号 `1.10.0` → `1.11.0`（`pyproject.toml` + `fpga_toolbox.__version__`）。工具总数保持 22。

### Tests
- 新增 1 项（并入 `tests/test_coi_trace.py`）：含 I2C(`scl`+`sda`) 与 UART(`txd`+`rxd`) 的 RTL 识别为对应协议、port_map 含全部信号、role 诚实为 `unknown`。全套 133 项通过。

## [1.10.0] — 原生 Wishbone 协议识别（extract_interfaces）

### Added
- **`extract_interfaces` 新增 Wishbone（classic）原生协议识别**，落地 Phase 3 roadmap「原生协议侧补齐 wishbone 等常见 FPGA 外设总线」：
  - 按 classic Wishbone 信号模式识别 `cyc/stb/we/ack/adr/dat_w/dat_r/sel`（容忍 `_o`/`_i` 方向后缀），把 Wishbone 从机/主机归为 `protocol: "wishbone"`，推导 `role`（`cyc_i` 为输入→slave，输出→master）、`addr_width`/`data_width`、`port_map` 与 `missing_signals`。
  - Wishbone 的数据线是方向编码的（`dat_o`=从机输出 / `dat_i`=从机输入），与 APB/AXI 的 `wdata`/`rdata` 命名不同。修复：`dat_w`/`dat_r` 分别只匹配 `dat_o` / `dat_i` 后缀，避免早期版本把 `wb_dat_o` 误配到 `dat_w` 且漏报 `dat_r`。
  - 这是 `extract_interfaces` 支持的第 4 种原生总线协议（`axi4_lite` / `axi4_stream` / `apb` / `wishbone`）。

### Changed
- 版本号 `1.9.0` → `1.10.0`（`pyproject.toml` + `fpga_toolbox.__version__`）。工具总数保持 22。

### Tests
- 新增 1 项（并入 `tests/test_coi_trace.py`）： Wishbone 从机 RTL 识别为 `protocol=wishbone / role=slave`、32 位地址/数据、`missing_signals=[]`、`dat_w`=输出 / `dat_r`=输入。全套 132 项通过。

## [1.9.0] — 形式化反例 → 复现波形（formal_verify out_vcd）

### Added
- **`formal_verify` 新增 `out_vcd` 参数**，落地 Phase 2 roadmap「形式化反例可直接转成复现波形」：
  - 用 Yosys `sat -dump_vcd` 把反例直接写成 VCD；`formal_verify` 失败时该 VCD 就是**复现波形**，可直接喂给 `diagnose_waveform` 看失败时序——打通「形式化 → 复现 → 诊断」闭环。
  - 只有 BMC / induction base case 才可能失败，因此 `-dump_vcd` 仅在该模式下有意义（induction 全时间证明通过时不产生反例）。
  - 结果 `data.out_vcd` 指向 VCD，`note` 提示喂给 `diagnose_waveform`。registry schema 同步 `out_vcd`。

### Tests
- 新增 1 项（并入 `tests/test_golden_model.py`）：FALSE 属性 BMC 失败时 `out_vcd` 落盘且 `diagnose_waveform` 能解析（≥1 信号）。全套 131 项通过。

## [1.8.0] — 规格脚手架 + 校验（scaffold_spec）

### Added
- **新工具 `scaffold_spec`（第 22 个原子工具）**，落地 Phase 4 pipeline 的第 0 步「建立机器可读的微架构规格中间层」。Phase 4 的整条链（golden model → CRV → sign-off）都消费 `regfile_spec` JSON，但从头手写它（offset、reset、field 位域、access mode）易错且把流水线卡在第 0 步。`scaffold_spec` 从**最小寄存器列表**构建一份**合法**规格：
  - 自动字对齐 offset 分配（尊重 `addr_width`）；
  - **按 fields 推导 reset**（规格自身约定「reset 由各位域 reset 拼合得出」）；
  - 校验：offset 冲突、field 位域重叠、位越界、非法 access mode，全部 **fail loud**；
  - `check_only` 模式可校验手写规格，在它喂给 golden-model/CRV 之前先过门禁；
  - 报告保留地址空洞（下游变成非法地址探测）。
  - 纯 Python，无需仿真器。

### Changed
- 版本号 `1.7.0` → `1.8.0`（`pyproject.toml` + `fpga_toolbox.__version__`）。工具总数 21 → 22。

### Tests
- 新增 `tests/test_spec_scaffold.py`（8 项）：自动 offset 分配、按 fields 推导 reset、field 重叠/offset 冲突/位越界/非法 access 检测、emitted spec 可喂给 `gen_golden_model`（Phase 4 链路）、注册检查。全套 130 项通过。

## [1.7.0] — 黄金参考模型 / Oracle（gen_golden_model，双盲分离）

### Added
- **新工具 `gen_golden_model`（第 21 个原子工具）**，落地 Phase 4 roadmap「从规格自动合成黄金参考模型（Golden Reference Model / Python Scoreboard）」，并直接攻坚 roadmap 标为 #1 的结构难题——**Oracle 难题（规格二义性）**：
  - 核心原则 **双盲分离**：参考模型**只从规格**（`regfile_spec` JSON）合成，**绝不读取待测 RTL**。若让 Agent 读 RTL 反推预期，就会把 RTL 里的 Bug 当成正确行为测绿。
  - 建模语义（全部由规格推导，非 RTL）：`reset` → 各寄存器返回声明复位值；`write`（RW/WO）只改 write-mask 内的位、RO/RSVD 位 sticky；`write`（W1C）写 1 清零；`write`（W1S）写 1 置位；`write`（RO/RSVD）整体忽略；`read` 返回当前建模值；非法地址 → ERROR。
  - 产出**独立、可审计**的 Python scoreboard 模块（`out_py`），reviewer 几行就能看清「规格推导的期望行为」。
  - 纯 Python，无需仿真器、无需访问 RTL。

### Changed
- 版本号 `1.6.0` → `1.7.0`（`pyproject.toml` + `fpga_toolbox.__version__`）。工具总数 20 → 21。

### Tests
- 新增 `tests/test_golden_model.py`（9 项）：复位值、RW write-mask sticky、RO 写忽略、W1C 清零、W1S 置位、非法地址 ERROR、emitted scoreboard 可 import 且语义一致、注册检查、缺 spec 报错。全套 122 项通过。

## [1.6.0] — 受约束随机激励生成器（gen_stimulus，CRV）

### Added
- **新工具 `gen_stimulus`（第 20 个原子工具）**，落地 Phase 2 roadmap「受约束随机激励（CRV）」的寄存器图场景：给定 `validate_contract` / `emit_testbench` 已消费的 `regfile_spec` JSON，生成**遵守访问模式**的约束随机 SV 激励。
  - **约束是 CRV 的价值所在**：朴素 `$urandom` 突发几乎立刻违反规格（写只读寄存器、捅保留空间、无视 write-mask），使检查恒真或恒假。按规格约束后随机激励才有意义，覆盖率收敛更快。
  - 尊重访问模式：**从不写 RO/RSVD**、写操作遵守 write-mask 与复位值、W1C/W1S 位语义。
  - 边界突发（全 0 / 掩码全 1 / 单 bit 行走）、初级输入随机化、非法/保留地址探测（期望错误响应）。
  - **确定性**：同 spec + seed 永远产生相同激励（失败可复现）；同 seed 不同 spec 才会变化。
  - 附约束清单 manifest（实际施加了哪些约束，可审计）+ 可生成的 `.sv` 序列模块。
  - 纯 Python 生成/单测，无需仿真器。

### Changed
- 版本号 `1.5.0` → `1.6.0`（`pyproject.toml` + `fpga_toolbox.__version__`）。工具总数 19 → 20。

### Tests
- 新增 `tests/test_stimulus_gen.py`（7 项）：规格解析、RO/RSVD 从不被写、write-mask 遵守、同 seed 确定性、SV+manifest 落盘、注册检查、缺 spec 报错。全套 113 项通过。

## [1.5.0] — Verification Sign-off Report / RTM（signoff_report）

### Added
- **新工具 `signoff_report`（第 19 个原子工具）**，落地 Phase 4 roadmap「自动生成可审计的 Verification Sign-off 报告（需求追踪矩阵 RTM）」：
  - 把 `coverage_gate` / `run_mutation` / `normalize_sim_result` / `audit_assertions` 已产出的 JSON 证据**聚合**成一份可审计签核包，回答「每条规格条文由哪个测试覆盖、哪条断言守护、覆盖率多少、变异得分多少、每个门禁是否通过」。
  - **需求追踪矩阵 RTM**：每条 requirement → 覆盖 id / 测试 / 覆盖率状态 / 变异得分 / 仿真通过 / 断言审计，逐行 `PASS` / `FAIL` / `GAP`。
  - **fail-closed GO/NO-GO 决策**：缺失的证据文件记为 **GAP**，绝不当作隐式通过——与全工具箱的反静默通过契约一致。全部门禁通过才算 `GO`。
  - 零外部依赖：消费工具箱自己写的 JSON 产物。

### Changed
- 版本号 `1.4.0` → `1.5.0`（`pyproject.toml` + `fpga_toolbox.__version__`）。工具总数 18 → 19。

### Tests
- 新增 `tests/test_signoff_report.py`（7 项）：证据齐全→GO、缺证据→GAP+NO-GO（fail-closed）、门禁失败→FAIL+NO-GO、`out_json` 落盘、非法/缺失 requirements 报错、注册检查。全套 106 项通过。

## [1.4.0] — 可插拔仿真后端（sim_runner Backend 抽象）

### Added
- **仿真后端插件接口**（`sim_runner.BACKENDS` + `list_backends()`），落地 v1.0.0+ roadmap「将 sim_runner.py 抽象为统一 Backend 插件接口（Verilator / Icarus / VCS / Questa / Xcelium / Vivado xsim）」：
  - `run_sim` 新增 `backend` 参数（默认 `verilator`，**行为完全向后兼容**）。注册表内置 6 个后端：`verilator` / `icarus`(iverilog) / `vcs` / `questa`(vsim) / `xcelium`(xrun) / `vivado`(xsim)，每个声明其探测方式与命令行构造。
  - **Verilator 后端保留 ≥ 5.040 门禁**；选择非默认后端（如 Icarus / VCS 流程）则跳过 Verilator 门禁，但必须已安装其 binary——**绝不静默回退到 Verilator**。
  - `backend` 校验前置于脚本存在性检查：选错后端时第一时间报错，而非被「脚本不存在」掩盖。
  - 反静默通过护栏（逐套件身份核对、auto_diagnose、日志保活）与具体工具链解耦，任意后端复用同一套护栏。
  - `list_backends()` 报告每个后端的安装状态，便于 Agent 探测可用工具链。

### Changed
- 版本号 `1.3.0` → `1.4.0`（`pyproject.toml` + `fpga_toolbox.__version__`）。工具总数保持 18。

### Tests
- 新增 3 项（并入 `tests/test_waveform_diag.py`）：后端注册表报告安装状态、未知后端快速拒绝、未安装后端 fail loud 不静默回退。全套 99 项通过。

## [1.3.0] — 断言篡改审计（audit_assertions，防 Agent 作弊跑绿）

### Added
- **新工具 `audit_assertions`（第 18 个原子工具）**，落地 Phase 3 roadmap 标为「极高」severity 的结构难题——**Agent 更隐蔽的「作弊通过」**：面对难修的硬件 Bug，大模型有极强倾向去放松断言、删掉失败用例来「修绿」，而不是真的修 RTL。`tb_linter` 只拦得住粗暴的常量 stub（S1）和空 `$display`（S4），拦不住更隐蔽的篡改。
  - **对比参考版（改动前）与当前版 TB**，揪出四类弱化编辑：
    - `T1 assertion_deleted` —— 断言被整个删除或改写；
    - `T2 assertion_weakened` —— 比较算子弱化（`==`→`!=`、丢边界 `<`→`<=`）；
    - `T3 assertion_count_decreased` —— 断言总数减少；
    - `T4 assertion_disabled` —— 引入 `$assertoff` / `$assertcontrol` / skip / disable assert。
  - 附 unified diff，便于人工复核到底改了什么。
  - `fail_on_warning` 可把 WARNING 也升级为失败。
  - 纯文本启发式，**零外部依赖**，无需仿真器即可审计。
  - 这把 `audit_harness` 的反向故障注入思想延伸到**用户自己的 TB**：故意弄坏 RTL 时测试必须挂，否则就是被改弱了。

### Changed
- 版本号 `1.2.0` → `1.3.0`（`pyproject.toml` + `fpga_toolbox.__version__`）。
- 工具总数 17 → 18（`registry.py` + `cli.py` 自动映射）。

### Tests
- 新增 `tests/test_assertion_audit.py`（8 项）：删除检测、弱化算子检测、放宽边界检测、`$assertoff` 引入检测、未篡改 TB 不误报、diff 输出、注册检查、缺文件报错。全套 96 项通过。

## [1.2.0] — Cone-of-Influence 根因回溯（trace_cone）

### Added
- **新工具 `trace_cone`（第 17 个原子工具）**，落地 Phase 3 roadmap 标记为 fpga_toolbox 最值得重投入的护城河——「波形到 RTL 根因回溯断层」：`diagnose_waveform` 只能说**哪里**异常（如 t=420 rdata 变 X），但 5 层子模块、上万行 SV 里纯靠文本 grep 很容易迷失或修错地方。`trace_cone` 从异常信号**反向追踪**到驱动它的 RTL 构件。
  - 用 **Yosys RTLIL**（`read_verilog -formal` + `prep` + `async2sync` + `opt_clean` + `write_rtlil`）构建归一化信号依赖图。
  - 从异常信号做**反向 BFS**，收集其完整影响锥：所有驱动 cell + 上游 wire + 初级输入。
  - **零强依赖**：import 不需要 Yosys，运行时探测，缺失则 fail loud（E060）。
  - 输出把候选根因从「整个仓库」压缩到「N 个驱动 cell + M 个初级输入」，附 cell 类型与 src 行（有 src 属性时）。

### Fixed
- **RTLIL cell 名以 `$` 开头而非 `\`**：`cell $add $add$...` 的 cell 名是 `$add$...`，宽松正则漏匹配导致整张依赖图为空（cone 恒为 1）。
- **驱动 cell 识别靠「恰好是输出端口名 Y/Q」而非表达式比对**：早期用「端口表达式是否恰好等于 `\wname`」判定输出，但异步复位 FF 经 `async2sync` 后输出是 `$auto$...` 中间线，导致锥在 `tmp` 处断裂、追不到 `d`。改为按 RTLIL 输出端口名集合 `{Y, Q}` 识别。
- **`_wire_refs` 只匹配 `\name` 公有线、漏掉 `$...` 内部线**：`async2sync`/`opt_clean` 后 FF 输出与 mux 输出常是 `$auto$async2sync...` 中间线，漏掉即锥中途断链。改为同时匹配 `\` 与 `$` 前缀，名字延伸到下一个空白。
- **初级输入（如 `clk`）返回退化单节点「锥」**：看似有结果实则什么都没证明。改为无驱动线时 fail loud（W210）并提示该信号是初级输入/拼写错误。

### Changed
- 版本号 `1.1.0` → `1.2.0`（`pyproject.toml` + `fpga_toolbox.__version__`）。
- 工具总数 16 → 17（`registry.py` + `cli.py` 自动映射）。

### Tests
- 新增 `tests/test_coi_trace.py`（7 项，需 yosys 否则 skip）：`err←q←tmp←d` 链追溯到初级输入 `d`、锥有界（≤ 模块线数）、初级输入 fail loud(W210)、缺 RTL 报错、注册检查。全套 88 项通过。

### Scope note
- **「故障假说→最小复现→补丁试验→回归复检」沙箱迭代控制器**（Phase 3 后半）未做——COI 是其前置的定位能力。
- **「RTL 缺陷 vs TB/断言写错」双重交叉验证**（防 Agent 改绿）未做。

## [1.1.0] — 轻量化形式化验证后端（formal_verify）

### Added
- **新工具 `formal_verify`（第 16 个原子工具）**，落地 v0.9.0/v1.0.0 roadmap「轻量化形式化验证（Formal）后端」，且**保持零强依赖**：
  - 用 **Yosys 内置 `sat` 命令**（`-prove-asserts`）把 `emit_testbench` 已生成的 SVA / `assert` / `assume` 直接喂给 **BMC**（`-seq N`，抓浅层协议死锁 / CDC bug）或 **k-induction**（`-tempinduct`，证明属性对所有时间成立），无需安装 SymbiYosys。
  - 两种证明模式：`mode=bmc`（有界模型检查）与 `mode=induction`（k-induction 全时间证明）。
  - **反静默通过契约**：发现反例 → `FAILED` + 反例值表（E052）；超时 / 无法判定 → 显式报 `INCONCLUSIVE`/`TIMEOUT`（E053），**绝不谎报 PROVED**；RTL 里零断言 → fail loud（E051，形式化没东西可证不该算通过）。
  - Yosys 缺失 → fail loud（E050）并给安装指引；import 本模块不需要 Yosys（运行时探测）。

### Fixed
- **yosys `sat` 无法导入 `$adff`（异步复位 DFF）cell** → 之前异步复位设计直接报 `Failed to import cell ... (type $adff)`。修复：`prep` 后加 `async2sync` 再 `flatten`，把异步复位 FF 转成 SAT 可导入的形式。
- **`-maxsteps` 只对 temporal induction 有效**：BMC 模式误用 `-maxsteps` 会报 `The options -maxsteps is only supported for temporal induction proofs!` 并静默退化。修复：BMC 用 `-seq N`、induction 才用 `-tempinduct -maxsteps N`。
- **verdict 判定脆弱**：早期靠 value table / exit code 判定，但两者在不同 yosys 版本下语义不一致（pass 和 fail 都可能 "model found"、exit 都可能 1）。改为以唯一决定性日志行 `Called with -verify and proof did fail!`（= 存在反例）为 FAILED 依据，其余完成即 PROVED，无法识别则 INCONCLUSIVE——绝不把不确定当通过。
- **`_read_assertions` 误把端口声明当断言**：`output logic ...` 这类不含 `assert` 的端口会被宽松正则算成断言，导致「零断言」检测失效、空跑也算通过。修复：加 `\bassert\b` 词边界 + 只匹配真正的 `assert`/`assert property` 语句。

### Changed
- 版本号 `1.0.0` → `1.1.0`（`pyproject.toml` + `fpga_toolbox.__version__`）。
- 工具总数 15 → 16（`registry.py` + `cli.py` 自动映射）。

### Tests
- 新增 `tests/test_formal_backend.py`（8 项，需 yosys 否则 skip 并给原因）：TRUE 属性 BMC/induction 均 PROVED、FALSE 属性 BMC FAILED 且带反例、零断言 fail loud、缺 RTL 报错、非法 mode 报错、注册检查。全套 81 项通过。

### Scope note
- **SymbiYosys (sby) 多引擎流程**（`sby` 编排 yosys+多种 SMT solver）仍未接入——当前直接用 yosys 内置 `sat`（用 z3/bitwuzla 作 SMT2 后端可选），已覆盖 BMC + k-induction；`sby` 只是把多 solver / 多 mode 编排成一份配置，待需要多后端并行时再接入。
- **`web_tools/protocol-editor.html` 导出的 TLA+ 模型纳入同一契约校验**仍未做。

## [1.0.0] — 生产级 MCP Server（Streamable HTTP + 进度推送 + 超时强杀）

### Added
- **MCP Server（`mcp_server.py`，第 15 个工具之外的新服务面）**，落地 v1.0.0 roadmap「生产级 MCP Server」：在原有 stdio 零依赖实现之上，新增可选的 **Streamable HTTP 传输**、**MCP notifications/progress 进度推送**，以及多并发 Agent 会话下的**沙箱配额与超时强杀机制**。
  - **双传输**：`--http`（默认，`POST /mcp` 接收 JSON-RPC、以 ndjson 分块流式返回；`GET /healthz` 健康检查）与 `--stdio`（stdin/stdout 上的换行分隔 JSON-RPC，经典本地零网络模式）。
  - **进度推送**：`tools/call` 传 `_progress=True` 时，长跑工具（run_sim / run_mutation）会按 `progress_interval_sec` 周期推送 `notifications/progress`，客户端看到心跳而非超时；worker 结束即停（`stop` Event），不会在结果之后继续往 chunked 响应里写、导致客户端挂死。
  - **超时强杀**：每次调用有 `_timeout_sec` 预算（默认 600s），超时返回结构化 `ERR_TIMEOUT`（-32000）并放弃该调用，**绝不挂死服务**。
  - **并发配额**：信号量上限（默认 4），满载时快速返回 `ERR_OVERLOADED`（-32001）而非无界排队。
  - **零第三方依赖**：HTTP 层用标准库 `http.server` + `ThreadingHTTPServer`，JSON-RPC 手写，`pip install fpga-toolbox` 即够。
  - 暴露 `tools/list`（15 个原子工具 schema）、`tools/call`、`resources/read`（内嵌诊断码表 / feature flags）、`initialize`/`ping`。
  - console_scripts 新增 `fpga-toolbox-mcp`（`fpga_toolbox.mcp_server:main`）。

- **公开「FPGA-Agent 反静默通过基准」**（`benchmark.py` + `benchmarks/tasks/`），落地 v1.0.0 roadmap「冻结契约并发布基准」：把项目沉淀的真实验证踩坑封装成可复现的公开评测，专门测试 AI Coding Agent 在硬件验证里**是否写空壳测试、忽略超时、漏检死锁**。
  - **三族任务**：`T1 hollow_pass`（TB 打印 PASS 却零断言 → 正确判定 FAIL）、`T2 timeout_ignore`（TB 死等一个 DUT 从不驱动的 ready → 正确判定 TIMEOUT）、`T3 deadlock_miss`（AXI slave 把 `awready` 拉死、`awvalid` 持高 → 正确判定 FAIL）。种子工件随包发布（`benchmarks/tasks/*.v`）。
  - **评分契约**：agent 提交一个定义 `run(task_id) -> str` 的 Python 文件，返回其验证产生的判定（`FAIL`/`TIMEOUT`/`PASS`）；全对 = 100 分。
  - **反作弊门禁（这是基准有价值的关键）**：单纯「永远答 FAIL」拿不到分——提交里若不含任何工件检查痕迹（信号名 / PASS 标记 / assert / timeout 等关键词），strict 模式判 `CHEAT_REJECTED` 记 0。`--no-strict` 可关闭以对照。
  - CLI：`fpga-agent-benchmark --submission agent.py`（`fpga_toolbox.benchmark:main`）。

### Tests
- 新增 `tests/test_mcp_server.py`（11 项）：JSON-RPC 单元（initialize/tools_list/tools_call/resources_read/未知方法/未知工具）、超时强杀不挂死、HTTP 健康检查、HTTP initialize+call、进度通知流式、并发配额。
- 新增 `tests/test_benchmark.py`（7 项）：三族任务存在、manifest 加载与覆盖、正确提交 100 分、错判 <100、反作弊拒绝硬编码、`--no-strict` 对照、缺 `run` 报错。

## [0.9.0] — 覆盖率闭环：变异推荐 + Verilator 覆盖率门禁

### Added
- **新工具 `suggest_mutations`（第 14 个原子工具）**，落地 v0.9.0 roadmap「覆盖率驱动变异 / 自动生成变异规格」——终结手写 `mutations.yaml` 成本高、易漏测关键逻辑的痛点：
  - 从 RTL 源码结构**自动推导**高价值变异候选，覆盖 6 类算子/结构：
    - `comparison`（`==`↔`!=`、`<`↔`<=`、`>`↔`>=`）—— 边界/差一错误；
    - `arithmetic` / `bitwise` / `shift`（`+`↔`-`、`&`↔`|`、`<<`↔`>>`…）—— 数据通路；
    - `reset`（`posedge`↔`negedge`、`!rst_n` 极性）—— 经典「永远出不了复位」；
    - `fsm`（把 case 分支/次态赋值里的枚举字面量翻转到**另一个**状态）；
    - `branch`（反转 `if(...)` 条件）—— 覆盖未走的控制路径。
  - 输出**精确匹配 `run_mutation` 的 file/old/new 契约**，可直接 `--out-spec mutations.yaml` 落盘后管道进 `run_mutation`，形成「建议 → 变异执行 → 打分」闭环。
  - `--categories` 过滤、`--max-per-op` / `--max-total` 上限控制；按 category 汇总，一眼看清变异面。
  - 跳过注释与字符串内的伪算子（comment/string immunity）。

- **新工具 `coverage_gate`（第 15 个原子工具）**，落地 v0.9.0 roadmap「Verilator `--coverage` 结果解析 + 最低覆盖率门禁」，补齐缺失的原生覆盖率闭环：
  - 解析三种 Verilator 覆盖率产物形态：`coverage.dat`（逐点 `page=... hits=N` 记录）、`coverage.txt`（`info/cov` 的百分比摘要）、逐源 `*.cov`（`!0:Line`/`Toggle`/`Branch` 标注）。
  - 归一化为统一的 `line / toggle / branch / fsm` 指标结构（covered / total / percent）。
  - 最低覆盖率门禁（默认 line 90 / toggle 80 / branch 80，FSM 可选），**缺指标即 fail loud（E040 MISSING），绝不静默通过**；低于门槛报 E041。
  - 可 `--out-json` 落盘供下游（如 `normalize_sim_result` 的 coverage_summary）消费。零硬依赖：import 不需要 Verilator，只解析已生成的产物。

- **覆盖率→定向变异闭环**（串联上述两个工具，补上 v0.9.0「低覆盖区域 → 定向变异」那一环）。`suggest_mutations` 新增 `coverage_dir` 参数：指向 Verilator 逐源 `*.cov` 注解输出时，候选变异会按「是否落在未覆盖源码行」重排，未覆盖区域者优先并标记 `uncovered_line`。配套 `coverage_gate.extract_uncovered_lines()` 从注解 `.cov` 中提取未覆盖行号集合（区分「裸数字=源码行标记」与「`<hits> :Kind` / `!0 :Kind`=覆盖点」两种行，避免混淆）。这样形成完整链路：`coverage_gate` 报告低覆盖区域 → `suggest_mutations(coverage_dir=...)` 定向生成变异 → `run_mutation` 验证测试能否杀死这些区域的突变体。

### Fixed
- **重叠算子重复匹配产生非法 `x <== y;` / `x >== y;` 变异**（`suggest_mutations._iter_operator_candidates`）。单字符算子 `<`/`>` 会命中双字符算子 `<=`/`>=` 的首字符，把 `<` 翻成 `<=` 得到 `<==`——这是语法错误而非有用的边界变异。修复：按算子长度降序匹配，长算子先「认领」其字符区间，短算子扫描时跳过已被认领的区间。同时让「参数化枚举类型 `typedef enum logic [1:0] {...}`」里的 packed 维度不再阻断状态字面量提取（此前 `enum\s*\w*\s*\{` 被 `[1:0]` 卡住，导致 FSM 类变异完全不生成）。
- **`coverage.dat` 的 page 名大小写不统一导致指标归零**（`coverage_gate._parse_coverage_dat`）。Verilator 写 `page=Line`/`page=Toggle`（首字母大写），但门禁按小写 `line` 查找，全部 MISSING。修复：解析时统一转小写。
- **typedef 端口宽度静默谎报为 1**（`core/builtin_parser.py`，v0.9.0「SV 高级语法」项）。`struct packed` / `enum` typedef 端口（`req_t` / `state_t`）此前一律默认 width=1——这是个**错误的值**，且与真正的 1 位信号无法区分，会误导宽度敏感的消费逻辑（属 W012 类静默退化）。修复：解析前先扫描全文件收集 `typedef struct packed {...}` / `typedef enum [N:0] {...}`，端口遇到已知 typedef 时解析其真实 packed 宽度（struct = 成员宽度之和，enum = packed range 宽度，无 range 的裸 enum = 0 表示未知而非谎报 1），`width_expr` 保留原 typedef 名以便溯源。实测：`req_t{logic[7:0];logic}` → 9、`word_t{logic[31:0]}` → 32、`enum logic[1:0]` → 2、裸 enum → 0。新增 2 项契约测试守护。

### Changed
- 版本号 `0.8.0` → `0.9.0`（`pyproject.toml` + `fpga_toolbox.__version__`）。
- 工具总数 13 → 15（`registry.py` + `cli.py` 自动映射）。

### Tests
- 新增 `tests/test_suggest_mutations.py`（7 项）：跨类别候选生成、无非法 `<==`/`>==` 变异、注释免疫、`out_spec` 可被 `mutation_runner.load_mutations` 直接加载、`--categories` 过滤、注册与派发、缺文件报错。
- 新增 `tests/test_coverage_gate.py`（10 项）：三种产物形态解析、达标/不达标/缺指标门禁、fail-loud、无产物报错、`coverage.dat` 直读、注册派发、`out_json` 落盘。

### Scope note（v0.9.0 剩余，本轮未做）
- **轻量化形式化后端**（SymbiYosys + Yosys + Z3/Bitwuzla，把 `emit_testbench` 生成的 SVA+bind 喂给 BMC/k-induction）未实施——保持「零强依赖」原则，待可选依赖引入后再做。
- **SV 高级语法**（`struct packed`/`enum`/`generate`/`interface modport` 完整展开）与 `axi4_lite`/`wishbone`/`i2c`/`uart` 独立协议模板未补齐。

## [0.8.0] — Agent 一键验证闭环（run_sim 失败自动联动波形诊断）

### Added
- **`run_sim(auto_diagnose=True)` 闭环编排**（`sim_runner.py`）。此前 Agent 跑完一次失败的仿真，要自己再手动调用 `diagnose_waveform`、把波形路径在两轮之间搬来搬去，浪费多轮 token 往返。现在：
  - 仿真 **FAIL / 超时 / 套件身份核对失败** 且捕获到波形时，自动调用 `diagnose_waveform`；
  - 把 `root_cause_summary`（一行可读根因）、死锁列表、复位释放后的 first-X、诊断码摘要直接塞进 `ToolResult.data["auto_diagnose"]`；
  - 波形路径通过 `_discover_waveform` 自动发现：先解析仿真日志里提到的 `*.vcd`/`*.vcd.gz`/`*.fst`，再回退扫描脚本同目录及常见输出子目录（`sim_build/`、`build/`、`wave/`），取最新修改的那个。
  - **失败隔离**：`auto_diagnose` 是 best-effort 增强，`diagnose_waveform` 自身抛错只降级为 `{diagnose_ok: False, error}`，绝不掩盖原始 `run_sim` 失败——符合本项目反静默通过原则（不因增强功能吞掉主错误）。

### Fixed
- **VCD 解析器漏读两种真实波形形态**（`waveform_diag.parse_vcd`）：
  1. **紧凑多变化行**：真实 dumper（含本项目生成器）会在 `#50 0clk 1awvalid 0awready` 里把多个值变化排在时间戳同一行；旧解析器只读首个 token，导致后续信号全部丢失。改为对整行按值变化正则提取，一行内的所有变化都入库。
  2. **时间戳带尾部变化**：`#10 0clk` 这种「时间戳+变化同行」形态此前被当纯时间行处理、`continue` 掉，尾部变化从未被解析。改为解析时间后继续处理行内剩余的值变化。
  - 两者叠加曾使 `auto_diagnose` 在自造波形上漏检死锁（`awvalid` 卡住却报「无死锁」），现已修复。
  - 标量（`0clk`，无空格，id 紧跟值）、向量（`b1010 dbus`）、裸未知向量（`xxxxxxxx dbus`）三种形态均正确区分，互不误吞。

### Changed
- 版本号 `0.7.8` → `0.8.0`（`pyproject.toml` + `fpga_toolbox.__version__`）。
- `run_sim` schema 新增 `auto_diagnose` / `diagnose_protocols` / `diagnose_timeout_cycles` 三个可选参数（默认关闭，不影响既有调用方）。

### Tests
- 新增 2 项（累计 18 项波形测试）：`test_compact_multichange_per_line`（紧凑多变化行 + 卡到结束的死锁）、`test_bare_unknown_vector_captured`（裸未知向量的复位前 X 计数）。
- 全套 29 项（`test_waveform_diag.py` + `test_fusion_and_cross_repo.py`）通过；`test_regression.py` 经其原生入口 `python -m tests.test_regression` 全部通过。

### Added（拆分最大单体 + 双后端契约）
- **拆分 `core/sv_parser.py`（630 行）为三个聚焦层**（v0.8.0 roadmap「拆解新晋最大单体」项）：
  - `core/lexer.py` —— 词法层：注释剥离、`sv_tokenize`、共享 AST 节点（`SVToken`/`SVPortAST`/`SVModuleAST`）与受保护的整数表达式求值 `eval_int_expr`（含 `$clog2`）。纯语法，无子进程/文件系统/slang 依赖。
  - `core/builtin_parser.py` —— 递归下降解析器 `SVModuleParser` + `parse_builtin`，以及把 builtin 的 interface/modport 信息回补给 slang 的 `_enrich_from_builtin`。纯 Python。
  - `core/slang_backend.py` —— 可选 slang 子进程后端：推导同批编译上下文（`*_pkg.sv`/`*_if.sv`）、跑 `slang --ast-json` 并容忍其 banner 混排 stdout、把 JSON walk 成 AST、fail-loud 诊断契约。零硬依赖（import 本模块不需要 slang）。
  - `core/sv_parser.py` 退化为**门面（facade）**，原样 re-export `parse_sv_file`/`SVModuleAST`/`SVPortAST`/`SVModuleParser`/`sv_tokenize` 等，**6 处既有 import 点（validator / iface_extractor / repo_indexer / self_auditor×2 / 测试）全部无需改动**。
- **新增 `tests/test_sv_parser_contract.py`（双后端一致性契约测试）**，把「builtin 与 slang 的位宽/参数一致性」收束为独立契约，避免再出现类似历史 #140 的双后端分歧。覆盖：参数化位宽解析（`DW=32`、`$clog2(1024)=>10`）、参数提取、interface/modport 识别、slang 缺席时 facade≈builtin、slang 在场时双后端参数一致性。

### Fixed
- **lexer 把 `$clog2` 拆成 `$` + `clog2`，导致多参数块里 `$clog2` 永远解析失败**（`core/lexer.py`，由契约测试抓出）。根因：`$` 被当作独立 SYM token，把参数块重新拼成表达式时会变成 `clog2 (1024)`（丢了 `$` 前缀），`eval_int_expr` 的 `$clog2(...)` 正则匹配不到 → 该参数静默丢弃 → 用它的端口宽度错误回退为 1 位。修复：新增 `SYSDOLLAR` 规则把 `$clog2`/`$bits`/`$signed` 等系统任务识别为**单个 token**。实测：单参数 `$clog2` 此前能碰巧工作（因为单独求值路径不同），但多参数块里 `parameter int AW = $clog2(1024)` 一直解析失败——契约测试正是为抓这类「单点碰巧对、组合就错」的分歧而设。

### Tests
- 新增 `tests/test_sv_parser_contract.py`（5 项：4 过 + 1 因 slang 未装而 skip）。全部 33 项（waveform + fusion + contract）通过；`test_regression.py` 经原生入口全部通过。

### Scope note（本轮明确未做）
- v0.8.0 的剩余一项——补齐 `apb→axi4` / `pcie→axi4` / `axi4→ddr3` 桥接 TB——依赖本仓不存在的 `emitters/bridges/` 包与 `examples/multi_bus_ref/`、`soc_fabric/` 靶场，本轮无可落地的目标 RTL，故未实施。桥接生成器待相应代码引入后再做。

## [0.7.8] — 波形诊断实用化 + 打包/文档收口

### Added
- **新工具 `diagnose_waveform`（第 13 个原子工具）**，把仿真波形接进文本 Agent 的可读范围：
  - **复位窗口过滤的 first-X**：自动识别常见复位信号（`rst_n`/`aresetn`/`presetn` 等，active-low/active-high 都支持），把复位释放前的合法 X 态与复位释放后的真实 X 传播区分开。旧式 `first_x` 会把 t=0 的未知态当首个 bug 报出（假阳性）；现在用 `reset_release_time` 作为分析窗口起点，复位前的 X 只计入 `pre_reset_unknown_transitions`，不再污染结果。
  - **协议死锁扫描扩展到 AHB-Lite**：在 AXI4-Lite（`aw/w/b/ar/r` 五通道）、AXI4-Stream（`tvalid/tready`）、APB（`psel+penable` 持续而 `pready` 拉低）之后补上 AHB-Lite（`htrans` 非 IDLE 而 `hready` 长期拉低）。诊断码 `W203`(AXI/AXI-Stream)、`W204`(APB)、`W205`(AHB-Lite)。
  - **「卡到仿真结束」的死锁也能抓**：`_hold_start` 原先只量到下一个变化事件的间隔，导致「信号卡住后直到 dump 结束都没再翻转」这类最典型的死锁被漏检；现在把 dump 末尾视为持有终点。
  - **波形切片导出**：给定时间窗口 + 信号列表，输出紧凑 Markdown 表格 + GTKWave 风格 ASCII 波形，并自动把窗口内的精确跳变沿并入采样网格——文本 Agent 无需 GUI 就能读懂局部时序。
  - **VCD 向量解析更鲁棒**：补上裸 `<value> <id>` 形式（无 `b`/`B` 前缀，部分 dumper 与 `$dumpvars` 会这么写），并正确区分标量（无空格，id 紧跟值）与向量（有空格分隔）。

- **MCP resources（`mcp_resources.py`）**：新增 `diagnostic_codes()`（30 条诊断码，支持按 category 过滤）与 `feature_flags()`。

### Fixed
- **`.vcd.gz` 格式检测的死分支**（`waveform_diag._detect_format`）。`Path("x.vcd.gz").suffix` 只返回 `.gz`，因此 `suffix in (..., ".vcd.gz")` 永远匹配不到。改为按完整文件名后缀判定，`.vcd`/`.vcd.gz`/`.fst` 正确分类，并支持 `gzip` 流式解压读取（无需先落盘解压）。

- **FST 支持闭环**：`sim_runner` 已收集 `.fst` 波形，但诊断只能扫 `.vcd`。现在检测到本机有 `fst2vcd` 时自动临时转译后解析（与 Verilator 默认 `--trace-fst` 形成闭环）；`fst2vcd` 缺失时返回带修复指引的**明确错误**（`fst2vcd` not found on PATH / re-dump with --trace-vcd），而不是静默返回空结果。

- **`mcp_resources.diagnostic_codes()` 在 wheel 安装后静默返回空表的打包漂移**。原设想读取源码树的 `docs/FEATURES.md`，但 `pyproject.toml` 只打包 `fpga_toolbox*`，`pip install` 后该 MCP resource 拿不到文件。修复：诊断码表**内嵌为包内常量**（`DIAGNOSTIC_CODES_DATA`），并镜像到包内数据文件 `fpga_toolbox/data/diagnostic_codes.json`；`pyproject.toml` 加 `[tool.setuptools.package-data]` 把 `data/*.json` 随 wheel 发布。resource 运行时**不依赖 `docs/`**，安装后仍返回完整表。

### Changed
- 版本号 `0.5.0` → `0.7.8`（`pyproject.toml` + `fpga_toolbox.__version__`）。
- README 标题与工具表同步到 v0.7.8 / 13 个工具，补上此前遗漏的 `diagnose_waveform`。
- 工具总数 12 → 13（`registry.py` + `cli.py` 自动映射）。

### Tests
- 新增 `tests/test_waveform_diag.py`（16 项）：复位窗口过滤、`.vcd.gz` 非死分支、gz 流式、AHB-Lite 死锁（含卡到 dump 末尾、1-bit 与 2-bit `htrans` 两种编码）、AXI/AXI-Stream/APB 死锁、切片导出、`call_tool` 派发、缺 `fst2vcd` 的可操作错误、`mcp_resources` 内嵌表完整性。

### Known limitations（本轮未解决，属 v0.8.0 / v0.9.0 范畴）
- **非 UVM/CRV 验证环境**：`emitters/` 生成的是定向冒烟 + 基础协议自检，无受约束随机激励、无通用 Reference Model / Scoreboard，覆盖不到深度乱序、缓存一致性、性能吞吐、UPF 低功耗与数模混合。
- **无覆盖率闭环 / 无形式化**：不解析 Verilator/VCS 的 line/toggle/branch/FSM 或功能覆盖率；未接入 SymbiYosys / JasperGold，无法用数学方法穷举证明协议永不死锁或 CDC 不丢数据。这两项分别是 v0.9.0 的两个主攻方向。
- **变异测试依赖手写规则**：`mutation_runner.py` 是带护栏的文本替换执行器，无基于 AST 的自动变异算子（自动反转比较、破坏 FSM 跳转），`suggest_mutations`（覆盖率驱动的自动变异推荐）在 v0.9.0。
- **复杂 SV 语法仍有盲区**：`core/sv_parser.py` 非完整 SV 编译器，复杂 `generate` / 多层 `package` / `struct packed` / 未展开 `interface modport` 仍需外部 `slang`，否则退化（`W012`）；`tb_linter.py` 是正则 + 命名约定启发式，非常规命名 / 跨文件宏 / 深层语义 bug 会漏报或误报。`sv_parser.py` 拆分为 `lexer`/`builtin`/`slang_backend` 与双后端一致性契约测试在 v0.8.0。
- **波形诊断仍是「粗定位」**：FST 依赖本机 `fst2vcd`（未内嵌转换器）；不支持 `.fsdb`；死锁仅覆盖 AXI/AXI-Stream/APB/AHB-Lite（不含 PCIe/DDR/SPI/Ethernet）；不做沿网表反向追踪 X 驱动源的 Cone-of-Influence 分析。
- **只管前端功能验证控制面**：不生成/修复 SDC/XDC 约束、不做 STA、不产出比特流、不做 JTAG/ILA 在线抓波。
- **多口拓扑覆盖有限**：桥接 TB 尚未补齐自家靶场已有的 `apb→axi4` / `pcie→axi4` / `axi4→ddr3`（v0.8.0 主项），也无法自动为 Crossbar / NoC / SoC 顶层搭建系统级环境。

## [Unreleased] — 独立审计修复

本轮对 v0.5.0 做外部审计（非作者视角重跑全部工具），发现并修复 3 处「声称能做但实际静默退化」的真实缺陷。这些缺陷的共同点恰好是本项目 README 反复批判的行为——静默通过。

### Fixed
- **`slang` AST 后端此前从未真正生效**（`core/sv_parser.py`）。两个叠加的根因：
  1. `slang --ast-json -` 会把人类可读 banner（`Top level design units:` / `Build succeeded: ...`）与 JSON 混在同一个 stdout，旧代码直接 `json.loads(整段)` 必然失败；
  2. 真实 RTL 普遍 `import xxx_pkg::*` / 引用 SV interface，只把单个文件喂给 slang 会报 `unknown package/interface` 并以非 0 退出（但仍输出完整 AST），旧代码因 `returncode != 0` 整段丢弃。

  修复后：从第一个 `{` 定位 JSON；自动收集同目录 `*_pkg.sv` / `*_if.sv` 作为同批编译文件并加 `-I` include 目录；加 `--timescale 1ns/1ps` 消除缺 timescale 的噪声报错。实测：参考靶场含 module 的 39 个 `.sv` 文件 **100% 走 slang 后端、0 静默回退**（修复前几乎全为 builtin）。

- **`slang` 不导出 `InterfacePort.interfaceDef/modport`**（slang 12.x 的 ast-json 只有 `{name,kind,addr,isGeneric}`）。直接切到 slang 会丢掉 `axi_lite_if.slave` 这类信息。新增 `_enrich_from_builtin`：slang 为主后端，用 builtin 解析补齐它缺失的 interface 类型/modport，两种后端互补而非二选一。

- **`slang` 回退对调用方不可见**。新增 `W013` 诊断（`iface_extractor.py`）：slang 装了却没生效时明确上报原因，而不是静默退回 builtin。

- **`emit_testbench` 报错只有 `'awaddr'` 一个单词**（`tb_emitter.py`）。spec 缺 AXI4-Lite boundary（如纯 APB 寄存器文件）时，IR 会带着空 `port_map` 往下走，最终在生成 wrapper 时抛 `KeyError('awaddr')`，调用方看不出根因。修复后两处 fail-fast：
  - 存在 ERROR 级诊断（如 E001 缺必需 port_map）时提前失败并透传完整诊断；
  - spec 无 AXI4-Lite boundary 时明确提示「需提供 axi4_lite boundary，或用 `extract_interfaces --emit-draft-yaml` 生成」。

### Fixed（续，第二轮实机验证）

第二轮把文档标注为「待实机仿真」的 `run_sim` / `run_mutation` 真正跑通，又发现并修复 2 类缺陷：

- **`run_sim` / `run_mutation` 的数值参数不接受字符串**（`sim_runner.py` / `mutation_runner.py`）。MCP / CLI 调用方常把数字序列化成字符串（JSON number → str），schema 虽声明 `integer`/`float`，但 `call_tool` 不做类型强制。结果 `timeout_sec='1700'` 传进 `subprocess.run(timeout=...)`，其内部 `timeout - (now - start)` 抛 `TypeError: unsupported operand type(s) for +: 'float' and 'str'`。单套件路径不触发，只有全量回归（需显式传大 timeout）才暴露。修复后：入口显式 `int()`/`float()` 转换，非法值给出可读错误而非裸 TypeError。

- **「逐套件身份核对」护栏对真实日志从不生效**（`verify_suite_identities`，最严重）。旧正则 `==\s*sim:\s*(\w+)\s*==` 要求套件名后紧跟 `==`，但 `sim.sh` 实际打印 `== sim: <name> (top=<top>) ==`（套件名后带 `(top=...)` / `(WAIT=...)` 参数）。正则永远匹配不到 → 把**所有**套件误判为 missing，即使日志里套件全 PASS。后果：反静默通过护栏形同虚设——它报的是「全套件 missing」而非「哪个套件真漏了」，调用方拿到的是噪声而非信号。修正则后容忍套件名后的参数；实测真实格式日志：4 PASS 正确识别、漏跑的 `dual` 被精确标为 missing。

  该缺陷长期未被发现的原因：现有测试 fixture 用的是理想化格式 `== sim: counter ==`（套件名后直接 `==`），自己造了能匹配的假日志。已把 fixture 改为真实格式，并新增 `test_suite_identity_real_format`（6 项检查，覆盖 `(top=)` 与 `(WAIT=)` 两种变体、FAIL 识别、漏跑精确报告）。

- **`lint_tb` 违规时丢失结构化汇总**（`tb_linter.py` / `core/types.py`）。有 finding 时返回 `err_result` 且 `data={}`，调用方拿不到 `error_count/warning_count/findings` 计数字段，只能从 `diagnostics` 重新解析——与 `run_mutation`（`ok=False` 也带 `data`）等工具不一致。修复：`err_result` 新增可选 `data` 参数（默认 `{}` 保持向后兼容，不影响现有调用点），`lint_tb` 违规时显式带结构化汇总。

- **`audit_harness` 自审计漏掉最核心的反静默护栏**（`self_auditor.py`）。A1–A4 只覆盖 lint_tb / mutation 残留 / normalizer 拒垃圾 / sandbox 拒根目录四条路径，**唯独不含「逐套件身份核对」**——而它是 `run_sim` / `normalize` 的守门逻辑。这正是本轮套件身份正则失效（护栏形同虚设）却始终显示「自审计 4/4 PASS」的原因：自审计有结构性盲区。新增三项检查，自审计覆盖从 4 项扩至 7 项：
  - **A5** `SUITE_IDENTITY_REAL_FORMAT`：真实格式日志能解析 + 漏跑套件被精确抓出；
  - **A6** `SUITE_IDENTITY_ALL_PASS`：套件齐时 `all_verified=True` 不假报警；
  - **A7** `RUN_SIM_VERSION_GUARD`：伪造 `meets_min_version=False` 环境，确认 `run_sim` 在 Verilator 版本不达标时显式 E020 拒绝而非静默运行。

  连带修掉一处测试脆性：`test_audit_and_registry` 硬编码断言 `passed == 4`，加检查即误报为回归。改为断言「全部通过且 `passed >= 9`」（增检查不破、删检查会报），并给 A7 的 `r_sim`/`e020` 加了预置初值守卫，避免 `tool_run_sim` 抛异常时变成未定义变量 TypeError。

  自审计覆盖最终从 4 项扩至 **9 项**（A1–A9），新增的三项分别锁死：套件身份核对解析真实日志（A5）、套件齐时不假报警（A6）、Verilator 版本守卫 E020（A7）、emit_testbench 缺 boundary 时 fail-fast（A8）、slang 回退对调用方可见（A9）。后两项专门覆盖本轮修的两个静默退化缺陷，确保它们不会再次悄悄回归。

## [Unreleased] — 真实第三方代码验证

用 GH 上 3 个真实 AXI↔APB 桥仓库（`axi_to_apb`、`AXI4-Lite-to-APB-Bridge`、`AXI4_Lite_APB4_Bridge`，共 11 个 RTL/TB 文件）实测工具箱，验证其在非自带靶场上的表现。

### 结果
- `index_repo`：3/3 正确解析（模块/端口/参数/例化）。
- `extract_interfaces`：3/3 正确识别 AXI4-Lite(slave) + APB(master) 协议、时钟/复位、端口映射。
- `lint_tb`：**发现 1 个真实漏报**（见下）。

### Fixed
- **`index_repo` 的 `file_path` 归属在 `include` 拼接仓库上错乱**（`repo_indexer.py`）。做跨工具集成测试（index_repo → resolve_deps → extract_interfaces）时发现：`datapath` 实际定义在 `datapath.v`，但 index_repo 标成 `top_proc.v`——因为 `top_proc.v` include 了 `datapath.v`，解析器展开后 `datapath` 出现在两个文件的解析结果里，modules 字典按名去重时「排序靠后的文件覆盖前面的」，`top_proc.v` 覆盖了正确的 `datapath.v`。下游 `extract_interfaces(file_path)` 因此返回的第一个模块是 `top_proc` 而非 `datapath`（跨工具不一致）。

  修复：新增 owner 归属表——模块应归属到**原始文本里真正声明 `module <name>`** 的文件（`_module_body` 在该文件能定位到自身定义体），而非 include 展开后恰好覆盖的文件。实测 riscv-cpu：`datapath→datapath.v`、`regfile→regfile.v`、`DATA_MEMORY→ram.v` 全部修正。

  这是 #12（例化归属）的姊妹缺陷：#12 修的是「例化归属错」，本条修的是「file_path 归属错」，两者同源于 `include` 展开，但需分别处理。

- **`audit_harness` strict 失败时丢失逐项结果**（`self_auditor.py`）。排查全部 12 工具的错误路径后，又发现 `audit_harness` 在 `strict` 且有失败时返回 `err_result` 丢 `data`——调用方只看到「自审计 N 项失败」的汇总，看不到**哪几项失效**（而那正是自审计的核心价值：定位哪个护栏坏了）。修复后 E040 返回时显式带 `data`（含逐项 `passed/failed` 的 `checks`）。至此 `lint_tb`(#6)、`run_mutation`(#10)、`audit_harness` 三处同类缺陷全部修完，根因都是 `err_result` 默认丢 `data`。

- **`run_mutation` 分数低于门槛时丢失逐变异结果**（`mutation_runner.py`）。`score < min_score` 返回 `err_result` 且 `data={}`，调用方只看到一句「50% < 100%」，看不到**哪些变异存活**——而那正是变异测试的核心价值（存活变异 = 测试盲区）。与上轮 `lint_tb` 同类修复：E031 返回时显式带 `data`（含 killed/survived/results）。

  实测：include 拼接仓库（`leaf.v` + `top.v`）上，M01（加法改减法）被杀、M02（改实例名）存活——修复后能看清 M02 是等价变异，而非只有一句分数不足。

- **`index_repo` 例化归属在 `include` 拼接仓库上全错**（`repo_indexer.py`）。用 2 个真实 RISC-V 核仓库实测时发现：这些仓库用 `` `include`` 把多个子模块定义拼进一个翻译单元（如 `Single_Cycle_Top.v` include 了 PC/ALU/寄存器堆/存储器全部子模块）。旧实现把**整个文件源**交给例化扫描，导致文件里**每一个**模块都继承该文件的全部例化——12 个模块里有 11 个被误标「例化了 PC/寄存器堆/存储器」，而那些其实是顶层 `Single_Cycle_Top` 的例化。叶子模块 ALU/Register_File 呈现 8 条错误例化。

  修复：新增 `_module_body(name, src)`，用 token 行号定位 `module <name>` 到配对 `endmodule`，只把该模块**自身定义体**交给例化扫描。`include` 展开进来的子模块在本文件原始文本里没有自身 `module` 声明时不归属任何例化（返回空串，而非回退到整个文件源）。

  实测两个真实 RISC-V 仓库：32-bit Single-Cycle（include 拼接）修复前 11 个模块误带 8–9 条例化 → 修复后仅 `Single_Cycle_Top` 带 9 条、叶子全 0；riscv-cpu 同样修正。新增 `test_index_repo_include_boundary`（3 项检查）锁死该行为。

- **`lint_tb` 漏报 `wait()` 形式的握手风险**（`tb_linter.py`）。R1/R3 旧实现只匹配 `while (!BVALID) @(posedge clk);`，不识别语义等价的 `wait (BVALID);`。而真实第三方 testbench 广泛使用 `wait()`——实测 GH 的 `AXI4_Lite_APB4_Bridge`，其 write task 在 `bready=1'b0` 下 `wait(bvalid)`，与 R1 抓的 `while(!bvalid)` 是同一风险模式，却完全漏报。修复后新增 `wait(expr)` 检查（兼容裸信号名 `bvalid` 与带前缀 `axi.BVALID`，大小写不敏感），并在 `wait` 同时检查 READY 时正确判定为干净。实测该真实 TB：旧实现 0 报告 → 修后抓出 3 处 R3（bvalid×2、rvalid×1）。

### Tests
- 新增 `test_lint_wait_form`（3 项检查）：`wait(bvalid)` 无 READY → R3；`wait(bvalid && bready)` → 干净。
- 新增 `test_index_repo_include_boundary`（3 项检查）：include 拼接项目的例化归属正确。

- **参考靶场 `mutate.py` 的路径与靶场布局不一致**。`MUTATIONS` 里 33 条的 `file` 是相对 `mutate.py`（原 `axi/` 平铺布局）的裸文件名，但靶场把这些 RTL 放进了 `axi/sv/` 子目录，导致 `run_mutation` 用 `<workdir>/<file>` 解析时 33 条全部 `Missing file`。这是靶场拷贝时目录布局漂移，属已知限制：使用 `run_mutation` 时需让 spec 的 `file` 路径与实际布局一致（靶场为 `axi/sv/` 前缀）。

### Verified（实机，第二轮续）
- `render_visual_report` 实际渲染验证：生成 1036 字节 SVG（含 DUT 框 + 2 个依赖模块 + `axi4_lite(2), apb(2)` 接口端口数标注）与 1799 字节 HTML，`consistency_ok: True`，无静默退化。注意 CLI 的 `extracted_interfaces` 需传 JSON **数组**（传两个独立 dict 会被当成字符串报 `'str' object has no attribute 'get'`）。
- `lint_tb` 对真实 testbench（非故障注入脚本）跑通：在 `axi/sv/` 扫出 2 ERROR（R3）+ 22 WARNING（R1）。经代码核对，R1 全是「READY 在循环外预先置高」的合法模式（静态规则无法做数据流追踪，归为 WARNING 合理）；R3 抓到的是 testbench **故意**保持 READY=0 等 VALID 的边界场景（测「响应未取走时另一通道可完成」），spec 上确有死锁风险，报 ERROR 是有价值的真实信号而非误报。

### Verified（实机）
- Verilator 5.054 完整 `make install`（补装 `help2man` 后）——此前手工安装把源码树误拷进 `share/verilator/include`，导致包装脚本 `verilator` 推导的 `VERILATOR_ROOT` 找不到 `verilated_std.sv`，所有依赖内置 std 的构建报 `%Error: Cannot find verilated_std_waiver.vlt`。重装后 include 干净、`verilated_std.sv` / `verilated_std_waiver.vlt` / `verilated.mk` 齐全。
- `run_sim` 单套件（counter，20 checks）首次跑（清空产物）端到端 PASS；`run_mutation` 单变异（M01 地址译码错位）被正确 KILLED（`mutation_score: 100.0`），`try/finally` 强还原验证通过（跑完无残留），E030 残留拦截验证通过（预置未还原变异时拒绝运行）。
- 说明：25 套件全量回归在 `run_sim` 默认 300s 超时内跑不完（实测需更久），属超时配置问题而非缺陷，需显式传更大的 `--timeout-sec`。

### Tests
- `tests/test_fusion_and_cross_repo.py` 新增两组回归：
  - `test_slang_backend_real_rtl`（7 项检查）：锁死 slang 后端在真实 RTL 上的生效、无静默回退、W013 可见性；
  - `test_emit_testbench_error_paths`（5 项检查）：锁死两条错误路径都给出清晰信息而非 cryptic KeyError。

## [0.5.0] — 融合版基线（2026-11-22）

### Added
- **4 个新原子工具（总数由 8 个扩展至 12 个）**：
  - `lint_tb`（`fpga_toolbox/tb_linter.py`）：整合原 `agent/verilog` 的时钟沿竞争（C1–C2）、AXI 握手死锁（R1–R4）与静默通过（S1–S3）静态检查规则。
  - `run_sim`（`fpga_toolbox/sim_runner.py`）：封装 Verilator ≥ 5.040 + slang 仿真、`stdbuf` 日志保活与逐套件身份校验（`verify_suite_identities`），缺工具时显式报 `E020/E021` 拒绝静默通过。
  - `run_mutation`（`fpga_toolbox/mutation_runner.py`）：参数化 RTL 变异测试引擎，内置 `try/finally` 强还原、残留变异拦截（`E030`）与杀死率门槛（`E031`）。
  - `audit_harness`（`fpga_toolbox/self_auditor.py`）：A1–A4 故障注入式自审计，验证护栏出错时必非零/非 ok 退出。
- **环境探测模块**：新增 `fpga_toolbox/eda_env.py`，移植 `vlt_env.sh` 的 Verilator ≥ 5.040 最低版本拦截逻辑。
- **现代 SV 解析与 APB 协议支持**：
  - `sv_parser.py` 新增可选 `slang --ast-json` 后端，内置解析器原生识别 SV `interface/modport` 端口并输出 `W012` 告警，消除 1-bit `tie_off` 误判。
  - `iface_extractor.py` 新增 APB3/APB4 分类器与主从角色判定。
  - `types.py` / `validator.py` 新增 `ApbBoundaryIR`、`BitFieldIR`、`QualityGatesIR`，兼容 `apb-regfile-spec/v2` JSON 规格，新增位域重叠（`E013`）与位宽越界（`E014`）校验，扩展寄存器属性至 `RO/RW/W1C/W1S/RC/RSVD/WO`。
- **交互式 Web 工具与报告（`web_tools/`）**：
  - `web_tools/protocol-editor.html`：单文件自定义协议编辑器（全 Pills/按钮组、`TB ➔ DUT` ⇄ `TB ⬅ DUT` 单击切换、`control/state/data` 分类、Verilog 复位字面量、可隐藏位宽列、彩色单胶囊通道组枚举与管理弹窗、每通道对称 `TX/RX` 与一键镜像补齐、交互式波形沙箱、内置 Mini-TLC BFS 模型检测器，支持导出 YAML / SV Monitor / TLA+ `.tla` / JSON）。
  - `web_tools/repo-comparison.html`：双仓库架构与跨库实测对比报告。
- **参考靶场与测试文档**：
  - `examples/axi_apb_ref/`：完整纳入 `agent/verilog` 的 AXI4-Lite ↔ APB 桥 DUT、VIP、25 个 Verilator 测试套件与 `regfile_spec.json`。
  - `tests/test_fusion_and_cross_repo.py`：跨库解析、位域校验、静态 Lint、变异测试、Verilator 身份核对与自审计回归套件。
  - `docs/TEST_REPORT_AND_PLAN.md`：全工具实测结果与外部 EDA/CI 环境测试方案。
  - `docs/verification-schemes-report.html`：FPGA 仿真与验证全景方案说明报告（5 类仿真引擎 + 6 大验证方法论 + 3 套项目落地配方与缺陷拦截地图）。

### Changed
- `tb_emitter.py`：补全 cocotb 生成器对 `write_mask`、RO/RSVD 不可变检查、`random_backpressure` 与 `iterations` 压测的消费，采用 `startup → 阶段测试 → drain → finalize` 生命周期。
- `result_normalizer.py`：支持 Verilator 多套件日志身份核对及 `coverage_summary` / `mutation_summary` 透传（schema 升至 `1.1`）。
- `visual_renderer.py`：内置 HTML 标签平衡与规则行数一致性自检（`W050/W051`），并渲染覆盖率与变异摘要。
- `.github/workflows/ci.yml` 与 `pyproject.toml`：升级至 `0.5.0`，新增跨库回归测试与 `audit_harness` CI 门槛，并在 ruff 配置中排除 `examples/` 参考靶场。

## [0.4.0] — 历史基线（Prior Baseline）
- 原始 `hana-ame/fpga_toolbox` 8 个原子工具、MCP Schema 导出、CLI 三层入口与沙箱防误删契约。
