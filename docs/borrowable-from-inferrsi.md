# InferRSI 借鉴分析（通用推理优化 RSI 引擎）

本文对照 InferRSI（github.com/InferMatrixLab/InferRSI，Apache-2.0，"A universal RSI engine for
inference optimization"），说明其中哪些机制值得 ForgeKernel 吸收、哪些已覆盖、哪些方向不符。

> 取材：README + `docs/benchmarks/benchmark-comparison.md`（二者设计密度最高）。`docs/architecture.md`
> 与 skill-library README 抓取时网络超时，未纳入；若需要可后续补读。

InferRSI 的定位与 ForgeKernel 的 loop 高度重叠（都做"agent profile → 改 → 冻结协议下测 → 证据驱动下一轮
→ 终局 fresh 进程复测"），但它多了一层 ForgeKernel 没有的东西：**用 A/B 对照证明"知识库到底有没有用"**。

---

## 一、InferRSI 的核心机制（速览）

| 层 | 职责 | 关键机制 |
|---|---|---|
| **Outer loop** | 改引擎 | profile workload → 提议改动 → harness 在**冻结协议**下过质量门 + 相对基线测 → 轮证据驱动下一改；campaign 末尾 **fresh 进程复测最优候选**。 |
| **Inner loop** | 改优化器本身 | **paired campaign：knowledge on vs off**，测"给了知识库是否真的提升优化效率"；评审过的 PR 把发现加进知识库供后续 campaign 查询。 |
| **Knowledge** | 交付材料 | source-linked skills + 既往测量 + 实现笔记；按 package 卡（card）交付，有 `context_bytes` 预算与 body-hash。 |
| **Harness** | 执行 + 留证 | 冻结输入/门/轮数，跑轮次，记录 verdict 与证据。 |
| **Benchmark** | 任务 + 规则 | packaged task + acceptance rules + 对照统计规则。 |
| **Apps** | CLI / dashboard / 集成 | `inferrsi dashboard --input .` 生成离线 `dashboard.html`。 |

模块边界：Apps（配置/呈现）/ Benchmark（任务/规则）/ Harness（执行/事实）/ Knowledge（交付物），
**core 间不新增 import**。

---

## 二、值得借鉴（ForgeKernel 当前没有或有差距）

### 借 I1（P0）：知识库 **on/off 配对 A/B**，证明 KB 真的有用（最值得做）

InferRSI 的内环：同一任务跑 **on / off 两臂**（off 臂把 `knowledge/data` 整个删掉 + 禁用检索），
冻结同 task/protocol/budget/model/effort/environment，报告给 **paired log-ratio 的中位数**，并区分
**observed improvement / no gain / regression / tradeoff / insufficient evidence**——且**只做描述性结论、
不上升到"知识有效性"普遍声明**。

ForgeKernel 有 `hw_kb/` + `kb_harvest` + `agentskills`，但**从未量化"KB 对优化结果的贡献"**——只能"相信
它有用"。这正是缺失的一环：把 KB 当**可被验证的实验变量**，而非默认前提。

- 落地点：设计一个**对照实验脚手架**（无 GPU 侧可先把"冻结协议 + 两臂 + 配对统计"做成纯逻辑）：
  给定两条 campaign 的轮记录（on/off），产出 paired log-ratio 中位、方向分类、以及"证据不足"判定。
- 与现有咬合：复用 `budget_audit`（STS/记账）+ `search_loop.lessons`（A3）作为每臂的证据结构。
- 可验证：**纯统计、无 GPU 可单测**（配对比值、分母保留缺失对、insufficient 判定）。

### 借 I2（P0）：**先诊断、再检索**的门（diagnosis-before-retrieval）

InferRSI 要求每个 session 在搜索前**必须** `diagnose`：记录实测瓶颈 + 证据文件（测量摘要）；
**知识检索是可选的，且发生在诊断之后**（KB 跟着"已测量的瓶颈"走，而不是先塞一堆知识）。

ForgeKernel 的 loop 已有 `diagnose_prompt.md`（F2 三桶→杠杆规则）与 gap_queue，但**没有"诊断产物作为
检索前提"的显式门**——学生可能先检索 KB 再瞎猜瓶颈。

- 落地点：在 loop 里加一个"检索前必须先记录 bottleneck + 证据"的软门（diagnosis 记录进入 `IterationRecord`
  或独立 `diagnosis/` 产物；未诊断时 KB 检索降级/提示）。
- 可验证：纯逻辑（有/无 diagnosis 记录 → 决定检索是否放行/提示），无 GPU。

### 借 I3（P1）：知识交付的 **context_bytes 预算 + body-hash + `delivery ≠ use`**

InferRSI：知识以 **card** 交付，per card 有 `context_bytes` 预算（默认 64 KiB，超预算的读取仍可见但
**该对被排除**）；card 的 **body hash + revision** 在准备时冻结、报告时校验；**"交付不等于使用"**——
轮次只能引用**本 campaign 已交付**的 context，引用被标为 *Agent declarations*，**未记录 = unknown**
（不把没引用的检索当成被用）。

ForgeKernel 的 KB 直接进学生读集（`kb_lint` 管泄漏），但**没有 per-交付预算、没有注入内容的 hash 校验、
没有"引用/使用"追踪**。

- 落地点：`kb_lint`/harvest 侧加"注入到学生的内容"的字节预算与 hash；prompt 侧要求引用已注入条目
  （未引用标 unknown）。低成本、无 GPU。
- 注意：ForgeKernel 的"读集"语义与 InferRSI 的"card 交付"不同，取其**预算 + hash + 使用跟踪**三件，
  不照搬 card 机制。

### 借 I4（P1）：**冻结协议 + digest + resume-by-output** 的纪律

InferRSI：CLI 值 > `.inferrsi/benchmarks.json` > 内置，**解析后的值与来源冻结进 `experiment.json` 并算
digest**，每个 job 引用该 digest；**只通过返回的 `--output` 目录 resume**，绝不覆盖已准备的路径；
未配置的 entry 返回 `configuration_required` 而**不伪造 NPU 主机**。

ForgeKernel 的 task/loop.toml 已有冻结（window.toml、tolerance_frozen 等），但**没有把"解析值+来源"整体
算 digest 并让每 job 引用**的统一账。

- 落地点：run 启动时把解析后的 config（含来源）+ digest 写进 run 记录，job 引用 digest；
  resume 严格按 run 目录。部分已有（`window_contract`），可对齐 digest 口径。

### 借 I5（P1）：**证据记账的"unknown 不估算"纪律**（与 STS 同源）

InferRSI 极严：tokens 只要任一 attempt 缺完整 `session_total` 就 **unknown（或 partial 标注）**，绝不
用更早的部分观测回填终值；attempt 的墙钟只取 **native session window**，缺边界则 unknown 并写原因；
采集记录**不可变**（collect 重入返回 `already_collected` 不改分类）；**重核 (reverification) 单列**，
current evidence 不复核则**扣掉成功墙钟、成本转 unknown**；**外来/交换的采集记录直接拒绝**（record 的 id
必须是所属 trial/attempt）。

ForgeKernel 的 STS/token 记账（A1/A2）已吸收"unavailable 不插值"，但**attempt 墙钟边界、采集不可变性、
重核单列、记录归属校验**这些更细的证据纪律尚未系统化。

- 落地点：`best_confirmation`/records 侧对齐"attempt window + unknown 原因 + 重核单列"；低成本。

### 借 I6（P2）：**native host handoff**（CLI 不偷偷起 agent，dispatch→bind→record→collect→report）

InferRSI 的 CLI **从不自己启动隐藏的 agent CLI、不臆造会话身份**：发起 agent 自己调用真实 host 工具创建
session，CLI 只在 `next_action` 驱动下 dispatch/bind/record/collect；每个 trial 要**不同的 native session id**；
**retry 显式、从不自动、不能重掷已有效的结果**。

ForgeKernel 的 agent 调用（`agent-cmd`/`scripts/agent-claude.sh`）是自己启进程的。若未来要接"外部 native
session"，这套 handoff 状态机（尤其"resume 看 `next_action`、retry 不能 re-roll valid"）是好的参照。
- 方向部分适用（ForgeKernel 当前是自起 agent）；取**retry 不可 re-roll + next_action 驱动 resume** 的思路即可。

### 借 I7（P2）：**dashboard 离线 HTML + JSON digest 链接**

`inferrsi dashboard --input <run>` → `dashboard.html`（离线、可分享），JSON digest 把两份可读文档绑到同一
快照；report 快照存 `reports/`。

ForgeKernel 的 report 多为文本/表格（`render_evolution`/`render_comparison_table`）。可加一个**离线单文件
HTML 仪表盘**（baseline vs candidate profile、每轮证据链）。低成本、无 GPU。

---

## 三、已覆盖（不必重复造）

| InferRSI 机制 | ForgeKernel 已有 |
|---|---|
| 从正确实现出发、冻结协议下相对基线测 | `loop` + `window.toml` + `tolerance_frozen` |
| 轮证据驱动下一改 | `gap_queue` + `diagnose_prompt` |
| 终局 fresh 复测最优候选 | `best_confirmation`（A5 已核实：在迭代流之外） |
| 成本感知评分 | `budget_audit` STS（A1/A2）|
| 知识库沉淀 + 泄漏 lint | `hw_kb/` + `kb_lint` + `kb_harvest` |
| 三态反馈 | `inner/results.feedback_triplet`（A4）|
| 复测不计预算 | A5 |

---

## 四、不吸收（方向不符）

| InferRSI 内容 | 为何不吸收 |
|---|---|
| vLLM-Omni / CANNbot / MindIE 等具体引擎与插件 | 绑定具体推理引擎；ForgeKernel 是 kernel/loop 层，引擎无关 |
| NPU/ascend 资源池编排（`npu run --gpus ...`） | 集群运维；ForgeKernel 单机/单卡定位（Ascend 走 A8/A9 的 tilelang 后端）|
| 双人 review + issue 驱动的 PR 协作流程 | 组织流程，非技术机制 |

---

## 五、落地优先级

| 优先级 | 借鉴项 | 成本 | 前置 | 推荐 | 落地点 |
|---|---|---|---|---|---|
| **P0** | I1 KB on/off 配对 A/B + 配对统计 | 中 | 统计无 GPU；真跑需 GPU | ✅ | 新 `knowledge_ab` 纯统计模块 + `budget_audit`/`lessons` |
| **P0** | I2 先诊断再检索门 | 低 | 无 GPU | ✅ | `loop` diagnosis 记录 + 检索放行 |
| **P1** | I3 交付预算 + hash + delivery≠use | 低 | 无 GPU | ✅ | `kb_lint`/prompt |
| **P1** | I4 冻结配置 digest + resume-by-output | 低 | 无 GPU | ✅ | run 记录（对齐 `window_contract`）|
| **P1** | I5 证据 unknown 不估算（attempt window/不可变/重核单列/归属校验） | 中 | 无 GPU | ✅ | `best_confirmation`/records |
| **P2** | I6 native handoff（retry 不 re-roll + next_action resume） | 低 | 部分适用 | ⬜ 取思路 | agent 调用侧 |
| **P2** | I7 离线 HTML dashboard | 低 | 无 GPU | ✅ | report |

> **落地状态（本轮）**：
> - ✅ **I1** `src/forgekernel/knowledge_ab.py`（`compare_knowledge`/`Pair`/`render_knowledge_ab`）
> - ✅ **I2** `src/forgekernel/diagnosis_gate.py`（`retrieval_gate`/`basis_from_meta_record`）
> - ✅ **I3** `src/forgekernel/knowledge_delivery.py`（预算 + `card_digest` + `usage_ledger` 交付≠使用）
> - ✅ **I4** `src/forgekernel/freeze.py`（`freeze_config`/`config_digest`/`resume_decision`）
> - ✅ **I5** `src/forgekernel/evidence_ledger.py`（tokens/wall unknown + `collect_once` 不可变 + `reverify` 单列 + 归属校验）
> - ⬜ **I6** 仅文档（ForgeKernel 自起 agent；取「retry 不 re-roll + next_action 驱动 resume」思路）
> - ✅ **I7** `src/forgekernel/dashboard.py`（`render_dashboard`/`verify_dashboard` 离线 HTML + JSON digest）
> - 测试：`tests/test_inferrsi_i1_i2.py`（16）、`tests/test_inferrsi_i3_i7.py`（14），共 30 项，纯 CPU。
> - 上述均为**纯逻辑模块 + 单测**；driver 侧接线（检索门接入 prompt、dashboard 接 run 产物）为集成点，逻辑已就绪。

---

## 六、验收标准（可机械检验）

- **I1**：给定两条 on/off campaign 的轮记录，`pair_ratio_medians()` 输出 paired log-ratio 中位 + 方向
  （improvement/no-gain/regression/tradeoff/insufficient）；**缺失对保留在分母**，缺到不足则判 insufficient；
  纯统计单测（无 GPU）。
- **I2**：无 diagnosis 记录时检索被提示/降级；有 diagnosis（bottleneck + 证据）时放行——纯逻辑单测。
- **I3**：注入内容的字节预算 + body-hash 校验；未引用标 unknown。
- **I4**：run 记录含 config 来源 + digest；resume 只按 run 目录。
- **I5**：attempt 缺 window → 墙钟 unknown + 原因；collect 重入返回 already_collected 不改分类；重核单列。
- **I7**：`dashboard` 生成单文件 HTML + JSON digest 链接。

---

## 七、一句话总结

InferRSI 与 ForgeKernel 同属"冻结协议下 agent 迭代优化"，但它是 **RSI（自我改进）引擎**：外环改引擎、
**内环用 knowledge on/off 配对 A/B 证明知识库有没有用**。对 ForgeKernel 最值钱的是 **I1（KB 的 A/B 效力
证明）+ I2（先诊断再检索）**——这两项把 ForgeKernel"默认相信 KB 有用"变成"可测量、可证伪"的工程变量，
且**统计/门控部分无 GPU 可单测**；I3–I5（交付预算/hash/使用跟踪、冻结 digest、证据 unknown 不估算）是
低成本证据纪律对齐；I6/I7 取"retry 不可 re-roll + 离线 HTML 仪表盘"思路。**具体推理引擎、NPU 编排、
双人 review 协作不借。**

> 待补：网络恢复后读 `docs/architecture.md` 与 skill-library README，可细化 I3/I4 的 card/检索实现细节。
