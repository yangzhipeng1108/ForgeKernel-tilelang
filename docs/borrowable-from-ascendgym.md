# AscendGYM 借鉴分析（AscendNPU 算子优化评测基准）

本文对照 AscendGYM（论文 arXiv:2611.17621，代码 github.com/SLAI-AITP/AscendGYM），说明其中哪些机制值得
ForgeKernel 吸收、哪些已覆盖、哪些方向不符不必做。AscendGYM 是**昇腾 NPU 上的算子优化基准**——任务是
「给一份**已正确**的 kernel，能不能在**预算内**把它优化得更快且保持正确」。这与 ForgeKernel 的
`loop`（从 kernel 出发做迭代优化 + 实测消融 + KB 沉淀）几乎同构，所以借鉴面比 PipeLink/CUDA-L2/ForeSight
更直接。

- 论文：https://arxiv.org/abs/2611.17621（AscendGYM: A Cost-Aware Kernel Optimization Benchmark）
- 代码：https://github.com/SLAI-AITP/AscendGYM（Apache-2.0，Batch 1 = 17 tasks，共 48 kernels / 3 难度级）

> 范围：AscendGYM 绑定昇腾硬件（Ascend 910C + CANN），**硬件栈不借**；借的是它的**评测方法论与 harness
> 机制**——指标（STS/CTG/fast_p）、经验累积（strategy/code lessons）、反馈分层、任务打包、复测口径。

---

## 一、AscendGYM 的核心机制（速览）

| 组件 | 做法 |
|---|---|
| **任务** | 从真实训推 workload（MindSpeed-LLM / vLLM-Ascend）profile 取 top-k 瓶颈算子；每个任务 = 基线源码 + 冻结测试 + CPU 参考输出(golden) + shape/dtype/阶段上下文。48 算子分 3 级（B1 访存、B2 归一化/量化多步、B3 复杂 attention/融合）。 |
| **执行环境 AscendForge** | 四层：执行/构建、资源编排（调度代理 + 任务队列 + 多执行节点）、开发反馈（编译日志/正确性/性能/**分开返回**）、部署运维。客户端与服务经 HTTP 分离（`SANDBOX_URL`）。 |
| **指标** | **STS**（Speedup-Token Score，主指标）、CTG（Cost-to-Gain）、`fast_p`、GM speedup、候选/任务通过率。 |
| **两评测模式** | model–harness（原生 agent：Claude Code/Codex/OpenCode 整系统）与 model（裸模型 + 固定 Default harness=AuraKernel）。 |
| **AuraKernel（默认 harness）** | **策略搜索 + 经验总结**：每轮循环 = 瓶颈分析 → 改码 → 实测 → **经验总结**。经验分 **strategy lessons** 与 **code lessons**；**每轮重建 context，但搜索历史与经验库跨轮持久**；warm 模式预置 5 条已验证策略经验（跨算子 or 同算子）。 |

---

## 二、值得借鉴（当前 ForgeKernel 未覆盖或有差距的点）

### 借 A1（P0）：`STS`——把"最终加速比"换成"预算内、越早越好"的加速比（最值得做）

AscendGYM 主指标：

```
S_k   = L0 / L_best(B_k)              # 第 k 次候选完成后、最优正确耗时相对基线的加速比
Δ_k   = log2(S_k) − log2(S_{k−1})
STS   = 100·log2(S_final)  −  50·Σ (B_k/B_max)·Δ_k
        └ 最终性能奖励 ┘      └ 对"晚才拿到改进"的惩罚 ┘
```

关键洞察：**同样最终加速比，越早拿到分越高；晚拿到的改进按 `B_k/B_max` 打折扣分**。B_k 是候选完成时的
**累计 token**（含失败、无改进、其他请求消耗）。ForgeKernel 现在只记最终 `metric_after`/加速比，
**不区分"3 步拿 1.5×"和"30 步拿 1.5×"**——这在多候选/进化搜索（`search_loop.evolve`）里恰恰是关键差异。

- **落地点**：`timing_audit` 或新的 `budget_audit` 增加 `sts(trajectory, b_max)`：输入每个候选的
  `(cumulative_tokens, best_speedup)` 序列，输出 STS + base_score + delay_penalty + curve。
- **可无 GPU 单测**：纯公式，给定固定序列断言 STS（含论文例子：100 预算、90 token 完成 2× → 55；20 token → 90）。
- **契合度**：高 / 成本低 / 无需 GPU。

### 借 A2（P0）：token 记账"宁可 unavailable，不可估算"的纪律

AscendGYM 对 STS 的 token 计量极严：候选完成时用**单调时钟坐标**向 per-run 计数器查该时刻累计
input/output token；**缺基线/缺某候选计数/候选完成时仍有请求在途 → `STS_token` 返回 `unavailable`，
不插值、不用终端总量回填**；可事后按原完成时刻从账本恢复。

ForgeKernel 的 `IterationRecord`/budget 记账相对松散（终态近似）。这条纪律能防止"用假成本算出的 STS
误导选型"。

- **落地点**：`budget`/`search_loop` 的候选记录带 `cumulative_tokens` + `tokens_available: bool`；
  STS 在不可用时返回 `unavailable`（不是 0、不是估算值）。
- **可无 GPU 单测**：给定缺计数输入 → 断言 `unavailable`；有完整账本 → 断言数值。

### 借 A3（P1）：经验分 **strategy lessons + code lessons**，且"每轮重建 context / 经验库跨轮持久"

AuraKernel 把经验拆两类——**策略经验**（"这种 kernel 该攻哪个方向"，抽象）与**代码经验**（"这段怎么写"，
具体片段）；**每次实现循环重建 context，但经验库与搜索历史持久**；warm 模式预置 **5 条已验证、有正
实测增益**的策略经验（可跨算子迁移，也可同算子）。

ForgeKernel 的 KB（`hw_kb/`）本质是**策略经验的沉淀**，但：① 没有区分 strategy vs code 两类；
② 没有"从一次 run 自动抽取经验、按实测增益筛选后才入 KB"的机制（现在靠人写 recipe）。

- **落地点**：`loop` 结束时可写 `candidates/` + 经验摘要，**只把"实测增益>阈值且通过正确性"的项**
  作为 warm-start 候选（这与现有 `kb_harvest` 接近，可加 strategy/code 分类 + "正增益才入"门槛）。
- **契合度**：中 / 成本中 / 无需 GPU（抽取是文本）；真验证增益需 GPU。

### 借 A4（P1）：反馈**三分层**（编译 / 正确性 / 性能）分开返回

AscendForge 明确把 **build 失败、数值不正确、性能回退** 作为三条独立信号返回——让 agent 能区分
"编不过 / 算错 / 变慢"。ForgeKernel 的 eval 也区分 correctness 与 timing，但可显式化成三态反馈对象。

- **落地点**：`inner/results.py` 或 eval 客户端把一次候选结果归为 `{build_ok, correct, perf}` 三字段
  （现在 `parse_eval` 已部分有，可对齐命名）。
- **契合度**：中 / 成本低 / 无需 GPU（解析层）。

### 借 A5（P2）：客户端 / 沙箱经 HTTP 分离 + 冻结测试随包 + `reprofile_best`

AscendGYM：客户端只跑 agent，编译/执行/测量在远程 `SANDBOX_URL` 沙箱（客户端无需 CANN/NPU）；冻结
测试与 golden **随任务包**、agent 不得改；搜完对最佳版本 **额外复测 5 次（不计预算、不回灌）**，
并有 `reprofile_best.py` 处理"单卡复测失败、换卡通过"。

ForgeKernel 的 serve/eval 已把"命令拼装/解析/门禁"与"真硬件调用"分层（`serve.runtime` 的 injected
callables），理念一致；可补的是 **"最佳版本独立复测、不回灌搜索预算"** 的口径（现在 `loop` 的复测逻辑
可对齐"终局 re-eval 不计入优化轨迹"）。

- **落地点**：`launch`/`loop` 的 final re-eval 明确标注"不计入 `IterationRecord` / 不作为改进事件"。
- **契合度**：中低 / 成本低 / 无需 GPU。

### 借 A6（P2）：`CTG` + `fast_p` + `GM speedup` 的组合口径

- **CTG(δ)**：从某 checkpoint 再涨 δ%（1/5/10%）还要再花多少 token（越低越省）；空集=+∞（预算内没达标）。
- **fast_p**：达到 >p× 的任务占比；**GM speedup**：几何平均（无改进记 1）。
- 三者组合揭示"总量 vs 分布 vs 边际成本"——比单一 GM 更能说明"广覆盖还是深优化"。

- **落地点**：`timing_audit`/report 已有 `render_comparison_table`（多基线）；可加 CTG/fast_p 聚合。
- **契合度**：中 / 成本低 / 无需 GPU（纯统计）。

### 借 A7（P2）：三难度分批 + 真实 shape 上下文随任务

Batch1/2/3 按难度分层（访存→多步→复杂 attention/融合），每个 case 保留**部署上下文**（模型、训练/
推理阶段、TP、dtype、batch、seq、shape）。ForgeKernel 的 `hw_kb` 已有类似"任务→shape→语言"结构，
可对齐"难度分级 + 上下文元数据"。

- **契合度**：中低 / 成本低 / 与现有 task 体系接近。

---

## 三、已覆盖（不必重复造）

| AscendGYM 机制 | ForgeKernel 已有 |
|---|---|
| 从已有正确 kernel 出发做迭代优化（非从零生成） | `loop` 的整条优化循环 |
| 用基线同条件实测延迟做参考、速度比相对基线 | `baseline.py`（arch baseline）+ `IterationRecord.metric_after` |
| 编译/正确性/性能必须分开实测验证 | eval 客户端 + `inner/results.py` |
| 冻结测试 + 参考输出用于数值校验 | task 体系 / `verify.json` golden / `run_parity` |
| KB 沉淀（策略经验） | `hw_kb/` + `kb_lint` + `kb_harvest` |
| 多次采样 / 复测 | `launch` 复测、`run_parity` |
| 反馈驱动的下一轮 | `loop` 的 gap_queue / diagnose |

---

## 四、不吸收（方向不符）

| AscendGYM 内容 | 为何不吸收 |
|---|---|
| Ascend 910C / CANN / Ascend C / torch_npu 硬件栈 | 绑昇腾；ForgeKernel 是 CUDA/TileLang 多后端，硬件层不通用 |
| AscendForge 的 NPU 资源编排（多节点/设备预留/热重载） | 集群运维，非 kernel 优化逻辑；ForgeKernel 单机/单卡定位 |
| 完整 48 算子榜单 + leaderboard 网站 | 榜单运营，非能力建设 |
| model–harness 的 agent CLI 私有接线（Codex HOME / OpenCode 配置） | 部署细节，与优化方法论无关 |

---

## 五、落地优先级

| 优先级 | 借鉴项 | 成本 | 前置 | 推荐 | 落地点 |
|---|---|---|---|---|---|
| **P0** | A1 `STS` 预算感知加速比公式 | 低 | 无 GPU，纯公式 + 单测 | ✅ | `timing_audit`/新 `budget_audit` |
| **P0** | A2 token 记账"unavailable 而非估算" | 低 | 无 GPU，单测 | ✅ | `budget`/`search_loop` 候选记录 |
| **P1** | A3 strategy/code 经验分离 + 正增益才入 KB | 中 | 抽取无 GPU；真验证需 GPU | ✅ | `loop`/`kb_harvest` |
| **P1** | A4 反馈三分层（build/correct/perf） | 低 | 无 GPU | ✅ | `inner/results.py`/eval 解析 |
| **P2** | A5 终局复测不计预算/不回灌 | 低 | 无 GPU | ✅ | `launch`/`loop` |
| **P2** | A6 CTG + fast_p + GM 组合口径 | 低 | 无 GPU | ✅ | `timing_audit`/report |
| **P2** | A7 难度分级 + 上下文元数据 | 低 | 无 GPU | ✅ | task 体系 |

---

## 六、验收标准（可机械检验）

- **A1**：`sts()` 给定论文两个例子（100 预算 / 90 token → 55；20 token → 90）断言精确；无改进返回 0；
  超预算候选不影响窗口内 STS。
- **A2**：缺任一候选可靠计数 → `STS_token == "unavailable"`（不是 0/估算）；完整账本 → 数值正确。
- **A3**：run 结束时只把"实测增益 ≥ 阈值且 correct"的 lesson 标为可 warm-start；分类字段 strategy/code。
- **A4**：一次候选结果序列化为 `{build_ok, correct, perf}` 三字段。
- **A5**：终局 re-eval 产出不进 `IterationRecord`、不计改进事件（断言）。
- **A6**：`ctg()` 空集返回 +∞；`fast_p`/`gm_speedup` 对固定输入断言。

---

## 七、对 ForgeKernel ****具体代码**** 的映射（落地点逐条）

这一节把每项映射到 ForgeKernel 现有文件/字段/函数，并指出**现状缺什么**（已对代码核实）。

### A1 `STS` —— 现状：无预算感知，只有"最终比"

> ✅ **已落地**：`src/forgekernel/budget_audit.py`（`sts()`/`Checkpoint`/`render_sts`），
> `search_loop.evolve(cost_hook=, budget_max=)` 结果带 `EvolutionResult.sts`；`tests/test_budget_audit.py`
> 22 项（含 AscendGYM 两个例子：90→55、20→90）。

- **现状核实**：`inner/trajectory.py` 的 `IterationRecord` 有 `iter:int`、`metric_before`、
  `vs_ref`/`vs_ref_device`/`vs_ref_server`（同任务速度比），**整个文件 `token` 出现 0 次、无任何成本/
  累计消耗字段**。`loop/search_loop.py` 的 `reward_of(rec, best_before, ...)` = **"比之前最好的比值涨了
  多少"**（UCB1 每轮奖励），**无 token、无"早拿到加分"**。即：ForgeKernel 会奖励"涨了 0.05"，但不区分
  这 0.05 是第 3 轮还是第 30 轮拿到的。
- **补什么**：新增 `budget_audit.sts(records, b_max)`，输入按 `iter` 顺序的 `(cumulative_tokens,
  best_speedup)` 序列 → `STS / base_score / delay_penalty / curve`。`best_speedup` 直接取
  `IterationRecord` 的 `vs_ref_device`（gate 窗口）累积最大值。
- **接线**：`search_loop` 的 `EvolutionResult`/`render_evolution` 末尾附 STS；作为**横向前后对比**的
  综合分（同噪声下，early 优势的可解释指标），不改 UCB1 内部奖励（奖励仍是逐步 ratio，STS 是对整条
  轨迹的事后评分）。

### A2 token 记账 —— 现状：完全没有

> ✅ **已落地**：`IterationRecord` 加 `cumulative_tokens:int|None` + `tokens_available:bool`；
> `sts()` 遇到任一未知成本返回 `unavailable`（不插值），`evolve(cost_hook=)` 每 distinct genome 记一次成本。

- **现状核实**：`IterationRecord` 无 `cumulative_tokens`/`tokens_available`；loop 的 budget 是
  **轮数/时间**而非 token。
- **补什么**：给 `IterationRecord`（或并行一张 `cost` 表）加 `cumulative_tokens: int | None` +
  `tokens_available: bool`；`sts()` 在任一所需候选 `tokens_available=False` 时返回
  `"unavailable"`（**不插值、不用终态总量回填**，对齐 AscendGYM 纪律）。取数来源：agent 后端 usage
  （若后端不暴露逐轮 usage，就如实标 unavailable）。

### A3 经验分类 + 正增益才入 KB —— 现状：KB 有沉淀、无自动抽取/分类/门槛

> ✅ **已落地**：`search_loop.lessons(records)` → `{strategy:[arm,mean,best], code:[change,reward,ratio]}`，
> 只收 `reward>min_reward` 的项（含 0.1 阈值）。测试见 `tests/test_ascendgym_a3a7.py`。

- **现状核实**：`hw_kb/` + `loop/kb_harvest`（harvest 时写 KB），但经验**不分类**（strategy vs code），
  也**不强制"实测正增益才入"**（靠 recipe 人工写）。
- **补什么**：harvest 时把候选按 **strategy**（攻哪个方向）/ **code**（怎么写）标注；只把
  `reward_of > 阈值 且 correctness` 的项标为可 warm-start。

### A4 反馈三分层 —— 现状：eval 已区分、命名可对齐

> ✅ **已落地**：`inner/results.feedback_triplet(stdout)` → `{build_ok, correct, perf_measured}`，
> 编不过/算错/变慢/歧义各走一轴（歧义为 None）。

- **现状核实**：`inner/results.py` 的 `parse_eval` 已判 PASS/FAILED；`IterationRecord.error` 存失败
  签名、`correctness` 存对错。
- **补什么**：把一次候选结果显式归一为 `{build_ok, correct, perf}` 三字段（现在 build 失败 vs 数值错
  vs 变慢 是混在 `verdict`/`error` 里），让诊断能分"编不过/算错/变慢"。

### A5 终局复测不计预算 —— 现状：复测存在、口径可明确

> ✅ **已核实+钉住**：`best_confirmation.run_best_confirmation` 只读 records、返回 dict，**不写
> IterationRecord**——终局复测本就在迭代流之外；`test_ascendgym_a3a7` 用源码断言钉住此契约。

- **现状核实**：`launch`/`run_parity` 有复测；loop 的 `NEUTRAL`（committed not evaluated）行接近。
- **补什么**：终局 re-eval 明确**不进 `IterationRecord` 的改进序列**、不作 `reward` 事件（AscendGYM
  的"final re-evaluation 不计预算、不回灌"）。

### A6 CTG / fast_p / GM —— 现状：有多基线对比、无这组聚合

> ✅ **已落地**：`budget_audit.ctg/gm_speedup/fast_p`（空集 +∞、缺成本 +∞，与 STS 同纪律）。

- **现状核实**：`timing_audit` + `launch.render_comparison_table`（多基线并列），但无 CTG/fast_p/GM。
- **补什么**：`ctg(records, delta)`（从 checkpoint 再涨 δ% 还要多少 token，空集=+∞）、`fast_p`（达
  >p× 的占比）、`gm_speedup`（几何均值），作为多 run/多任务的聚合口径。

### A7 难度分级 + 上下文 —— 现状：task/hw_kb 已有结构

> ✅ **已落地**：`Task.difficulty`(1/2/3，可空) + `Task.context`(dict) + `[task]` 解析（`_KEYS` 已加）。

- **现状核实**：`tasks/` + `hw_kb/<lang>/<arch>/` 已按语言/arch 分层、`task.toml` 带 arch/shape。
- **补什么**：可加 `difficulty`(1/2/3) 与"部署上下文"元数据（模型/阶段/TP/dtype/batch/seq），与
  AscendGYM 的 case 打包对齐（低成本，非必须）。

### 一句话映射

**最硬的两个缺口都在"成本维度"**：`IterationRecord`/`search_loop` 有**完整的性能比**（`vs_ref*`）但
`token` 出现 0 次、`reward_of` 只看"涨多少"不看"第几步涨" → **A1(STS)+A2(token 记账) 直接补上，
且纯公式无 GPU 可单测**；A3–A7 是把已有的 KB/eval/复测/task 结构对齐到 AscendGYM 的**口径与分类**，
低成本。

## 八、一句话总结

AscendGYM 与 ForgeKernel 几乎同构（都从已正确 kernel 出发做预算内迭代优化），所以它的**评测方法论**
比前几个来源更可借：最值得做的是 **A1 `STS` + A2（token 记账宁可 unavailable 不可估算）**——ForgeKernel
的 `IterationRecord`/`search_loop` 有完整性能比却**完全没有成本维度**（token 出现 0 次、reward 不分早晚），
这两项纯公式、无 GPU 可单测，直接补上。其余（A3 经验分类、A4 反馈分层、A5 终局复测口径、A6
CTG/fast_p、A7 难度分级）是低成本对齐项。**昇腾硬件栈、集群编排、榜单运营不借。**

---

## 九、昇腾可用 TileLang —— 这改变了"硬件栈不借"的判断

**事实核实**：TileLang 官方文档（0.1.16）有**完整的 Ascend NPU 后端**——整个 `tilelang.ascend.*`
命名空间：`backend` / `codegen` / `language.{allocate,copy_op,dma,gemm_op,kernel,pipeline,sync,...}` /
`op.gemm.gemm_mad` + `gemm_mad_blockscaled` / `pipeline` / `target` / `transform.z3_scheduler` /
`cache.ascend_binary_cache` / `profiler.msprof` / `carver.arch.driver.ascend_driver` /
`contrib.bisheng`(毕昇编译器) / `layout.ascend` / `jit.adapter.pto`。**昇腾是 TileLang 的一等后端，不是外挂。**

这意味着前面"昇腾硬件栈不借"**要修正**：AscendGYM 绑的是 **Ascend C**（`ccec`/CANN 原生），但同样的
910C 可以**改用 TileLang 写**——于是 AscendGYM 的 **48 个真实 workload 任务**直接就是 ForgeKernel
`tilelang` 模式下 **Ascend 架构的工作负载集**，不是"别人的硬件栈"。

### 对 ForgeKernel 的具体含义（已核代码）

ForgeKernel 的 `lang_mode.py` 只有 **3 个模式** `cutedsl / cuda / tilelang`，KB 为
`hw_kb/{cutedsl,cuda,tilelang}/<arch>/`；`arch.py` 的 `_ARCH_TOKEN_RE = ^sm(?P<major>\d+)…$`
**只认 CUDA `smNN` token，没有 Ascend arch 形式**。所以"昇腾用 TileLang"落地需要三件（**无需新增语言
模式**，Ascend 走 `language=tilelang`）：

1. **arch token 语法**：`arch.py` 的 `_ARCH_TOKEN_RE` 目前硬绑 `smNN`。加一种 ascend token（如
   `ascend910c`）的解析（与 `smNN` 并列，`parse()` 分派），`Arch.sm_code()` 对 ascend 返回
   TileLang 的 Ascend target 而非 CUDA `-arch=`。
2. **KB 树**：新建 `hw_kb/tilelang/<ascend-arch>/`（如 `hw_kb/tilelang/ascend910c/`），沿用现有
   `index.md` + `> State:` + `kb_lint` 纪律。
3. **arch→target 映射**：现 `measure_kb_entries.KB_ARCH_TO_TARGET` 是 `{sm90:sm_90a,…}`；Ascend 需映射
   到 TileLang `tilelang.ascend.target` 的 target 形式（不是 `sm_`）。

### 于是 AscendGYM 借的东西**升级**

| 项 | 之前判断 | 昇腾可用 TileLang 后 |
|---|---|---|
| A1 `STS` / A2 token 记账 | 借（方法论） | 同，且现在能**真在 Ascend 上跑**验证 |
| A3 经验分类/KB 沉淀 | 借 | 直接产出 `hw_kb/tilelang/ascend910c/*`（与现有 KB 同构） |
| A4 反馈三分层 / A5 复测 / A6 指标 | 借 | 同 |
| **48 算子任务集** | "榜单运营不借" | **可借为 Ascend 架构的真实 workload 集**：`datasets/ops_src` 的 baseline + 冻结测试 + golden，转写为 `tilelang` kernel_tl.py 任务 |
| **Ascend C 基线** | "硬件栈不借" | TileLang 后端让 910C 可跑，**基线可换 TileLang**（用 Ascend C 原实现做 ref/对照，TileLang 做 student） |
| AscendForge 集群编排 / CANN 工具链细节 | 不借 | 仍不借（编排层与 ForgeKernel 单机定位不符；CANN 由 TileLang ascend backend 内部处理） |

### 新增落地项（相对前八节）

- **A8（P1）Ascend arch 支持**：`arch.py` 加 `ascendNNNx` token 解析 + `Arch` 分派；`lang_mode` 不变
  （仍 `tilelang`）。**纯解析、无 GPU 可单测**（`parse("ascend910c")` 不抛、`sm_code()` 给 ascend target）。
  > ✅ **已落地**：`arch.parse` 认 `ascendNNNx`（`Arch.family="ascend"`）；`sm_code` 对 ascend 抛错（不喂 nvcc）；
  > `supports` 对 ascend 抛 category error、`unsupported` 返回 `[]`；`available_arches` 认 ascend 目录。
  > `tests/test_arch.py` +8 项。
- **A9（P2）`hw_kb/tilelang/ascend910c/`**：用 AscendGYM Batch1 的真实 shape 建 KB 骨架，标 `PARTIAL`
  待 910C 探针（与 sm12x 的 PARTIAL 同法）。
  > ✅ **已落地（骨架）**：`hw_kb/tilelang/ascend910c/index.md`（空 ledger，msprof 计时、Cube/DMA/SIMD
  > 接口、CANN/torch_npu/Bisheng 版本口径）；`measure_kb_entries.KB_ARCH_NON_CUDA={"ascend910c"}`
  > （脚本拒绝并对 ascend 给明确提示）；kb_lint 0、test_tilelang_mode/test_kb_arch/test_arch 104 passed。
  > 数值待 910C 探针升 WORKS。
- **A10（P2）任务转写**：AscendGYM 的 ops_src baseline → ForgeKernel task（Ascend C 做 ref / TileLang
  做 student），复用其冻结测试 + golden。

> 诚实边界：TileLang 的 Ascend 后端**是否在本机/目标 910C + CANN 版本上真能编过、跑对**，需在 910C
> 上实测（本机无 NPU）。上述 A8 是纯解析可单测；A9/A10 的 KB/任务在无 910C 时只能建 PARTIAL 骨架。

### 修正后的一句话

**昇腾能用 TileLang 把这个来源从"只借方法论"提升为"方法论 + 真实 workload 集都能借"**：ForgeKernel
只需 **① 加 Ascend arch token 解析（A8，纯代码可测）② 建 `hw_kb/tilelang/ascend910c/`（A9，PARTIAL）
③ 转写 AscendGYM 任务（A10）**，就能在 tilelang 模式下评测 Ascend NPU——硬件栈不再是障碍，AscendGYM
的 48 算子真实 shape 反而成了现成的 Ascend 负载。

---

## 十、功能增量量化（能加多少）

对照 ForgeKernel 现状（已核：源码 88 文件 / 45K 行，测试 103 文件 / 38K 行，KB 261 / 47K 行；
`iter/token-cost` 记账不存在、arch 只认 `smNN`、task 仅 3 个）。AscendGYM 的机制按**新增 / 对齐 /
不适用**归类，给工作量与门槛：

| 项 | 性质 | 新增功能 | 工作量 | 无 GPU 可测 | 优先级 |
|---|---|---|---|---|---|
| **A1 STS**（预算感知加速比公式） | **真新增**（现无预算/早晚概念） | 新指标 `sts()` + 接 search_loop 报告 | 1 新模块 ~150 行 + ~15 单测 | ✅ | P0 |
| **A2 token 记账纪律** | **真新增**（现无 LLM token 成本） | `IterationRecord` 加 `cumulative_tokens/tokens_available`；unavailable 语义 | ~60 行改 + ~10 单测 | ✅ | P0 |
| **A3 经验分类 + 正增益才入 KB** | 对齐增强（`harvest.py` 已有沉淀） | strategy/code 分类 + reward>阈值门槛 | ~80 行 + ~8 单测 | ✅（抽取）/ 真验证需 GPU | P1 |
| **A4 反馈三分层** | 对齐（`parse_eval` 已有 PASS/FAIL） | 归一 `{build_ok,correct,perf}` | ~40 行 + ~6 单测 | ✅ | P1 |
| **A5 终局复测不计预算** | 对齐（复测/NEUTRAL 已有） | 口径明确：re-eval 不进改进序列 | ~30 行 + ~4 单测 | ✅ | P2 |
| **A6 CTG/fast_p/GM** | 对齐增强（有多基线对比） | 3 个聚合指标 | ~100 行 + ~10 单测 | ✅ | P2 |
| **A7 难度分级 + 上下文** | 对齐（task 已有 arch/shape） | difficulty 字段 + 部署上下文元数据 | ~50 行 + ~5 单测 | ✅ | P2 |
| **A8 Ascend arch token** | **真新增**（arch 只 `smNN`） | `arch.py` 解析 `ascendNNNx` + target 分派 | ~80 行 + ~10 单测 | ✅ | P1 |
| **A9 `hw_kb/tilelang/ascend910c/`** | **真新增**（无 ascend 树） | KB 骨架（Batch1 真实 shape，PARTIAL） | 脚手架 + N 份 md | ✅ 骨架 / 数值需 910C | P2 |
| **A10 AscendGYM 任务转写** | **真新增**（现 3 个 task） | +17（Batch1）→ 最多 +48 task | 大（每个 baseline+测试+golden） | ⚠️ 需 910C 真跑 | P2 |

**合计（可无 910C 全做完的部分：A1–A8）**：约 **7 项新功能/对齐 + 1 项 Ascend 解析**，代码约
**600–700 行 + ~70 单测**，全部无 GPU 可单测；其中 **A1/A2 是真补"成本维度"空白**（价值最高）。
**需 910C 才能完成的部分（A9 数值 + A10 真跑）**：KB 骨架与任务转写可先建 PARTIAL，读数待 NPU。

**"增加多少"最保守的诚实表述**：*不带 910C 硬件，AscendGYM 能给 ForgeKernel 增加 **8 个可落地项**
（A1–A8），全部纯代码 + 单测、无 GPU 可验证，其中 **2 个（A1 STS / A2 token 记账）填补现有"只有性能比、
零成本维度"的真空白**；* 带 910C 则再加 **Ascend 架构 KB（A9）+ 最多 48 个真实算子任务（A10）**。
