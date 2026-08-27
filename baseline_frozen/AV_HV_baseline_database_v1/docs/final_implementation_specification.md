# AV-HV 基准仿真数据库设计规范

日期：2026-08-05  
状态：最终实施依据，已获用户批准  
方法学来源：`Literature_review_methodology_AAP_journal_style_three_reviewer_corrected_final.docx`

## 1. 目标

基于论文 Chapter 4 中定义的 complete information（CI）、open-loop commitment（OL）、frozen-belief feedback（FB）和 unilateral belief updating（BU）四种信息条件，实际实现并运行可复现的 Python 仿真，生成 54,000 次基准运行及其完整审计数据。第一阶段只交付数据库、生成代码和分析指南，不提前撰写 Results 结论，也不运行 Appendix D 的敏感性分析。

数据库必须由可执行模型真实生成，不得手工构造、删选或修改结果。任何生产运行前的技术修正必须源于公式歧义、实现错误或预先定义的质量检查，不能为了获得期望方向或“更好看”的结果调参。

## 2. 实验范围

### 2.1 基准实验矩阵

- 500 个三维 Latin hypercube scenarios；
- 3 种 AV preference profiles：safety-oriented、balanced、efficiency-oriented；
- 9 种真实 HV latent states：3 种 behavioural profiles 与 3 种 response-onset delays 的笛卡尔积；
- 4 种 information conditions：CI、OL、FB、BU；
- 总运行数：`500 × 3 × 9 × 4 = 54,000`；
- master seed 固定为 `2026`，写入 `config.json`、`scenarios.csv` 和生产日志。

### 2.2 本阶段不包含

- Appendix D robustness variants；
- 真实轨迹数据校准；
- population significance tests；
- Results 章节正文、最终论文图和结论性解释；
- 将模型输出解释为真实道路事故概率。

## 3. 计算环境

在项目目录创建独立 Python 3.12.13 虚拟环境，不修改 Codex 共享运行时。核心版本与 Appendix E 保持一致：

- NumPy 2.5.1；
- SciPy 1.18.0；
- pandas 3.0.3；
- Matplotlib 3.10.8。

Jupyter、pytest 及其依赖使用生产环境实际安装版本，并由最终 `requirements.txt` 完整冻结。生产运行同时记录 `sys.executable`、Python 来源、Windows 版本、操作系统架构、locale、时区、文本编码、全部实际包版本、配置哈希、源代码树哈希、开始/结束时间和退出状态。

当前工作目录没有有效 Git 仓库，因此不得虚构 commit id。`git_commit` 记录为 `null`，由对规范化源代码文件计算的 `source_tree_sha256` 作为正式代码身份标识；如果后续在有效 Git 仓库中生产运行，则同时记录真实 commit id。

## 4. 数据生成规则

### 4.1 Scenario bank

使用 SciPy 1.18.0 的 `scipy.stats.qmc.LatinHypercube` 生成 500 个三维 LHS 点。构造参数固定为：

```python
qmc.LatinHypercube(
    d=3,
    scramble=True,
    strength=1,
    optimization=None,
    rng=np.random.default_rng(2026),
)
```

维度顺序固定为 `[v_A_initial, closing_speed_initial, safety_margin_initial]`。生成的 unit-hypercube rows 不再排序或优化，按原始行顺序分配 `SCN0001` 至 `SCN0500`。区间映射使用 `lower + u * (upper - lower)`，不在映射阶段提前舍入。三个区间为：

- AV initial speed：22–30 m/s；
- initial closing speed：−3–3 m/s；
- initial safety margin：−15–15 m。

HV initial speed、rear gap 和位置严格按 Equations (3a)–(3b) 推导，不能独立抽样。`scenarios.csv` 同时保存三个原始 `[0,1)` LHS coordinates 和映射后的输入值。相同 `scenario_id` 在全部 AV profiles、真实 HV states 和 information conditions 中重复使用。

### 4.2 Baseline constants

核心常数采用 Chapter 4 与 Appendix A 的基准值，包括：`Δt = 0.10 s`、`ΔT_d = 0.50 s`、`T_W = 3.0 s`、`T_L = 6.7 s`、`T_R = 2.0 s`、`T_B = 2.0 s`、`a_adj = a_block = 1.0 m/s²`、`a_yield = −2.0 m/s²`、`v_max = 33.3 m/s`、`1 − α = 0.95`、`σ_a = 0.50 m/s²` 和 neutral prior。

### 4.3 Condition invariants

- CI 使用真实 latent state；
- OL 仅在初始 epoch 求解，并冻结完整 A2/A3 schedule；
- FB 保持初始 prior，但从自身 realised physical state 重新求解；
- BU 从自身 realised state 出发，按不重叠 observation intervals 更新 posterior 后重新求解；
- `k = N_d` 的更新只用于 terminal posterior reporting，不产生第七次决策；
- merge initiation 后策略 committed，不再更新 belief 或重新规划；
- H1/H3 在全局时钟上第一个不早于 nominal delay 的 integration instant 启动，replanning 不重置时钟。

## 5. 数据库结构

所有标识符、字段、枚举和提交材料均使用英文。缺失值在 CSV 中使用空字段，并在 `dictionary.csv` 明确说明；分析时由 pandas 读取为 NA。布尔指标统一存为 0/1。

`config.json` 是所有会改变仿真结果或输出身份的设置的唯一运行时来源。Python 源代码不得为这些字段提供隐藏默认值。配置由版本化 JSON Schema 验证：缺失必需字段、未知字段、非法枚举、权重和不为一、prior 和不为一、非正时间步或不兼容时间网格均使运行立即失败。配置至少完整包含：

- schema、model 和 output-format versions；
- master seed、LHS function、`d`、`scramble`、`strength`、`optimization`、维度顺序、上下界、映射方法和 scenario-id 规则；
- integration、decision、waiting、transition、response-pulse 和 buffer timing；
- vehicle geometry、speed/acceleration bounds、spacing 和 headway；
- 全部 AV/HV profiles、utility weights、normalisation bounds 和 tie tolerance；
- 九个 latent states 的固定顺序、neutral prior anchor 和九个概率；
- posterior likelihood scale、安全概率阈值及 observation/update rules；
- A1/A2/A3、H1/H2/H3 ordering、tie-breaking、no-trigger、conflict fallback、commitment 和 terminal rules；
- missing-value、row/column ordering、float、JSON、newline 和 gzip serialization rules。

### 5.1 `scenarios.csv`

一行对应一个 contextual scenario，共 500 行。主键为 `scenario_id`。至少包含 LHS coordinates、三项原始输入、所有推导初始状态、master seed、scenario-bank id 和 design variant。

### 5.2 `game_instances.csv`

一行对应一次完整运行，共 54,000 行。主键为 `run_id`；唯一组合为 `scenario_id + av_profile + true_hv_profile + true_delay + information_condition`。保存最终策略、realised HV response、completion/deferral、waiting、margin、TTC、conflict、control effort、belief terminal diagnostics 和运行状态。

### 5.3 `decisions.csv`

一行对应一个实际执行的 pre-merge decision epoch。复合键为 `run_id + decision_epoch`。保存 realised physical state、belief id、feasible action set、selected AV action、selected trigger、predicted response、realised response、safe probability、selected utility 和 execution status。

### 5.4 `beliefs.csv`

采用 Appendix E 的 long format：一行对应一个 `run_id + decision_epoch + latent_state_id`。保存 prior、log likelihood、posterior、true-state flag、posterior safe probability、modal response 和 update-opportunity flag。CI、OL 和 FB 也保留必要的 belief records，以支持条件不变量审计。

### 5.5 `trajectories.csv.gz`

一行对应 selected realised trajectory 的一个 integration step。保存 `run_id`、`step_index`、time、epoch、phase、positions、speeds、requested/effective accelerations、gap、closing speed、required gap、margin、exposure、TTC 和 terminal reason。使用 gzip 无损压缩。

### 5.6 `policy_pairs.csv.gz`

完整保存每个 decision epoch 的 candidate-plan、latent-state-specific HV best response、candidate utility components、minimum predicted margin、safe probability、feasibility、tie-breaking 和 candidate terminal status。该表是决策审计层，不用于直接计算主要 Results。使用流式写入和 gzip 压缩，避免内存峰值。

### 5.7 元数据文件

- `dictionary.csv`：每个 stored variable 的 definition、unit、dtype、allowed values、table、role、missing rule 和 methodology source；
- `config.json`：上述完整配置，采用稳定 JSON key 顺序；
- `config.schema.json`：配置字段、类型、约束与 additional-properties prohibition；
- `manifest.json`：不含墙上时钟时间的稳定数据清单，保存文件行数、大小、`content_sha256`、`file_sha256`、配置哈希和代码版本；
- `run_metadata.json`：解释器来源、平台、locale、时区、实际包版本和真实开始/结束时间；
- `requirements.txt`：冻结生产环境；
- `production_run.log`：环境、测试、pilot、生产运行与异常记录。

### 5.8 确定性序列化与双层哈希

科学复现以标准化数据内容一致为主要标准，压缩文件字节一致为冻结环境内的附加工程保证：

- 所有表定义固定列顺序和主键行顺序；
- CSV 使用 UTF-8、LF (`\n`) 换行、逗号分隔、最小必要引号、空字段表示缺失值、布尔值 `0/1` 和统一 `.12g` 浮点格式；
- JSON 使用 UTF-8、`sort_keys=True`、固定两空格缩进、LF 换行和 `allow_nan=False`；
- gzip 使用固定 compression level 6、`mtime=0`、空 original-filename header 和单一 stream；
- `content_sha256` 对标准化的未压缩 CSV bytes 计算，是跨重新压缩的主要一致性证据；
- `file_sha256` 对最终磁盘文件计算，用于传输与文件完整性检查；
- `config_sha256` 对 canonical compact JSON (`sort_keys=True`, separators `(',', ':')`) 计算；
- `source_tree_sha256` 对按相对路径排序的提交源文件及其规范化 bytes 计算；
- 含真实时间的 `run_metadata.json` 和 `production_run.log` 不参加逐字节复现断言。

## 6. 软件结构

代码按职责分离：

- `config.py`：加载并验证配置；
- `scenario_design.py`：LHS 与初始状态推导；
- `dynamics.py`：kinematics、bounds、gap、margin 和 TTC；
- `policies.py`：A1/A2/A3 与 H1/H2/H3 schedule；
- `utilities.py`：normalisation 与 AV/HV utilities；
- `solver.py`：HV best response、feasibility 和 AV selection；
- `beliefs.py`：likelihood、log-sum-exp posterior 和 diagnostics；
- `conditions.py`：CI/OL/FB/BU execution engines；
- `outcomes.py`：run-level outcomes 与 denominator rules；
- `writers.py`：流式、原子化 CSV/GZIP 输出；
- `run_pilot.py`、`run_baseline.py`：命令入口；
- `analyze_baseline.py`：不带结论的标准化结果汇总；
- `tests/`：对应 Appendix C 的 verification suite。

## 7. Pilot 与配置冻结

先运行 50 个 scenarios，即 5,400 个 pilot runs。pilot 不进入正式数据库。通过以下质量门后才能冻结配置：

- 运动学手算一致；
- acceleration/speed clipping 正确；
- response delays 映射为 0.80、1.30 和 1.50 s；
- posterior 非负且和为 1；
- CI point-mass invariant；
- OL schedule freezing；
- FB frozen-belief invariant；
- terminal update 不产生第七次 action；
- no-exposure 和 no-closing missing-value rules；
- 每项保留动作至少在某个设计状态中具有 feasible 或 selected support；
- waiting dominance 被量化并报告；
- 每个 matched cell 存在四个 information conditions；
- 相同冻结环境、源代码与配置的 pilot 具有相同主要表 `content_sha256`；确定性序列化的数据文件同时具有相同 `file_sha256`。

若失败，仅允许修正实现错误或方法学歧义。所有修正写入 `pilot_validation_report.md` 和配置变更记录；修正后从头重跑 pilot。通过后生成只读 frozen config，并从 seed 2026 重新生成正式 scenario bank。

## 8. 正式运行与验收

正式生产过程采用确定性排序和流式写入。每个输出先写临时文件，通过行数、键、schema 和内容检查后原子重命名。验收要求：

- `scenarios.csv` 恰好 500 行；
- `game_instances.csv` 恰好 54,000 行；
- 每个 matched design cell 恰好包含 CI、OL、FB、BU；
- 所有主键唯一、外键可解析；
- trajectory、decision、belief 和 policy records 与 run terminal status 一致；
- 所有 posterior sums、boundary rules 和 Appendix C tests 通过；
- 不存在未解释的 NaN、inf、重复 observation interval 或 post-commit decision；
- 从清洁环境执行相同配置可再生成相同 scenarios 和 run-level outcomes；
- 所有稳定数据和配置文件写入 manifest，并分别计算适用的 content、file、config 或 source-tree SHA-256；
- 重新压缩后允许 `file_sha256` 改变，但 `content_sha256` 必须保持不变；冻结生产环境的直接重跑应同时保持稳定数据文件的 content 与 file hashes。

## 9. Results 分析支持

本阶段提供 Python CLI 和 Jupyter Notebook，但不代写结论：

- RQ1：筛选 CI，按 AV profile、HV profile 和 delay 汇总 decision、completion、margin、TTC 和 effort；
- RQ2：在相同 scenario/profile/state 上配对 FB 与 OL，计算 policy transitions 和 matched differences；
- RQ3：配对 BU 与 FB，计算 mitigation、harm、prediction error、posterior trajectories 和 numbers at risk；
- secondary：配对 CI 与 BU，描述 remaining information gap。

主要报告 effect sizes、percentage-point differences、paired medians、IQR、transition matrices 和明确 denominators。基准分析不做 population p-value tests；重复 LHS banks 和参数变体保留给后续 sensitivity analysis。

## 10. 语言与交付

潜在提交材料使用英文：代码、注释、变量名、CSV、dictionary、config、manifest、README、日志和 Notebook。个人操作指南使用中文，文件名为 `Database_and_Results_Guide_CN.docx`。

最终交付项目文件夹及 ZIP 归档。ZIP 包含数据库、源代码、测试、Notebook、配置、元数据、日志、英文 README 和中文指南。不会包含 `.venv`，但可通过 `requirements.txt` 重建。

## 11. 已知解释边界

结果只代表指定模型和设计空间中的 model-implied comparisons。无真实数据校准时，不得把完成率、冲突率、belief accuracy 或 safety measures 表述为现实交通总体估计。模型验证、真实驾驶人适用性和 Appendix D sensitivity analysis 属于后续工作。

## 12. 最终实施冻结条款

本节记录 pilot 验收后确定的最终工程规则。它与前述方法学定义共同构成正式生产运行的唯一实施依据。

### 12.1 配置顺序语义

`config.json` 必须完整保存所有会改变结果的参数、权重、阈值、边界、策略与输出规则。JSON object 的物理 key 顺序不承载模型语义，因为规范化 JSON 会使用 `sort_keys=True`。所有有意义的顺序只由显式数组定义，包括：

- `av_profile_order`、`hv_profile_order` 和 `information_condition_order`；
- `delay_order_s`、`latent_states` 和 `belief.state_order`；
- `lhs.dimension_order`；
- AV/HV action order 与 leader/follower tie-breaking order；
- 每张表的 `columns` 和 `row_sort`。

配置经过 key sorting、缩进变化或 UTF-8 规范化后必须仍能通过同一 JSON Schema 和 semantic validator，并生成相同的 canonical `config_sha256`。

### 12.2 LHS 与解释器身份

正式 scenario bank 只能使用已声明的 SciPy 1.18.0 `LatinHypercube` 构造、NumPy `default_rng(2026)`、三维固定顺序和线性区间映射。不得在生成后排序、筛选或舍入。运行元数据同时记录 Python executable 的绝对路径、CPython 版本、操作系统、architecture、locale、timezone、filesystem/preferred encoding、实际包版本、`config_sha256` 和 `source_tree_sha256`。当前目录没有有效 Git repository，因此 `git_commit` 固定记录为 JSON `null`，不得虚构 commit。

### 12.3 逐场景 checkpoint 与恢复

正式 500-scenario 运行先在 `data/staging/SCNxxxx` 生成六张场景片段表。每个片段恰好包含一个 scenario 和 108 个 game instances。六张表全部原子关闭后，最后写入 `checkpoint.json`。恢复时只有同时满足以下条件的片段才可复用：

- scenario id 与预期一致；
- frozen `config_sha256` 与生产启动时一致；
- `source_tree_sha256` 与生产启动时一致；
- 六张表的 filename、byte size 和 `file_sha256` 与 checkpoint 一致；
- checkpoint 状态为 `complete`。

无 checkpoint、身份不匹配或文件被修改的片段必须从该 scenario 起重新计算。最终表按 `SCN0001` 至 `SCN0500` 顺序合并；普通 CSV 只保留一次 header，gzip 片段必须先解压再写入一个固定 metadata 的单一 gzip stream，不得以多 stream 拼接代替。最终六表需要独立再合并一次并比较 row count、`content_sha256` 和 `file_sha256`。

### 12.4 Pilot 验收与冻结决定

两个独立 50-scenario pilot 均完成 5,400 个 game instances，并通过关系、posterior、condition balance、missingness、no-seventh-action 和 action-support 检查。两次运行的配置与源码身份一致，六张科学数据表、变量字典、配置快照、schema 和英文验证报告的稳定文件哈希全部匹配；两个 `.csv.gz` 的未压缩内容哈希和实际文件哈希也均匹配。

Pilot 显示 A1、A2 和 A3 均有 selected support，同时 A3 占多数，safety-oriented profile 表现出完整等待 dominance。BU posterior 确实更新，但只在少量 pilot cells 中改变最终动作。以上属于需要如实报告的模型行为，不构成实现错误，也不得成为事后调整 utility weights、posterior-safe threshold 或 tie order 以制造偏好结果的理由。参数因此保持原值并冻结。

### 12.5 字节级输出规范

稳定科学表固定使用 UTF-8、LF、最小引用、声明列序、声明行序、空字段缺失值、0/1 布尔值和 `.12g` 浮点格式。JSON 固定使用 UTF-8、sorted keys、两空格缩进、LF 结尾和 `allow_nan=False`。gzip 固定使用 compression level 6、`mtime=0`、空 filename header 和单一 stream。只有 `run_metadata.json` 与运行日志中的时间、路径和 elapsed time 被视为 volatile；任何科学数据表、配置、schema、字典或验证报告的稳定哈希差异都必须调查。
