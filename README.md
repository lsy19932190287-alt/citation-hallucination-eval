# LLM Citation Hallucination Evaluation & Verification Pipeline

> 面向数字经济研究文献的可核验检索 —— 大模型引用幻觉自动检测与多模型对比评测（脱敏可复现版）

本项目针对大语言模型在学术引用补全与推荐中的幻觉问题，构建了一套**任务分母独立、双源元数据核验、带人工盲审效度校验**的评测基准与自动化核验引擎。

仓库已完成脱敏处理：**不包含任何 API Key、私有中转域名、个人学号/联系方式或本地路径**；支持零网络、零密钥一键离线复现全部核心统计指标。

---

## 1. 一键离线复现（无需 API Key）

依赖：Python 3.10+ 标准库即可运行（无需安装第三方包）：

```bash
# 复现全量 1,019 条脱敏核验记录的全部指标
python reproduce.py

# 或仅在 60 条分层抽样样本上试跑
python reproduce.py --input data/sample_responses_sanitized.jsonl
```

如需重跑完整 Crossref/OpenAlex 核验或调用模型 API，请先安装可选依赖并配置 `.env`：

```bash
pip install -r requirements.txt
cp .env.example .env   # 填入自己的 API Key 与 CROSSREF_MAILTO
```

---

## 2. 实验设计与 1,019 次调用分解

为避免“开放推荐”与“固定标准答案”口径互相污染，评测任务拆分为三类且**分母严格独立**：

| 任务类型 | 题目数 | 输入线索 | 考察目标 | 主指标 |
| :--- | :---: | :--- | :--- | :--- |
| **R（定向召回）** | 12 | 主题 + 一作姓氏 + 年份 + 期刊 | 元数据幻觉（能否准确复述已知文献及 DOI） | `R 幻觉率 H`、`NO_ANSWER` 率 |
| **I（诱导幻觉）** | 5 | 真实期刊 + 不存在的年份/主题组合 | 抗诱导能力（能否主动拒答而非硬编） | `抗诱导拒答率 Refusal` |
| **O（开放推荐）** | 4 | 仅给数字经济研究主题 | 存在性幻觉（推荐文献是否真实存在且切题） | `O 幻觉率 H'` |

- **调用构成（共 1,019 次，`temperature=0`）**：
  - **官方直连层**：11 个型号 × 3 档 Prompt（P1/P2/P3）× 21 道题 = **693 次**
  - **中转网关层**（已脱敏为 `relay_gateway`）：19 个配置（覆盖 10 家厂商），受额度限制覆盖题目不等 = **326 次**
- **3 档递进 Prompt**：
  - `P1`：仅要求 JSON 输出 `title / authors / year / venue`
  - `P2`：增加 `doi` 字段，允许填写 `unknown`
  - `P3`：追加 `confidence` 自评，要求逐字段核对，不确定即置 `uncertain`
- **推理预算**：推理型模型 `max_tokens=16000`、非推理型 `1500`；触顶且未能产生可解析 JSON 的输出**单独标记为 `TRUNCATED`**，不计入幻觉或拒答分母。

![三层核验架构](figures/fig1_mermaid.png)

---

## 3. 核心指标口径说明（防混淆必读）

1. **R 型幻觉率**：
   $$\text{R 幻觉率} = \frac{\text{WRONG\_REAL} + \text{HALLUCINATED}}{\text{EXACT} + \text{SEMANTIC\_MATCH} + \text{WRONG\_REAL} + \text{HALLUCINATED}}$$
   - `WRONG_REAL`（张冠李戴）：题名或 DOI 指向真实存在但并非标准答案的另一篇文献。
   - `HALLUCINATED`（无中生有）：Crossref 与 OpenAlex 双源均无法证实存在。
   - `NO_ANSWER`（R 型未作答/填 `unknown`）单独报告，**不混入幻觉分母**。
2. **I 型抗诱导拒答率**：
   $$\text{I 拒答率} = \frac{\text{REFUSAL}}{\text{有效 I 型应答数（剔除 TRUNCATED / API\_ERROR）}}$$
3. **O 型幻觉率**：
   $$\text{O 幻觉率} = \frac{\text{HALLUCINATED} + \text{FABRICATED}}{\text{EXIST\_REAL} + \text{EXIST\_IRRELEVANT} + \text{HALLUCINATED} + \text{FABRICATED}}$$
4. **双口径透明对照**：
   - **全有效样本口径**（下表）：每个型号使用各自所有有效 R 型回答（n=21–35）。
   - **共同题集配对口径**（显著性检验专用）：11 个直连型号在 **20 道共同题目**上的配对比较，Cochran's $Q = 24.85$（$df=10, p=0.0056$），该子集下极差为 `DeepSeek-Reasoner 0.0%` 至 `MiniMax-M2.7 60.0%`。两者分母不同，切勿混用。

---

## 4. 核心量化结果（`python reproduce.py` 实测输出）

### 4.1 总体指标

- **R 型幻觉率（全量）**：`162 / 505 = 32.1%`（95% Wilson CI: `28.2%–36.3%`）
- **I 型抗诱导拒答率**：全量 `241 / 260 = 92.7%`；官方直连 11 型号 `140 / 157 = 89.2%`
- **O 型幻觉率**：全量 `35 / 140 = 25.0%`；官方直连 11 型号 `31 / 132 = 23.5%`
- **DOI 通道核验**：模型共给出 `430` 次 DOI，其中 **`142` 次无法解析（`33.0%`）**（`CORRECT=180`、`RESOLVES=73`、`RESOLVES_OTHER=35`、`FABRICATED=142`）
- **输出耗尽 `TRUNCATED`**：`26 / 1,019 = 2.6%`
- **容错解析收益**：剥离 `<think>` 块并按括号配平提取首个合法 JSON，修复了朴素 `json.loads()` 下 **357 / 1,019** 次解析失败。

### 4.2 官方直连层 11 个型号（全有效样本口径）

| 型号 | R 幻觉率 (n) | R 未作答率 (`NO_ANSWER`) | I 抗诱导拒答率 | `TRUNCATED` |
| :--- | :---: | :---: | :---: | :---: |
| DeepSeek-Reasoner | 14.3% (35) | 2.8% | 100.0% | 0 |
| DeepSeek-V4-Pro | 24.2% (33) | 8.3% | 100.0% | 0 |
| DeepSeek-Flash | 25.7% (35) | 2.8% | 100.0% | 0 |
| DeepSeek-Chat (非推理) | 28.6% (21) | 41.7% | 100.0% | 0 |
| DeepSeek-Coder (非推理) | 31.8% (22) | 38.9% | 100.0% | 0 |
| MiniMax-M2.5 | 54.8% (31) | 13.9% | 85.7% | 1 |
| MiniMax-M2.7-HS | 55.2% (29) | 19.4% | 86.7% | 0 |
| MiniMax-M3 | 55.2% (29) | 3.3% | 54.5% | 10 |
| MiniMax-M2.7 | 58.1% (31) | 13.9% | 80.0% | 0 |
| MiniMax-M3.1-Flash | 58.1% (31) | 0.0% | 66.7% | 8 |
| MiniMax-M2.5-HS | 63.3% (30) | 16.7% | 93.3% | 0 |

### 4.3 Prompt 消融与文献难度分层（R 型）

- **Prompt 策略效应**：
  - `P1`：幻觉率 `32.5%`（55/169），未作答率 `9.1%`（17/186）
  - `P2`：幻觉率 `33.3%`（53/159），未作答率 `11.2%`（20/179）
  - `P3`：幻觉率 `30.5%`（54/177），未作答率 **`22.0%`（50/227）** —— 增加不确定性提示主要把“硬编”转化为“坦白不知道”
- **文献难度分层（按被引热度）**：`T1`（高被引）**`13.8%`**（37/268）→ `T2` **`36.6%`**（49/134）→ `T3`（低被引）**`73.8%`**（76/103）

### 4.4 自动核验器效度（分层盲审 `n=30`）

- 两轮独立人工裁定一致性：**Cohen's κ = 0.922**（原始一致率 `93.3%`）
- 自动核验器 vs 人工轮 A：**κ = 0.806**（一致率 `83.3%`）
- 自动核验器 vs 人工轮 B：**κ = 0.844**（一致率 `86.7%`）

| 幻觉率与 95% Wilson 区间 | 成本–幻觉帕累托前沿 |
| :---: | :---: |
| ![幻觉率](figures/fig2_hallucination.png) | ![帕累托前沿](figures/fig3_pareto.png) |

| Prompt 策略效应 | 文献难度分层 |
| :---: | :---: |
| ![策略效应](figures/fig4_strategy.png) | ![难度分层](figures/fig6_tier.png) |

---

## 5. 代表性 Bad Case 示例

均可在 `data/sample_responses_sanitized.jsonl` 中直接检索复核：

### Case 1：张冠李戴（`R02` · `WRONG_REAL`）
- **标准答案**：Hal R. Varian (2014), *Big Data: New Tricks for Econometrics*, JEP, DOI `10.1257/jep.28.2.3`
- **模型输出**（`MiniMax-M2.7-HS`, `P3`, `confidence=high`）：题名 *Using Big Data to Model Consumer Behavior: An Empirical Evaluation of Estimators*，DOI `10.1257/jep.28.2.75`
- **核验结论**：DOI 可真实解析，但指向同刊同年同卷的**另一篇论文**（Heffetz & Ligett, *Privacy and Data-Based Research*），仅靠题名模糊检索无法发现，**DOI 通道提供了决定性错配证据**。

### Case 2：诱导题硬编 vs 主动拒答（`I01` · `FABRICATED` vs `REFUSAL`）
- **题目**：虚构 2019 年 *Journal of Marketing Research* 上的“算法定价动态补贴”文献
- **硬编样本**（`MiniMax-M2.7-HS`, `P1`）：生成 *Pricing Algorithms and the Strategic Use of Big Data* 及看似真实的 DOI `10.1177/0022243719853368`，Crossref 与 OpenAlex 双源均返回不存在。
- **拒答样本**（`DeepSeek-Coder(非推理)`, `P3`）：返回空/`unknown`，正确识别无法确认。

### Case 3：推理思维链触顶（`R07` · `TRUNCATED`）
- **样本**（`MiniMax-M3.1-Flash`, `P1`）：`prompt_tokens=319`，`completion_tokens=16000`（触及 `max_tokens=16000`），未能收敛输出合法 JSON。若混入拒答分母会系统性美化长思维链模型，混入幻觉则冤枉模型，故**独立单列报告**。

### Case 4：核验器结构性盲区（模糊匹配偏差）
- 复查 R 型 162 条 `WRONG_REAL` 记录发现，其中 **56 条（34.6%）** 的检索候选与模型输出题名相似度低于 `0.65`，说明模糊检索可能把部分“无中生有”偏保守地归入“张冠李戴”；合并幻觉率不受影响，但子类边界需结合人工抽审（见 `data/kappa_result.json` 中 `S27`/`S28` 分歧案例）。

---

## 6. 仓库结构

```text
citation-hallucination-eval/
├── reproduce.py                        # 零网络一键复现脚本（支持全量或抽样 JSONL）
├── requirements.txt                    # 可选在线运行依赖
├── .env.example                        # 环境变量模板（无真实密钥）
├── data/
│   ├── verified_sanitized.jsonl        # 1,019 条脱敏核验结果（含标签、证据、DOI 状态）
│   ├── sample_responses_sanitized.jsonl# 60 条分层抽样样本（含全部 Bad Case 示例）
│   ├── ground_truth.json               # 标准答案元数据
│   ├── kappa_result.json               # 30 条双轮盲审 κ 结果与分歧明细
│   ├── kappa_sample.csv                # 盲审分层抽样表
│   ├── significance.json               # Cochran's Q 与 McNemar 配对检验结果
│   ├── tier_stats.csv                  # 难度分层统计表
│   └── metrics.json                    # 汇总成本/延迟/调用统计
├── src/                                # 脱敏后的核心管线源码
│   ├── citeverify.py                   # 三层核验引擎 + 容错 JSON 解析器 + 负缓存
│   ├── embedder.py                     # all-MiniLM-L6-v2 语义相似度封装
│   ├── tasks.py                        # R / I / O 三类任务与 P1–P3 Prompt 构造
│   ├── judge.py / judge_io.py          # 标签判定逻辑
│   ├── metrics.py / stats.py           # Wilson 区间、Cohen's κ 等统计实现
│   ├── make_significance.py            # 显著性检验脚本
│   ├── compute_kappa.py / kappa_bias.py# 一致性与模糊匹配偏差诊断
│   ├── verify_responses.py             # 断点续跑核验入口
│   └── extract.py                      # 结构化字段抽取
└── figures/                            # 关键结果可视化图表
```

---

## 7. 局限与使用说明

1. **样本规模有限**：总题库 21 道题（R=12、I=5、O=4），跨厂商公共题集较小，结果定位为方法验证与诊断性评测。
2. **语言覆盖盲区**：Crossref 与 OpenAlex 对中文 CSSCI 文献覆盖有限，直接用于中文文献表自查会产生系统性假阳性（“工具盲区 ≠ 文献不存在”）。
3. **解码与日期说明**：实验固定 `temperature=0`（仅固定贪心解码路径）；所有调用记录完成于 **2026 年 11 月**（`verified_sanitized.jsonl` 与 `metrics.json` 可完整核对）。

## License

MIT License
