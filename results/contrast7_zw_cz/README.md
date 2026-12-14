# contrast7：按 RL 侧审计改写 agentic-tools

## 结论（2026-12-14）

**dev 准则与内容门槛都通过，按登记规则发布；全量生成与导出进行中。不动用 holdout。**

依据是 `rubric_judge_audit.md`（RL 侧对 judge 日志的审计）：rubric 把参考答案写死（指定
名称、背景事实、每一步推导和机制）、同一事实拆成多条、近义的风格项反复出现、题目数据自相
矛盾时仍强迫标准答案、对等价表达和符号约定不宽容、Pitfall 连"提到过"都罚。contrast7 仍以
`agentic-tools` 为基底（不经过 contrast2），把每题改写成短而不重复的清单。这是这一系列里第一个
按事先登记的门槛通过、不需要覆盖的版本。

| dev 600（zw-cz 默认 judge，官方 forward） | 答对 | contrast7 胜/负（双方都作答） | p |
|---|--:|--:|--:|
| baseline（存档 / 同轮重判） | 366 / 368 | 56/44，54/43 | 0.27，0.31 |
| agentic-tools（基底） | 356 | 59/38 | 0.042 |
| contrast2 | 383 | 41/47 | 0.59 |
| contrast4 | 390 | 38/51 | 0.20 |
| contrast5 | 371 | 47/40 | 0.52 |
| **contrast7** | **376** | | |

相对基底的提升在 5% 水平上显著；领先 baseline 约 1.7 个百分点，不显著，远未达到动用
holdout 的条件（+3.7 个百分点且 p<0.05）。

| RaR 试跑 200 题（同一批 UID） | 每题条数 | 每题 Essential | Essential 权重占比 | 有 Pitfall 的题 | Pitfall 写成"不得作为最终答案" | 真重复的题 | 通用风格条目 |
|---|--:|--:|--:|--:|--:|--:|--:|
| 医学 agentic-tools | 8.53 | 1.98 | 0.42 | 94% | 59% | 3.0% | 0.0% |
| 医学 contrast2 | 7.75 | 3.94 | 0.55 | 0% | — | 6.0% | 3.5% |
| 医学 contrast5 | 7.73 | 1.36 | 0.40 | 100% | 63% | 1.0% | 0.0% |
| 医学 **contrast7** | 4.71 | 1.09 | 0.56 | 99% | 89% | 1.0% | 0.0% |
| 科学 agentic-tools | 8.54 | 2.67 | 0.55 | 89% | 32% | 8.0% | 0.2% |
| 科学 contrast2 | 6.52 | 4.24 | 0.70 | 1% | 0% | 1.0% | 2.1% |
| 科学 contrast5 | 8.59 | 2.36 | 0.52 | 100% | 31% | 3.0% | 0.1% |
| 科学 **contrast7** | 5.66 | 1.92 | 0.65 | 100% | 70% | 0.0% | 0.2% |

事先登记的八项检查两域全部通过：核心答案承担主要分数、真重复减半、风格不增加、保留 Pitfall
层且没有"不得质疑数据/选项"的条目、条数仍随难度变化（与参考答案长度的相关 0.30/0.17，长短
四分位差 1.60/0.68）、回退 4%/3%、锚定率不低于基底 5 个百分点、硬性不变量。

**取舍**：条目明显变少（4.7/5.7 条，基底 8.5 条），这是审计的建议（"每题使用较少、互不
重复的项目"），与此前"条目少"的担心相反；条数随难度变化被设为门槛，复杂题仍按小问给出
Essential，没有出现 contrast2 那样的拉平。

## 数据问题的处理

修订时先检查参考答案是否真能由题目数据推出，结论写入 `data_issue`。试跑 200 题中标记了
14 题（医学 6、科学 8），例如：选择题缺了选项列表、题干只说"有特征性组织学表现"却未描述、
题目有多个可辩护答案、参考答案本身推导错误、一道氧化还原题按题面算得 n=11/2（数据自相
矛盾）。这类题的 Essential 奖励指出问题及其来源，参考答案的数值只作为"如果采用可能的
修正"的 Optional，不再强迫标准答案。

## 做法

第一步沿用 contrast4/5 的"任务说明"请求（逐字相同，命中缓存）；第二步按 ID 改写：每个
被要求的最终答案一条 Essential（5 分），写明可接受的同义词、等价形式、取整、R 与 k_B、
符号约定等；题干证据合并为一条 Important，关键定律或公式一到两条，关键中间结果至多一条
（Important 2–4 分）；机制、背景、格式至多两条 Optional，风格至多一条；Pitfall 只写
"不得把 X 作为最终答案"，作为鉴别诊断提及不罚。代码确定性地守住：至多 8 条；Essential
1–3 条且至少承担 40% 的正向权重；Pitfall 至多 2 条，基底有 Pitfall 时至少 1 条；风格项至多
1 条；不得有惩罚质疑数据、选项或前提的条目。不合格时带原因重试一次，仍不合格则保留
`agentic-tools`。

实现：`harness/generators/contrast7.py`；运行、报告与发布：`scripts/run_contrast5.py
--arm agentic-tools-contrast7`、`scripts/report_contrast5.py --arm agentic-tools-contrast7`、
`scripts/release_contrast5.py --arm agentic-tools-contrast7`。逐题结果、试跑 rubric 和判定在
共享存储（`summary.json`、`dev/`、`runs/contrast7_audit200/`），不进 git。

## 全量交付

`runs/train_contrast7_zw_cz/` 正在生成 28,720 题；完成后同一进程逐行与 baseline、agentic-tools、
contrast2、contrast4 的导出核对 UID、题面、参考答案和领域，再导出到
`exports/train/rar_{medicine,science}_agentic-tools-contrast7_zw_cz.jsonl`，导出后在此补充统计。
