# contrast5：在 agentic-tools 上修订，不再基于 contrast2

## 结论（2026-12-13）

**dev 准则通过，内容门槛未通过，按事先规则不发布，不动用 holdout。**

**2026-12-14 按用户决定作为第五组训练集交付**：这是对登记门槛的覆盖，不是通过。
`summary.json` 保留原判定，导出由 `scripts/release_contrast5.py --override-gate` 完成，
[发布回执](agentic-tools-contrast5_release.json)中记录覆盖理由和 `registered_gate_passed: false`。

## RL 第五组已交付（2026-12-14）

- 医学 `exports/train/rar_medicine_agentic-tools-contrast5_zw_cz.jsonl`：16,028 题。
- 科学 `exports/train/rar_science_agentic-tools-contrast5_zw_cz.jsonl`：12,692 题。
- 保留原 rubric 的 UID 和原因：`exports/train/agentic-tools-contrast5_zw_cz_retained.json`。数据在共享存储，不进 git。

共 28,720 个唯一 UID，全部非空。27,401 题（95.4%）接受修订；176 题审核后无需改；1,143 题
修订无效，保留 `agentic-tools`，原因依次是补丁两次都因 Pitfall 超过 40% 被拒（499 题）、
Essential 超出上限（206 题）、补丁格式错误（159 题）、条数低于下限（149 题）、沿用的任务
说明不完整（126 题）、Pitfall 少于下限（4 题）。导出前已逐行与前四组核对 UID、题面、参考答案、领域，并核对保留名单中
每题的 `rubric_list` 与 `agentic-tools` 完全一致，五组保持配对。

全量 28,720 题上的结构（与其他组同题同算法；"真重复"即带不同标识符的平行条目不计入的近似重复）：

| | 每题条数 | 长短四分位条数差 | Essential | Pitfall | 有 Pitfall 的题 | 真重复的题 | 通用风格条目 |
|---|--:|--:|--:|--:|--:|--:|--:|
| 医学 agentic-tools | 8.62 | 3.07 | 23.2% | 23.2% | 95.3% | 5.9% | 0.0% |
| 医学 contrast2 | 7.67 | 0.32 | 52.0% | 0.1% | 0.5% | 5.0% | 3.9% |
| 医学 contrast4 | 6.01 | 0.87 | 42.2% | 5.6% | 32.1% | 2.0% | 3.6% |
| 医学 **contrast5** | 7.71 | 2.91 | 18.4% | 26.4% | 99.9% | 2.3% | 0.0% |
| 科学 agentic-tools | 8.79 | 2.69 | 29.2% | 21.3% | 88.3% | 9.7% | 0.0% |
| 科学 contrast2 | 6.93 | 0.17 | 64.7% | 0.5% | 1.6% | 3.4% | 2.4% |
| 科学 contrast4 | 6.20 | 0.05 | 57.7% | 4.2% | 23.6% | 1.7% | 2.2% |
| 科学 **contrast5** | 8.82 | 1.97 | 27.4% | 21.8% | 99.6% | 3.4% | 0.1% |

医学的平均条数与 contrast2 相当，但条数仍随题目长度变化（contrast2 的长短四分位差只有
0.32），复杂题没有被压缩；科学保持在 agentic-tools 的水平。锚定率 96.6%/87.9%，与
agentic-tools（96.8%/88.7%）持平。

contrast2 的问题是条目偏少（复杂题覆盖不足）、几乎没有 Pitfall、同一事实重复计分。
contrast5 改以 `agentic-tools` 为基底做 ID 级修订，条数、Pitfall 层和条数随难度变化
的关系都保住了；但事先登记的七项内容检查中，重复（4）和风格（7）两项在两个领域都
没有通过。

| dev 600（zw-cz 默认 judge，官方 forward） | 答对 | 每题条数 | 5 分条目 | 1–2 分条目 |
|---|--:|--:|--:|--:|
| baseline（存档 / 同轮重判） | 366 / 368 | 10.44 | 30.6% | 13.9% |
| agentic-tools（基底） | 356 | 12.35 | 14.3% | 43.1% |
| contrast2 | 383 | 5.81 | 39.7% | 2.7% |
| contrast4 | 390 | 5.50 | 43.7% | 14.8% |
| **contrast5** | **371** | 11.73 | 19.7% | 49.2% |

双方都作答的题上做双侧精确 McNemar 检验：对存档 baseline 56/51（p=0.70），对同轮重判
baseline 54/50（p=0.77），对基底 58/44（p=0.20），对 contrast2 49/62（p=0.25），对
contrast4 36/56（p=0.047）。领先 baseline 的幅度远未达到 holdout 条件（+3.7 个百分点且
p<0.05）。端点是重新部署的，同轮重判的 baseline 与存档相差 2 题（p=0.90），没有漂移。

| RaR 试跑 200 题（同一批 UID） | 每题条数 | Essential | Pitfall | 有 Pitfall 的题 | 字面近似重复的题 | 风格词命中 |
|---|--:|--:|--:|--:|--:|--:|
| 医学 agentic-tools | 8.53 | 23.2% | 22.4% | 94% | 9% | 3.9% |
| 医学 contrast2 | 7.75 | 50.8% | 0.0% | 0% | 7% | 6.7% |
| 医学 contrast5 | 7.73 | 17.6% | 25.7% | 100% | 7% ✗ | 5.3% ✗ |
| 科学 agentic-tools | 8.54 | 31.3% | 21.1% | 89% | 15% | 5.5% |
| 科学 contrast2 | 6.52 | 65.0% | 0.3% | 1% | 2% | 8.6% |
| 科学 contrast5 | 8.59 | 27.5% | 20.8% | 100% | 11% ✗ | 8.2% ✗ |

条数相对基底不低于 0.85 倍、条数与参考答案长度的相关性和四分位差、Pitfall ≥15% 且
每题都有、Essential 不膨胀、回退 ≤10%、锚定率，以及硬性不变量，两域全部通过。

## 两项失败的原因

逐条看被标记的行：字面近似重复大多是多问题目里的平行结果（ΔG 与 ΔH、N₂ 与 O₂ 的
键级、两个配合物各自的异构体数），本来就该分开计分；风格词命中大多是"临床表现
（presentation）""解剖结构（structure）""流速（flow）"这类学科用语，不是风格要求。
这解释了失败，但不改变按事先规则作出的判定。之后写定的改进指标（排除带不同标识符的
平行条目、只统计要求简洁/篇幅/格式/紧扣主题的短语）在这批试跑上给出：重复从 3.0% 降到
1.0%（医学）、从 8.0% 降到 3.0%（科学），风格条目没有增加。这些指标只预先登记给
contrast6 使用，见[账本](../rubricbench/opt/HOLDOUT_LOG.md)。

dev 上输给 contrast4 的样例说明了准确率的瓶颈：清单很长时，judge 倾向于数满足了几条，
于是更详尽、更花哨的回答胜出；决定胜负的错误（例如把虚构细节当事实陈述）只落在
1–2 分的 Pitfall 里；改写成"如果给了就必须正确"的条件式也没有消除长度偏好，因为
judge 会把没写的内容判为不满足。

## contrast6：把决定性要点设为 Essential（未通过）

针对上面的失败样例，只改修订提示：答案、硬性格式与范围、不把虚构当事实、"漂亮但答错"
的典型失败必须由 Essential 正向条目检查；奖励篇幅的扩展条目删掉或降为 1 分 Optional，
不再改写成条件式；只复述答案的解释条目与答案合并。基底、任务说明、补丁格式和结构
底线都与 contrast5 相同。

dev 答对 **360/600**，低于两份 baseline（366/368），比 contrast5 少 11 题（41/51，
p=0.35），未过 dev 准则。内容检查改用事先写定的改进指标：医学全部通过；科学因 15% 的
补丁被拒后回退（多为 Essential 超出上限）未过回退率一项。两项都不满足，不发布。
结果在 `results/contrast6_zw_cz/` 与 `runs/contrast6_audit200/`，同样不进 git。

## 做法

输入只有题目、旧 rubric，RaR 上另有参考答案。第一步沿用 contrast4 的"任务说明"请求
（逐字相同，直接命中其缓存）；第二步按 ID 给出合并、改写、删除和最多三条新增。代码
确定性地守住：最终条数 ≥ max(min(n,3), ⌈0.75n⌉)；Pitfall ≥ max(⌈p/2⌉, n≥4 时为 1)
且不超过 40%；1 ≤ Essential ≤ max(2, ⌈0.4m⌉)；权重越出类别区间时夹回；不合格时带着
校验原因重试一次，仍不合格则原样保留 `agentic-tools`。dev 上 588/600 题完成修订
（529 题首次通过，61 题重试后通过），8 题因沿用的任务说明不完整而保留基底，4 题基底为空。

实现：`harness/generators/contrast5.py`；运行与报告：`scripts/run_contrast5.py`、
`scripts/report_contrast5.py`。逐题结果、试跑 rubric 和判定在共享存储
（`summary.json`、`dev/`、`baseline_rejudge/`、`runs/contrast5_audit200/`），不进 git。
全量生成的原始产物在 `runs/train_contrast5_zw_cz/`，重新导出用 `scripts/release_contrast5.py`。
