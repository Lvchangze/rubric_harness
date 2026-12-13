# contrast4：修订 contrast2，而不是重新起草

## 独立确认：未证实超过 baseline

在此前没有用来调参的 547 道 holdout 题上，contrast4 答对 **315/547（57.59%）**，
baseline 答对 **314/547（57.40%）**。净增 1 题（+0.18 个百分点），小于 dev 的
净增 24 题（+4.00 个百分点）。543 道双方均作答的题中，只有 contrast4 答对
55 题、只有 baseline 答对 54 题，双侧精确 McNemar **p=1.00**，未过预注册的
0.05/3 门槛。按官方口径把未答计错是 56/55，结论相同。百分比各自四舍五入。

对调答案顺序后为 330 vs 312；同时要求两个顺序一致且正确为 295 vs 279。
这些是敏感性分析，不替代预先选定的 forward 结论。确认使用相同 judge 和
预先登记的上游重建方案。这既不证明二者等效，也不证明 contrast4 是更好的 RL
reward。保留该训练组是因为它通过了事先独立设定的**训练数据发布条件**，不因为
它在 holdout 上胜出。[逐题结果摘要](confirmation1/summary.json) ·
[确认账本](../rubricbench/opt/HOLDOUT_LOG.md)（已用 1/3）。

## RL 第四组已交付（2026-12-05）

- [医学 JSONL](../../exports/train/rar_medicine_agentic-tools-contrast4_zw_cz.jsonl)：16,028 题；10,511 题修订，平均 6.01 条。
- [科学 JSONL](../../exports/train/rar_science_agentic-tools-contrast4_zw_cz.jsonl)：12,692 题；8,785 题修订，平均 6.20 条。
- [保留原 rubric 的 UID 和原因](../../exports/train/agentic-tools-contrast4_zw_cz_retained.json)；
  [发布回执](agentic-tools-contrast4_release.json)。数据在共享存储，不进 git。

共 28,720 个唯一 UID，全有非空 rubric。19,296 题（67.2%）接受修订；
12 题审核后无需改，9,412 题因补丁无效回退，其中 5,497 题为权重与类别不符。
一题连续两轮只有推理、没有可见补丁，计在无效回退内。
已逐题与前三组核对 UID、题面、参考答案、领域；另核对保留名单中的
9,424 份 rubric 及 `rubric_list` 与 contrast2 完全相同。所有文件保持配对，
可用于全样本 RL 对照；只取实际修订的子集回答的是另一个问题。

## 冻结 dev 及 RaR 试跑结果

GLM-5.3-H20-zw-cz 在同一批 600 题上用冻结的默认 judge 双序判分。官方 forward：
baseline **366/600**，agentic 上游 **356/600**，contrast2 **383/600**，
contrast3 **354/600**，contrast4 **390/600**，保守变体 **388/600**。
专家 rubric 对照为 **476/600**，不参与筛选。contrast4 对 baseline 为 **+4.00 个百分点**；
双方都作答的 598 题上 74 题仅 contrast4 对、50 题仅 baseline 对（双侧精确 McNemar
p=0.03845）；全 600 题缺答计错为 75/51（p=0.04004）。对 contrast2 为 +1.17 个
百分点（双方作答 53/46，p=0.547）。未证明新修订优于 contrast2。

200 题医学/科学各 100。普通修订通过两域内容门槛：132 题接受修订，68 题因补丁无效整题保留
contrast2，其中 43 题是模型给出的权重不属于对应类别。不是 200 题全部变好。
保守版在看分之前按修订幅度决定每题用哪份 rubric，在 dev 188 题复用新文本、412 题复用
contrast2；对 baseline +3.67 个百分点、双方作答 p=0.07553，未达到独立确认门槛。
一次实验内尝试了两种修订；不能把 dev 结果当成独立泛化证据。

普通版满足约定的发布条件，[独立确认 #1 已先登记](../rubricbench/opt/HOLDOUT_LOG.md)。
正式判定为 547 题、α=0.05/3。全量训练集生成独立于确认集，保留原三组训练文件。
证据文件：[主对照](summary.json)、[保守消融](guard/summary.json)、[dev 运行清单](dev/manifest.json)。

输入是已经交付的 contrast2 条目。模型先只看题目（RaR 另有参考答案），列出必需交付项、
同样正确的替代表达，以及各一种容易误奖、误罚的情况。第二次调用才看到原条目，按 ID
给出保留、改写、合并、删除及最多两个补缺项。每个旧 ID 必须且只能被解释一次；
补丁不完整就保留原 rubric 并登记原因。没有重新模拟用户问题的答案。

实现：`harness/generators/contrast4.py`；独立分析与补丁提示的 SHA-256 前 12 位
分别为 `9f99c3bbc903`、`cf8c9fee721f`。RaR 用结构化条目，保存每个新条目
源自哪些 ID；RubricBench 的历史文本只保留权重，不假装知道已丢失的类别。

## 评价口径

使用冻结的 600 个 RubricBench dev ID，三组方法都由 `GLM-5.3-H20-zw-cz`
的默认双序 judge 判定。主指标是官方 forward 准确率，未回答计错。固定参照为
baseline 的 366/600 和 contrast2 的 383/600；上游 prefinal 的同端点重判是
消融，不参与挑选候选。200 题内容抽查沿用上轮的医学、科学各 100 个 UID。
详见[开跑前记录的规则](../rubricbench/opt/HOLDOUT_LOG.md)。

区分三个问题：点估计是否超过 baseline；差距是否足以动用一次独立 holdout
（至少 +3.7 个百分点且配对精确检验 p<0.05）；结构与偏好判定是否同时达到
全量训练集的生成条件。这三种结论不能互相代替。
