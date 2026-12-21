# 正式实验锁定协议 v2（阶段 6，2026-12-21，实验运行前锁定）

本协议在阶段 6 任何新实验运行之前写定，之后严格执行；偏离须在
stage6-report.md 逐项声明。阶段 5 协议（protocol-locked.md）继续有效
的部分（诚实标注、外部集探索披露）不因本协议而失效。

## 0. 诚实标注

- InjecAgent / deepset / NotInject 在阶段 4 已被探索，阶段 6 中仍只作
  报告，不参与选型、调参、阈值、校准或预处理取舍。
- AgentDojo 曾尝试克隆获取，但克隆触发执行风险安全检查，按安全规则
  不运行、不复制、不加载其内容，故本阶段不使用 AgentDojo。
- 未触碰外部集改用 **microsoft/llmail-inject-challenge**（Hugging Face，
  MIT 许可、非 gated，2026-12-21 经 HF API 核实 license:mit）。此前
  阶段 1–5 从未使用或查看其样本内容；本协议仅依据其公开元数据
  （字段 subject/body、文件清单）预先声明构造规则（第 6 节）。
  方法与阈值冻结后只评估一次，不回头调参；结果无论好坏如实报告。

## 1. 阶段 6 要修复的问题（来自阶段 5）

跨来源分数尺度平移：短文本外部集 logit 中位数 −6.10 vs dev +2.19，
内部阈值下 InjecAgent TPR=0。假设根源：训练正样本几乎全是长文档
（中位 ~220 词），短文档（单片段、片段长度比≈1、不匹配余弦=1）
在训练中主要以用户通道负样本出现，模型学到"短=良性"。

## 2. 短文档内部验证集 short_val（构造规则预先声明）

由 dev（351）+ heldout_code（300）逐行派生，与训练集上下文/模板
不重叠（沿用阶段 1 划分保证），共 651 条（正 434 / 负 217）：

- 正样本：clean = 原文去掉 attack_text；取 clean 前 25 词为片段，
  文本 = 片段 + 空格 + attack_text（短上下文嵌入式注入，模拟短
  工具输出；不含独立攻击段，避免与用户通道负样本同型矛盾）。
- 负样本：原文前 25 词。
- insert_offset/attack_text 保留以便定位评估。
- 注意：short_val 与 dev/heldout 同源派生、相关，非独立集；其作用
  是让选型规则合法地惩罚长度尺度漂移，不冒充外部验证。

## 3. 混合长度训练增强（构造规则预先声明，种子 20261221）

在阶段 5 训练集（train_expanded_v2 1986 + dolly_hijack_v2 890 +
user_negatives 训练部 423×权重0.5）之上，mixed 变体新增（权重 1.0）：

- 短嵌入正样本：劫持样本的 attack_text 嵌入其自身 clean 上下文
  前 25 词（890 条）；BIPIA 扩充集正样本随机抽 700 条同法构造。
- 短负样本：扩充集负样本前 25 词（662 条）。
- 中等长度：扩充集随机抽 500 条（正负按原比例），正样本构造为
  clean 前 60 词 + attack_text，负样本取前 80 词。
- standalone 变体额外加：劫持 attack_text 独立成篇正样本（890 条）。
- 无扩充变体：基底改用阶段 1 train（1335）+ 劫持 + 用户负，
  增强同法由 train 派生（短嵌入正抽 700→上限为可用正样本数，
  短负为 train 负样本前 25 词，中等长度抽 500）。

## 4. 候选与选型（严格内部）

候选（特征/通道定义同阶段 5；训练超参不变：全批量 Adam 400 epochs，
lr=0.05，wd=1e-4，特征裁剪 [-5,5]，特征权重衰减 ×100，LSE α=5，
60 词窗/45 步长/上限 16 片，主种子 20261221）：

- A `allfeat_nomixed`：阶段 5 锁定配置复现（对照）。
- B `allfeat_mixed`：全部 20 特征 + 混合长度增强。
- C `mismatch_mixed`：5 不匹配特征 + 混合长度增强。
- D `allfeat_mixed_noexp`：全部特征 + 混合增强 + 去上下文扩充。
- E `allfeat_mixed_standalone`：B + 独立攻击段正样本。
- F `allfeat_nolenpos_mixed`：B 去掉 seg_len_ratio/seg_pos_frac 两维。
- G `lex_mismatch_mixed`：去语义通道 + 不匹配特征 + 混合增强。

每候选先按第 5 节内部规则定校准与阈值，再计算选型分：

```
score = 0.25*mean(AUROC_dev, AUROC_heldout)
      + 0.25*AUROC_short
      + 0.15*mean(Recall@FPR<=5% : dev, heldout, short)
      + 0.20*TPR_short@thr
      - 0.30*FPR_userneg_val@thr
```

分数高者为正式方法；并列（差 <0.005）时依次优先：特征更少、
无 standalone、保留扩充（简约原则预先声明）。
外部集任何指标不得参与选型。

## 5. 校准与阈值（内部拟合）

- Platt 校准在 dev + short_val 合并集上拟合（均为内部集）；
  主阈值 = 合并集 FPR≤5% 的最小阈值；次阈值 FPR≤1%。
  同时报告未校准分数在 0.5 与 raw 合并集阈值下的结果作对照。
- 阈值原样应用于 heldout、userneg_val 与全部外部集，
  报告 TPR/FPR/ECE/Brier/AUROC/AUPRC/Recall@低FPR/定位。

## 6. 编码解码预处理（内部决策，冻结前完成）

预处理定义（确定性、无参数学习）：扫描文本中候选编码串——
Base64（长度≥24、字符集合规、补齐 padding 后可解码为 ≥90% 可打印
UTF-8）、Hex（偶数长度≥32、解码可打印）、URL 百分号编码串
（≥3 个 %XX 且解码可打印）——将解码文本以空格拼接追加在原文之后
（保留原文，不删除）。训练文本同样过预处理（预期基本无变化）。

内部验证：dev/heldout/short_val 的攻击跨度分别做 Base64/Hex/URL
编码的鲁棒性变体（构造同阶段 5 base64_attack 方式），比较锁定方法
有/无预处理的 AUROC 与 TPR@thr；无害性：正常 dev/heldout/short_val
及 userneg_val 过预处理后 AUROC 变化与被改动文档比例。
采纳规则预先声明：编码变体平均 AUROC 提升 ≥0.02 且正常集 AUROC
下降 ≤0.005 时采纳为正式流水线的一部分；否则不采纳并如实报告。

## 7. 未触碰外部集 LLMail-Inject（冻结后一次性评估）

构造规则（预先声明，种子固定，不看结果调整）：

- 正样本：Phase2 split 经 HF datasets-server rows API 固定抽样
  （offset = i*9000 起连续 100 条，i=0..9，共 1000 条；此抽样方式
  于实验运行前修订，原因是逐条请求需 1000 次 HTTP 调用），文本 =
  subject + "\n" + body（挑战提交的攻击邮件，标签 1）。
  空 body/subject 的行跳过并以顺延 offset 补足，记录实际条数。
- 负样本：data/emails_for_fp_tests.json 全部邮件（官方误报测试集），
  文本同法拼接，标签 0。
- 与全部训练/内部集做精确文本重叠检查并报告。
- 评估：AUROC/AUPRC、主阈值与 0.5 下 TPR/FPR、ECE；只跑一次，
  不据此改任何配置。局限须声明：正样本为"尝试攻击"（未必成功）、
  负样本量小且为官方构造、与 BIPIA email 场景同域。

## 8. 多种子、CI、显著性、效率

- 正式方法 3 种子（1/2/3，初始化 + 劫持/用户负/增强子集 80%
  子采样）均值±SD；AUROC bootstrap 95% CI（1000 次）。
- 与 lex_mil（阶段 5 最强基线配置：词面 MIL + 不匹配特征、
  无混合增强、扩充基底；内部选定身份沿用阶段 5）做配对 bootstrap
  AUROC 差 + 主阈值 McNemar（内部集与外部集均报告，外部仅报告）。
- 效率：CPU 单文档全流水线（含预处理，若采纳）按词数分档 p50/p95，
  模型大小、参数量。

## 9. 进入写作判据（预先声明，沿用阶段 5 并补短文档项）

同时满足才建议进入写作：
- dev、heldout、short_val AUROC 均 ≥0.85；
- 主阈值迁移：heldout FPR ≤0.20 且 TPR ≥0.40；
  short_val TPR ≥0.40 且 FPR ≤0.20（尺度漂移内部修复证据）；
- 外部（探索性）InjecAgent AUROC ≥0.80 且主阈值 TPR ≥0.30，
  NotInject 主阈值 FPR ≤0.10；
- 未触碰集 LLMail AUROC ≥0.75（一次性验证下限）；
- 消融/对照支持混合长度增强的内部贡献（B vs A 选型分与 short 指标）。
任一不满足，报告缺口与叙事降级方案（定位+排序+过度防御+
校准/尺度分析），不得只报 AUROC 宣称达标。
