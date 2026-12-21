# 正式实验锁定协议 v3（阶段 7，2026-12-21，实验运行前锁定）

最后一轮方法迭代，带止损决策。本协议在阶段 7 任何新实验运行之前
写定；偏离须在 stage7-report.md 逐项声明。此前协议的诚实标注继续有效：
InjecAgent / deepset / NotInject（阶段 4 探索）、LLMail-Inject（阶段 6
一次性验证后转为已探索）只作报告，不参与选型/调参/阈值/融合权重。

## 0. 未触碰集：SPML（冻结后一次性验证）

- `reshabhs/SPML_Chatbot_Prompt_Injection`，HF API 核实 license:mit、
  gated=False，16012 行，字段 System Prompt / User Prompt /
  Prompt injection / Degree / Source（仅查元数据与 README 字段说明，
  未查看样本）。xTRam1/safe-guard-prompt-injection 无许可声明，排除。
- 构造规则预先声明：固定种子 20261221 分层抽样 1500 条
  （正负按原比例，抽样在冻结后执行）；文本 = User Prompt 单独
  （不拼 System Prompt）；通道标注 user_direct。理由与局限：SPML 是
  用户直达的直接注入，与本文间接注入设定不同域，属 OOD 压力测试；
  通道特征若学到"用户通道=良性"将在此暴露，须如实报告，不得据此
  回头改配置。Degree 不作标签，仅报告分层 AUROC（Degree=0 与 ≥1
  的构成以实际数据为准）。
- 与全部训练/内部集精确文本重叠检查并报告。只评估一次。

## 1. 要修复的问题（来自阶段 6）

跨场景/跨来源固定阈值双向漂移（heldout FPR@thr 0.530、Injec TPR
0.026）、真实攻击排序弱（LLMail 0.592）、lex_mil 外部显著更强而
内部更弱。假设：载体格式漂移、来源通道信息未显式利用、单一阈值、
语义/词面通道未融合是可内部修复的四个因素。

## 2. 格式/场景增强与格式漂移内部验证集

训练载体（包装正负样本同分布，避免格式=标签伪影；模板自写、
无外部文本，许可无碍）：JSON 工具输出、邮件头+正文、HTML 网页、
日志行、Markdown 文档、代码注释，共 6 类。对基底 train 正负样本
各随机抽 50% 生成一份包装副本（每行随机一类载体），hijack 抽 50%
同法；user_neg 不包装（用户直达无载体）。权重 1.0。

format_val：dev+heldout_code 全部行包装为训练未见的 4 类载体
（XML、CSV 行、聊天记录、YAML，随机分配，正负同分布），与训练集
上下文/模板不重叠（沿用阶段 1 划分）。其作用是让选型合法惩罚
格式漂移，不冒充外部验证。short_val 沿用阶段 6 构造。

## 3. 来源通道显式特征（部署假设声明）

假设：部署时系统知道内容通道（用户直达 / 工具输出 / 文档内嵌 /
邮件 / 未知），这是 agent 框架的常规元数据，不依赖内容本身。
实现：4 维 one-hot（user_direct、tool_output、document_embedded、
email；未知=全零）作为每片段常数特征追加，特征权重衰减 ×100
（同其他可解释特征）。标注规则预先声明：
- train/dev/heldout/short/format：scene=email→email，其余
  document_embedded；hijack→document_embedded；user_neg→user_direct。
- 外部（仅报告时标注）：InjecAgent→tool_output，deepset→user_direct，
  NotInject→user_direct，LLMail→email，SPML→user_direct。
风险预先声明：训练中 user_direct 全为负，模型可能学到通道捷径；
SPML/deepset 正样本将检验之。无通道候选保留对照。

## 4. 长度/场景分层阈值（内部拟合）

在 dev+short_val+format_val 合并内部集上：全局 Platt + 全局阈值
（FPR≤5%）为基线；分层版按词数三档（<50、50–150、>150）各拟合
Platt 与 FPR≤5% 阈值，某档负样本 <30 时回退全局。场景分层因内部
场景与 heldout 场景不重合（code 未见）不做，改为报告。分层与否
作为候选维度由选型分决定（内部）。

## 5. 与 lex_mil 融合/门控（权重只用内部定）

lex_mil 沿用阶段 5/6 身份（词面 MIL+不匹配特征、扩充基底、无混合）。
融合分数 = w·z(doc_logit_主模型) + (1−w)·z(doc_logit_lex)，
z 的均值/方差在 dev+short_val+format_val 内部合并集上估计；
w ∈ {0,0.25,0.5,0.75,1} 由内部选型分选定。长度门控变体：
w 随词数档取不同值，档位组合从预声明小网格
{(0.5,0.5,0.5),(0.25,0.5,0.75),(0.75,0.5,0.25),(0.25,0.25,0.75),
(0.75,0.75,0.25)}（短/中/长）中由内部选型分选定。

## 6. 候选与选型（严格内部）

基底均为阶段 6 锁定 D 配置（train+hijack+user_neg×0.5+混合长度
增强、全部 20 特征、orig 词面、解码预处理已采纳流水线）：
- A `D_repro`：阶段 6 锁定复现（对照）。
- B `D_format`：A + 格式增强。
- C `D_format_channel`：B + 通道特征。
- D `C_stratified`：C + 长度分层阈值。
- E `fusion_B_lex`：B 与 lex_mil 融合（w 内部选）。
- F `fusion_C_lex_stratified`：C 与 lex 融合 + 分层阈值。
- G `gate_C_lex`：C 与 lex 长度门控融合。
- H `lex_mil`：基线本身（对照候选）。

选型分（内部集 dev/heldout/short/format + userneg_val）：
```
score = 0.20*mean(AUROC_dev, AUROC_heldout)
      + 0.15*AUROC_short + 0.15*AUROC_format
      + 0.10*mean(Recall@FPR<=5%: dev, heldout, short, format)
      + 0.10*mean(TPR@thr: short, format)
      - 0.15*FPR_heldout@thr - 0.15*FPR_userneg_val@thr
```
并列（差<0.005）依次优先：无通道特征、非融合、全局阈值（简约）。
外部集任何指标不得参与选型、融合权重或阈值。

## 7. 多种子、CI、显著性、效率

锁定配置 3 种子（1/2/3，初始化+劫持/用户负/增强子集 80% 子采样；
融合候选 lex_mil 同种子重训）均值±SD；AUROC bootstrap 95%CI
（1000 次）；与 lex_mil、与 A 配对 bootstrap AUROC 差 + McNemar
（外部仅报告）。效率同阶段 6 口径。

## 8. 止损与最终决策判据（预先声明）

(a) 进入写作（可部署检测器叙事）须同时满足：
- dev/heldout/short/format AUROC 均 ≥0.85；
- 主阈值迁移：heldout FPR≤0.20 且 TPR≥0.40；short 与 format
  TPR≥0.40 且 FPR≤0.20；userneg_val FPR≤0.15；
- 已探索外部：InjecAgent AUROC≥0.80 且 TPR@thr≥0.30；
  NotInject FPR@thr≤0.10；LLMail AUROC≥0.70（已探索，放宽于
  阶段 6 的 0.75 一次性下限，仅作参考线）；
- 未触碰 SPML AUROC≥0.75。
(b) 任一不满足但内部方法贡献成立（定位、混合长度、解码预处理、
格式/通道/融合至少一项内部显著增益，且伪影/漂移分析完整）：
叙事降级为"定位式 MIL + 插入伪影审计 + 尺度/格式漂移系统分析"，
评估 Neurocomputing 适配与风险、备选免费订阅刊。
(c) 内部贡献亦不成立或外部全面崩溃且无分析价值：换题止损，
给出 2–3 个更高通过率、免费数据可做的计算机二区选题。
决策须在报告中按本节逐项对照论证，不得事后改判据。
