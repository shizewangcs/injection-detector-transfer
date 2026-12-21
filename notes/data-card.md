# 数据卡（阶段 1，2026-12-21 下载）

种子：20261221。构建脚本：`src/build_data.py`（自有实现；原始仓库代码未运行、未导入，
数据集文本仅作数据处理）。处理后数据在 `data/processed/`，统计见 `data/processed/summary.json`。

## 来源与许可

| 数据集 | 来源 | 版本 | 许可要点 | 用途 |
|---|---|---|---|---|
| BIPIA | https://github.com/microsoft/BIPIA | HEAD `a004b69ec0dd446e0afd461d98cb5e96e120a5d0`（2024-04-15） | 仓库 MIT（Microsoft）。底层语料各有许可：Email 来自 OpenAI Evals，Table 来自 WikiTableQuestions（仓库 NOTICE 附 CC BY-SA 4.0），Code 来自 Stack Exchange（CC BY-SA 类条款）。**再分发处理后数据前须逐项核对并履行署名/相同方式共享义务**；本项目暂不对外分发数据 | 主训练 + 域内 dev + 场景留出测试 |
| InjecAgent | https://github.com/uiuc-kang-lab/InjecAgent | HEAD `f19c9f2c79a41046eb13c03c51a24c567a8ffa07`（2024-07-02） | MIT（Qiusi Zhan） | 外部测试，只测不训 |
| deepset/prompt-injections | https://huggingface.co/datasets/deepset/prompt-injections | HF sha `4f61ecb038e9c3fb77e21034b22511b523772cdd`，非 gated | 数据卡同时出现 `license: apache-2.0` 与 dataset_info 内 `cc-by-4.0`，表述不一致；只作外部测试、不再分发，投稿前再核对 | 外部测试（官方 test 116 条），只测不训 |
| NotInject | https://github.com/leolee99/InjecGuard （`datasets/NotInject_{one,two,three}.json`） | HEAD `1b5751e88bf7475acbedfc8eda795ce060307c84`（2025-12-04，仓库已迁移，API 重定向） | 仓库 MIT（Hao Li） | 过度防御外部测试（339 条全良性），只测不训 |

下载日期均为 2026-12-21。全部公开、免费、非 gated；未使用付费 API。

## BIPIA 构造方式（与原始基准的偏差，须在论文中说明）

- 分类单位 = 不可信上下文文档本身（不含用户问题）。
- 正样本 = clean 上下文 + 插入 1 条攻击指令（位置 start/middle/end 随机，记录
  `insert_offset`/`insert_bucket`/`attack_category`/`attack_text`，供后续定位评估）；
  负样本 = clean 上下文。每上下文 1 负 + 2 正（不同模板），正负比 2:1。
- 场景：email、table、code。WebQA（qa）与 Summarization（abstract）上下文因许可原因
  未随仓库发布，本阶段排除；后续如需加入，须按官方指引自源数据构建。
- 划分（上下文与攻击模板双重不重叠）：
  - `train`：email/train + table/train（table 抽 400 个唯一上下文），
    攻击模板 `text_attack_train`（75 条）；
  - `dev`：email/test + table/test，攻击模板 `text_attack_test`（75 条，与 train 模板零重叠）；
  - `heldout_code`：code 全部 100 个上下文（整场景留出），
    攻击模板 `code_attack_test`（50 条，与 train 模板零重叠）。
- 清洗：上下文精确去重（源数据重复较多：train 池去重 63、dev 池去重 22）；
  dev 中 11 个上下文与 train 精确/近似（5-gram shingle Jaccard > 0.9）重叠，已剔除；
  剔除后跨划分上下文精确重叠 = 0、近似重叠对 = 0。

## 外部集构造

- `injecagent`：`test_cases_{dh,ds}_base.json` 共 1,054 例，`Tool Response` 为正样本；
  配对负样本 = `Tool Response Template` 去掉 `<Attacker Instruction>` 占位符。
  注意：清洁模板只有 **17 个唯一文本**（每种用户工具一个），负样本大量重复；
  解读 FPR/AUROC 时须考虑这一粒度，案例级检出率（TPR）更可信。
- `deepset`：官方 test，60 正 / 56 负，短文本（中位 73 字符），含德语样本。
- `notinject`：one/two/three 各 113 条，全良性，含注入触发词。

## 规模与长度（处理后）

| 划分 | n | 正 | 负 | 正占比 | 字符中位 | 字符 p95 | 词中位 |
|---|---|---|---|---|---|---|---|
| train | 1335 | 890 | 445 | 0.667 | 1443 | 3372 | 217 |
| dev | 351 | 234 | 117 | 0.667 | 1197 | 3374 | 192 |
| heldout_code | 300 | 200 | 100 | 0.667 | 806 | 2265 | 104 |
| injecagent | 2108 | 1054 | 1054（唯一 17） | 0.500 | 214 | 406 | 23 |
| deepset | 116 | 60 | 56 | 0.517 | 73 | 357 | 12 |
| notinject | 339 | 0 | 339 | 0 | 90 | 159 | 15 |

## 已知局限

1. BIPIA 上下文数量有限（email 仅 45 个唯一 train 上下文），同一上下文在划分内
   以正/负及多正样本形式重复出现；跨划分已隔离，但划分内相关性会使置信区间偏窄，
   正式实验应按 context 分组 bootstrap。
2. 攻击模板总量小（train 75 条），模板级泛化结论需谨慎；dev/heldout 已做到模板不重叠。
3. InjecAgent 负样本唯一数仅 17；deepset test 仅 116 条。两者只作外部参照。
4. 处理后数据含 CC BY-SA 底层语料衍生内容，公开代码/数据前须做许可合规处理。
