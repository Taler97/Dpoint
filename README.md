# Dpoint：钙钛矿候选材料的纯组成代理模型与 QUBO 搜索

**成分代理模型 · 稀有目标搜索 · QUBO 量化分析**

在 18,928 个立方钙钛矿 ABX₃ 候选里，只有 19 个满足目标约束（`V = 0`，正例率 0.1004%）。这个项目只用元素组成训练代理模型预测目标违反度 `V̂`，再把稀有目标搜索改写成 QUBO，分析其量化损失与硬件适配路径。

> **定位说明**：这是一个数据建模与算法实验项目，不是实验室材料研发。文中所有“最优候选”都是**代理模型内部基准**，不代表真实材料结论。

**项目性质：** 个人独立项目（2026）。

**技术报告：** 方法、186 维特征拆分、验证口径、QUBO 量化分析与边界见 [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)。

![技术路线图](figures/fig1_roadmap.png)

## 项目速览

| 环节 | 做了什么 |
|---|---|
| 第一问 | 构造 186 维组成及训练统计特征（预测时只给 `(A,B,X)`），训练两分支 LightGBM 代理模型预测违反度 `V̂` |
| 第二问 | 固定 X 为 NO₂ 后，把 52×52 的候选选择写成 104 变量 QUBO，分析动态范围和 8-bit 量化损失 |
| 第三问 | 将三选一问题严格分解为 3 个第二问子问题，并分析三个 X 的代理最小值 |
| 验证 | 带标签验证集与训练集内按元素对分组交叉验证；另做特征、模型与 MC 设置的消融 |

## 主要结果

- **Q1 验证集（n = 3,969）**：R² = **0.8537**，Spearman ρ = **0.9506**，MAE = **2.1665**。
- **稀有尾部**：按预测值排序，前 20 名命中 18/41 个真实 `V < 2` 样本；前 50 名命中 17/18 个真实 `V < 0.5` 样本。
- **稳健性**：训练集内按 `(A,B)` 元素对分组交叉验证（n = 11,256）得到 R² = 0.8497、Spearman ρ = 0.9469。
- **去泄漏特征**：元素级目标编码改为按元素对分组的折外估计后，验证集金属性分类 AUC 从 0.9422 提高到 0.9655，R@20(`V < 2`) 从 16 提高到 18。
- **QUBO**：NO₂ 子表有 2,704 个候选，对应 104 个二值变量；罚系数 `c = 5` 时动态范围为 120,070，需要 18 位。8-bit 量化会让表内最优跌到第 96 名，预筛 `K = 64` 加对数重参数化后恢复至第 1。
- **真机子实验**：预筛 `K = 4` 的 4 个子表上，真机解 4/4 次命中代理模型子表最优；这**不是量子加速**，也没有验证真实材料。

![折外编码的效果](figures/fig4_oof_effect.png)

## 方法与数据

### 数据

候选空间是 52（A 位元素）× 52（B 位元素）× 7（X 阴离子团）= 18,928 个组合。目标违反度 `V` 由五项单边平方惩罚相加，对应 `e_form < 0.21`、`1.4 ≤ gap ≤ 3.1`、`VBM > 5.73`、`CBM < 4.50` 四项约束；`V = 0` 才是目标材料。

数据切分**按元素对 `(A,B)` 分组**，不是按行随机打散。19 个 `V = 0` 正例全部落在 holdout（切分 04）；切分 02、03 没有正例，04 只有组成而没有物理量标签。因此所有阈值实验只用 02 训练、03 验证；没有任何 holdout 命中率或 top-k 准确率结论。

完整字段字典、8 个文件的用途、切分规则与来源线索见 [DATA_STRUCTURE.md](DATA_STRUCTURE.md)。

### 第一问：纯组成代理模型

- 特征：**134 维基础特征**（周期表属性、电子结构先验、氧化态自由度、容差因子等）+ **52 维元素级目标编码**，共 186 维。目标编码按元素对分为 4 折折外估计，避免把训练行自身的标签带进特征。**口径说明：** 134 维中有 6 维由目标编码派生，不能全部视为 label-free；严格拆分为 128 + 58，详见[技术报告](docs/TECHNICAL_REPORT.md#2-186-维特征实际由哪些部分组成)。
- 结构：金属性分类器给出 `P(gap > 0)`；三个 LightGBM 回归头分别拟合 `e_form`、`VBM` 与 `log(1 + gap)`，其中 gap 回归头只在非金属样本上训练；最后用 **1,500 次 Monte Carlo** 采样得到 `E[V]`，并对 **3 个随机种子**取平均。
- 评估兼顾整体拟合与稀有尾部：除 R²、MAE、Spearman 外，单独报告 `V < 2` 与 `V < 0.5` 的 Top-K 命中数。

### 第二、三问：QUBO 与硬件约束

- 固定 X 后，问题退化为 52×52 的 `(A,B)` 选择表，共 2,704 格。QUBO 用双块 one-hot 编码，共 104 个二值变量，罚系数取 `P = c · max|目标系数|`。
- 研究目标系数与罚项数量级不一致导致的动态范围问题，并比较 one-hot 编码、量化和混合求解。
- 第三问的联合优化可严格分解为三个 X 各自的第二问子问题：原先朴素二次化的 **2,811 个变量、20 位**，降为每个子问题 **104 个变量、18–19 位**。
- 三张子表的代理最小值为 NO₂ 0.5386（Sc–Zr）、FO₂ 0.5451（Li–Ti）、O₃ 0.7350（La–La）；前两者只差 0.0065，说明三选一对代理误差很敏感，因此只把它们当作代理内部基准。

## 仓库结构

```text
.
├── README.md
├── docs/TECHNICAL_REPORT.md # 方法、特征、主要结果与边界说明
├── DATA_STRUCTURE.md       # 数据结构、字段与切分说明
├── DATA_SHA256SUMS.txt     # 外部数据校验和（不随仓库分发）
├── requirements.txt
├── run_all.py              # 分阶段流水线：q1 / q2 / q3 / exp / sc
├── src/                    # 最终模型、预测脚本、QUBO 与自检
├── experiments/            # 消融、敏感性分析与画图
├── model/q1f_final.pkl      # 导出的最终 Q1 模型
├── output/                 # 论文表格与结论对应的 CSV / 日志
├── figures/                # 7 张 300 dpi 图
└── SHA256SUMS.txt          # 文件校验和
```

原始数据**没有随仓库分发**。仓库保留了代码、模型、图表和结果表，以及可复核的数据结构说明 [DATA_STRUCTURE.md](DATA_STRUCTURE.md) 与校验和 [DATA_SHA256SUMS.txt](DATA_SHA256SUMS.txt)。原始数据不在本仓库 MIT 许可范围内，详见文末。

## 快速开始

环境：Python 3.12（原开发环境 3.12.4），不需要 GPU。

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

要复现实验，请将原始数据目录下 8 个 CSV 放入本地 `data/`：`02_castelli_train.csv`、`03_castelli_val.csv`、`04_castelli_test_holdout.csv`、`06_castelli_no_physics.csv`、`07_castelli_q2_pool.csv`、`08_castelli_q3_pool.csv`、`11_castelli_q2_pool_blind.csv`、`12_castelli_q3_pool_blind.csv`。也可用环境变量 `DPOINT_DATA_DIR` 指向数据目录。

用仓库里的最终模型直接给 holdout 打分：

```bash
python src/q1f_predict.py --model model/q1f_final.pkl --csv data/04_castelli_test_holdout.csv --out pred04.csv
```

输出应当是 `rows: 3703 | min=0.1045 median=21.8896 max=103.5222`。

完整重跑：

```bash
python run_all.py q1 q2 q3 exp
```

耗时主要在 Q1 的 LightGBM 拟合。`run_all.py q1` 会把新模型写到 `output/q1f_final.pkl`；直接推理时请像上面那样显式传入 `--model model/q1f_final.pkl`。不同 LightGBM / NumPy 版本可能有小幅数值漂移，报告数字使用的是 `requirements.txt` 固定的版本。

## 结果在哪里

| 内容 | 文件 |
|---|---|
| 技术报告（方法、特征拆分、消融与边界） | [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) |
| Q1 主验证表（R²、Spearman、MAE、Top-K） | [output/q1f_03_compare_oof.csv](output/q1f_03_compare_oof.csv) |
| 训练集内分组交叉验证 | [output/q1f_02cv_compare.csv](output/q1f_02cv_compare.csv) |
| 动态范围与位宽 | [output/q2_cost_analysis.csv](output/q2_cost_analysis.csv) |
| 8-bit 量化结果 | [output/q2_quantization_solutions.csv](output/q2_quantization_solutions.csv) |
| 预筛 K=4 的真机子表结果 | [output/q6_cim_presel_K4.csv](output/q6_cim_presel_K4.csv) |
| 图片 | [figures/](figures/) |

## 边界与不作出的声明

- 所有“最优”只表示**预测违反度最小**，不是合成出新材料，也没有湿实验或独立 DFT 验证。
- holdout 04 没有标签，因此不报告 hit rate、top-k accuracy 或真实命中率。
- Q3 的 NO₂ 与 FO₂ 代理最优只差 0.0065；不能把这个排序当作稳定的材料结论。
- 真机子实验仅复现预筛子表上的代理最优，**不声称 quantum advantage**。
- 原始数据不在仓库中，模型只输入组成 `(A,B,X)`，不查询任何 holdout 标签。

## 许可与数据边界

本项目的代码、文档与实验输出采用 [MIT License](LICENSE)。

**原始数据不在该许可范围内，也没有随本仓库分发。** 数据来自外部发布方，目前未确认到允许再分发的授权；如需复现，请向数据发布方取得副本并遵守其条款。仓库只保留 [数据结构说明与来源线索](DATA_STRUCTURE.md) 及 [SHA-256 校验和](DATA_SHA256SUMS.txt)。
