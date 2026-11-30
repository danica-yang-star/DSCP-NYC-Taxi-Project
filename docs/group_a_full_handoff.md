# Group A 全量分析交接

本次数据范围为 **2022 年 1 月至 2025 年 12 月，共 48 个月**。基础模型、完整模型和全部测试集预测已完成；逐条预测核对结果为 PASS。

## 1. 从这里开始

- 交接分支：[`xingyou/group-a-full-data`](https://github.com/danica-yang-star/DSCP-NYC-Taxi-Project/tree/xingyou/group-a-full-data)。整理脚本成功 push 后，此链接才对应本次交付。
- 全量程序：[`scripts/group_a_full/`](../scripts/group_a_full/)。旧 `scripts/fit_models.py` 等顶层脚本和旧 `reports/` 结果属于此前的 0.5% 样本分析。
- 本次小型结果及运行记录：[`reports/group_a_full/`](../reports/group_a_full/)。
- HPC 仓库：`/workspace/xyang666/nyc_tipping_A/repo`。
- HPC 数据根目录：`/workspace/xyang666/nyc_tipping_A/full_v1`。
- Python：`/workspace/xyang666/nyc_tipping_A/.venv-a/bin/python`。

新建本地工作副本：

```bash
git clone --branch xingyou/group-a-full-data \
  git@github.com:danica-yang-star/DSCP-NYC-Taxi-Project.git
```

已有仓库时先保存自己的未提交修改，再 fetch 并切换该分支。不要覆盖其他组员的工作。精确提交号以本次 push 的输出或 GitHub 分支历史为准；`reports/group_a_full/code_sha256.txt` 记录本次整理的脚本校验值。

## 2. 按两人分工，需要哪些材料

| 对方负责的工作 | 本次提供的材料与用法 |
|---|---|
| 确认分析范围、检查数据结果 | 48 份 `cleaning_audits/`、固定划分清单 `split_manifest.json`、清洗和准备脚本 |
| 确定变量、编码和参考组 | 本文第 4 节；实现为 `model.py`，两个模型的变量集合已固定 |
| 描述性分析和作图 | HPC 的 `prepared/` 含全部 A 组有效记录；需要小费金额、上下车区域时用 `clean/` 并筛选 `valid_for_primary_model` |
| 确定训练/测试划分并共用 | 已保存的 `prepared/` 与 `split_manifest.json`；两人直接使用 `is_test`，不要另行随机划分 |
| 明确基础/完整模型变量 | 本文第 4 节和 `model.py`，目前没有交互项或额外筛选 |
| 解释 OR、置信区间并作图 | `baseline_coefficients.csv`、`full_coefficients.csv`，均已导出系数、SE、p 值、OR 和 95% CI |
| 计算评价指标、画图、比较模型 | HPC `results/predictions/` 的 48 份预测文件；两个模型在完全相同的测试记录上比较 |
| 制定并解释稳健性检查 | 方案待小组确定；本次没有宣称已完成稳健性分析。确定方案后由 Xingyou 按方案重跑 |
| 整理自己的分析、作图和评价脚本 | 以本分支为起点，保留自己的脚本；本次交付负责数据、模型和运行记录 |

## 3. 数据范围、路径与固定划分

| 范围 | 记录数 | 正小费记录数 |
|---|---:|---:|
| A 组全部有效记录 | 927,013,004 | 180,532,712 |
| 训练集 | 741,610,404 | 144,426,170 |
| 测试集 | 185,402,600 | 36,106,542 |

以下相对路径均以 `/workspace/xyang666/nyc_tipping_A/full_v1` 为根目录。

| HPC 路径 | 内容 |
|---|---|
| `clean/model_full_YYYY-MM.parquet` | 共享清洗后的全量逐条数据，包含 `DOLocationID`、小费金额及有效性标志 |
| `audits/cleaning_audit_YYYY-MM.json` | 每月原始、拒绝、共享有效、A 组有效记录数等核对信息 |
| `summaries/monthly_summary_YYYY-MM.csv` | 共享有效数据的月内分类汇总，统计范围见下文 |
| `prepared/YYYY-MM.parquet` | A 组有效记录、模型变量、记录 ID 和固定 `is_test` |
| `prepared/manifest.json` | 划分方式、随机种子、各月/总体计数和源文件信息 |
| `results/baseline_coefficients.csv` | 基础模型结果表 |
| `results/full_coefficients.csv` | 完整模型结果表 |
| `results/models.npz` | 两模型参数、协方差矩阵、参数顺序及划分校验信息 |
| `results/fit_summary.json` | 训练记录数、收敛轮数及收敛诊断 |
| `results/predictions/YYYY-MM.parquet` | 每月测试记录真实标签和两模型概率 |
| `results/predictions/manifest.json` | 预测文件清单、计数及对应模型/划分的校验值 |
| `results/predictions_check.json` | 全部测试记录和预测核对结果，PASS |
| `logs/` | Slurm 标准输出、错误输出和 `/usr/bin/time -v` 资源记录 |

**筛选规则。** 共享清洗剔除必需字段缺失、非有限数值、负车费/里程/小费、错误上车月份、无效上车区域、未知平台和无法匹配的上车区域。共享清洗仍保留零车费或零里程记录并标记。A 组使用 `valid_for_primary_model == True`，要求车费和里程均大于零，并保留零小费和正小费两类。没有额外按大额小费或长距离截尾。

`DOLocationID` 在全量清洗文件中保留；缺失的下车区域没有被另设为删除记录的条件。它目前不在模型或 prepared 文件中。特殊上车 borough 映射为 `Other/Unknown`，保留在模型中。

清洗审计可能仍包含继承的 `rules_status: PROVISIONAL_PENDING_GROUP_APPROVAL`。本次 PASS 表示文件和计数检查通过，不代表已经替小组完成规则批准；组内采用的最终规则需要在报告中一致说明。

**汇总数据范围。** `shared_summaries/` 中的 CSV 对共享有效记录按年、月、平台、上车 borough、星期和小时汇总，含 `trip_count`、`positive_tip_count`、小费/车费/里程总和、零值计数及 `primary_model_eligible_count`。它包含共享层保留的零车费/里程记录，不能直接当作 A 组筛选后的描述性结果；尤其不能用共享的 `positive_tip_count` 除以 `primary_model_eligible_count`。需要 A 组的准确分类比例、均值或分位数时，从 prepared 数据或筛选后的 clean 数据计算。

**固定划分。** 按 `tip_positive` 在全体 A 组记录中分层，约 80% 训练、20% 测试，随机种子 405；每类测试名额为 `round(0.2 * 类别总数)`。分批分配名额，最终严格满足全局计数，不是每月独立抽取 20%。具体实现和 batch size 在 `prepare_data.py` 及 manifest 中。`is_test=True` 为测试集，False 为训练集。本次划分不是旧样本的 `group_a_split.parquet`。

`source_file` 是全量 clean 源文件名（例如 `model_full_2022-01.parquet`）；`source_row` 是在该文件中过滤 A 组有效性之前的、从 0 开始的物理行位置。二者组成记录标识。它不是原始 TLC 文件行号，也不是旧样本行号。若要从 clean 文件附加 `tips` 或 `DOLocationID`，先保留这个未过滤的行位置再筛选和匹配。

## 4. 变量、模型和解释

响应为 `tip_positive = (tips > 0)`，0 表示零小费，1 表示正小费。

| 变量 | 编码或参考组 |
|---|---|
| `fare_10` | `base_passenger_fare / 10`；OR 对应车费增加 10 美元 |
| `miles_5` | `trip_miles / 5`；OR 对应里程增加 5 英里 |
| `platform` | 类别变量；参考 Uber，另一类 Lyft |
| `year` | 类别变量；参考 2022，含 2023–2025 |
| `month` | 类别变量；参考 1 月，含 2–12 月 |
| `pickup_borough_model` | 类别变量；参考 Manhattan，含 Bronx、Brooklyn、Queens、Staten Island、Other/Unknown |
| `pickup_hour` | 类别变量；参考 12 点，含 0–23 点 |
| `pickup_weekday` | 类别变量；参考 Monday，含其余六天 |

基础模型：`tip_positive ~ fare_10 + miles_5 + platform + year + month`，含截距共 18 个参数。

完整模型：基础模型加 `pickup_borough_model + pickup_hour + pickup_weekday`，含截距共 52 个参数。

两者均为无惩罚 logistic 回归；没有交互项、对数变换、重采样或样本权重。所有训练记录共同估计一个模型，不是各月系数取平均。程序按批累计得分和信息矩阵，再做 Newton 更新，以避免整张设计矩阵驻留内存。

结果 CSV 的 `term` 是参数名；列包括 `coefficient`、`std_error`、`p_value`、`coef_ci_lower`、`coef_ci_upper`、`odds_ratio`、`or_ci_lower`、`or_ci_upper`。参考组不单独输出系数；若图中补画参考组，标明 OR=1 是参考值。OR 表示控制其他模型变量后的 odds 比，不是概率比或概率增加的百分比。

95% CI 是基于逆信息矩阵的模型标准误和 Wald 区间，未做聚类稳健标准误。应讨论独立性等模型假设；这些结果反映关联，不作因果解释。随机划分评价的是同一 2022–2025 时期内的留出行程，不等于预测未来年份。

分批求解器是为全量规模新增的数值实现，不是课堂示例的直接照搬。它已在本地同一小数据训练集上与 statsmodels 对比；验证说明在 [`group_a_full_validation.md`](group_a_full_validation.md)。本地验证结果不能当作本次全量 HPC 的运行时间。

## 5. 预测文件与模型评价

每份预测文件的列为：

| 列 | 含义 |
|---|---|
| `source_file`, `source_row` | 全量清洗数据中的记录标识 |
| `tip_positive` | 测试集真实标签，0/1 |
| `baseline_probability` | 基础模型预测的正小费概率 |
| `full_probability` | 完整模型预测的正小费概率 |

48 个月合计 185,402,600 行，正标签 36,106,542 行。核对已确认：记录及标签与固定测试集完全一致、无缺失、无重复/乱序 ID、所有概率有限且处于 [0,1]。核对不代表已经计算 AUC、准确率、校准或模型优劣；这些是对方下一步的工作。

数据较大，评价和作图程序请在计算节点通过 Slurm 运行，按月或按批读取。下面仅是读取方式示例：

```python
from pathlib import Path
import pyarrow.parquet as pq

folder = Path('/workspace/xyang666/nyc_tipping_A/full_v1/results/predictions')
for path in sorted(folder.glob('*.parquet')):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=100000):
        data = batch.to_pandas()
        # 在这里累计评价指标或作图所需的统计量。
```

混淆矩阵、Brier score 和 log loss 可分批累计后汇总。若按月计算均值，合并时按记录数加权。整体 AUC 涉及跨月份的概率排序，不能用 48 个“每月 AUC”的简单或加权平均代替。两个模型应使用同一测试记录、同一评价规则；阈值方案不要通过测试集反复挑选。本文没有额外替小组决定新的指标或稳健性方案。

## 6. 实际运行记录与命令

| 阶段 | 作业号 | 实际耗时 | 分配 CPU | Slurm batch MaxRSS |
|---|---|---|---:|---|
| 48 个月全量清洗，最多同时 2 个任务 | 114306_1–114306_48 | 各任务见 job_resources.txt | 1/任务 | 见 job_resources.txt |
| 数据检查和固定划分 | 114404 | 见 job_resources.txt | 见 job_resources.txt | 见 job_resources.txt |
| 两个模型训练 | 114469 | 03:35:54 | 16 | 665424K（约 650 MiB） |
| 全部测试集预测 | 114543 | 00:15:48 | 2 | 435992K（约 426 MiB） |
| 全部预测核对 | 114544 | 00:02:40 | 1 | 382812K（约 374 MiB） |

训练、预测、核对均为 `COMPLETED`、退出码 `0:0`。训练收敛轮数分别为 4、5。分配 CPU 数不等于平均 CPU 利用率；实际 `TotalCPU`、申请内存及所有作业状态保存在 [`job_resources.txt`](../reports/group_a_full/job_resources.txt)。磁盘占用见 `disk_usage.txt`。

**以下是已执行命令的记录，不需要对已完成的目录重新提交。** 清洗脚本会替换对应 clean 文件，prepare/fit/predict 会拒绝覆盖已有产物。完整的 Slurm `SubmitLine`（包括准备作业 114404 的实际命令）由整理脚本直接从 sacct 导出至 [`actual_submit_commands.txt`](../reports/group_a_full/actual_submit_commands.txt)，以该记录为准。

提交工作目录：`/workspace/xyang666/nyc_tipping_A/repo`；本次使用默认 `full_v1` 根目录。

```bash
sbatch --array=1-48%2 scripts/group_a_full/clean_month.sbatch

sbatch --partition=short --ntasks=1 --cpus-per-task=16 --mem-per-cpu=1G \
  --time=2-00:00:00 \
  --output=../full_v1/logs/models_%j.out --error=../full_v1/logs/models_%j.err \
  scripts/group_a_full/run.sh fit_models

sbatch --partition=short --ntasks=1 --cpus-per-task=2 --mem-per-cpu=2G \
  --time=04:00:00 \
  --output=../full_v1/logs/predict_%j.out --error=../full_v1/logs/predict_%j.err \
  scripts/group_a_full/run.sh predict

sbatch --partition=short --ntasks=1 --cpus-per-task=1 --mem=2G \
  --time=04:00:00 \
  --output=../full_v1/logs/check_%j.out --error=../full_v1/logs/check_%j.err \
  scripts/group_a_full/run.sh check_predictions
```

清洗脚本内配置为 1 CPU、2G 内存、30 分钟时限；调用 cleaner 时明确使用 `--sample-fraction 1 --include-dropoff --force --batch-size 100000`。审计中虽然沿用 `sample_output`/`sample_rows` 等字段名，这次的 fraction 是 1，保存的是共享有效记录的全量。

每一步的 stdout、stderr 小文件在 [`reports/group_a_full/logs/`](../reports/group_a_full/logs/)，原始记录仍保留于 HPC。依赖版本由本次 HPC 环境实际导出为 `requirements.txt`，解释器版本记录在 `environment.txt`；本次整理不安装或升级包。

## 7. 文件权限与后续交付

GitHub 保存代码、文档、模型小文件、系数表、清单、审计、共享汇总及运行记录。几亿条逐行数据和预测保留在 HPC，不上传 GitHub。

组员请用自己的 HPC 账号确认读取权限：

```bash
test -r /workspace/xyang666/nyc_tipping_A/full_v1/prepared/2022-01.parquet && echo 'Prepared readable'
test -r /workspace/xyang666/nyc_tipping_A/full_v1/results/predictions/2022-01.parquet && echo 'Predictions readable'
test -r /workspace/xyang666/nyc_tipping_A/full_v1/clean/model_full_2022-01.parquet && echo 'Clean readable'
```

本次尚未从组员账号验证权限；没有输出时，提供实际 HPC 用户名再针对需要的目录设置只读权限。没有为了交接修改整个 workspace 的权限。

对方接下来可以做描述性分析、结果解释、评价与作图。稳健性检查方案待小组确定后再执行；目前没有额外重跑或宣称该项已经完成。请保持本次 clean、prepared、模型和预测文件一致，使用新方案时先约定输出位置，避免覆盖共同使用的数据。
