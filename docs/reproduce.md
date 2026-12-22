# 复现说明

在仓库根目录运行下列命令。所有示例都使用当前环境中的 Python，不依赖固定盘符。图表和汇总表可直接查看。重新训练和撮合另需相应的数据和运行环境。

## 不使用行情的核对

```bash
python src/verify.py
```

脚本使用标准库核对时间折、组数、收益复合、换手、交易成本和年度超额的勾稽关系。它只校验汇总表的一致性，无法从这些表还原个股交易。

在 Python 3.13 环境中，可以运行全部合成样本测试并重建图表与 HTML。

```bash
python -m pip install -r requirements-analysis.txt
python -m unittest discover -s tests -v
python src/figures.py
python src/report.py
```

报告模板中的文字解读对应本次研究快照。若换数据、修改交易逻辑或模型，请同步更新模板和 README 的解释，重新运行汇总检查。建议在单独的工作副本中复算，汇总程序会替换同名报告。

## 全量研究

使用两个隔离环境。首次配置时在分析环境安装 `requirements.txt`，在撮合环境安装 `requirements-rq.txt`。本次使用 Python 3.13.9 和 Python 3.11.18。版本固定为本次实验使用的版本，未在其他平台从零安装验证。不要使用 Python 的 `-O` 选项，数据检查使用 assert。

| 环境变量 | 含义 |
|---|---|
| `WIND_DIR` | 本地 Wind 数据根目录，计算因子、标签和核对成交时需要 |
| `RQ_BUNDLE` | RQAlpha 行情包根目录，默认读取用户目录下的 `.rqalpha/bundle` |
| `HS300_WORK` | 缓存、模型和逐笔文件的根目录，默认 `private/`。建议使用仓库外的独立目录 |
| `HS300_INPUT` | 已经生成的评分表和指数目录，默认为工作目录下的 `results/`。新训练时保持未设置 |
| `HS300_CACHE` | 可选的特征和折外预测缓存目录。默认使用工作目录下的 `cache/` |
| `N_THREADS` | 训练线程数，默认 8 |

PowerShell 路径示例，两个环境应使用同一组数据和工作目录。

```powershell
$env:WIND_DIR = 'E:\market-data\hs300'
$env:RQ_BUNDLE = 'E:\market-data\rq-bundle'
$env:HS300_WORK = 'E:\research-output\hs300'
```

### 数据文件

下列路径均相对 `WIND_DIR`。文件名中的 2026 是原始数据版本标记，建模与回测仅使用 2016—2025 年。

| 文件 | 最小字段要求 |
|---|---|
| `沪深300名单/hs300_daily_constituents_2016_2026_wide_trading_days.csv` | 首列日期，其他列为股票代码，成分标记 0 或 1，每日恰好 300 只 |
| `沪深300指数行情/hs300_index_daily.csv` | 首列交易日，open、close 为价格指数点位 |
| `hs300_2016_2026.parquet` | 股票日行情，具体字段见下文 |

股票日行情须含日期、代码、交易状态、开盘价后复权(元)、最高价后复权(元)、最低价后复权(元)、收盘价后复权(元)、开盘价(元)、收盘价(元)、成交量(股)、成交金额(元)、换手率(%)。日期为时间类型，代码按六位数字加 .SH 或 .SZ。日期和代码联合唯一，交易状态等于 1 表示正常交易。

RQAlpha 本地数据包须包含相同日期的交易日历、证券信息、未复权日行情、分红和除权数据。程序不下载、分发或自动更新数据。

### 第一步 · 分析环境

```bash
python -m pip install -r requirements.txt
python src/prepare.py
python src/train.py --force
python src/signals.py
```

若已有相同版本的预测结果，可跳过准备与训练，设置 `HS300_INPUT` 后直接运行信号检验。该目录需有 `scores.csv`（date、code、equal、lightgbm、stacking）和 `benchmark.csv`（date、open、close）。日期为 YYYY-MM-DD。提供 `splits.csv` 与 `stacking_weights.csv` 以更新训练审计表，提供 `oos_predictions.parquet` 可额外核对标签和精度。撮合只从评分表读取指定模型分数。

训练支持 `--collect`。它读取每个模型每年的折外与测试预测缓存并重新拟合元模型。只有在特征、行顺序、模型参数和日期完全相同时才可复用。修改数据后使用新的工作目录和 `--force`。

### 第二步 · 撮合环境

```bash
python -m pip install -r requirements-rq.txt
python src/simulate.py --workers 4
python src/grid.py --simulate --workers 4
```

第一条回测命令运行 72 条路径。第二条是可选的 100 组 LightGBM 历史参数实验。原始网格的压缩路径如果已在本地，可在分析环境改用 `python src/grid.py --archive 路径` 汇总。主实验默认重新运行所有路径，只有输入和假设完全相同时才使用 `--resume` 续跑。

### 第三步 · 回到分析环境

```bash
python src/performance.py
python src/verify.py
python -m unittest discover -s tests -v
python src/figures.py
python src/report.py
```

### 本次复核范围

本次从原始行情重建因子并与原有矩阵逐项核对，随后复用五个基模型在五个测试年度的预测缓存，重新合成三种信号。评分表与原表逐字节一致。72 条统一对照路径使用 RQAlpha 重新运行。100 组参数实验由原有逐日路径重算，并单独复跑一组 10 日调仓作一致性核对。未在本次整理中重新训练全部基模型。
