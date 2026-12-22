# 结果表索引

所有表位于 [reports](../reports)。收益、标准差、回撤与单期换手以小数记录，0.01 表示 1%。年均换手以倍数记录。费用表以万元记录。n 为目标持仓数，k 为保留名次，d 为调仓天数，phase 为首个信号相对原起点推迟的交易日数。

| 表格 | 读取方式 |
|---|---|
| [performance.csv](../reports/performance.csv) | 12 个主起点组合。free_cagr 为零费用年化，cost_drag 为成本拖累，net_excess 为净年化超额，pre25 为截至 2024 年底累计净收益 |
| [annual.csv](../reports/annual.csv) | 分年度列出有费与零费用回报、基准和超额收益分解 |
| [paired.csv](../reports/paired.csv) | 相同持仓数下的有无缓冲配对。delta_cagr 等于 delta_free 加 saved_drag |
| [costs_wan.csv](../reports/costs_wan.csv) | 按模型、规则与年份列示佣金、卖出印花税、过户费和模拟滑点 |
| [execution_checks.csv](../reports/execution_checks.csv) | 实际成交数、Wind 开盘核对、未成交数、末日持仓。prev_nav_error 仅在有原净值作比较时填写 |
| [monthly_nav.csv](../reports/monthly_nav.csv) | 月末净值与相对于此前每日最高净值的月末回撤 |
| [phases.csv](../reports/phases.csv) · [phase_summary.csv](../reports/phase_summary.csv) | 60 条有费路径及各规则五起点的汇总 |
| [ic_decay.csv](../reports/ic_decay.csv) · [ic_yearly.csv](../reports/ic_yearly.csv) | 1、3、5、10、20 日累计收益的日均 Rank IC、ICIR 和正值比例。common_ic 对各期限使用同一有效样本 |
| [ic_blocks.csv](../reports/ic_blocks.csv) | 固定 T 日评分，对后续四段五日收益分别计算 Rank IC |
| [deciles.csv](../reports/deciles.csv) | 十组模拟结果。mean_5d 为每五日平均收益，slots 为分组股票日槽位数，missing 为无完整标签的槽位数，available_mean 为仅使用有报价股票的均值 |
| [spread.csv](../reports/spread.csv) | 高低分组价差、两端贡献、Newey–West t 值和单调性。monotonicity 为十个组号与其平均收益的秩相关，positive_steps 为九个相邻组差为正的个数 |
| [grid.csv](../reports/grid.csv) · [neighborhoods.csv](../reports/neighborhoods.csv) | 100 个 LightGBM 参数组合与 18 个中心的邻域统计。early 和 late 分别为前三年和后两年年化收益 |
| [folds.csv](../reports/folds.csv) · [stacking_weights.csv](../reports/stacking_weights.csv) | 20 个时间折、五个基模型逐年非负系数、截距和折外样本量 |
