# 数据与代码来源

本项目由 2026-Big-Data-Challenge-Competition-main 工作目录中的滚动选股研究整理而来，研究框架与原始比赛提交脚本相互独立。

- 原项目将 [THU-BDC2026](https://github.com/Sherlock1956/THU-BDC2026) 列为比赛基准代码来源。本研究采用本地 Wind 历史行情和动态成分股，没有使用比赛样例数据替代真实回测。
- [indicators.py](../src/indicators.py) 沿用原项目 `code/src/featurework.py` 中的量价及市场指标。保留原特征顺序，并在 [prepare.py](../src/prepare.py) 中按窗口中心重算线性斜率，使 VWAP 与收盘价使用相同复权基准。列顺序由 [features.json](../src/features.json) 固定。
- 滚动预测、时间边界检查、持仓缓冲、起点与零费用对照、分组及归因分析由本研究代码实现。回测引擎为 RQAlpha 6.5.1。数据接口见[复现说明](reproduce.md)。
- 仓库未附第三方数据、行情包、第三方软件或证券级研究文件。上游代码及数据的使用与再分发取决于各自适用的授权。本项目没有为上游材料附加新的授权。
