# 细化网格结果存档

- [设计与参数](../../docs/grid_refinement/DESIGN.md)
- [训练状态、测试表格与分析](../../docs/grid_refinement/RESULTS.md)
- `dqn_and_training_summary.json`：各版本DQN指标、训练进度及历史错误电量结果，含明确版本标签。
- `validation_curve_data.csv`：绘制验证曲线的原始与平滑数据。
- `urban_paired_summary.json`、`urban_discovery_curves.csv`：城市1000布局配对结果和发现率—步数均值。
- `urban_row/`、`urban_dqn/`：逐行覆盖与冻结DQN的逐场景数据、路线、设置和来源核对。
- `urban_dqn_original/`：停训后原始正式测试，供重放一致性核对。
- `highway10/`：修正电量后的高速完整对照汇总、逐场景记录、发现率曲线及路径审计；包含额外启发式方法。
- `figures/`：PNG及SVG图表；病害/先验图使用固定测试布局0，遮挡示例使用真实5×5查询窗口。
- `sources.json`：原始本地来源、原始内容SHA256与仓库文件位置。大体积逐场景JSON以gzip无损压缩，解压后哈希对应原文件。

用标准库检查存档和主要指标：

```text
python results/grid_refinement_20261211/verify_archive.py
```

模型与经验回放位于本机忽略的runs目录，不在本存档中。仅凭这里的指标文件不能重放模型推理；重新评估DQN需提供保存的模型。汇报PNG审阅稿独立保存在本机，未作为正式可编辑PPT纳入本结果包。
