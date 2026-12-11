# 本次仓库更新检查（2026-12-11）

在已有WSL Python环境执行，未重新训练。

| 检查 | 结果 |
|---|---|
| `python highway_search/experiment/checks.py` | 8项通过，包括10米道路面积守恒、5圈缓冲及750步耗尽 |
| `python urban_search/experiment/checks.py` | 4项通过，包括遮挡、密度、划分去重及750步耗尽 |
| `python -m unittest discover -s highway_search/experiment -p 'test_*.py'` | 15项通过 |
| `python results/grid_refinement_20261211/verify_archive.py` | 58份来源哈希、1000组城市配对、曲线与汇总通过 |
| 暂存Python源码语法、`git diff --cached --check` | 通过 |

高速几何测试原位于测试类之外，本次移入Contracts类后重新执行，确认实际被发现并通过。

SB3对小图输入给出默认CnnPolicy尺寸提示；本工程使用自定义局部/全局特征提取器，实际输入输出契约已通过。

图表在PNG审阅阶段完成逐图检查，12个图表共24项文字与碰撞审计通过。结果存档保留对应PNG/SVG。Matplotlib SVG路径中的行尾空格通过该结果目录局部gitattributes保留，避免修改原始图表及其来源哈希。
