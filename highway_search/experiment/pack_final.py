from pathlib import Path
import json
import zipfile
import shutil
import numpy as np
import fitz
from adapter import ROOT

out=ROOT.parent/'results/final_20261031'
s=json.loads((out/'test_summary.json').read_text())
v=json.loads((out/'selection_validation.json').read_text())
rows=json.loads((out/'test_episodes.json').read_text())
f=np.array([r['found_fraction'] for r in rows])
stop=json.loads((ROOT.parent/'runs/paper_land_seed1234_resume001/status.json').read_text())
pdf=fitz.open()
for name in ['01_learning','02_test_distribution','03_routes']:
    with fitz.open(out/f'{name}.pdf') as page: pdf.insert_pdf(page)
pdf.save(out/'all_figures.pdf')
pdf.close()
report=f'''# 高速公路病害搜索：停止训练后的结果

训练按用户要求在 **{stop['timesteps']:,} 步**停止，累计 **{stop['gradient_updates']:,} 次梯度更新**。最后模型和经验回放已保存；Windows后台训练任务已禁用。这是提前结束的单次训练实验，没有完成原计划的1,000万步。

评估模型按120个固定验证场景的平均奖励选择，位于 **{v['timesteps']:,} 步**，不是简单使用最后一步模型。模型选择完成后，才在1,000个独立test场景上进行一次贪心策略评估，没有根据test结果重选模型。

| 指标 | 独立测试结果 |
|---|---:|
| 平均病害栅格发现率 | {s['mean_found_fraction']:.2%} |
| 场景间发现率标准差 | {s['std_found_fraction']*100:.2f} 个百分点 |
| 中位病害栅格发现率 | {np.median(f):.2%} |
| 平均巡检路程 | {s['mean_path_m']:.2f} 米 |
| 路程标准差 | {s['std_path_m']:.2f} 米 |
| 平均动作数 | {s['mean_steps']:.2f} |
| 电量耗尽 | {sum(r['battery_exhausted'] for r in rows)} / 1,000 场景 |
| 平均道路栅格视野覆盖率 | {s['mean_road_coverage']:.2%} |

此前最佳模型验证集平均发现率为 {v['mean_found_fraction']:.2%}，采用随机softmax策略。最终测试采用贪心策略，两者的场景与动作选择方式不同，因此不应将数字视为同一口径的重复测量。

## 图1：学习过程与验证表现

![学习过程](01_learning.png)

所有已完成验证的检查点均保留。实线为120个固定验证场景的均值；阴影为场景间±1标准差，发现率阴影截于0–100%。它不是多次独立训练种子的置信区间。虚线标记70万步附近的中断及回放重建续训，橙点是按验证奖励选出的最佳模型。曲线早期快速改善，之后处于约90%的平台区间。

## 图2：独立测试场景分布

![测试分布](02_test_distribution.png)

左图为每个场景的病害栅格发现比例，右图为实际飞行路程，均包含全部1,000个场景。图中路程以20米/格换算；动作数还包含无效移动和结束动作，因此不等于路程除以20。

## 图3：测试巡检路线

![测试路线](03_routes.png)

按全部测试场景的发现率，选择最低、中位和最高三个案例。橙点为真实模拟病害栅格，深蓝线为路线，绿三角为起点，红叉为终点。最低发现率案例在起点即结束，显示该策略仍有提前结束的失败情形；相同起终点会重叠。全部测试路线经核对均在道路加缓冲的640格允许区域内，移动保持四方向。

## 使用范围与文件

这些结果来自同一张路网上的模拟病害分布，独立的是场景布局，不是不同地区的道路。发现率表示找到了多少含病害的栅格，不是实际裂缝图像检测精度。未开展基线对照，不能据此声称比常规巡检缩短多少路程。

- `all_figures.pdf`：三张图的合并矢量PDF。
- `01_learning`、`02_test_distribution`、`03_routes`：各提供600 dpi PNG、PDF、可编辑文字SVG，图宽183毫米。
- `test_metrics.csv`：1,000个场景的逐场景指标。
- `test_episodes.json`：指标及全部路线坐标，行0为北侧，列0为西侧。
- `validation_curve.csv`：验证曲线及场景间标准差。
- `selected_model.zip`：用于最终测试的冻结模型，单独保留，未放入图件压缩包。

图件来源脚本和数据均保留，检查记录位于QA文件中。
'''
(out/'RESULTS.md').write_text(report,encoding='utf-8')
(out/'QA.md').write_text('''# 图件检查记录

三张图均通过源代码预检、最终渲染面板对齐、PDF最小字形7 pt检查及文字碰撞检查（0 FAIL、0 WARN）。已逐图目视核对中文、坐标、图例、路线、阴影和整页布局。源代码预检唯一提示为未提供TIFF；本次交付600 dpi PNG和矢量PDF/SVG，不是期刊指定TIFF投稿包。

| 图件 | 样本与统计 | 检查结论 |
|---|---|---|
| 学习过程 | 全部完成的固定120场景验证；均值±场景间SD；单个训练种子 | 纵向图版对齐通过，文字不重叠 |
| 测试分布 | 全部1,000个独立test场景；原始频数直方图 | 横向图版等宽等高，文字不重叠 |
| 路线 | 全部test发现率排序的最低、中位、最高案例；展示包含失败情形 | 三幅图同尺度、等宽等高，文字不重叠 |

1,000条测试路线均通过活动范围和四方向移动检查。不存在为美观剔除的测试场景。停止时正在计算的验证回合未完成，未形成完整检查点记录；训练曲线使用所有已完整写入的验证结果。
''',encoding='utf-8')
for name in ['final_figures.py','final_evaluate.py']:
    shutil.copy2(ROOT/name,out/name)
included=[p for p in out.iterdir() if p.suffix in ['.png','.pdf','.svg','.csv','.md','.py'] or p.name in ['test_summary.json','test_episodes.json','selection_validation.json','route_selection.json','trajectory_audit.json']]
with zipfile.ZipFile(out/'figures_and_data.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in included: z.write(p,p.name)
print(out/'figures_and_data.zip')
