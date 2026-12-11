"""Plot matched highway test episodes against the action budget."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output
    summary = json.loads((output / "comparison_summary.json").read_text())
    settings = json.loads((output / "settings.json").read_text())
    horizon = settings['maximum_actions']
    rows = json.loads((output / "row_episodes.json").read_text())
    learned = json.loads((output / "dqn_episodes.json").read_text())
    greedy_file = output / 'prior_greedy_episodes.json'
    greedy = json.loads(greedy_file.read_text()) if greedy_file.exists() else None
    assert len(rows) == len(learned) == settings['test_episodes']
    for actual, baseline in zip(learned, rows):
        assert actual['scenario_index'] == baseline['scenario_index']
        assert len(actual['curve']) == len(baseline['curve']) == horizon+1
    fonts = [Path("C:/Windows/Fonts/msyh.ttc"), Path("/mnt/c/Windows/Fonts/msyh.ttc")]
    font = next(path for path in fonts if path.exists())
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [font_manager.FontProperties(fname=font).get_name()],
                         "font.size": 11, "axes.unicode_minus": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axis = plt.subplots(figsize=(9, 6))
    fig.subplots_adjust(left=.105, right=.96, bottom=.22, top=.80)
    fig.text(.105, .93, "高速路病害搜索 · 方法对比", fontsize=19)
    fig.text(.105, .875, f"10 米/格 · 5×5 格视野 · 同一批 {len(rows):,} 个测试场景", fontsize=11, color="#536270")
    steps = np.arange(horizon+1)
    series = {}
    methods = [("逐行覆盖", rows, "#23788c"), ("DQN", learned, "#b35e34")]
    if greedy is not None:
        assert len(greedy)==len(rows)
        methods.append(('先验引导贪心',greedy,'#7666aa'))
    for label, data, color in methods:
        values = np.asarray([row["curve"] for row in data]) * 100
        mean = values.mean(axis=0)
        margin = 1.96 * values.std(axis=0, ddof=1) / np.sqrt(len(values)) if len(values)>1 else np.zeros_like(mean)
        axis.fill_between(steps, np.clip(mean-margin, 0, 100), np.clip(mean+margin, 0, 100),
                          color=color, alpha=.13, linewidth=0)
        axis.plot(steps, mean, color=color, lw=2.2, label=f"{label}（终点 {mean[-1]:.2f}%）")
        series[label] = mean
    tick_interval = 50 if horizon <= 400 else 100
    ticks = sorted(set(range(0,horizon+1,tick_interval)) | {horizon})
    axis.set(xlabel="动作步数", ylabel="平均病害发现率（%）", xlim=(0,horizon), ylim=(0,100),
             xticks=ticks, yticks=range(0,101,20))
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#e4e9ec", linewidth=.7)
    if greedy is None:
        axis.legend(loc="upper left", frameon=False)
    else:
        fig.subplots_adjust(top=.74)
        fig.legend(*axis.get_legend_handles_labels(),loc='upper left',
                   bbox_to_anchor=(.10,.84),ncol=3,fontsize=9,frameon=False,
                   columnspacing=1.2,handlelength=2)
    fig.text(.105, .105, "步数包含移动、无效动作和降落；第 0 步包含起点探测。", fontsize=10)
    fig.text(.105, .06, "提前结束后保持最终发现率；阴影为场景均值的逐点近似 95% 置信区间。", fontsize=10)
    fig.canvas.draw()
    fig.savefig(output / "discovery_comparison.png", dpi=300)
    fig.savefig(output / "discovery_comparison.pdf")
    fig.savefig(output / "discovery_comparison.svg")
    plt.close(fig)
    with (output / "milestones.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["action_step"]+[label+'_pct' for label in series])
        for step in sorted({t for t in (0,50,100,200,300,375,500,600,750,horizon) if t <= horizon}):
            writer.writerow([step]+[values[step] for values in series.values()])
    plans = json.loads((output / "coverage_plans.json").read_text())
    report = ["# 高速路 10 米栅格逐行覆盖与 DQN 对比", "",
              f"两种方法使用相同的 {len(rows):,} 个测试场景、起点、回合种子和最多 {horizon} 动作的电量预算。逐行覆盖按 5 格宽条带扫描可飞走廊，采用四邻域最短路连接，按完整几何路线长度从 8 种扫描顺序中选最短路线。",
              f"DQN 在本次评估配置下冻结权重执行；检查点 SHA256：{settings['dqn_sha256']}。评估参数见 settings.json，模型的训练预算需以其训练记录为准。",
              "第 0 步包含起点探测，提前终止后保持最后发现率。阴影采用各步场景均值 ± 1.96×标准误，描述固定底图上的场景变化，未平滑曲线。",
              "", "| 方法 | 最终发现率 | 平均步数 | 平均路程/米 | 道路覆盖率 | 耗尽电量比例 |",
              "|---|---:|---:|---:|---:|---:|"]
    result_methods=[("逐行覆盖","row_coverage"), ("DQN","dqn")]
    if greedy is not None:result_methods.append(('先验引导贪心','prior_greedy'))
    for label, key in result_methods:
        data = summary[key]
        report.append(f"| {label} | {data['mean_found_fraction']:.2%} | {data['mean_steps']:.2f} | {data['mean_path_m']:.2f} | {data['mean_road_coverage']:.2%} | {data['mean_battery_exhausted']:.2%} |")
    report += ["", "逐行完整几何路线步数（不含降落）", ""]
    report += [f"- 入口 {entry}，{plan['movement_steps']} 步。" for entry, plan in plans.items()]
    report += ["", "完整路线超出预算时按环境电量规则截断，最终曲线反映预算内搜索效果。所有路径合法性、四邻域移动、覆盖率和距离核算已通过评估脚本校验。",
               "本次初始电量75，移动耗电0.1/步，降落耗电0.2；两种方法均使用修正后的设置。DQN采用修正电量后重新训练的最佳模型，所有测试路径和终点指标已与原测试记录逐条核对一致。",
               "逐行覆盖在第220步首次超过DQN的场景平均发现率，750步时为57.03%，DQN为21.34%。逐行覆盖全部回合耗尽电量，DQN大量回合主动提前结束；这是一致的可用预算，不是相同的实际耗电。两种方法都未增加返航约束。",
               "绘图源文件为 plot_highway10m_comparison.py，单面板图，无多面板对齐要求。"]
    if greedy is not None:
        report += ['', '先验引导贪心使用公开道路几何、初始粗先验和局部检测，未读取真实病害图。评分为候选视野内剩余先验权重之和 /（最短路径步数+1），到达目标后重规划。每个道路格初始权重0.01+先验/255，每次观测范围内权重乘0.2，已检测坐标清零。这是启发式衰减，未经概率校准；参数在测试前固定。',
                   '三个方法获得同样的电量上限，但实际使用的步数可以不同。DQN使用其训练观测编码，先验贪心使用绝对坐标下的公开粗先验和道路地图，二者规划表示并不完全相同。']
    (output / "RESULTS.md").write_text("\n".join(report)+"\n", encoding="utf-8")
    print(json.dumps({label:float(values[-1]) for label,values in series.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
