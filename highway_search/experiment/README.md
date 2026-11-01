# 高速公路病害搜索：作者代码适配实验

本工程复用 van Essen 等（2025），*UAV-based path planning for efficient localization of non-uniformly distributed weeds using prior knowledge: A reinforcement-learning approach*，DOI 10.1016/j.compag.2025.110651 的源代码。

作者仓库位于工作区 `rl_drone_object_search`，下载版本为 `a900b36318ba0f1d563382f8a5268444a057c7b1`。提供的数据包 vendor 记录的是同一版本。`checks.py` 校验源码哈希（下载的 Windows checkout 先统一换行），核心策略、网络、奖励、状态、停止条件、检测流程直接使用 vendor 中的作者代码。三处原包改动只涉及可选依赖的延迟导入和关闭自动图形模块导入。

## 采用的方法

|设置|本次值|依据|
|---|---|---|
|主实验|五动作：四方向移动、自主结束|论文实验4/5；作者 stopping_criteria/land 配置|
|局部/全局输入|3×11×11 / 3×32×32，电量标量|论文2.2；作者 StateSpace，95×95 居中图经3倍池化并补边|
|网络|局部与全局两支CNN，各2层、16核、5×5；MLP 256×3+输出|论文图5；作者策略代码及 YAML|
|五动作网络参数|2,544,805；四动作2,544,548|作者实现；四动作数与论文图5一致|
|优化|Adam AMSGrad，学习率3e-5，smooth L1|论文2.3；作者实现及 YAML|
|折扣/软更新|γ=.95，τ=.005，target_update_interval=1|论文表2；作者 YAML|
|回放/批次/预热|50,000 / 128 / 25,000步|论文表2和50%预填说明|
|探索|softmax温度.1，epsilon=0|论文公式3；作者自定义策略|
|采集/更新|12并行环境，train_freq=12，gradient_steps=128|作者 YAML；train_freq单位为并行环境步，非单一transition|
|训练总量|10,000,000条环境transition|论文表2；作者 YAML；向量采集可能略超目标|
|验证|每约10,000步，固定120回合，按平均奖励选择最佳模型|论文表2及2.3.3；作者 YAML 使用 stochastic 验证|
|最终测试|最佳模型在固定1,000个test场景上贪心评估|论文作者评估脚本；模型选择不接触test|
|电量|75，每动作.2；失败动作仍耗电|论文表1；作者 Drone|
|奖励|有效移动−.5，无效移动−1，耗尽电量−150，病害发现奖励|论文表1及作者 RewardSpace|
|发现奖励的实际实现|每个新真阳性奖励200/N；误报奖励0|作者 normalize_objects=true；不同于仅阅读表1中的名义1.0|
|检测误差|位置σ=.2格、FP=.0001、FN=.05|作者配置及论文表3moderate；论文表1部分FP/FN标签疑似互换，采用与表3一致的代码|
|先验|12×12粗先验，位置σ=.5格、FP=.001、FN=.20|作者配置及先验处理代码|
|随机种子|1234|作者评估配置、数据包训练脚本|

## 场景适配及实现边界

- 道路：使用上传数据的 road_fraction>0，共369格。病害仅位于这些道路格。
- 活动范围：道路掩码做一次3×3膨胀，共640格，新增271格。这里“一圈”是八邻域栅格操作，轴向20米，斜向中心距离约28.3米，并非严格的20米欧氏缓冲。
- 连通性：640格按四邻域连通；不增加对角动作，不引入动作掩码。
- 起点：仅选择道路与地图边界相交的连续入口段，每段取中心格，共4处，行列坐标(0,8)、(6,47)、(31,47)、(36,0)。每回合用作者 IN_START_ZONE 均匀选择入口。
- CorridorDrone 继承作者 Drone，仅额外拒绝飞入区外；被拒绝时沿用作者扣电和−1惩罚。区外掩码进入作者原有 no_fly 通道。
- reset时清除coverage缓存，修复立即结束回合后可能跨回合保留覆盖图的问题；奖励和检测算法不改动。
- 20米格子意味着原11格视野在本场景对应220×220米；当前是抽象搜索仿真，并没有训练裂缝图像检测器或验证该物理视野下的识别能力。
- 病害语义为“该20米道路格含病害”，每格二值；不是单条裂缝计数。使用上传包的道路条件化簇分布与独立场景划分，不声称是原论文的田间分布。
- 训练在线生成病害场景；固定validation=120、test=1000。各划分是同一处道路的不同病害分布，没有跨地区测试。训练生成器防止与held-out病害布局完全重复。
- 保留作者 LAND 语义：可在任意允许格结束，未增加返航约束。

## 文件与实验记录

`adapter.py` 为走廊环境，`run.py` 为作者DQN训练与评估入口，`checks.py` 验证来源及关键环境契约，`launch.py` 后台启动并记录进程结果。数据包及作者源码保留原状。旧论文复现目录未并入本工程。

正式结果位于 `../runs/paper_land_seed1234_20261030`，后台日志位于 `../jobs/paper_land_seed1234_20261030.log`。

- `settings.json`：实际参数与软件版本。
- `status.json`、`progress.jsonl`：步数、梯度更新数、loss和训练回合表现。
- `env_*.monitor.csv`：逐回合奖励、发现率、路程和道路覆盖率。
- `validation.jsonl`、`best_validation.json`：固定验证集结果及最佳模型选择依据。
- `checkpoint.zip`：每50,000步保存一次；`best_model.zip`：按验证奖励选择；`last_model.zip`：训练结束模型。checkpoint仅含模型与优化器，不含完整回放或环境状态，不能声称精确续训。
- 完整训练后自动生成 `test_summary.json` 与 `test_episodes.json`，含发现率、路程、耗尽电量比例、每回合路线。100/200/300步指标在提前终止后沿用最终发现率。
- `checks.log`、各smoke目录是本机重新运行的检查记录，上传包中已有报告不视为本次结果。

运行环境使用现有WSL CUDA PyTorch 2.11.0+cu128，Stable-Baselines3 2.6.0、Gymnasium 1.1.1。PyTorch版本与数据包CPU验证版本2.5.1不同；正式运行记录实际版本。

在工作区中执行：

```powershell
wsl -d Ubuntu-24.04 -- /home/gollie/.venvs/qwen3-trip-chain/bin/python -u highway_search/experiment/checks.py
wsl -d Ubuntu-24.04 -- /home/gollie/.venvs/qwen3-trip-chain/bin/python -u highway_search/experiment/launch.py
```

启动器拒绝重复任务及覆盖已有输出。正式训练过程中不会用smoke的缩减参数替代论文配置。当前阶段的梯度验证和早期训练表现不构成收敛结论，也没有实现或比较论文Fields2Cover基线。
