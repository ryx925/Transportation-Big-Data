# 交通大数据：无人机道路病害搜索与覆盖实验

## 当前道路病害搜索实验（2026-12-13更新）

高速与城市均已加入10米网格、5×5格视野、按米修正的电量设置，以及冻结DQN与逐行覆盖对照。

- [城市20米逐行覆盖补充实验与前后对比曲线](results/urban20m_row_coverage_20261213/README.md)
- [细化网格设计、网络与超参数](docs/grid_refinement/DESIGN.md)
- [训练状态与测试结果](docs/grid_refinement/RESULTS.md)：训练与测试分别记录，包含城市10米逐行覆盖1000场景补测。
- [可核对的结果、逐步曲线与图表](results/grid_refinement_20261211/README.md)
- 场景入口：[高速](highway_search/experiment/README.md)、[城市](urban_search/experiment/README.md)

当前病害搜索使用普通DQN；下面保留的多无人机Dueling DQN复现是另一项历史实验。

## 二维多无人机覆盖：历史论文方法复现

依据 Ni et al., *An Improved Multi-UAV Area Coverage Path Planning Approach Based on Deep Q-Networks*, Applied Sciences 2025, 15, 11211，DOI: 10.3390/app152011211。原文为根目录的 `applsci-15-11211.pdf`。

本工程实现：合成二维地图 → 边界连通性筛查 → DARP 任务分区 → 各无人机独立训练改进 Dueling DQN → 独立贪心评估。当前不下载 PDOK、不模拟三维、不建模相机 FOV。

这是根据论文描述进行的工程重建。原文没有提供完整源代码、可直接加载的原始实验地图或足够复现全部数值的实现细节，当前不声称与原文表格数值一致。

## 运行环境

已验证可用解释器：`C:\Users\24171\anaconda3\envs\myenv\python.exe`，PyTorch 2.10.0+cpu。系统 Python 3.12 下另一份 torch 加载失败，因此不要直接用未指定环境的 `python`。

后续已验证WSL GPU环境：Ubuntu-24.04，`/home/gollie/.venvs/qwen3-trip-chain/bin/python`，PyTorch 2.11.0+cu128，RTX 3060 Laptop 6GB；真实前向、反向和Adam更新已成功。另一个`/home/gollie/.venvs/gollie/bin/python`也支持CUDA，但缺少报告所需Pillow，因此优先用前者，不必安装新环境。

**训练量更正：首轮CPU实验每32步更新一次，只是缩减训练量的初步实现验证，不能作为充分的论文效果复现。默认已更正为每步更新；每轮日志新增累计环境步、梯度更新次数与耗时。** 原文表3给出的改进方法训练时间为3小时57分钟（普通DQN为4小时11分钟），不能只以500轮匹配就认为训练充分，也不能人为把墙钟时间凑到4小时。应同时核对观测、网络、地图、更新次数和收敛指标。

```powershell
# 使用现有WSL GPU，默认每步更新；输出目录须尚未使用
.\run_wsl.ps1 -Output outputs/my_wsl_gpu_run

# 后台运行并保存日志、源代码快照、完成/失败状态，训练后自动评估
wsl -d Ubuntu-24.04 -- /home/gollie/.venvs/qwen3-trip-chain/bin/python -m coverage_repro.job --launch --output outputs/my_background_run

# 检查实际CUDA训练能力（不安装软件）
wsl -d Ubuntu-24.04 -- /home/gollie/.venvs/qwen3-trip-chain/bin/python -m coverage_repro.runtime --device cuda
```

无需安装 QGIS、MATLAB 或无人机仿真软件。依赖只有 NumPy、PyTorch、Pillow；报告用 Pillow 和 HTML 生成，无需 Matplotlib。根目录 `.venv` 是早期排查时创建的未完成环境，不用于本工程。

```powershell
# 核心正确性测试
& 'C:\Users\24171\anaconda3\envs\myenv\python.exe' -X utf8 -m unittest discover -s tests -v

# 2×2最小学习诊断：500轮，batch=32，每步更新，不属于论文规模对照
& 'C:\Users\24171\anaconda3\envs\myenv\python.exe' -X utf8 -m coverage_repro.diagnose

# 小规模端到端验证：不是收敛实验
.\run_reproduction.ps1 -Episodes 5 -Size 8 -Agents 2 -Output outputs/my_smoke_run

# 论文主要训练参数，20×20、3架无人机、各500轮
.\run_reproduction.ps1 -Output outputs/paper_20x20

# 使用相同地图和参数分别训练普通DQN与改进模型
.\run_reproduction.ps1 -Variants dqn,improved -Output outputs/comparison

# 本次实际CPU长实验：每32步更新一次，其他表2参数保留
& 'C:\Users\24171\anaconda3\envs\myenv\python.exe' -X utf8 -m coverage_repro.run --episodes 500 --size 20 --agents 3 --output outputs/paper_20x20_cpu --variants improved --threads 1 --train-every 32

# 使用保存模型，从10个额外随机起点重新评估（仍然是同一地图）
& 'C:\Users\24171\anaconda3\envs\myenv\python.exe' -X utf8 -m coverage_repro.evaluate outputs/paper_20x20_cpu --random-starts 10

# 网络消融（需单独训练）
& 'C:\Users\24171\anaconda3\envs\myenv\python.exe' -X utf8 -m coverage_repro.run --variants improved no_per no_encoding dueling --output outputs/ablation
```

每次使用新的输出目录，防止覆盖已有实验。CPU训练耗时取决于地图、步数与计算机性能。

独立运行完成后可合并对照报告（程序会核对地图、分区和训练条件一致）：

```powershell
& 'C:\Users\24171\anaconda3\envs\myenv\python.exe' -X utf8 -m coverage_repro.compare outputs/paper_20x20_cpu outputs/paper_20x20_dqn_cpu --output outputs/first_comparison
```

## 对照论文与补充设定

|项目|实现|依据或补充说明|
|---|---|---|
|地图|20×20，另支持50×50|正文4.1及4.5；具体障碍布置由seed=42生成，不是论文原图|
|无人机数|默认3，可配置|第一轮验证的工程选择；正文4.5可再做4/7/10架|
|预处理|从全部可通行边界格开始四连通搜索|算法1；使用迭代队列，避免递归深度问题，连通结果与DFS一致|
|DARP|距离成本、负载修正、起点锚定及连通性修正|算法2未具体规定连通性处理；这里用图距离，采用有符号负载更新，最后做保持连通的边界迁移。此实现不是作者源代码|
|DARP验收|覆盖所有可通行格、互斥、起点在区内、各区四连通|实际输出格数偏差与balanced标志；不把近似结果宣称为最优|
|观测|3通道：责任区、访问记录、位置；使用完整二维责任区的全图表示|式10缺少具体编码；用户当前取消FOV，因此使用全图可观测适配，没有声称实现局部POMDP|
|网络|两层3×3卷积16/32通道、stride=2→5×5自适应池化→128维；value/advantage隐藏层64|论文3.3.3给出结构原理，但未给层宽、卷积或观测尺寸；这些是补充设定。stride=2降低CPU训练成本|
|动作编码|上/下/左/右的二维位移，与状态特征拼接进入共享优势MLP|式12、14、15；对四个动作批量并行计算|
|回放|容量4096，alpha=.6，beta=.4→1，IS加权平方TD误差|表2、式19—21；加1e-6稳定项，IS权重按批次最大值归一化|
|优化|Adam，lr=.0001，gamma=.9，batch=128，每20轮同步目标网络，500轮|表2|
|训练频率|默认每步更新一次|论文未说明；首轮CPU缩减实验使用每32步更新，不能作为充分训练结果|
|探索|epsilon从1线性降到.05，80%训练轮数时降完|论文未说明epsilon方案|
|单轮上限|责任区格数×4|论文未说明；超时为truncation，TD目标继续bootstrap|
|种子|基础种子42；第i架使用42+i|可重复又避免独立无人机完全相同的随机序列；区别于原文统一42的简述|
|起点|DARP锚点固定；每轮训练在责任区内随机起点；评估使用锚点|论文随机初始化与固定分区衔接未说明，这里明确选定|
|重复率|包括非法动作后留在原格的重复占位|遵循式5的位置历史；起始格计已覆盖，不计运动步数|

### 奖励公式的解释

式17将移动成本与事件奖励列在同一分段中，但文字描述移动成本作用于每一步；本实现采用每步-0.05，再叠加新覆盖+2、非法动作-2、存在未访问邻居的重访-0.5、其余重访-0.05。完成当前责任区+20。原文“整个地图完成”在局部独立策略内解释为当前责任区完成。

式18未规定里程碑阈值、边界奖励是否可重复，以及多条奖励是否叠加。本实现设25%/50%/75%里程碑各一次+1；边界/障碍邻接首次覆盖+0.5，各项可叠加。为避免反复访问边界获正奖励，默认`--frontier new`只奖励首次覆盖；`--frontier every`保留“每次到达都奖励”的字面解释以供对照。**默认方案属于明确的工程解释，不能宣称是作者原始奖励实现。**

状态没有检测对象这一额外概念，因此式10中的目标历史图以责任区地图替代。单格覆盖，无FOV，不使用动作掩码或补路径的启发式来修饰学习结果。转弯、航程、电池、连续动力学与碰撞体积不在当前模型内。

### 方法变体与比较范围

- `improved`：动作条件Dueling网络+PER。
- `dqn`：普通CNN DQN，均匀回放。
- `dueling`：普通Dueling网络，均匀回放。
- `no_per`：动作条件Dueling网络，均匀回放。
- `no_encoding`：普通Dueling网络+PER，移除动作编码。
- `nearest_unvisited`：额外的已知地图最近未访问格BFS诊断基线，无需训练，**不是原文STC或Boustrophedon**。

当前版本不声称实现了论文全部基线及DFS/DARP消融。优先验证主方法；后续严格比较需补充原文对照方法，并明确其地图分解、单元尺度和边界处理。不能仅凭奖励上升判定复现成功。

## 结果与验收

每个运行目录包含：

- `report.html`：可直接打开的图文报告。
- `map.npz`：原始地图、预处理地图、区域归属与锚点。
- `partition.png`：分区图；`paths_*.png`及JSON：独立评估轨迹。
- `training.jsonl`：每轮增量日志，长任务中途也可查看。
- `training.csv`、`training.png`：完整训练记录与20轮平滑覆盖率曲线。
- `summary.json`：训练外评估，覆盖率按目标格数加权，重复率按总步数加权，同时给总步数、最长单机步数、非法动作和单机指标。
- `*_uav*.pt`：最终模型参数和配置。

后续运行每25轮保存`*_latest.pt`并从固定锚点关闭探索评估，另存`*_best.pt`。best是同一地图固定锚点的检查点选择，不是泛化测试；最终报告仍使用500轮结束模型。后台启动器还生成`job.json`、`run.log`、`source`源码快照，结束后自动做额外随机起点评估。中间快照用于保留模型与查看阶段结果，不含完整回放与优化器状态，不声称可以精确断点续训。

训练采用epsilon-greedy，评估采用纯argmax；两者数据不同，必须分别报告。评估步数上限内未覆盖完成就按实际比例报告，不补齐、不隐藏失败。单seed结果是流程验证；对算法优越性的结论需要多种地图、多个种子和完整对照。

## 下一阶段

若首轮训练未收敛，先用小型单机地图定位观测编码、探索和奖励问题，再调整明确标记为补充设定的超参数；保留原始结果与配置，不以调参后结果冒充论文原设定。模型通过验证后，再加入PDOK二维地图输入。
