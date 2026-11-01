# 高速公路表格Q-learning基线

入口为qlearning.py。保留原48×48、20米/格高速路网、369道路格、640格道路加缓冲活动区和4个入口，不加入新增城市障碍或禁飞区。

直接调用原CorridorEnv、RewardSpace和病害/先验生成器。五动作保持西、东、北、南、LAND；有效移动-0.5、无效移动-1、新真阳性+200/N、未正常结束而耗尽电量额外-150；gamma=0.95。未更改原DQN代码、权重或数据划分。

## 算法与离散状态

采用真正的查表式一步Q-learning：

    target = reward                         # terminated=True
    target = reward + gamma * max(Q[next])   # 非终止
    Q[state, action] += alpha * (target - Q[state, action])

默认alpha=0.1；每条环境transition更新一次；训练epsilon从1线性降至0.05，在80%预算处降完。Q表初值0；训练中最大Q值并列时随机选；贪心评估并列时取编码最小动作。没有动作掩码或路径补全。

编码只读取与DQN相同的公开观测：local_map、global_map、flying_time，不读取真值图、目标总数、累计奖励或未来信息。编码是有损聚合，不等同于DQN完整图像状态：

| 特征 | 类别数 |
|---|---:|
| 四方向相邻格可通行位掩码 | 16 |
| 剩余先验最强方向（8方向/无剩余） | 9 |
| 该方向先验距离档 | 4 |
| 剩余先验占原先验强度的比例档 | 5 |
| 局部已发现位置密度档 | 4 |
| 剩余电量档 | 6 |

共69,120个离散状态，5个动作。剩余先验特征取max(global_prior-global_found,0)，方向得分按1/(1+距离)加权；这只是状态特征，不是校准后验概率、不强制朝该方向移动。细节和阈值保存在源码及每次运行settings.json。

## 训练、选模与测试

默认先做500,000条transition的单种子初步实验；训练病害场景在线生成。每50,000步对固定120个validation场景做贪心验证，按平均奖励选最佳Q表。选模后固定，在既有1,000个test场景上按原索引与reset(seed=1234+i)测试一次；另外复评先前10病害格场景。

历史DQN实际训练4,362,984条transition，验证采用随机softmax；当前Q-learning默认预算更小、状态压缩和探索方式也不同。因此comparison.json明确记录差异，不把初步对比解释为同训练预算下的单因素算法优劣。可用--steps 4362984 --eval-every 50000运行与DQN实际采样量相同的进一步实验。

## 运行

在工作区PowerShell执行（使用已有WSL Python，无需安装新环境）：

```powershell
# 算法与环境契约检查
wsl -d Ubuntu-24.04 -- /home/gollie/.venvs/qwen3-trip-chain/bin/python -u highway_search/experiment/test_qlearning.py

# 1024步短流程检查，固定4个验证/8个测试场景
wsl -d Ubuntu-24.04 -- /home/gollie/.venvs/qwen3-trip-chain/bin/python -u highway_search/experiment/qlearning.py --smoke --output highway_search/runs/qlearning_smoke_NEW

# 50万步初步实验；默认验证120、测试1000
wsl -d Ubuntu-24.04 -- /home/gollie/.venvs/qwen3-trip-chain/bin/python -u highway_search/experiment/qlearning.py --output highway_search/runs/qlearning_highway_NEW
```

每次使用新输出目录；已有目录会拒绝覆盖。输出包含settings、来源快照、训练回合CSV、progress/validation日志、最佳与最后Q表、测试汇总和全路线、比较JSON、稀疏场景结果。状态文件记录完成或失败；中断Q表可供评估，但当前未提供环境/RNG完全连续的断点恢复入口。
