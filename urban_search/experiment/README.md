# 城市建筑遮挡DQN：病害密度10%-20%

本实验按用户确认，以原高速DQN实际完成的4,362,984条环境transition为总训练预算，从头训练；不是按回合数固定，也不是原计划的1,000万步。

## 场景与病害数量

沿用城市数据包的48×48、20米/格路网、建筑碰撞、二维视线遮挡、两个出生点、11×11视野及噪声。可生成病害的道路格有683个；每场景接受69至136个二值病害格，即10.102%-19.912%。

原生成器保持不变：病害数仍来自round(Normal(100,30))，仅拒绝数量落在区间外的场景种子，不裁剪数量。接受的种子逐字节复现原病害布局与先验。新工作数据位于../datasets/urban_density10_20_20261101；输入原包保持原状。

训练在线生成新场景，按相同数量规则筛选并排除与验证/测试完全相同的布局。固定train示例10,000、validation=120、test=1,000均已重新生成并跨集合去重。三个集合仍共享这一张城市底图。

## 学习方法

使用原高速DQN的CustomDQN及LocalGlobalSoftmaxScalingPolicy，五动作：西、东、北、南、LAND；在线Q网络参数2,544,805。局部3×11×11、全局3×32×32、电量标量。

12并行环境；学习率3e-5、Adam AMSGrad、gamma=.95、tau=.005、target_update_interval=1、回放50,000、batch=128、预热25,000条transition、train_freq=12、gradient_steps=128。预热后softmax温度.1、epsilon=0，seed=1234。正式参数与历史高速settings.json自动逐字段核对。

奖励直接复用：每个新真阳性200/N，有效移动-.5、无效移动-1，未正常结束而耗尽预算额外-150；LAND可在允许区直接结束，未加入返航约束。

每约10,000条transition，对固定120个验证场景按随机softmax策略验证，按平均奖励保存best_model。每场景reset(seed=1234+i)，验证隔离训练的Python/NumPy/Torch随机状态。选模完成后在固定1,000个test场景执行一次贪心评估。

目标步数可被12整除，但不被完整144条采集块整除；回调在4,362,984条环境步精确停止，最后未满采集块不再触发一个新的优化块。连续从头训练不复刻历史高速实验中断后额外的25,000步回放预热；实际梯度更新量据实保存。

## 启动与检查

在工作区通过已有WSL Python执行experiment/checks.py；再用run.py --smoke做514步CUDA短训练。514步可验证精确预算停止、并行环境、真实梯度、有限loss和保存重载。短测试只验证接口与更新，不作效果结论。

正式启动器为launch.py，创建单独监督进程，拒绝已有job或输出目录，避免重复训练。运行名为urban_land_density10_20_seed1234_20261101，输出在../runs，日志与进程信息在../jobs。

状态文件status.json及progress.jsonl含实际步数、目标、梯度更新次数、loss、近期奖励/发现率和病害格数范围。env_*.monitor.csv保存逐回合数据。结束后生成test_summary.json与test_episodes.json。

## 恢复材料

每约50,000步交替保存recovery_0和recovery_1模型/优化器与经验回放，并写recovery.json指向最近完整一组；checkpoint.zip额外提供直接模型入口。结束时保存last_model.zip及last_replay.pkl，异常时保存interrupted文件。环境中途回合及各进程RNG状态未捕获，所以这些文件用于恢复训练状态，不宣称逐步完全等价续训。

地理数据来源为© OpenStreetMap contributors，ODbL；建筑为二维不透明栅格抽象，病害和感知误差为模拟。
