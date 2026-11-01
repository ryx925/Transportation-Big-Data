# OSM 高速公路病害搜索：论文接口训练数据

本包根据 van Essen 等（2025）论文正文第2节，以及作者公开实现整理。真实道路来自先前选定的鹿特丹 Kleinpolderplein（A13/A20）OpenStreetMap 子集；病害及先验均为模拟数据。

固定规格：48×48网格，每格20×20米，整体960×960米。这里的目标表示“一个20米网格内存在待发现的病害区域”，不是一个精细裂缝实例。每格最多一个目标，以保持作者的二值状态编码。

## 直接训练

本机已在原任务目录的 `work/train_runtime` 建立独立Python 3.12 CPU环境，不改系统Python。
在本文件所在目录执行：

```powershell
# 短训练：512步，检查环境、回放、梯度和保存/重载。
.\run_training.ps1 -Smoke

# 正式训练：作者配置，默认12个进程、10,000,000环境步。
.\run_training.ps1
```

正式训练可能耗时较长；本次交付只做短训练验证，不宣称模型已经收敛。短训练修改了预热步数、回放容量、batch及更新频率，详细设置在train.py中，不能当作论文训练结果。
本次已实际完成512环境步、120次梯度更新；7项检查和Windows双进程环境启动检查通过。原作者四动作Q网络参数量核对为2,544,548，五动作版本为2,544,805。归档不包含短训练权重，避免将接口测试模型误当作已训练模型。

迁移到其他机器时先创建Python 3.12环境，安装合适的PyTorch CPU/CUDA版本及requirements.txt，然后在包目录运行：

```text
python train.py --smoke
python train.py --device auto
python train.py --stop-mode all_objects
```

`land`模式是5动作，允许主动停止，对应论文实验4的学习停止思路；`all_objects`是4动作，以发现所有目标或预算耗尽结束，对应实验1—3。train.py读取作者原始DQN配置，使用原始CustomDQN和SoftmaxScalingPolicy，并使用固定120场景按平均回报选最佳权重。
作者CustomDQN重载时需要显式传入环境：`CustomDQN.load(path, env=env)`；不要省略env。训练脚本已处理此要求。

## 文件与数据量

| 文件 | 内容 |
|---|---|
| data/train.npz | 10,000个可重现训练场景 |
| data/validation.npz | 120个验证场景 |
| data/test.npz | 1,000个测试场景，未用于短训练评分或选模型 |
| data/road_fraction.npy | 48×48道路覆盖比例，仅供场景生成及诊断 |
| data/example_objects_rc.txt | 作者SimWorld.from_file支持的空格分隔行列坐标示例 |
| data/example_transitions_256.npz | 实际环境产生的256条(s,a,r,s',done)示例 |
| data/manifest.json | 场景种子、计数统计和去重记录 |
| highway_env.py | 可直接传给DQN的无渲染Gymnasium环境 |
| preprocess.py | 确定性生成与重处理脚本 |
| configs/author_*.yaml | 原作者停止条件环境和DQN配置，保留原文参数 |
| vendor/ | 所需作者核心代码及MIT许可、来源哈希 |
| geography/ | 真实道路中心线、估计路面、GPKG与原始OSM快照 |
| reports/ | 参数对照、验证记录、输入预览 |

这是强化学习在线环境数据，不是监督学习的固定输入/标签对。正式训练默认每次reset在线随机生成新布局，从训练种子族取样；目标与粗先验可重复生成，局部观测中的检测误差随环境运行动态采样。train.npz也可通过`HighwaySearchEnv(online=False)`作为有限场景集使用。

## 数组格式

每个场景文件包含：

- object_maps：`[N,48,48] bool`，环境私有目标真值。
- prior_maps：`[N,48,48] uint8`，作者4×4均值池化并最近邻展开的先验。
- prior_coarse：`[N,12,12] uint8`，上述先验的粗网格存储形式。
- scenario_seed：`[N] uint64`，独立种子族。
- n_objects、n_patches：目标数与高斯簇数。

行0是北侧，列0是西侧；空间坐标转换及范围见geography/metadata.json。road_fraction只是道路面与网格交叠面积比例，不能当作病害先验。

## 与论文及作者实现对齐的预处理

1. 不沿用上一版的病害数量通道；重新生成不重复的二值目标格。目标数按N(100,30)取整、至少1；簇数按N(3,2)取整、至少1。高斯协方差使用作者strong设置。
2. 任务适配：高斯中心选在道路格上，概率按真实道路覆盖比例加权，并限制目标只能落在道路相交格。为防浮点下溢设置极小概率下限。这一道路约束不是原论文的农田分布。
3. 先验直接调用作者SimWorld的处理：位置误差0.5格、漏检比例0.20、每格误报概率0.001；生成0/255地图，4×4平均池化、截断为uint8，再最近邻展开到48×48。不是块求和，也不是最大值归一化。
4. 局部检测直接使用作者create_observation：位置误差0.2格、漏检比例0.05、每格误报概率0.0001；每次新的有效位置产生观测，同一位置的观测缓存行为也保留。
5. 两种观测均以无人机为中心：
   - local_map：`uint8 [3,11,11]`，通道依次为检测、边界/禁飞、已发现目标。
   - global_map：`uint8 [3,32,32]`，通道依次为先验、边界/禁飞、已发现目标。
   - flying_time：`uint8 [1]`，剩余预算/初始预算×255。
6. 全局地图先居中填充为95×95，再使用作者skimage.block_reduce的3×3均值池化；边缘补齐后得到ceil(95/3)=32，因此实际代码输入是32×32，不是31×31。局部从居中地图裁出11×11。
7. 通道存储在0—255范围。网络对图像地图按作者/SB3流程归一化；不要在预处理时再额外归一化。预算标量按作者原始实现处理。
8. 采用作者Drone、StateSpace、RewardSpace、StoppingCriteria与DQN策略。道路掩膜不添加为新网络通道，也不把路外区域自动设成禁飞区，保持输入维度一致。
9. 随机起点保留作者配置中的两个3×3起降区中心；动作顺序为西0、东1、北2、南3、停止4。

## 参数差异与复现边界

论文Table 1中检测FP/FN及先验FP/FN的标注存在不一致；本包使用作者`stopping_criteria/env_config_land.yaml`和`env_config_all_objects.yaml`的明确配置。论文Table 3的moderate位置误差与该默认配置也不同，不混用。详见reports/paper_alignment.json。

作者奖励配置开启normalize_objects，因此每个新发现真目标的实际奖励为`1×200/N`，而非对每个场景固定为1；有效移动-0.5、撞边界-1、耗尽预算且任务未完成时追加-150，误检奖励0。这里不把论文简写替代为另一套奖励。

保持20米格意味着移动步长20米；11格视野对应220×220米，是抽象探测模型，不代表真实相机能在该范围识别细裂缝。预算75、每步0.2沿用原作者数值，未做真实续航标定。

上下层道路的OSM layer/bridge/tunnel标签保留在地理文件，但当前二维掩膜合并投影，不模拟桥梁或车辆遮挡。路面边界由OSM中心线与车道宽度估计，不是实测道路面。没有真实病害或真实检测器精度。

## 划分与信息隔离

训练、验证、测试属于同一地理区域，只按病害场景划分；不能据此宣称跨地区泛化。三个集合使用不同种子族，固定集合之间的完全重复目标地图已重采样排除。在线训练也拒绝与固定验证/测试完全相同的目标地图。

object_maps只提供给仿真环境及评分。策略观测中不包含完整真值、未发现目标数量、簇中心或道路生成概率。粗先验通过真值加噪模拟，属于论文仿真实验设定，不是现实中免费取得的历史记录。

只有一个区域时增加场景数并不能替代增加地理区域；120和1000分别沿用论文验证与评估规模，训练固定集10,000是本包的工程选择。正式训练按原论文采用在线生成，非复用一个固定布局。

## 重新生成与检查

```text
python preprocess.py
python export_examples.py
python -m unittest discover -s tests -v
```

预处理会重写data下的生成文件；不改geography中的原始地图。短训练报告在reports/smoke_training_report.json，测试记录在reports/tests.txt。原作者无渲染核心不依赖图像数据；本包仅将渲染、rasterio及KML导入改为可选，具体修改与未修改文件哈希见vendor/AUTHOR_SOURCE.json。

## 来源

- 用户提供的正式论文：`1-s2.0-S0168169925007574-main.pdf`，14页。
- 论文DOI：https://doi.org/10.1016/j.compag.2025.110651
- 作者代码：https://github.com/WUR-ABE/rl_drone_object_search （MIT）
- © OpenStreetMap contributors；道路及其派生数据库依ODbL：https://www.openstreetmap.org/copyright

本包是保持论文状态/先验/观测/训练接口的高速路场景适配，不是原农田数据的逐数值复现，也不包含已收敛模型。
