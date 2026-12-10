# Player Contact Detection

NFL 球员接触检测课程项目，基于 [NFL Player Contact Detection](https://www.kaggle.com/competitions/nfl-player-contact-detection) 数据集。

任务包括球员间接触（PP）与球员非足部接地（PG）。模型融合球员轨迹、RTMO 二维姿态和 DINOv2 空间视觉特征，通过身份对齐的对象槽与关系槽预测指定时刻的接触状态。

## 方法

```text
轨迹 + 姿态 + 头盔几何 → 对象查询
对象查询 + 双视角空间 token → 对象槽 → 双视角融合与时间编码 → 球员表示
球员表示 + 双视角空间 token → 关系槽
球员表示 + PP 相对特征 → PP 查询
球员表示 → PG 查询
PP / PG 查询 + 关系槽 → 接触得分
```

- 轨迹：31 维单人特征与 20 维 PP 相对特征。
- 姿态：RTMO-s 提取 COCO 17 个二维关节点，第三维为置信度；通过头部位置与头盔身份框进行一对一匹配。
- 视觉：冻结 DINOv2-S/14，保留 8×8 空间 token，特征维度为 384。
- 对象表示：最多 22 个球员槽与 4 个背景槽，使用槽注意力和 GRU 更新。
- 关系表示：32 个关系槽，隐层维度为 128；PP 与 PG 使用独立预测头。
- 时间窗口：中心前后各 10 步，采样率 10 Hz，共 21 步。

实现借鉴 UNO 的对象中心表示，使用比赛提供的球员身份进行关系寻址；动态三元组端点预测与场景图匹配训练分支未纳入当前实现。

## 数据处理

1. 检查原始文件、字段、唯一键、标签分布和轨迹连续性。
2. 按比赛 `game_key` 分组划分，固定第 0 折验证；同场比赛不跨训练集和验证集。
3. 统一 UTC 时间，按各视频实测 FPS 换算零起始解码索引；头盔表采用一基帧编号。
4. 回合内按 NFL ID 升序建立固定球员槽。ID 仅用于寻址，地面不占球员槽。
5. 生成轨迹特征、身份匹配姿态和空间视觉缓存，分别保存轨迹、视频、头盔及姿态有效性 mask。
6. 标准化参数仅从训练折拟合；训练和验证均保留全部 PP/PG 候选。

位置单位为码；轨迹字段 `distance` 表示单步移动距离，球员间距离由位置另行计算。角度采用正余弦表示。居中差分使用同回合前后观测，适用于离线整段视频推理。未确认的 `Endzone2` 记录单独保留。

## 实验结果

固定划分包含 192 个训练回合和 48 个验证回合。完成 16 轮训练，选择第 11 轮权重，再以 0.001 间隔联合细化 PP/PG 阈值。

| 验证指标 | 数值 |
| --- | ---: |
| 合并 MCC | 0.730814 |
| PP MCC | 0.748181 |
| PG MCC | 0.650127 |
| PP 阈值 | 0.925 |
| PG 阈值 | 0.246 |

以上为模型选择验证成绩，验证集同时用于选择轮次和阈值。公开测试回合来自训练数据，仅用于流程与格式检查。本地提交文件共 49,588 行，Kaggle 隐藏测试尚未运行或提交。

详细记录：[RESULTS.md](RESULTS.md)。

## 项目结构

```text
notebooks/               数据查看、预处理、训练、评估与推理
src/pcd/                 特征、Dataset、模型、训练、阈值细化代码
src/check_results.py     本地产物验收
dataset/                 原始比赛文件（本地）
weights/                 预训练权重（本地）
outputs/                 缓存、检查点、验证预测与图表（本地）
download_weights.py      预训练权重下载
run_pipeline.py          缓存、训练、预测与打包入口
package_submission.py    Kaggle 离线推理包生成
RESULTS.md               实验结果
DEPLOYMENT.md            离线推理配置
```

数据集、虚拟环境、缓存、权重、提交文件和离线安装包通过 `.gitignore` 排除。数据从比赛页面单独下载，放置于 `dataset/`。预训练权重由 `download_weights.py` 获取，来源及 SHA256 保存于本地 `weights/assets.json`。

## 环境

已运行环境：Python 3.12.3、PyTorch 2.11.0+cu126、torchvision 0.26.0+cu126、ONNX Runtime GPU 1.20.2、rtmlib 0.0.16、timm 1.0.28。GPU 为 NVIDIA GeForce GTX 1650 Ti，显存 4 GB。

Notebook 内核为 `Player Contact Detection (GPU)`。接触模型使用 GPU 训练，RTMO 与 DINOv2 权重冻结。

当前 Notebook 与顶层脚本保留本地路径配置。迁移目录时需调整 Notebook 的 `PROJECT`、脚本的 `root` 及解释器检查；`src/pcd/config.py` 支持 `PCD_ROOT` 和 `PCD_DATA` 环境变量。

## 运行顺序

| Notebook | 内容 |
| --- | --- |
| `00_environment_check` | 解释器、PyTorch、CUDA 与 GPU 运算检查 |
| `01_data_overview` | 文件、字段、标签、轨迹与视频样例 |
| `02_split_and_alignment` | 比赛分组划分、球员槽位与时间对齐 |
| `03_tracking_features` | 轨迹特征、标签缓存与训练折标准化 |
| `04_pose_visual_probe` | 小规模姿态匹配和视觉提取 |
| `05_visual_cache` | 全量训练与测试视觉缓存 |
| `06_dataset_model_check` | 真实批次、梯度、置换与缺失输入检查 |
| `07_train_validate` | 训练、验证与最佳检查点选择 |
| `08_predict_submission` | 最终阈值细化、测试预测与格式检查 |
| `09_kaggle_inference` | Kaggle 隐藏测试离线推理入口 |
| `10_results` | MCC、混淆矩阵、PR 曲线与回合统计 |

本地 Notebook 00—08、10 已执行并保留输出；09 为目标平台入口。原始数据、预训练权重、划分和轨迹缓存就绪后，`run_pipeline.py` 串行执行剩余缓存、检查、训练、预测及打包。完整回合的缓存通过 `complete.json` 跳过，训练状态通过检查点恢复。

## Kaggle 推理

离线入口为 `notebooks/09_kaggle_inference.ipynb`，模型附件为本地生成的 `submission_bundle.zip`。推理输入包含官方测试视频、轨迹、头盔框、视频元数据与待预测 ID。输出文件为 `/kaggle/working/submission.csv`。

推理使用保存的权重、训练折标准化参数和验证阈值。部署配置见 [DEPLOYMENT.md](DEPLOYMENT.md)。

## 参考实现

- [UNO](https://github.com/Fsoft-AIC/UNO)
- [RTMO / MMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmo)
- [rtmlib](https://github.com/Tau-J/rtmlib)
- [DINOv2](https://github.com/facebookresearch/dinov2)
- [timm](https://github.com/huggingface/pytorch-image-models)
