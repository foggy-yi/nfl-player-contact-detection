# 离线推理配置

平台：Kaggle Notebook，GPU 启用，Internet 关闭。

比赛输入：nfl-player-contact-detection。
模型输入：submission_bundle.zip 解压后的内容，包含唯一 bundle_manifest.json。
入口：notebooks/09_kaggle_inference.ipynb。
输出：/kaggle/working/submission.csv。

推理流程：测试轨迹特征生成 → 双视角视频与姿态提取 → 模型预测 → PP/PG 阈值 → 原始提交 ID 顺序恢复。

禁止依赖：训练标签、公开测试回合固定编号、训练期间的内存状态、在线下载。

附件包含 Python 3.11/3.12 的 Linux ONNX Runtime 安装包，rtmlib 和 timm 安装包，以及两个冻结编码器的预训练权重。

本地根目录 submission.csv 对应公开测试样例。Kaggle 代码赛正式分数来自隐藏测试重新运行；本地格式通过不等于平台提交通过。

当前部署状态以 outputs/execution_record.json 为准。
