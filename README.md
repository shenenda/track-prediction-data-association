# 雷达多目标航迹预测网络（第四章 4.2 节）

本仓库存放雷达多目标跟踪中**多步概率航迹预测网络**（同时预测未来 1~5 步状态均值与保正定误差协方差，统一接入 JPDA 闭环验证）的核心源码、训练/评估脚本及设计文档。

## 核心代码结构

| 文件 | 说明 |
| :--- | :--- |
| `common.py` | 雷达物理参数（$T=1\ \text{s}$，$\sigma_r=20\ \text{m}$，$\sigma_\theta=0.1^\circ$）、无偏转换量测（UCM）与多模式机动轨迹生成 |
| `methods.py` | 航迹状态缓冲、体坐标系特征构建（23 维主特征 + 8 维快特征）、Joseph PDA 更新与 `CV-KF` / `IMM` 基线 |
| `models_v5.py` | 对比模型与主模型库：`LSTM`、`InforMTP-2D`、`GRU-D`、`DualPathGRUNet`（`M5 直接全秩` / `M6 物理加性` / `Phys-Calib` 及去 $P$ 输入/去快路径消融接口）、`PhysMambaCalibNet` 与多目标场景生成器（`S1_compact` / `S1_stress` / `S2` / `S3`） |
| `train_v5.py` | `v5.3` 近似 PDA 闭环递推训练脚本（背景杂波/邻机增强独立随机流隔离、标准/鲁棒多步高斯 NLL 开关与逐轮数值诊断日志） |
| `eval_v5.py` | 统一评估脚本（支持 `val` / `legacy_test` / `final_test` 隔离划分、4 维 NLL 均值与中位数、`NEES2/4`、95% 置信覆盖率、99% 波门覆盖率、跨 $P_d$ 扫描及配对 Bootstrap 95% CI） |
| `jpda.py` | 多目标 JPDA 闭环跟踪器与评价指标（OSPA、目标视角持续漏跟率、重复跟踪帧率、全程身份保持率与编队合并统计） |
| `runner.py` | 单目标开环多步预测与真值关联递推引擎 |
| `plots_v5.py` | 开环预测、跨 $P_d$ 泛化及多目标 JPDA 闭环可视化脚本 |
| `run_v5_3.ps1` | `v5.3` 阶段 1 一键训练与独立验证集评估脚本 |
| `train.py` / `evaluate.py` / `plots.py` / `finetune.py` / `make_tables.py` | 前期版本（v2~v4）归档源码 |
| `网络设计思路/` | 网络架构方案、迭代分析、专家审阅复核记录与最新实验计划 |
| `问题分析/` | 现有方法瓶颈与研究动机提炼 |

## 运行示例

```powershell
# 运行 v5.3 阶段 1 训练与独立验证评估（需 PyTorch CUDA 环境）
.\run_v5_3.ps1
```

> 注：生成的仿真数据集（`.npz`）、训练权重（`.pt`）、评估缓存（`.pkl`）与大图（`figures/`）已通过 `.gitignore` 排除，首次运行训练/评估脚本将按固定随机种子自动生成对应数据。
