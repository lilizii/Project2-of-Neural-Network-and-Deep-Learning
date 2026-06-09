# Project2-of-Neural-Network-and-Deep-Learning

## 项目结构

```
├── models/
│   ├── vgg.py              # 所有模型定义 (VGG-A, 残差, WRN, DenseNet, GDPNet 等)
│   └── __init__.py         # 模型导出
├── data/
│   ├── loaders.py          # CIFAR-10 数据加载与增强
│   └── __init__.py
├── utils/
│   ├── trainer.py          # 训练循环、评估函数、随机种子
│   ├── nn.py               # 权重初始化
│   ├── losses.py           # Focal Loss 等
│   └── __init__.py
├── task1_train.py          # Task 1 单次训练脚本
├── run_task1_experiments.py # Task 1 消融实验批量运行
├── VGG_Loss_Landscape.py   # Task 2 BN LossLandscape分析
├── run_model_comparison.py # 模型架构对比
├── replot_loss_landscape.py # 从 .npy 数据重绘（不重新训练）
├── plot_pareto.py          # 生成参数量 vs 准确率散点图
└── outputs/                # 所有输出（训练日志、模型、图表）
```

## 环境依赖

- Python 3.8+
- PyTorch 2.0+
- torchvision
- numpy, matplotlib, tqdm

## 使用说明

### 1. Task 1 消融实验（组件探索）

**批量运行所有消融实验（在残差基线上）：**

```bash
python run_task1_experiments.py --epochs 100
```

只运行部分实验（如只测不同通道数）：

```bash
python run_task1_experiments.py --only c96,leaky_relu
```

输出保存在 `outputs/task1_runs/` 。

---

### 2. 模型架构对比

**运行所有架构：**

```bash
python run_model_comparison.py --epochs 200
```

**只运行指定模型：**

```bash
# 指定模型
python run_model_comparison.py --models cifar_convnet,wrn,residual --epochs 50
```

**可选模型：**

| 模型名 | 说明 |
|---|---|
| `cifar_convnet` | 紧凑 CNN (~1.2M) |
| `inception_lite` | Inception 风格 (~0.6M) |
| `residual` | 残差网络基线 (~10M) |
| `residual_se` | 残差 + SE (~10M) |
| `cifar_resnet18` | CIFAR 适配 ResNet-18 (~11M) |
| `cifar_googlenet` | CIFAR 适配 GoogLeNet (~5.6M) |
| `wrn` | WideResNet-28-5 + SE (~9.6M) |

**常用参数：**

```bash
python run_model_comparison.py \
    --models wrn,residual,cifar_convnet \
    --epochs 100 \
    --lr 0.001 \
    --batch-size 128 \
    --data-root ./data \
    --device cuda
```

输出保存在 `outputs/model_comparison_runs/` 和 `outputs/model_comparison.csv`。

---

### 3. Task 2 批量归一化Loss Landscape分析

**完整训练 + 绘图：**

```bash
python VGG_Loss_Landscape.py --epochs 20 --landscape-lrs 0.001,0.0005,0.0001,0.003
```

**只绘图（不重新训练，读已有 .npy 数据）：**

```bash
python replot_loss_landscape.py --step-interval 50 --lrs 0.001,0.0005,0.0001
```

输出保存在 `outputs/task2_bn/` 或自定义输出目录。

生成的图表：

| 文件 | 内容 |
|---|---|
| `loss_landscape_bn_vs_no_bn.png` | loss包络 |
| `gradient_predictiveness_bn_vs_no_bn.png` | 梯度可预测性 |
| `beta_smoothness_bn_vs_no_bn.png` | β-平滑度 |
| `combined_landscape_dashboard.png` | 三合一综合图 |
| `per_lr_validation_curves.png` | 各 LR 的验证曲线 |
| `per_lr_results.csv` | 各 LR 的测试结果 |

---

### 4. 辅助工具

**生成参数量 vs 准确率散点图：**

```bash
python plot_pareto.py
```

---

## 自定义模型

在 `models/vgg.py` 末尾添加新模型类，然后在 `run_model_comparison.py` 的 `build_model()` 函数中注册即可。
