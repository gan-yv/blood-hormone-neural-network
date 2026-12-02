# 血液激素神经网络（Blood-Hormone Neural Network）

一个**借鉴血液流动与激素调控机制**设计的深度时序预测模型，用于股票多步收益率预测。本项目是独立仓库，与作者的数据分析作品集分开维护。

## 一句话介绍

把股票过去 30 天的技术指标序列，通过「图注意力（模拟血液流动传播）+ 激素调控模块（模拟全局慢变量调节局部活动）+ 多尺度时序编码」的脑启发架构，预测未来 1~5 天的收益率。

## 任务与数据

- 任务：多变量时间序列 → 多步回归（`TIME_STEP=30` 天窗口，`HORIZON=5` 天收益）。
- 数据：Kaggle 公开数据集「S&P 500 stock data」（`all_stocks_5yr.csv`），本项目以 MSFT 单只股票演示。
- 特征：收益率与滞后项、累计收益、成交量类、SMA/EMA、波动率、RSI、MACD、价格 Z-score、星期/月份时间编码等（约 30 维）。
- 数据下载：https://www.kaggle.com/datasets/camnugent/sandp500

## 模型结构

核心模型为 `BrainInspiredNetV2`，由以下模块组成：

```mermaid
flowchart LR
    A[30 天 × 30 特征] --> B[GraphAttentionLayer 图注意力]
    B --> C[HormoneModule 激素动态调控]
    C --> D[RoPE 旋转位置编码 + 相对偏置]
    D --> E[多尺度膨胀卷积 + 融合 Transformer]
    E --> F[未来 1~5 天收益率]
```

| 模块 | 作用 |
| --- | --- |
| `GraphAttentionLayer` | 把时间序列建模为图上的信息传播，类似血液在血管网络中的流动，捕获序列内部依赖 |
| `HormoneModule` | 用可学习的「激素」隐状态动态调节各通路门控（gate），模拟全局慢变量对局部活动的调控 |
| `RoPEWithRelativeBias` | 旋转位置编码 + 相对位置偏置，保留序列时间顺序信息 |
| `ResidualDilatedConvUp` / `ScaleFusionTransformer` | 多尺度时间特征提取与融合 |
| `FinalMultiScaleTemporalEncoder` | 多尺度时序编码器，输出最终表示 |

## 消融实验设计

为验证各模块贡献，代码中设计了多个消融变体：

- `Full`：完整模型（当前仓库默认运行）
- `NoHormone`：移除激素调控模块
- `NoIndirect`：移除间接注意力路径
- `NoTemporal`：移除多尺度时序编码器
- `SimpleFC`：仅全连接基线

## 结果

`Full` 模型在验证集上的最优结果：

| 指标 | 值 |
| --- | --- |
| best val loss | 0.000174 |
| best epoch | 142 / 200 |
| input_dim | 30 |
| hidden_dim / hormone_dim | 16 / 16 |
| output_dim（预测步数） | 5 |
| 训练设备 | cuda |

完整训练曲线见 `figures/`，训练配置见 `results/training_config_Full.json`，特征与标签相关性见 `results/feature_label_correlation.csv`（RSI、MACD、Price_SMA_Ratio 与未来收益呈负相关，体现均值回归特征）。

## 目录结构

```text
.
├── train.py                          # 数据预处理 + 模型定义 + 训练主流程
├── results/
│   ├── all_training_results.json
│   ├── training_config_Full.json
│   └── feature_label_correlation.csv
├── figures/                          # 训练曲线、模型对比、特征相关性热力图
├── requirements.txt
└── README.md
```

## 运行方式

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 1. 下载 Kaggle 数据集 all_stocks_5yr.csv，放到 data/ 目录
# 2. 运行训练（默认 GPU，无 GPU 会自动回落到 CPU）
python train.py
```

说明：`train.py` 已把原脚本中的绝对路径改为项目内相对路径（`data/all_stocks_5yr.csv` 与 `data/processed/`），运行前请先准备数据。

## 相关仓库

- [data-analysis-portfolio](https://github.com/gan-yv/data-analysis-portfolio)：作者的数据分析作品集，覆盖 A/B 实验、SQL、机器学习、BI 看板、Excel 与大数据生态。
