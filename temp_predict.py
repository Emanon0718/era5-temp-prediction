# -*- coding: utf-8 -*-
"""
随机森林气温预测 —— 完整机器学习入门示例
大气科学专业适用：使用 ERA5 真实再分析数据，从加载到模型评估的全流程
"""

# =============================================================================
# 第1部分：导入库
# =============================================================================
import sys
import io
# 强制 stdout 使用 UTF-8 编码，避免 Windows 控制台 GBK 编码报错
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import os
import glob
import numpy as np                          # 数学计算
import pandas as pd                         # 数据处理，DataFrame 格式
import matplotlib
matplotlib.use("Agg")                       # 非交互式后端，不需要弹窗即可保存图片
import matplotlib.pyplot as plt             # 画图
from sklearn.ensemble import RandomForestRegressor   # 随机森林回归模型
from sklearn.metrics import mean_squared_error       # 计算均方误差（MSE）

# ---- 配置中文字体 ----
# 如果 SimHei 字体不可用，请将下面路径改成你电脑上的中文字体路径
import matplotlib.font_manager as fm
_simhei_path = "C:/Windows/Fonts/simhei.ttf"
try:
    fm.fontManager.addfont(_simhei_path)
    plt.rcParams["font.sans-serif"] = ["SimHei"]
    plt.rcParams["font.family"] = "sans-serif"
except Exception:
    # 如果 SimHei 不可用，尝试 Microsoft YaHei 或其他后备字体
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans SC"]
plt.rcParams["axes.unicode_minus"] = False   # 防止负号显示为方块

# =============================================================================
# 第2部分：加载 ERA5 真实观测数据
# =============================================================================
# 自动查找当前目录下以 "era5_guangzhou_" 开头、以 ".csv" 结尾的文件
csv_files = glob.glob("era5_guangzhou_*.csv")

if len(csv_files) == 0:
    print("=" * 60)
    print("错误：找不到 ERA5 数据文件！")
    print("请先运行 download_era5.py 下载数据，")
    print("或确保 era5_guangzhou_<年份>.csv 文件在当前目录下。")
    print("=" * 60)
    sys.exit(1)

# 如果有多个年份的 CSV，选第一个（通常是年份最晚的）
csv_file = sorted(csv_files)[-1]
print("=" * 60)
print(f"【加载 ERA5 数据】{csv_file}")

# 读取 CSV：两列 —— time（时间戳）和 temperature（2米气温，°C）
df = pd.read_csv(csv_file, parse_dates=["time"])
print(f"数据量：{len(df)} 条（约 {len(df)//24} 天的逐小时数据）")
print(f"时间范围：{df['time'].min()} ~ {df['time'].max()}")
print(f"气温范围：{df['temperature'].min():.1f}°C ~ {df['temperature'].max():.1f}°C")
print(f"缺失值数量：{df['temperature'].isna().sum()}")

# 如果还有缺失值，前向填充（用前一小时的值填充）
if df["temperature"].isna().sum() > 0:
    df["temperature"].fillna(method="ffill", inplace=True)
    print("已用前向填充处理缺失值")

# ---- 简单可视化：看原始气温序列 ----
fig0, ax0 = plt.subplots(figsize=(14, 4))
ax0.plot(df["time"], df["temperature"], linewidth=0.5, color="steelblue", alpha=0.8)
ax0.set_xlabel("时间", fontsize=12)
ax0.set_ylabel("气温 (°C)", fontsize=12)
ax0.set_title("广州 ERA5 逐小时 2m 气温", fontsize=14, fontweight="bold")
ax0.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("era5_raw_series.png", dpi=150, bbox_inches="tight")
print("【图片已保存】→ era5_raw_series.png（原始气温序列）")

# 打印前 10 行看看数据长什么样
print("\n数据预览（前 10 行）：")
print(df.head(10).to_string(index=False))
print("...")
print(df.tail(5).to_string(index=False))

# =============================================================================
# 第3部分：构造过去3小时的滞后特征（lag features）
# =============================================================================
# 核心思路：用过去 3 个小时的气温来预测当前小时的气温。
# 如果 1 小时前很冷，那现在大概率也冷 —— 这就是"滞后"的含义。
# shift(1) 把整列往下移 1 行，于是第 i 行的 lag1 存的是第 i-1 行的温度。

df["T_lag1"] = df["temperature"].shift(1)   # 1 小时前的温度
df["T_lag2"] = df["temperature"].shift(2)   # 2 小时前的温度
df["T_lag3"] = df["temperature"].shift(3)   # 3 小时前的温度

# 前 3 行因为数据不够（shift 后变 NaN），直接丢弃
df.dropna(inplace=True)
print("\n" + "=" * 60)
print("【滞后特征构造完成】")
print(f"丢弃前 3 行 NaN 后，剩余 {len(df)} 条数据")
print(df[["time", "temperature", "T_lag1", "T_lag2", "T_lag3"]].head(10).to_string(index=False))

# ---- 拆分特征矩阵 X 和目标向量 y ----
feature_cols = ["T_lag1", "T_lag2", "T_lag3"]   # 3 个特征
X = df[feature_cols].values                       # 特征矩阵，形状 (n_samples, 3)
y = df["temperature"].values                      # 目标向量：当前时刻的真实温度

# =============================================================================
# 第4部分：按时间顺序切分训练集和测试集（80% / 20%）
# =============================================================================
# 时间序列数据绝对不能随机打乱！必须保持先后顺序。
# 原因：如果用未来的数据训练模型去预测过去，就等于"作弊"。

split_idx = int(len(df) * 0.8)          # 前 80% 的索引位置
X_train, X_test = X[:split_idx], X[split_idx:]   # 特征切分
y_train, y_test = y[:split_idx], y[split_idx:]   # 目标切分

print("\n" + "=" * 60)
print("【数据切分】")
print(f"训练集大小：{len(X_train)} 条（{len(X_train)/24:.0f} 天）")
print(f"测试集大小：{len(X_test)} 条（{len(X_test)/24:.0f} 天）")

# =============================================================================
# 第5部分：训练随机森林回归模型
# =============================================================================
# 随机森林 = 很多棵决策树投票取平均。不容易过拟合，对新手友好。
# n_estimators=100：建 100 棵树
# random_state=42：固定随机种子，保证每次训练结果一致

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)             # 用训练数据"学习"规律
print("\n" + "=" * 60)
print("【模型训练完成】")

# ---- 打印特征重要性 ----
# 特征重要性反映每个特征对预测的贡献程度。值越大越重要。
# 预期 T_lag1（1小时前温度）最重要，因为时间越近关联越强。
importances = model.feature_importances_
print("\n【特征重要性】")
for name, imp in zip(feature_cols, importances):
    print(f"  {name}：{imp:.4f}  ({imp*100:.1f}%)")

# =============================================================================
# 第6部分：在测试集上预测并计算 RMSE
# =============================================================================
y_pred = model.predict(X_test)          # 模型对测试集进行预测

# RMSE（均方根误差）是最常用的回归评价指标。
# 它衡量预测值和真实值之间的平均差距，单位与气温一致（°C）。
# 越小越好。0 表示完美预测。
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("\n" + "=" * 60)
print("【模型评估】")
print(f"测试集 MSE  = {mse:.4f}  °C²")
print(f"测试集 RMSE = {rmse:.4f}  °C")
print(f"解释：平均而言，预测值与真实值相差约 {rmse:.2f}°C")

# =============================================================================
# 第7部分：可视化（1）—— 折线图：真实值 vs 预测值
# =============================================================================
# 取测试集前 200 个数据点画图，避免一屏塞进上千个点看不清楚。

# 提取测试集时间列（已和 X_test 对齐）
test_time = df["time"].iloc[split_idx:]   # 测试集对应的时间
N = 200  # 只画前 200 个点

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(test_time[:N], y_test[:N], "o-", color="royalblue", markersize=3,
        linewidth=1.2, label="真实值")
ax.plot(test_time[:N], y_pred[:N], "s--", color="crimson", markersize=3,
        linewidth=1.2, label="预测值")
ax.set_xlabel("时间", fontsize=12)
ax.set_ylabel("气温 (°C)", fontsize=12)
ax.set_title(f"随机森林气温预测：真实值 vs 预测值（测试集前 {N} 小时）\nRMSE = {rmse:.3f} °C",
             fontsize=14, fontweight="bold")
ax.legend(fontsize=11, loc="upper right")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("prediction_comparison.png", dpi=150, bbox_inches="tight")
print("\n" + "=" * 60)
print("【图片已保存】→ prediction_comparison.png")

# =============================================================================
# 第8部分：可视化（2）—— 散点图：所有测试集点 + y=x 参考线
# =============================================================================
# 散点图能直观判断模型有没有系统性偏差：
# 如果点在 y=x 线上下均匀分布，说明模型没有明显偏差。
# 如果高温区（或低温区）普遍偏离，说明有系统性偏差需要关注。

fig2, ax2 = plt.subplots(figsize=(6, 6))
ax2.scatter(y_test, y_pred, alpha=0.4, s=10, c="steelblue", edgecolors="none")
# 画 y=x 完美预测参考线
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
ax2.plot([min_val, max_val], [min_val, max_val], "--", color="gray", linewidth=1.5,
         label="y = x（完美预测）")
ax2.set_xlabel("真实气温 (°C)", fontsize=12)
ax2.set_ylabel("预测气温 (°C)", fontsize=12)
ax2.set_title(f"散点图：真实值 vs 预测值（全部 {len(y_test)} 个测试点）\nRMSE = {rmse:.3f} °C",
              fontsize=13, fontweight="bold")
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("prediction_scatter.png", dpi=150, bbox_inches="tight")
print("【图片已保存】→ prediction_scatter.png")

# 注意：如果在本地有图形界面的电脑上运行，想要弹窗看图，
# 可以把上面 matplotlib.use("Agg") 那一行注释掉，然后取消下面这行的注释：
# plt.show()

print("\n" + "=" * 60)
print("【全部完成！】")
print("生成文件：era5_raw_series.png （原始 ERA5 气温序列）")
print("          prediction_comparison.png（预测对比折线图）")
print("          prediction_scatter.png  （预测对比散点图）")
print("=" * 60)
