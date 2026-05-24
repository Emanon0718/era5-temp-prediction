# ERA5 逐小时气温预测（广州）

基于ERA5再分析数据和随机森林的逐小时2米气温短期预测。

## 数据来源

- ERA5 单层再分析资料（ECMWF）
- 变量：2m_temperature
- 区域：广州（23.25°N, 113.25°E）
- 时间：2026年1月1日 ~ 5月19日，逐小时

## 方法

- 滞后特征：T_lag1, T_lag2, T_lag3（过去3小时温度）
- 模型：随机森林回归（100棵树）
- 评估：时间序列顺序切分（8:2），RMSE

## 结果

- RMSE = 0.91°C
- T_lag1 特征重要性 = 97%

## 环境

- Python 3.9
- pandas, numpy, matplotlib, scikit-learn, cdsapi, xarray, netcdf4

## 使用步骤

1. 创建虚拟环境并安装依赖
2. 注册CDS账号，配置 `.cdsapirc`
3. `python download_era5.py` 下载数据
4. `python temp_predict.py` 训练并评估

详见 `环境搭建说明.md`。
