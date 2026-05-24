# -*- coding: utf-8 -*-
"""
下载 ERA5 逐小时 2m 气温数据 —— 广州
通过 Copernicus CDS API 下载 NetCDF，提取单点并转为 CSV
"""

import sys
import io
import os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import cdsapi                          # CDS API 客户端
import xarray as xr                    # 读取 NetCDF 气象数据
import numpy as np
import pandas as pd

# =============================================================================
# 参数配置
# =============================================================================
# 广州坐标：北纬 23.13°，东经 113.26°
LAT = 23.13
LON = 113.26

# 要下载的年份列表（按优先级排序：先试 2026，失败则用 2025）
# ERA5 通常有 2-3 个月的发布延迟
YEARS_TO_TRY = [2026, 2025]

# 输出文件名模板
OUTPUT_TEMPLATE = "era5_guangzhou_{year}.csv"

# ERA5 单层再分析数据集名称
DATASET = "reanalysis-era5-single-levels"

# =============================================================================
# 辅助函数
# =============================================================================
def build_request(year):
    """
    构造 CDS API 请求参数字典。
    ERA5 单层数据每小时一个文件，按月份循环请求。
    广州区域：用一个小矩形框住广州（ERA5 网格 0.25°，取最邻近格点）。
    CDS area 格式：[北, 西, 南, 东]
    """
    return {
        "product_type": "reanalysis",               # 再分析产品（不是 ensemble）
        "format": "netcdf",                          # NetCDF 格式
        "variable": "2m_temperature",                # 2 米气温（单位：开尔文 K）
        "year": str(year),
        "month": [f"{m:02d}" for m in range(1, 13)],  # 所有 12 个月
        "day": [f"{d:02d}" for d in range(1, 32)],    # 每月所有日期（API 自动忽略无效日）
        "time": [f"{h:02d}:00" for h in range(24)],    # 每天 24 小时
        "area": [LAT + 0.5, LON - 0.5, LAT - 0.5, LON + 0.5],  # 约 1°×1° 小矩形
    }


def download_era5(year, output_path):
    """
    从 CDS 下载 ERA5 数据，保存为 NetCDF 临时文件。
    返回下载的临时文件路径，失败返回 None。
    """
    temp_nc = f"_era5_temp_{year}.nc"

    print(f"正在请求 CDS 服务器下载 {year} 年 ERA5 数据...")
    print(f"  区域：广州附近 ({LAT-0.5}~{LAT+0.5}°N, {LON-0.5}~{LON+0.5}°E)")
    print(f"  变量：2m_temperature（2米气温）")
    print("  提示：CDS 有排队机制，可能需要等待几分钟...")

    try:
        client = cdsapi.Client()
        request = build_request(year)
        client.retrieve(DATASET, request, temp_nc)
        print(f"  √ 下载成功 → {temp_nc}")
        return temp_nc
    except Exception as e:
        print(f"  × 下载失败：{e}")
        return None


def netcdf_to_csv(nc_path, output_csv):
    """
    读取 ERA5 NetCDF 文件，提取最邻近广州的格点，
    将 2m 温度从开尔文转换为摄氏度，保存为 CSV。
    """
    print(f"\n正在处理 NetCDF 文件：{nc_path}")

    # 用 xarray 打开 NetCDF
    ds = xr.open_dataset(nc_path)

    # ERA5 经度变量可能叫 "longitude" 或 "lon"
    lon_var = "longitude" if "longitude" in ds.coords else "lon"
    lat_var = "latitude" if "latitude" in ds.coords else "lat"

    # 找到离广州最近的格点索引
    # xarray 的 sel 支持 nearest 方法，直接取最近值
    t2m = ds["t2m"].sel({lon_var: LON, lat_var: LAT}, method="nearest")

    # 获取实际匹配的经纬度（告知用户偏差）
    actual_lat = t2m[lat_var].values
    actual_lon = t2m[lon_var].values
    print(f"  目标坐标：({LAT:.2f}°N, {LON:.2f}°E)")
    print(f"  最邻近格点：({actual_lat:.2f}°N, {actual_lon:.2f}°E)")

    # 提取时间和温度值
    time_vals = t2m["valid_time"].values      # 时间数组 (numpy datetime64)
    temp_k = t2m.values                        # 温度 (开尔文)

    # 检查是否有 NaN
    nan_count = np.isnan(temp_k).sum()
    if nan_count > 0:
        print(f"  警告：发现 {nan_count} 个缺失值，将丢弃")

    # 开尔文 → 摄氏度
    temp_c = temp_k - 273.15

    # 构建 DataFrame
    df = pd.DataFrame({
        "time": pd.to_datetime(time_vals),
        "temperature": temp_c
    })

    # 丢弃缺失值
    df.dropna(inplace=True)

    # 保存 CSV
    df.to_csv(output_csv, index=False, encoding="utf-8")
    print(f"  √ 已保存 CSV：{output_csv}")
    print(f"    数据量：{len(df)} 条（约 {len(df)/24:.0f} 天）")
    print(f"    时间范围：{df['time'].min()} ~ {df['time'].max()}")
    print(f"    气温范围：{df['temperature'].min():.1f}°C ~ {df['temperature'].max():.1f}°C")

    # 关闭数据集
    ds.close()

    # 删除临时 NetCDF 文件（节省空间）
    os.remove(nc_path)
    print(f"  已删除临时文件：{nc_path}")


# =============================================================================
# 主流程：逐个年份尝试下载
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("ERA5 广州逐小时 2m 气温下载工具")
    print("=" * 60)

    success = False

    for year in YEARS_TO_TRY:
        output_csv = OUTPUT_TEMPLATE.format(year=year)

        # 检查 CSV 是否已存在
        if os.path.exists(output_csv):
            print(f"\n{output_csv} 已存在，跳过下载。")
            success = True
            break

        # 尝试下载
        nc_path = download_era5(year, output_csv)
        if nc_path is None:
            print(f"\n{year} 年数据下载失败，尝试下一年份...")
            continue

        # 转换 NetCDF → CSV
        try:
            netcdf_to_csv(nc_path, output_csv)
            success = True
            break
        except Exception as e:
            print(f"  × 处理失败：{e}")
            if os.path.exists(nc_path):
                os.remove(nc_path)
            continue

    if success:
        print("\n" + "=" * 60)
        print("√ 数据准备完成！可以运行 temp_predict.py 了")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("× 所有年份均下载失败。")
        print("  请检查：")
        print("  1. CDS 账号是否注册并验证邮箱")
        print("  2. C:\\Users\\Administrator\\.cdsapirc 是否存在且内容正确")
        print("  3. 网络是否能访问 https://cds.climate.copernicus.eu/")
        print("=" * 60)
        sys.exit(1)
