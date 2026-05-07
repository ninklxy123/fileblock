#!/usr/bin/env python3
"""
S2 GEE tif 清洗脚本
- 26 波段 → 13 波段 (B1-B12 + SCL)
- Float64 → uint16
- 保留原数据,新数据写入 _clean 目录
- 多进程并行,断点续传
- 只处理 S2_zhejiang2025_MM_10m-*.tif,跳过 SAFE 风格异常文件
"""

import os
import re
import sys
import numpy as np
from osgeo import gdal
from pathlib import Path
from multiprocessing import Pool
from tqdm import tqdm
import argparse

gdal.UseExceptions()

# ============== 配置区 ==============
SRC_DIR = "/mnt/ht2-nas2/EO_Pretrain_Data/OpenDataset/GEE-zhejiang/2025_S2"
DST_DIR = "/mnt/ht2-nas2/00-data/00-LXY/2025_S2"

# 文件名匹配:S2_zhejiang2025_MM_10m-NNNNNNNNNN-NNNNNNNNNN.tif
FILENAME_PATTERN = re.compile(
    r"^S2_zhejiang2025_(0[1-9]|1[0-2])_10m-\d{10}-\d{10}\.tif$"
)

# 要保留的波段 (GDAL 是 1-indexed)
# Band 1-12 = B1-B12, Band 15 = SCL
BANDS_TO_KEEP = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15]
BAND_NAMES = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8",
              "B8A", "B9", "B11", "B12", "SCL"]

NUM_WORKERS = 8  # 看 NAS IO,可以试着调到 4 或 16
# ====================================


def filter_valid_tifs(all_tifs):
    """只保留主数据集格式,排除 SAFE 风格 (S2A/S2B/S2C_MSIL2A_*) 等异常文件"""
    valid, excluded = [], []
    for t in all_tifs:
        if FILENAME_PATTERN.match(t.name):
            valid.append(t)
        else:
            excluded.append(t)
    print(f"匹配主数据集格式: {len(valid)} 个")
    print(f"排除 (SAFE 风格 / 异常命名): {len(excluded)} 个")
    if excluded:
        print(f"  排除示例: {excluded[0].name}")
        if len(excluded) > 1:
            print(f"  ... 共 {len(excluded)} 个被排除")
    return valid


def convert_one(src_path: str):
    """转换单个 tif。返回 (文件名, 是否成功, 信息)。"""
    src = Path(src_path)
    dst = Path(DST_DIR) / src.name

    # 断点续传
    if dst.exists() and dst.stat().st_size > 1024:
        return (src.name, True, "skipped")

    try:
        ds = gdal.Open(str(src))
        if ds is None:
            return (src.name, False, "cannot open source")

        # 检查波段数,防止意外
        if ds.RasterCount < max(BANDS_TO_KEEP):
            return (src.name, False, f"only {ds.RasterCount} bands, need {max(BANDS_TO_KEEP)}")

        width, height = ds.RasterXSize, ds.RasterYSize
        geotransform = ds.GetGeoTransform()
        projection = ds.GetProjection()

        driver = gdal.GetDriverByName("GTiff")
        out_ds = driver.Create(
            str(dst),
            width,
            height,
            len(BANDS_TO_KEEP),
            gdal.GDT_UInt16,
            options=[
                "COMPRESS=LZW",
                "TILED=YES",
                "BLOCKXSIZE=256",
                "BLOCKYSIZE=256",
                "BIGTIFF=IF_SAFER",
            ],
        )
        out_ds.SetGeoTransform(geotransform)
        out_ds.SetProjection(projection)

        for new_idx, src_band_idx in enumerate(BANDS_TO_KEEP, start=1):
            band = ds.GetRasterBand(src_band_idx)
            arr = band.ReadAsArray()  # Float64

            # NaN/inf → 0,负值 → 0,>65535 → 65535
            arr = np.nan_to_num(arr, nan=0.0, posinf=65535.0, neginf=0.0)
            arr = np.clip(arr, 0, 65535)
            arr = arr.astype(np.uint16)

            out_band = out_ds.GetRasterBand(new_idx)
            out_band.WriteArray(arr)
            out_band.SetDescription(BAND_NAMES[new_idx - 1])
            out_band.FlushCache()

        out_ds.FlushCache()
        out_ds = None
        ds = None

        if not dst.exists() or dst.stat().st_size < 1024:
            return (src.name, False, "output file empty")

        return (src.name, True, "ok")

    except Exception as e:
        if dst.exists():
            dst.unlink()  # 删半成品
        return (src.name, False, f"error: {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="只列出要处理的文件,不真转换")
    parser.add_argument("--limit", type=int, default=None,
                        help="只处理前 N 个文件 (测试用)")
    parser.add_argument("--workers", type=int, default=NUM_WORKERS,
                        help=f"并行进程数 (默认 {NUM_WORKERS})")
    args = parser.parse_args()

    Path(DST_DIR).mkdir(parents=True, exist_ok=True)

    all_tifs = sorted(Path(SRC_DIR).glob("*.tif"))
    print(f"源目录扫到 {len(all_tifs)} 个 .tif")

    valid_tifs = filter_valid_tifs(all_tifs)

    if args.limit:
        valid_tifs = valid_tifs[: args.limit]
        print(f"--limit: 只处理前 {len(valid_tifs)} 个")

    if args.dry_run:
        print("\nDry run, 前 10 个:")
        for t in valid_tifs[:10]:
            print(f"  {t.name}")
        return

    paths = [str(t) for t in valid_tifs]
    failed = []

    with Pool(args.workers) as pool:
        for name, ok, msg in tqdm(
            pool.imap_unordered(convert_one, paths),
            total=len(paths),
            desc="Converting",
        ):
            if not ok:
                failed.append((name, msg))
                tqdm.write(f"FAIL: {name}: {msg}")

    print(f"\n完成: {len(paths) - len(failed)} 成功, {len(failed)} 失败")
    if failed:
        print("失败列表 (前 20 个):")
        for name, msg in failed[:20]:
            print(f"  {name}: {msg}")


if __name__ == "__main__":
    main()
