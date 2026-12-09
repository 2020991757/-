"""预处理对比实验：比较三种"提取亮端面"的方式对最终计数误差的影响。

  adaptive  自适应高斯阈值（原代码做法，邻域21、常数4）
  otsu      全局 Otsu 阈值（对照：不考虑局部光照）
  hsv       自适应阈值 与 HSV 颜色筛选相与（原代码算出了 HSV 掩膜但从未使用，这里把它用上）

三种方式之后都做同样的闭运算+开运算，再走同一套距离变换+分水岭流程。

用法：
  python 代码/preprocess_compare.py 样图 --truth 实验结果/人工计数.csv --out 预处理对比
"""

import argparse
import statistics
from pathlib import Path

import cv2 as cv
import numpy as np

from wood_count import SUFFIXES, detect, load_image, preprocess, read_truth, save_image, write_csv

MODES = ("adaptive", "otsu", "hsv")
TILE_HEIGHT = 240


def tile(image, caption):
    if image.ndim == 2:
        image = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
    scale = TILE_HEIGHT / image.shape[0]
    image = cv.resize(image, (max(1, round(image.shape[1] * scale)), TILE_HEIGHT), interpolation=cv.INTER_AREA)
    cv.rectangle(image, (0, 0), (image.shape[1], 26), (30, 30, 30), -1)
    cv.putText(image, caption, (6, 19), cv.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", default=["A", "B"])
    args = parser.parse_args()
    truth = read_truth(args.truth)
    paths = [p for p in sorted(args.input.iterdir()) if p.is_file() and p.suffix.lower() in SUFFIXES and p.name in truth]
    if not paths:
        parser.error("没有可用的图像（需要 status=confirmed 的真值）")
    args.out.mkdir(parents=True, exist_ok=True)

    rows, panels = [], []
    for path in paths:
        image = load_image(path)
        tiles = [tile(image, path.name)]
        for mode in MODES:
            _, _, binary, cleaned = preprocess(image, mode=mode)
            tiles.append(tile(cleaned, f"{mode} + morph"))
            for method in args.methods:
                count = detect(image, method, mode=mode)[0]
                rows.append(dict(image=path.name, mode=mode, method=method, truth=truth[path.name],
                                 predicted=count, abs_error=abs(count - truth[path.name])))
                print(f"{path.name:8} {mode:9} {method}  truth={truth[path.name]:4} pred={count:4}", flush=True)
        panels.append(np.hstack(tiles))
    width = max(p.shape[1] for p in panels)
    panels = [cv.copyMakeBorder(p, 0, 4, 0, width - p.shape[1], cv.BORDER_CONSTANT, value=(255, 255, 255)) for p in panels]
    save_image(args.out / "preprocess_compare.jpg", np.vstack(panels))
    write_csv(args.out / "preprocess_compare.csv", ["image", "mode", "method", "truth", "predicted", "abs_error"], rows)

    summary = []
    for mode in MODES:
        for method in args.methods:
            part = [r for r in rows if r["mode"] == mode and r["method"] == method]
            summary.append(dict(mode=mode, method=method, images=len(part),
                                mae=round(statistics.mean(r["abs_error"] for r in part), 3),
                                mean_relative_error_pct=round(statistics.mean(100 * r["abs_error"] / r["truth"] for r in part), 2),
                                exact=sum(r["abs_error"] == 0 for r in part)))
    write_csv(args.out / "preprocess_summary.csv", ["mode", "method", "images", "mae", "mean_relative_error_pct", "exact"], summary)
    print("\n预处理方式  方法   MAE    平均相对误差%  精确张数")
    for r in summary:
        print(f"{r['mode']:10} {r['method']:5} {r['mae']:7} {r['mean_relative_error_pct']:10} {r['exact']:8}")


if __name__ == "__main__":
    main()
