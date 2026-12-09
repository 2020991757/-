"""参数敏感性实验：一次只改一个参数，其余保持原值，看各方法的误差(MAE)怎么变。

扫描的参数（括号内为原代码取值）：
  coef  种子阈值系数  (0.8)      —— 对 A 无效（原代码的阈值被覆盖），曲线应是一条水平线
  block 自适应阈值邻域 (21)
  c     自适应阈值常数 (4)
  ksize 形态学核大小   (5)

用法：
  python 代码/sensitivity.py 样图 --truth 实验结果/人工计数.csv --out 敏感性
需要画图时请先安装： python -m pip install matplotlib
"""

import argparse
import statistics
from pathlib import Path

import cv2 as cv

from wood_count import SUFFIXES, detect, load_image, read_truth, write_csv

SWEEPS = {
    "coef": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    "block": [11, 21, 31, 41],
    "c": [2, 4, 6, 8],
    "ksize": [3, 5, 7],
}
DEFAULTS = {"coef": 0.8, "block": 21, "c": 4, "ksize": 5}
LABELS = {"coef": "seed threshold coefficient", "block": "adaptive block size",
          "c": "adaptive constant C", "ksize": "morphology kernel size"}


def plot(rows, methods, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("未安装 matplotlib，跳过画图（python -m pip install matplotlib）")
        return
    figure, axes = plt.subplots(1, len(SWEEPS), figsize=(4.2 * len(SWEEPS), 3.8))
    for axis, parameter in zip(axes, SWEEPS):
        for method in methods:
            points = sorted((r["value"], r["mae"]) for r in rows
                            if r["parameter"] == parameter and r["method"] == method and r["mae"] is not None)
            axis.plot([p[0] for p in points], [p[1] for p in points], marker="o", label=method)
        axis.axvline(DEFAULTS[parameter], color="gray", linestyle=":", linewidth=1)
        axis.set_xlabel(LABELS[parameter])
        axis.set_ylabel("MAE (logs)")
        axis.grid(alpha=.3)
    axes[0].legend()
    figure.suptitle("Parameter sensitivity (dotted line = original value)")
    figure.tight_layout()
    figure.savefig(out / "sensitivity.png", dpi=150)
    print(f"已保存 {out / 'sensitivity.png'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="原图目录")
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", default=["A", "A_filter", "B", "C"])
    args = parser.parse_args()
    truth = read_truth(args.truth)
    if not truth:
        parser.error("没有 status=confirmed 的真值，请先填写人工计数.csv")
    images = {p.name: load_image(p) for p in sorted(args.input.iterdir())
              if p.is_file() and p.suffix.lower() in SUFFIXES and p.name in truth}
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for parameter, values in SWEEPS.items():
        for value in values:
            params = {**DEFAULTS, parameter: value}
            for method in args.methods:
                errors, relative = [], []
                for name, image in images.items():
                    try:
                        count = detect(image, method, **params)[0]
                    except cv.error:
                        continue
                    errors.append(abs(count - truth[name]))
                    relative.append(100 * errors[-1] / truth[name])
                ok = len(errors) == len(images)
                rows.append(dict(parameter=parameter, value=value, method=method, images=len(errors),
                                 mae=round(statistics.mean(errors), 3) if ok else None,
                                 mean_relative_error_pct=round(statistics.mean(relative), 2) if ok else None,
                                 is_original_value=value == DEFAULTS[parameter]))
                print(f"{parameter:6}={value:<5} {method:9} MAE={rows[-1]['mae']}", flush=True)
    write_csv(args.out / "sensitivity.csv",
              ["parameter", "value", "method", "images", "mae", "mean_relative_error_pct", "is_original_value"], rows)
    plot(rows, args.methods, args.out)


if __name__ == "__main__":
    main()
