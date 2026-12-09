"""错误分析：把人工标注点与算法给出的区域轮廓配对，统计命中、欠分割、过分割(多余轮廓)和漏检。

判定规则（对每个轮廓统计落在其内部的标注点个数 k）：
  k == 1  命中 hit        该轮廓恰好对应一个真实端面
  k >= 2  合并 merge      一个轮廓吞掉了多个端面（欠分割），少数了 k-1 根
  k == 0  多余 extra      轮廓里没有任何标注点（多为一个端面被切碎后的碎片，即过分割）
  点不在任何轮廓内        漏检 missed（点落在分水岭边界或被当作背景）

恒等式：  预测数 = 命中 + 合并轮廓数 + 多余轮廓数
          真值数 = 命中 + 合并轮廓内的点数 + 漏检点数

用法：
  python 代码/error_analysis.py 样图 --points 实验结果/端面标注_李伟东.json --out 错误分析
  python 代码/error_analysis.py 样图 --points 实验结果/端面标注_李伟东.json --out 错误分析 --methods A B C
"""

import argparse
import json
import sys
from pathlib import Path

import cv2 as cv

from wood_count import METHODS, load_image, save_image, segment, write_csv

# 标注真值数 <= DENSE_SPLIT 视为"端面少而大"，否则视为"端面多而小"
DENSE_SPLIT = 50

COLORS = {  # BGR
    "hit": (0, 200, 0),
    "merge": (0, 0, 255),
    "extra": (0, 215, 255),
    "missed": (255, 0, 255),
}


def classify(regions, points):
    """返回 (命中数, 合并轮廓数, 合并轮廓内点数, 多余轮廓数, 漏检点数, 每个轮廓的类别, 漏检点列表)。"""
    covered = set()
    kinds = []
    for contour, *_ in regions:
        inside = [i for i, (x, y) in enumerate(points) if cv.pointPolygonTest(contour, (float(x), float(y)), False) >= 0]
        covered.update(inside)
        kinds.append("hit" if len(inside) == 1 else "merge" if len(inside) >= 2 else "extra")
        kinds[-1] = (kinds[-1], len(inside))
    missed = [points[i] for i in range(len(points)) if i not in covered]
    hit = sum(k[0] == "hit" for k in kinds)
    merges = [k for k in kinds if k[0] == "merge"]
    extra = sum(k[0] == "extra" for k in kinds)
    return hit, len(merges), sum(k[1] for k in merges), extra, missed, kinds


def draw(image, regions, kinds, points, missed, method, counts):
    canvas = image.copy()
    for (contour, *_), (kind, _) in zip(regions, kinds):
        cv.drawContours(canvas, [contour], 0, COLORS[kind], 2)
    for x, y in points:
        cv.circle(canvas, (int(x), int(y)), 4, (255, 255, 255), -1)
        cv.circle(canvas, (int(x), int(y)), 4, (0, 0, 0), 1)
    for x, y in missed:
        cv.circle(canvas, (int(x), int(y)), 11, COLORS["missed"], 3)
    legend = [(f"{method}  truth={counts['truth']} pred={counts['predicted']}", (255, 255, 255)),
              (f"hit {counts['hit']}", COLORS["hit"]),
              (f"merge(under-seg) {counts['merge_regions']} regions / {counts['merge_points']} pts", COLORS["merge"]),
              (f"extra(over-seg) {counts['extra']}", COLORS["extra"]),
              (f"missed {counts['missed']}", COLORS["missed"])]
    height = 34 * len(legend) + 14
    cv.rectangle(canvas, (0, 0), (min(canvas.shape[1], 620), height), (30, 30, 30), -1)
    for row, (text, color) in enumerate(legend):
        cv.putText(canvas, text, (12, 32 + 34 * row), cv.FONT_HERSHEY_SIMPLEX, .8, color, 2)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="原图目录")
    parser.add_argument("--points", type=Path, required=True, help="标注 JSON（人工标注.html 导出的文件）")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", default=["A", "A_filter", "B", "C"], choices=METHODS)
    args = parser.parse_args()
    if not args.input.is_dir() or not args.points.is_file():
        parser.error("原图目录或标注文件不存在")

    annotation = json.loads(args.points.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in annotation["results"]:
        path = args.input / item["image"]
        if not path.is_file():
            print(f"跳过：找不到图像 {path}", file=sys.stderr)
            continue
        image = load_image(path)
        height, width = image.shape[:2]
        points = [(x, y) for x, y in item["points"] if 0 <= x < width and 0 <= y < height]
        if len(points) != len(item["points"]):
            print(f"警告 {item['image']}: {len(item['points']) - len(points)} 个点在图像外，已忽略", file=sys.stderr)
        for method in args.methods:
            regions = segment(image, method)["regions"]
            hit, merge_regions, merge_points, extra, missed, kinds = classify(regions, points)
            counts = dict(image=item["image"], method=method, density="sparse" if len(points) <= DENSE_SPLIT else "dense",
                          truth=len(points), predicted=len(regions), hit=hit, merge_regions=merge_regions,
                          merge_points=merge_points, extra=extra, missed=len(missed))
            counts["abs_error"] = abs(counts["predicted"] - counts["truth"])
            counts["precision"] = round(hit / len(regions), 4) if regions else 0
            counts["recall"] = round(hit / len(points), 4) if points else 0
            p, r = counts["precision"], counts["recall"]
            counts["f1"] = round(2 * p * r / (p + r), 4) if p + r else 0
            rows.append(counts)
            target = args.out / "图像" / item["image"]
            target.mkdir(parents=True, exist_ok=True)
            save_image(target / f"{method}.jpg", draw(image, regions, kinds, points, missed, method, counts))
            print(f"{item['image']:8} {method:9} truth={counts['truth']:4} pred={counts['predicted']:4} "
                  f"hit={hit:4} merge={merge_regions:3}({merge_points:3}pts) extra={extra:4} missed={len(missed):3} f1={counts['f1']:.3f}",
                  flush=True)

    fields = ["image", "method", "density", "truth", "predicted", "abs_error", "hit", "merge_regions", "merge_points",
              "extra", "missed", "precision", "recall", "f1"]
    write_csv(args.out / "error_analysis.csv", fields, rows)

    # 按方法汇总，以及按"端面多少"分组汇总
    def aggregate(group_rows):
        hit = sum(r["hit"] for r in group_rows)
        predicted = sum(r["predicted"] for r in group_rows)
        truth = sum(r["truth"] for r in group_rows)
        precision, recall = hit / predicted if predicted else 0, hit / truth if truth else 0
        return dict(images=len(group_rows), truth=truth, predicted=predicted, hit=hit,
                    merge_regions=sum(r["merge_regions"] for r in group_rows),
                    merge_points=sum(r["merge_points"] for r in group_rows),
                    extra=sum(r["extra"] for r in group_rows), missed=sum(r["missed"] for r in group_rows),
                    mae=round(sum(r["abs_error"] for r in group_rows) / len(group_rows), 3),
                    precision=round(precision, 4), recall=round(recall, 4),
                    f1=round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0)

    summary_fields = ["method", "density", "images", "truth", "predicted", "hit", "merge_regions", "merge_points",
                      "extra", "missed", "mae", "precision", "recall", "f1"]
    summary = []
    for method in args.methods:
        mine = [r for r in rows if r["method"] == method]
        if not mine:
            continue
        summary.append(dict(method=method, density="all", **aggregate(mine)))
        for density in ("sparse", "dense"):
            part = [r for r in mine if r["density"] == density]
            if part:
                summary.append(dict(method=method, density=density, **aggregate(part)))
    write_csv(args.out / "error_summary.csv", summary_fields, summary)
    print(f"\n已写入 {args.out / 'error_analysis.csv'} 和 {args.out / 'error_summary.csv'}")
    print("汇总（precision=命中/预测，recall=命中/真值）：")
    for row in summary:
        print(f"  {row['method']:9} {row['density']:6} imgs={row['images']} hit={row['hit']:4} merge={row['merge_regions']:3} "
              f"extra={row['extra']:4} missed={row['missed']:3} P={row['precision']:.3f} R={row['recall']:.3f} F1={row['f1']:.3f}")


if __name__ == "__main__":
    main()
