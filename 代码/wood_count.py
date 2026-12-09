"""Reproduce and compare the reference wood-counting pipeline."""

import argparse
import csv
import statistics
import sys
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np


METHODS = ("A", "A_filter", "B", "C", "B_no_morph")
SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def load_image(path):
    image = cv.imdecode(np.fromfile(path, dtype=np.uint8), cv.IMREAD_COLOR) if path.stat().st_size else None
    if image is None:
        raise ValueError("无法解码图像")
    return image


def save_image(path, image):
    ok, data = cv.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"无法编码 {path}")
    data.tofile(path)


def make_kernel(ksize=5):
    return cv.getStructuringElement(cv.MORPH_RECT, (ksize, ksize))


def preprocess(image, block=21, c=4, ksize=5, mode="adaptive"):
    """mode: adaptive=原始做法; otsu=全局Otsu; hsv=自适应二值化再与原代码里未使用的HSV颜色筛选相与"""
    kernel = make_kernel(ksize)
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    blur = cv.GaussianBlur(gray, (5, 5), 0)
    if mode == "otsu":
        _, binary = cv.threshold(blur, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    else:
        binary = cv.adaptiveThreshold(blur, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, block, c)
        if mode == "hsv":
            hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
            binary = cv.bitwise_and(binary, cv.inRange(hsv, (10, 20, 40), (35, 255, 255)))
    closed = cv.morphologyEx(binary, cv.MORPH_CLOSE, kernel)
    cleaned = cv.morphologyEx(closed, cv.MORPH_OPEN, kernel)
    return gray, blur, binary, cleaned


def get_regions(markers, labels, filtered):
    regions = []
    for label in range(2, labels + 1):
        mask = cv.compare(markers, label, cv.CMP_EQ)
        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        if contours:
            contour = contours[0]
            x, y, width, height = cv.boundingRect(contour)
            regions.append((contour, cv.contourArea(contour), x, y, width, height))
    if not filtered or not regions:
        return regions
    areas = sorted(region[1] for region in regions)
    q1, q3 = areas[len(areas) // 4], areas[len(areas) * 3 // 4]
    iqr = q3 - q1
    lower, upper = max(5, q1 - 1.5 * iqr), q3 + 1.5 * iqr
    return [
        region for region in regions
        if lower <= region[1] <= upper and max(region[4:]) / min(region[4:]) < 8
    ]


def segment(image, method, block=21, c=4, ksize=5, coef=0.8, mode="adaptive"):
    """完整分割流程，返回各阶段图像、分水岭标记和区域列表（供 detect 和 error_analysis 共用）。"""
    kernel = make_kernel(ksize)
    gray, blur, binary, cleaned = preprocess(image, block, c, ksize, mode)
    mask = binary if method == "B_no_morph" else cleaned
    background = cv.dilate(mask, kernel, iterations=1)
    distance = cv.distanceTransform(mask, cv.DIST_L2, 5)
    distance = cv.normalize(distance, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U)
    otsu, otsu_binary = cv.threshold(distance, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    # A / A_filter 保留原代码行为：阈值是在已二值化的图上再切，系数 coef 实际无效
    source = otsu_binary if method in ("A", "A_filter") else distance
    seed_threshold = round(otsu * coef)
    _, foreground = cv.threshold(source, seed_threshold, 255, cv.THRESH_BINARY)
    unknown = cv.subtract(background, foreground)
    labels, markers = cv.connectedComponents(foreground)
    markers += 1
    markers[unknown != 0] = 0
    cv.watershed(image, markers)
    # A_filter / C 启用面积(IQR)与长宽比过滤；A / B 不过滤（原代码的 if 后有分号，过滤不生效）
    regions = get_regions(markers, labels, filtered=method in ("A_filter", "C"))
    return dict(gray=gray, blur=blur, binary=binary, morph=cleaned, mask_used=mask, distance=distance,
                seeds=foreground, markers=markers, labels=labels, regions=regions,
                seed_threshold=seed_threshold)


def detect(image, method, **params):
    result = segment(image, method, **params)
    regions, markers = result["regions"], result["markers"]
    marked = image.copy()
    for number, (contour, _, x, y, width, height) in enumerate(regions, 1):
        cv.drawContours(marked, [contour], 0, (0, 255, 0), 2)
        m = cv.moments(contour)
        center = (int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])) if m["m00"] else (x + width // 2, y + height // 2)
        cv.putText(marked, str(number), center, cv.FONT_HERSHEY_SIMPLEX, .62, (0, 0, 255), 2)
    marked[markers == 0] = (255, 0, 0)
    cv.putText(marked, f"Total: {len(regions)}", (20, 50), cv.FONT_HERSHEY_SIMPLEX, 1.5, (255, 0, 0), 3)
    stages = {
        "gray": result["gray"], "blur": result["blur"], "binary": result["binary"], "morph": result["morph"],
        "mask_used": result["mask_used"], "distance": result["distance"], "seeds": result["seeds"],
        "boundaries": np.uint8(markers == -1) * 255, "counted": marked,
    }
    return len(regions), stages, result["labels"] - 1, result["seed_threshold"]


def read_truth(path):
    if path is None:
        return {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        truth = {}
        for row in csv.DictReader(source):
            if row["status"] == "confirmed":
                count = int(row["truth"])
                if count < 0 or row["image"] in truth:
                    raise ValueError(f"真值无效或重复: {row['image']}")
                truth[row["image"]] = count
        return truth


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="A single image or a directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--method", choices=("all", *METHODS), default="all")
    parser.add_argument("--truth", type=Path)
    parser.add_argument("--show", action="store_true", help="Show the numbered result for a single image")
    args = parser.parse_args()
    if args.show and (args.input.is_dir() or args.method == "all"):
        parser.error("--show requires a single image and one method")
    if not args.input.exists():
        parser.error(f"输入不存在: {args.input}")
    try:
        truth = read_truth(args.truth)
    except (OSError, ValueError, KeyError) as error:
        parser.error(f"真值表读取失败: {error}")
    paths = sorted(
        (p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES),
        key=lambda p: p.name.casefold(),
    ) if args.input.is_dir() else [args.input]
    if not paths:
        parser.error("目录中没有受支持的图像")
    args.out.mkdir(parents=True, exist_ok=True)
    rows, failures = [], []
    methods = METHODS if args.method == "all" else (args.method,)
    for path in paths:
        try:
            image = load_image(path)
        except (ValueError, OSError, cv.error) as error:
            failures.append({"image": path.name, "error": str(error)})
            print(f"{path.name}: {error}", file=sys.stderr)
            continue
        for method in methods:
            start = perf_counter()
            try:
                count, stages, seeds, threshold = detect(image, method)
            except (ValueError, cv.error) as error:
                failures.append({"image": path.name, "error": f"{method}: {error}"})
                print(f"{path.name} / {method}: {error}", file=sys.stderr)
                continue
            duration = (perf_counter() - start) * 1000
            destination = args.out / "图像" / path.name / method
            destination.mkdir(parents=True, exist_ok=True)
            for stage, data in stages.items():
                suffix = ".jpg" if stage == "counted" else ".png"
                save_image(destination / f"{stage}{suffix}", data)
            actual = truth.get(path.name)
            absolute = abs(count - actual) if actual is not None else None
            rows.append(dict(image=path.name, method=method, truth=actual, predicted=count,
                             abs_error=absolute, relative_error_pct=(round(100 * absolute / actual, 4) if actual else None),
                             time_ms=round(duration, 2), seeds=seeds, seed_threshold=threshold))
            print(f"{path.name}  {method:10}  count={count:4}  seeds={seeds:4}  {duration:.1f} ms", flush=True)
            if args.show:
                view = stages["counted"]
                scale = min(1, 1150 / view.shape[1], 720 / view.shape[0])
                if scale < 1:
                    view = cv.resize(view, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
                cv.imshow("Wood count - press any key to close", view)
                cv.waitKey()
                cv.destroyAllWindows()
    write_csv(args.out / "metrics.csv",
              ["image", "method", "truth", "predicted", "abs_error", "relative_error_pct", "time_ms", "seeds", "seed_threshold"], rows)
    summary = []
    for method in methods:
        group = [row for row in rows if row["method"] == method]
        verified = [row for row in group if row["truth"] is not None]
        relative = [row["relative_error_pct"] for row in verified if row["relative_error_pct"] is not None]
        summary.append(dict(method=method, n_images=len(group), n_confirmed=len(verified),
                            mae=round(statistics.mean(row["abs_error"] for row in verified), 4) if verified else None,
                            mean_relative_error_pct=round(statistics.mean(relative), 4) if relative else None,
                            n_relative=len(relative),
                            exact_images=sum(row["abs_error"] == 0 for row in verified) if verified else None,
                            median_time_ms=round(statistics.median(row["time_ms"] for row in group), 2) if group else None))
    write_csv(args.out / "summary.csv",
              ["method", "n_images", "n_confirmed", "mae", "mean_relative_error_pct", "n_relative", "exact_images", "median_time_ms"], summary)
    write_csv(args.out / "failures.csv", ["image", "error"], failures)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
