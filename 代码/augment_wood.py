"""Generate count-preserving derivatives and measure paired prediction changes."""

import argparse
import hashlib
import statistics
from pathlib import Path

import cv2 as cv
import numpy as np

from wood_count import SUFFIXES, detect, load_image, read_truth, save_image, write_csv


SEED = 20261207
METHODS = ("A", "A_filter", "B", "C")
VARIANTS = {
    "gamma_bright": ("提亮", "gamma=0.72"),
    "gamma_dark": ("压暗", "gamma=1.45"),
    "clahe": ("局部对比度增强", "Lab L; clipLimit=2.0; tileGrid=8x8"),
    "low_contrast": ("降低对比度", "y=0.65*x+44.8"),
    "gaussian_blur": ("高斯模糊", "kernel=9x9; sigma=2.2"),
    "gaussian_noise": ("高斯噪声", "sigma=9; mean=0; shared across BGR channels"),
    "flip_horizontal": ("水平翻转", "flipCode=1"),
    "rotate_180": ("旋转180度", "rotateCode=ROTATE_180"),
    "downscale_50": ("降低分辨率", "resize 0.5x; INTER_AREA"),
    "jpeg_q20": ("JPEG压缩", "quality=20"),
    "rotate_90": ("顺时针旋转90度", "rotateCode=ROTATE_90_CLOCKWISE"),
}


def gamma(image, exponent):
    ramp = np.arange(256, dtype=np.float64) / 255
    return cv.LUT(image, np.rint(255 * ramp**exponent).astype(np.uint8))


def transform(image, name, source_seed):
    if name == "gamma_bright":
        return gamma(image, 0.72)
    if name == "gamma_dark":
        return gamma(image, 1.45)
    if name == "clahe":
        lab = cv.cvtColor(image, cv.COLOR_BGR2LAB)
        lab[:, :, 0] = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
        return cv.cvtColor(lab, cv.COLOR_LAB2BGR)
    if name == "low_contrast":
        return cv.convertScaleAbs(image, alpha=0.65, beta=44.8)
    if name == "gaussian_blur":
        return cv.GaussianBlur(image, (9, 9), sigmaX=2.2)
    if name == "gaussian_noise":
        random = np.random.default_rng(source_seed)
        noise = random.normal(0, 9, image.shape[:2]).astype(np.float32)
        return np.clip(np.rint(image.astype(np.float32) + noise[:, :, None]), 0, 255).astype(np.uint8)
    if name == "flip_horizontal":
        return cv.flip(image, 1)
    if name == "rotate_180":
        return cv.rotate(image, cv.ROTATE_180)
    if name == "downscale_50":
        return cv.resize(image, None, fx=.5, fy=.5, interpolation=cv.INTER_AREA)
    if name == "jpeg_q20":
        ok, data = cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, 20])
        return cv.imdecode(data, cv.IMREAD_COLOR)
    if name == "rotate_90":
        return cv.rotate(image, cv.ROTATE_90_CLOCKWISE)
    raise ValueError(f"Unknown variant: {name}")


def summarize(rows):
    for method in METHODS:
        method_rows = [r for r in rows if r["method"] == method]
        for variant in ("all", *VARIANTS):
            subset = method_rows if variant == "all" else [r for r in method_rows if r["variant"] == variant]
            shifts = [r["absolute_shift"] for r in subset]
            yield dict(method=method, variant=variant, pairs=len(shifts),
                       sources=len({r["source"] for r in subset}), unchanged=shifts.count(0),
                       mean_absolute_shift=round(statistics.mean(shifts), 3), max_absolute_shift=max(shifts))


def accuracy_summary(rows):
    for method in METHODS:
        for variant in ("original", *VARIANTS):
            subset = [r for r in rows if r["method"] == method and r["variant"] == variant]
            if not subset:
                continue
            errors = [r["abs_error"] for r in subset]
            yield dict(method=method, variant=variant, images=len(subset),
                       mae=round(statistics.mean(errors), 3),
                       mean_relative_error_pct=round(statistics.mean(100 * r["abs_error"] / r["truth"] for r in subset), 2),
                       exact=errors.count(0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Directory of original images")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--truth", type=Path, help="人工计数.csv；提供后，增强图沿用原图真值，额外输出准确率(MAE)")
    args = parser.parse_args()
    truth = read_truth(args.truth) if args.truth else {}
    if not args.input.is_dir():
        parser.error(f"输入目录不存在: {args.input}")
    paths = sorted(p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES)
    if not paths:
        parser.error("输入目录中没有可支持的图像")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest, results, accuracy = [], [], []
    for path in paths:
        source = load_image(path)
        original_counts = {method: detect(source, method)[0] for method in METHODS}
        actual = truth.get(path.name)
        if actual:
            accuracy += [dict(source=path.name, variant="original", method=m, truth=actual, predicted=c,
                              abs_error=abs(c - actual)) for m, c in original_counts.items()]
        source_seed = SEED + int.from_bytes(hashlib.sha256(path.name.encode()).digest()[:4], "big")
        group = args.out / "派生样图" / path.name
        group.mkdir(parents=True, exist_ok=True)
        for variant, (label, parameters) in VARIANTS.items():
            image = transform(source, variant, source_seed)
            output = group / f"{variant}.png"
            save_image(output, image)
            manifest.append(dict(source=path.name, variant=variant, label=label, parameters=parameters,
                                 noise_seed=source_seed if variant == "gaussian_noise" else "",
                                 width=image.shape[1], height=image.shape[0],
                                 output=output.relative_to(args.out).as_posix(),
                                 sha256=hashlib.sha256(output.read_bytes()).hexdigest()))
            for method in METHODS:
                count, _, seeds, _ = detect(image, method)
                base = original_counts[method]
                results.append(dict(source=path.name, variant=variant, method=method, original_predicted=base,
                                    augmented_predicted=count, signed_shift=count-base,
                                    absolute_shift=abs(count-base), seeds=seeds))
                if actual:
                    accuracy.append(dict(source=path.name, variant=variant, method=method, truth=actual,
                                         predicted=count, abs_error=abs(count - actual)))
        print(f"{path.name}  variants={len(VARIANTS)}  methods={len(METHODS)}", flush=True)
    write_csv(args.out / "augmentation_manifest.csv",
              ["source", "variant", "label", "parameters", "noise_seed", "width", "height", "output", "sha256"], manifest)
    write_csv(args.out / "paired_results.csv",
              ["source", "variant", "method", "original_predicted", "augmented_predicted", "signed_shift", "absolute_shift", "seeds"], results)
    write_csv(args.out / "paired_summary.csv",
              ["method", "variant", "pairs", "sources", "unchanged", "mean_absolute_shift", "max_absolute_shift"],
              summarize(results))
    if accuracy:
        write_csv(args.out / "accuracy_results.csv",
                  ["source", "variant", "method", "truth", "predicted", "abs_error"], accuracy)
        write_csv(args.out / "accuracy_summary.csv",
                  ["method", "variant", "images", "mae", "mean_relative_error_pct", "exact"], accuracy_summary(accuracy))
        print("已写入 accuracy_results.csv 和 accuracy_summary.csv")


if __name__ == "__main__":
    main()
