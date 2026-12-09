"""把原始 C++ 程序(opencvSample.exe)给出的计数，与 Python 方法 A 逐张对比，用来证明复现是否忠实。

步骤：
  1. 在 Windows 上运行 opencvSample.exe：按 1 选图，按 2 检测，记下窗口/控制台显示的“最终计数”。
  2. 把 6 个数填进 实验结果/exe对照.csv 的 exe_count 列。
  3. 运行： python 代码/exe_compare.py 样图 --exe 实验结果/exe对照.csv --out 实验结果/exe对照结果
"""

import argparse
import csv
from pathlib import Path

from wood_count import detect, load_image, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="原图目录")
    parser.add_argument("--exe", type=Path, required=True, help="exe对照.csv（image, exe_count）")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.exe.open(encoding="utf-8-sig", newline="") as source:
        entries = list(csv.DictReader(source))
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for entry in entries:
        name, raw = entry["image"].strip(), (entry["exe_count"] or "").strip()
        if not raw:
            print(f"{name}: exe_count 还没填，已跳过")
            continue
        python_count = detect(load_image(args.input / name), "A")[0]
        rows.append(dict(image=name, exe_count=int(raw), python_A=python_count, difference=python_count - int(raw),
                         same="yes" if python_count == int(raw) else "NO"))
        print(f"{name:8} exe={raw:>4}  python A={python_count:>4}  {'一致' if python_count == int(raw) else '不一致 ←'}")
    write_csv(args.out / "exe_vs_A.csv", ["image", "exe_count", "python_A", "difference", "same"], rows)
    same = sum(r["same"] == "yes" for r in rows)
    print(f"\n一致 {same} / {len(rows)} 张。结果已写入 {args.out / 'exe_vs_A.csv'}")


if __name__ == "__main__":
    main()
