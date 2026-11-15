"""在本地核对配对并导出仅含模型输入的 NPZ。"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from openpyxl import load_workbook


def read_sheet(path, group_col, first_peak, name_col):
    # 代谢峰位于固定列区间，用第 1 行的峰 ID 验证边界。
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = list(book["+临床信息"].values)
    finally:
        book.close()
    if rows[4][group_col] != "组别":
        raise ValueError("组别列与当前工作簿结构不符")
    if not all(isinstance(x, (int, float)) for x in rows[0][first_peak:]):
        raise ValueError("峰 ID 与当前工作簿结构不符")
    names = [f"{j + 1}:{rows[3][j] or rows[0][j]}"
             for j in range(first_peak, len(rows[0]))]
    samples = {}
    for row in rows[5:]:
        if row[group_col] not in (0, 1) or row[4] is None:
            continue
        key = str(row[4]).strip()
        if key in samples:
            raise ValueError("发现重复住院号，需要先核对样本")
        group = "pdr" if row[group_col] == 1 else "non_dm"
        peaks = [x if isinstance(x, (int, float)) else np.nan for x in row[first_peak:]]
        samples[key] = (str(row[name_col] or "").strip(), group, peaks)
    return samples, names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    vh, vh_features = read_sheet(args.data_dir / "玻璃体原始数据.xlsx", 6, 30, 5)
    pl, pl_features = read_sheet(args.data_dir / "血液代谢组学原始数据.xlsx", 7, 35, 6)
    # 以住院号交集配对，并复核校对姓名与组别。标识符仅在本地内存中使用。
    common = vh.keys() & pl.keys()
    pairs = [key for key in sorted(common) if vh[key][0] and vh[key][:2] == pl[key][:2]]
    stages = [vh[key][1] for key in pairs]
    print(f"vitreous={len(vh)}, plasma={len(pl)}, id_overlap={len(common)}, "
          f"verified={dict(Counter(stages))}, conflicting={len(common) - len(pairs)}")
    if set(stages) != {"non_dm", "pdr"}:
        raise ValueError("配对后缺少端点组")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        vitreous=np.array([vh[key][2] for key in pairs], dtype=np.float32),
        plasma=np.array([pl[key][2] for key in pairs], dtype=np.float32),
        stage=stages, vitreous_features=vh_features, plasma_features=pl_features,
    )


if __name__ == "__main__":
    main()
