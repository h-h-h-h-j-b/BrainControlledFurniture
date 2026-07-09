from pathlib import Path
import numpy as np


DATA_ROOT = Path(r"D:\研究生\2026世界机器人大赛\P300\MetaBCI\BrainControlledFurniture\data")
SUBJECT = "brainstorming"

subject_dir = DATA_ROOT / SUBJECT

pages = ["Main", "AC", "Phone", "TV"]

for page in pages:
    page_dir = subject_dir / page

    print("\n" + "=" * 80)
    print(f"PAGE: {page}")
    print(f"DIR : {page_dir}")

    if not page_dir.exists():
        print("[ERROR] 页面文件夹不存在")
        continue

    files = sorted(page_dir.glob("*.npy"))

    # 和训练代码保持一致，排除 stim 调试文件
    files = [
        f for f in files
        if "stim" not in f.name.lower()
        and "speller_block" in f.name.lower()
        and "test" not in f.name.lower()

    ]

    if not files:
        print("[ERROR] 没有找到 *P300_Speller_Block*.npy 文件")
        all_npy = sorted(page_dir.glob("*.npy"))
        print("当前 npy 文件：")
        for f in all_npy:
            print("  ", f.name)
        continue

    for file_path in files:
        print("\nFILE:", file_path.name)

        data = np.load(file_path)

        if data.ndim != 2:
            print("[ERROR] 数据不是二维：", data.shape)
            continue

        if data.shape[0] == 33:
            stim = data[-1, :]
        elif data.shape[1] == 33:
            stim = data[:, -1]
        else:
            print("[ERROR] 数据 shape 不是 33 × samples 或 samples × 33:", data.shape)
            continue

        stim = stim.astype(int)
        nonzero = stim[stim > 0]

        if len(nonzero) == 0:
            print("[ERROR] stim 通道没有任何非零 trigger")
            continue

        codes, counts = np.unique(nonzero, return_counts=True)
        code_count = dict(zip(codes.astype(int), counts.astype(int)))

        print("shape:", data.shape)
        print("unique trigger codes:")
        print(code_count)

        if page == "Main":
            target_codes = [c for c in codes if 100 <= c <= 108]
            flash_codes = [c for c in codes if 1 <= c <= 6]

        elif page == "AC":
            target_codes = [c for c in codes if 200 <= c <= 208]
            flash_codes = [c for c in codes if 1 <= c <= 6]

        elif page == "Phone":
            target_codes = [c for c in codes if 300 <= c <= 314]
            flash_codes = [c for c in codes if 1 <= c <= 8]

        elif page == "TV":
            target_codes = [c for c in codes if 400 <= c <= 414]
            flash_codes = [c for c in codes if 1 <= c <= 8]

        print("target codes:", [int(c) for c in target_codes])
        print("flash codes :", [int(c) for c in flash_codes])
