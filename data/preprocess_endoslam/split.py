import os
import re
import shutil
from pathlib import Path


src = Path("/root/workspace/Endo-2DTAM/data/EndoSLAM/Stomach").resolve()
dst = Path("/root/workspace/Endo-2DTAM/data/EndoSLAM_split1").resolve()
chunk_size = 300
folders = ["Frames", "Pixelwise Depths", "Poses", "flow"]

def natural_key(path):
    return [
        (0, int(part)) if part.isdigit() else (1, part.lower())
        for part in re.split(r"(\d+)", path.name)
    ]

def files_in(folder):
    if not folder.is_dir():
        raise SystemExit(f"缺少目录：{folder}")
    if any(p.is_dir() for p in folder.iterdir()):
        raise SystemExit(f"发现嵌套目录，需要按实际结构调整脚本：{folder}")
    return sorted(
        (p for p in folder.iterdir()
         if p.is_file() and not p.name.startswith(".")),
        key=natural_key,
    )

frame_files = files_in(src / "Frames")
n = len(frame_files)
if not n:
    raise SystemExit("Frames 中没有帧文件")

# 先检查数据结构，检查通过后才开始复制。
plans = {}
for name in folders:
    files = files_in(src / name)

    # 支持 Poses 为单个逐行位姿表：每帧一行，可带一行表头。
    if name == "Poses" and len(files) == 1 and n > 1:
        file = files[0]
        if file.suffix.lower() not in {".txt", ".csv"}:
            raise SystemExit(f"不支持的位姿总表格式：{file}")
        lines = file.read_text(encoding="utf-8-sig").splitlines(keepends=True)
        if len(lines) == n:
            header, rows = [], lines
        elif len(lines) == n + 1:
            header, rows = lines[:1], lines[1:]
        else:
            raise SystemExit(
                f"{file} 有 {len(lines)} 行，但有 {n} 帧；"
                "当前脚本要求位姿总表每帧一行，可带一行表头。"
            )
        plans[name] = ("table", file.name, header, rows)
    elif len(files) == n:
        plans[name] = ("files", files)
    elif name == "flow" and len(files) == n - 1:
        # 此时假设第 i 个光流对应第 i 帧到第 i+1 帧。
        plans[name] = ("flow_pairs", files)
    else:
        raise SystemExit(
            f"{name} 文件数量异常：{len(files)}，Frames：{n}；"
            "请先检查帧与文件的对应关系。"
        )

ranges = [(start, min(start + chunk_size, n))
          for start in range(0, n, chunk_size)]

# 防止覆盖已有序列。
for index in range(len(ranges)):
    target = dst / f"Stomach_{index:04d}"
    if target.exists():
        raise SystemExit(f"目标已存在，停止以避免覆盖：{target}")

dst.mkdir(parents=True, exist_ok=True)

for index, (start, end) in enumerate(ranges):
    target = dst / f"Stomach_{index:04d}"
    target.mkdir()

    for name, plan in plans.items():
        output = target / name
        output.mkdir()

        if plan[0] == "table":
            _, filename, header, rows = plan
            (output / filename).write_text(
                "".join(header + rows[start:end]),
                encoding="utf-8",
            )
        else:
            # 成对光流只保留小序列内部的相邻帧关系。
            stop = end - 1 if plan[0] == "flow_pairs" else end
            for file in plan[1][start:stop]:
                shutil.copy2(file, output / file.name)

    print(f"{target.name}: 第 {start + 1}–{end} 帧，共 {end - start} 帧")

print(f"完成：{n} 帧，{len(ranges)} 个序列，保存至 {dst}")