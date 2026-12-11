"""缩放 YOLO 标注框尺寸；缩放高度时保持框的上边缘不变。

运行前修改下方“运行参数”，然后运行本文件。标签目录留空时会弹窗选择。
"""
from pathlib import Path
from typing import Optional
import tkinter as tk
from tkinter import filedialog


ROOT = Path(__file__).resolve().parents[2]

# 运行参数：按需修改这一组设置，然后运行本文件。
LABELS_DIR: Optional[Path] = None  # 标签目录；None 时弹窗选择。
OUTPUT_DIR: Optional[Path] = None  # 输出目录；None 时原地修改并按 BACKUP 设置备份。
HEIGHT_SCALE = 0.6  # 高度比例；0.6 表示新高度为原来的 60%，上边缘不变。
WIDTH_SCALE = 1.0  # 宽度比例；1.0 表示不改变宽度。
CLASSES: Optional[list[str]] = ["joker", "JOKER"]  # 仅修改指定类别，如 ["two", "joker"] 或 ["13"]；None 表示全部类别。
CLASSES_FILE: Optional[Path] = None  # 类别文件；类别文件留空或无效时弹窗选择。
BACKUP = False  # 原地修改时创建 .txt.bak 备份文件。


def resolve_path(value: Optional[Path]) -> Optional[Path]:
    if value is None:
        return None
    path = value.expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def choose_path(
    configured_path: Optional[Path],
    kind: str,
    title: str,
    initial_dir: Path,
) -> Optional[Path]:
    candidate = resolve_path(configured_path)
    if candidate is not None:
        exists = candidate.is_dir() if kind == "directory" else candidate.is_file()
        if exists:
            return candidate

    picker_root = tk.Tk()
    picker_root.withdraw()
    start_dir = initial_dir if initial_dir.is_dir() else ROOT
    if kind == "directory":
        selected = filedialog.askdirectory(
            parent=picker_root,
            title=title,
            initialdir=str(start_dir),
            mustexist=True,
        )
    else:
        selected = filedialog.askopenfilename(
            parent=picker_root,
            title=title,
            initialdir=str(start_dir),
            filetypes=[("类别文本文件", "*.txt"), ("所有文件", "*.*")],
        )
    picker_root.destroy()
    return Path(selected).resolve() if selected else None


def resolve_class_ids(selectors: list[str], classes_file: Path) -> set[int]:
    """把类别名称或类别 ID 转换为类别 ID 集合。"""
    class_names = [
        line.strip()
        for line in classes_file.read_text(encoding="utf-8-sig").splitlines()
    ]
    name_to_id = {name: index for index, name in enumerate(class_names) if name}
    class_ids = set()

    for selector in selectors:
        try:
            class_id = int(selector)
        except ValueError:
            if selector not in name_to_id:
                raise ValueError(f"类别名称不存在于 {classes_file}：{selector}")
            class_id = name_to_id[selector]

        if not 0 <= class_id < len(class_names) or not class_names[class_id]:
            raise ValueError(f"类别 ID 超出类别文件范围：{class_id}")
        class_ids.add(class_id)

    return class_ids


def modify_labels(
    input_dir: Path,
    output_dir: Optional[Path],
    height_scale: float,
    width_scale: float,
    backup: bool,
    class_ids: Optional[set[int]] = None,
) -> None:
    if not input_dir.is_dir():
        raise FileNotFoundError(f"标注目录不存在：{input_dir}")
    if height_scale <= 0 or width_scale <= 0:
        raise ValueError("宽度和高度缩放比例必须大于 0")

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    # 只处理输入目录顶层的 YOLO 标签文件。
    files = sorted(input_dir.glob("*.txt"))
    modified_box_count = 0
    for source in files:
        original_lines = source.read_text(encoding="utf-8").splitlines()
        converted = []
        for line_number, line in enumerate(original_lines, start=1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(f"格式错误：{source.name}:{line_number}")

            class_id = parts[0]
            if class_ids is not None and int(class_id) not in class_ids:
                converted.append(line)
                continue

            center_x, center_y, width, height = map(float, parts[1:])
            # 先记录原框上边缘，再根据新高度回算中心点，使上边缘保持不动。
            top_edge = center_y - height / 2
            new_width = width * width_scale
            new_height = height * height_scale
            new_center_y = top_edge + new_height / 2
            converted.append(
                f"{class_id} {center_x:.6f} {new_center_y:.6f} "
                f"{new_width:.6f} {new_height:.6f}"
            )
            modified_box_count += 1

        destination = source if output_dir is None else output_dir / source.name
        if output_dir is None and backup:
            source.with_suffix(source.suffix + ".bak").write_text(
                "".join(f"{line}\n" for line in original_lines), encoding="utf-8"
            )
        destination.write_text("".join(f"{line}\n" for line in converted), encoding="utf-8")

    print(f"处理完成：{len(files)} 个文件，修改 {modified_box_count} 个标注框。")
    print(f"输出目录：{output_dir or input_dir}")


def main() -> None:
    input_dir = choose_path(
        LABELS_DIR, "directory", "选择 YOLO 标签文件夹", ROOT
    )
    if input_dir is None:
        print("已取消，未处理标签。")
        return

    classes_file = resolve_path(CLASSES_FILE)
    if CLASSES and (classes_file is None or not classes_file.is_file()):
        classes_file = choose_path(
            None, "file", "选择类别 txt 文件", input_dir.parent
        )
        if classes_file is None:
            print("已取消，未处理标签。")
            return

    class_ids = (
        resolve_class_ids(CLASSES, classes_file)
        if CLASSES and classes_file is not None
        else None
    )
    modify_labels(
        input_dir=input_dir,
        output_dir=resolve_path(OUTPUT_DIR),
        height_scale=HEIGHT_SCALE,
        width_scale=WIDTH_SCALE,
        backup=BACKUP,
        class_ids=class_ids,
    )


if __name__ == "__main__":
    main()
