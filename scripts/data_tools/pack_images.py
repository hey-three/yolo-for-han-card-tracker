"""把原始斗地主图片按业务区域拼成 YOLO 训练图片，并同步变换标签。

拼图几何规则复刻 han-card-tracker：归一化选区、重叠保护切分、MaxRects
二维装箱、等比缩放、4 像素间隔、114 灰底和 768×480 固定画布。
本脚本独立运行，不依赖 han-card-tracker，也不会覆盖原始图片或标签。

日常使用只需修改下方“用户配置区”，然后运行：
    python scripts/data_tools/pack_images.py

可选命令：
    python scripts/data_tools/pack_images.py --dry-run
    python scripts/data_tools/pack_images.py --limit 5
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
import json
from math import ceil, floor, isfinite, sqrt
from pathlib import Path
import sys
import tkinter as tk
from tkinter import filedialog
from typing import cast

from PIL import Image


# ============================================================================
# 用户配置区：只改这里
# ============================================================================

ROOT = Path(__file__).resolve().parents[2]

# 原始图片目录。支持递归查找子目录；输出会保留相对目录结构。
INPUT_IMAGE_DIR: Path | None = None
INPUT_LABEL_DIR: Path | None = None

# 拼图产物目录。请勿指向原始图片目录或它的子目录。
OUTPUT_IMAGE_DIR = ROOT / "dataset_packed" / "images" / "train"
OUTPUT_LABEL_DIR = ROOT / "dataset_packed" / "labels" / "train"

# 固定画布尺寸，与实际检测输入一致。
CANVAS_SIZE = (960, 600)

# 切口单侧保护宽度占原图宽度的比例，与 han-card-tracker 一致。
GUARD = 0.04

# 图块之间的最小间隔，与 han-card-tracker 一致。
TILE_GAP = 4

# 同类重复框的 IoU 去重阈值，与 han-card-tracker 的还原逻辑一致。
DUPLICATE_IOU = 0.65

# 单个输出最多接受的目标数，防止异常标注拖慢后续训练。
MAX_OBJECTS_PER_IMAGE = 500


@dataclass(frozen=True)
class RegionGroup:
    """一组业务选区及其对应的单牌缩放权重。

    Attributes:
        name: 输出文件名后缀，例如 opening 或 recording。
        regions: 归一化矩形列表，顺序为 (left, top, right, bottom)。
        scales: 与 regions 一一对应的正缩放权重；None 表示所有区域同尺度。
    """

    name: str
    regions: tuple[tuple[float, float, float, float], ...]
    scales: tuple[float, ...] | None = None


# han-card-tracker 的固定实测初值；实际运行时还会在线更新，训练使用初值。
_REFERENCE_CARD_HEIGHT = 38.581787109375
_MEASURED_CARD_HEIGHTS = {
    "landlord_cards": 26.15540885925293,
    "opponent_left": 38.57362365722656,
    "opponent_right": 38.489990234375,
    "player_hand": 54.80694580078125,
    "player_played": 46.147979736328125,
}


def _region_scale(name: str) -> float:
    """把实测牌高转换成训练拼图使用的区域权重。

    Args:
        name: packing_profile 中的区域名。

    Returns:
        float: 相对参考牌高的正比例。

    Raises:
        KeyError: 区域名没有对应的实测牌高。
    """
    factor = 1.12 if name == "landlord_cards" else 1.0
    return _REFERENCE_CARD_HEIGHT / _MEASURED_CARD_HEIGHTS[name] * factor


# 区域坐标可以直接改。坐标为相对于整张图片的 0~1 比例。
# 默认布局来自 han-card-tracker 的 EXAMPLE_LAYOUTS["full"]。
#
# 开局：底牌 + 本家手牌。
# 记牌：底牌 + 上家出牌 + 下家出牌 + 本家出牌。
#
# 如果只想生成一种拼图，把另一个 RegionGroup 删掉即可。
# 如果改成自己的区域，请同时提供与 regions 等长的 scales；不需要分区
# 缩放时可写 scales=None。区域数量最多 5 个。
PACKING_GROUPS = (
    RegionGroup(
        name="opening",
        regions=(
            (0.37, 0.00, 0.55, 0.08),
            (0.04, 0.70, 0.96, 0.85),
        ),
        scales=(_region_scale("landlord_cards"), _region_scale("player_hand")),
    ),
    RegionGroup(
        name="recording",
        regions=(
            (0.37, 0.00, 0.55, 0.08),
            (0.20, 0.25, 0.47, 0.45),
            (0.48, 0.25, 0.85, 0.45),
            (0.04, 0.46, 0.96, 0.57),
        ),
        scales=(
            _region_scale("landlord_cards"),
            _region_scale("opponent_left"),
            _region_scale("opponent_right"),
            _region_scale("player_played"),
        ),
    ),
)

# 支持的图片扩展名。
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

# ============================================================================
# 以下为拼图实现，日常使用一般不需要修改
# ============================================================================

Rect = tuple[int, int, int, int]
Box = tuple[float, float, float, float]
NormalizedRegion = tuple[float, float, float, float]


@dataclass(frozen=True)
class Tile:
    """记录一个源图裁片及其在画布上的位置。

    Attributes:
        source: 原图裁片矩形 (left, top, right, bottom)。
        x: 画布横向偏移。
        y: 画布纵向偏移。
        render_size: 实际绘制的 (width, height)。
        source_region: 该裁片所属的完整业务选区。
    """

    source: Rect
    x: int
    y: int
    render_size: tuple[int, int]
    source_region: Rect

    @property
    def bounds(self) -> Rect:
        """返回图块在画布上的整数矩形。"""
        return self.x, self.y, self.x + self.render_size[0], self.y + self.render_size[1]

    def project(self, box: Box) -> Box:
        """把原图像素框映射到当前图块的画布坐标。

        Args:
            box: 原图像素框。

        Returns:
            Box: 画布像素框。
        """
        a, b, c, d = self.source
        sx = self.render_size[0] / (c - a)
        sy = self.render_size[1] / (d - b)
        return (
            (box[0] - a) * sx + self.x,
            (box[1] - b) * sy + self.y,
            (box[2] - a) * sx + self.x,
            (box[3] - b) * sy + self.y,
        )

    def unproject(self, box: Box) -> Box:
        """把画布像素框恢复为当前图块的原图坐标。

        Args:
            box: 已限制在图块范围内的画布像素框。

        Returns:
            Box: 原图像素框。
        """
        a, b, c, d = self.source
        sx = (c - a) / self.render_size[0]
        sy = (d - b) / self.render_size[1]
        return (
            (box[0] - self.x) * sx + a,
            (box[1] - self.y) * sy + b,
            (box[2] - self.x) * sx + a,
            (box[3] - self.y) * sy + b,
        )


@dataclass(frozen=True)
class PackingPlan:
    """保存一张图片的完整拼图规划。

    Attributes:
        size: 原图宽高。
        tiles: 全部图块。
        canvas_size: 固定画布宽高。
    """

    size: tuple[int, int]
    tiles: tuple[Tile, ...]
    canvas_size: tuple[int, int]


@dataclass(frozen=True)
class SourceObject:
    """原始 YOLO 标签中的单个目标。

    Attributes:
        class_id: 类别 ID。
        box: 原图像素框。
    """

    class_id: int
    box: Box


def _area(rect: Rect) -> int:
    """返回非空整数矩形的像素面积。"""
    return (rect[2] - rect[0]) * (rect[3] - rect[1])


def _source_rects(
    size: tuple[int, int], regions: Sequence[NormalizedRegion]
) -> list[Rect]:
    """把归一化区域转换成原图整数矩形，不添加框外保护边。

    Args:
        size: 原图宽高。
        regions: 一至五个归一化矩形。

    Returns:
        list[Rect]: 向内取整的源矩形。

    Raises:
        TypeError: 尺寸或区域类型错误。
        ValueError: 尺寸非正、区域数量或坐标非法。
    """
    if len(size) != 2 or any(type(value) is not int for value in size):
        raise TypeError("原图尺寸必须是整数二元组")
    if not regions:
        raise ValueError("至少需要一个拼图区域")
    if len(regions) > 5:
        raise ValueError("拼图最多接受五个业务区域")
    width, height = size
    if min(size) <= 0:
        raise ValueError("原图尺寸必须为正")
    rects: list[Rect] = []
    for region in regions:
        if len(region) != 4 or any(type(value) not in (int, float) for value in region):
            raise TypeError("每个区域必须包含四个数字")
        a, b, c, d = region
        if not all(isfinite(value) for value in region) or not (0 <= a < c <= 1 and 0 <= b < d <= 1):
            raise ValueError("区域必须是 0~1 以内的非空矩形")
        rect = (
            ceil(a * width - 1e-7),
            ceil(b * height - 1e-7),
            floor(c * width + 1e-7),
            floor(d * height + 1e-7),
        )
        if rect[0] >= rect[2] or rect[1] >= rect[3]:
            raise ValueError("用户选区不足一个完整像素，请重新框选")
        rects.append(rect)
    return rects


def _split_options(rect: Rect, margin: int) -> list[tuple[Rect, ...]]:
    """为长条生成一至六块的重叠切分候选，保留完整高度。

    Args:
        rect: 业务选区矩形。
        margin: 每条切口单侧的保护宽度上限。

    Returns:
        list[tuple[Rect, ...]]: 不切分及不同块数的候选。
    """
    a, b, c, d = rect
    width, height = c - a, d - b
    maximum = min(6, max(1, ceil(width / (2 * height))))
    options: list[tuple[Rect, ...]] = []
    for count in range(1, maximum + 1):
        guard = min(margin, max(1, width // (2 * count)))
        options.append(
            tuple(
                (
                    max(a, a + width * index // count - (guard if index else 0)),
                    b,
                    min(c, a + width * (index + 1) // count + (guard if index + 1 < count else 0)),
                    d,
                )
                for index in range(count)
            )
        )
    return options


def _split_free(free: Sequence[Rect], used: Rect) -> list[Rect]:
    """更新 MaxRects 空闲矩形，并去除被包含的冗余空间。

    Args:
        free: 尚未占用的候选空间。
        used: 本次占用的含间隔矩形。

    Returns:
        list[Rect]: 不与 used 相交的最大空闲矩形列表。
    """
    result: list[Rect] = []
    x1, y1, x2, y2 = used
    for a, b, c, d in free:
        if x2 <= a or c <= x1 or y2 <= b or d <= y1:
            result.append((a, b, c, d))
            continue
        if a < x1:
            result.append((a, b, x1, d))
        if x2 < c:
            result.append((x2, b, c, d))
        if b < y1:
            result.append((a, b, c, y1))
        if y2 < d:
            result.append((a, y2, c, d))
    unique = list(dict.fromkeys(result))
    return [
        rect
        for index, rect in enumerate(unique)
        if not any(
            other_index != index
            and other[0] <= rect[0]
            and other[1] <= rect[1]
            and other[2] >= rect[2]
            and other[3] >= rect[3]
            for other_index, other in enumerate(unique)
        )
    ]


def _place(
    pieces: Sequence[Rect],
    scale: float,
    side: int | tuple[int, int],
    weights: Sequence[float] | None = None,
    source_regions: Sequence[Rect] | None = None,
) -> list[Tile] | None:
    """用短边优先装箱，保持朝向及统一缩放，图块之间留固定间隔。

    Args:
        pieces: 已排序的源图块。
        scale: 所有图块共同使用的正比例。
        side: 画布边长或宽高二元组。
        weights: 每块的等比例权重；None 表示统一尺度。
        source_regions: 每片原属的业务选区。

    Returns:
        list[Tile] | None: 完整放下的图块；放不下时返回 None。
    """
    width_limit, height_limit = (side, side) if isinstance(side, int) else side
    free: list[Rect] = [(TILE_GAP, TILE_GAP, width_limit, height_limit)]
    tiles: list[Tile] = []
    for index, piece in enumerate(pieces):
        factor = scale * (weights[index] if weights is not None else 1.0)
        width = max(1, ceil((piece[2] - piece[0]) * factor))
        height = max(1, ceil((piece[3] - piece[1]) * factor))
        padded_w, padded_h = width + TILE_GAP, height + TILE_GAP
        candidates = [
            (
                min(rect[2] - rect[0] - padded_w, rect[3] - rect[1] - padded_h),
                max(rect[2] - rect[0] - padded_w, rect[3] - rect[1] - padded_h),
                rect[1],
                rect[0],
                rect,
            )
            for rect in free
            if rect[2] - rect[0] >= padded_w and rect[3] - rect[1] >= padded_h
        ]
        if not candidates:
            return None
        rect = min(candidates)[-1]
        x, y = rect[:2]
        parent = source_regions[index] if source_regions is not None else piece
        tiles.append(Tile(piece, x, y, (width, height), parent))
        free = _split_free(free, (x, y, x + padded_w, y + padded_h))
    return tiles


def make_plan(
    size: tuple[int, int],
    regions: Sequence[NormalizedRegion],
    scales: Sequence[float] | None = None,
    canvas_size: tuple[int, int] = CANVAS_SIZE,
    guard: float = GUARD,
) -> PackingPlan:
    """搜索保护切分和二维排列，把所有选区完整放入固定画布。

    Args:
        size: 原图宽高。
        regions: 一至五个归一化业务区域。
        scales: 与区域一一对应的正权重；None 表示统一尺度。
        canvas_size: 固定目标宽高。
        guard: 切口单侧保护宽度占原图宽度的比例。

    Returns:
        PackingPlan: 可恢复坐标的完整规划。

    Raises:
        TypeError: 参数类型错误。
        ValueError: 参数非法或画布无法容纳全部图块。
    """
    rects = _source_rects(size, regions)
    if len(canvas_size) != 2 or any(type(value) is not int for value in canvas_size):
        raise TypeError("画布必须是整数宽高二元组")
    if min(canvas_size) < 32:
        raise ValueError("画布边长至少为 32")
    if type(guard) not in (int, float):
        raise TypeError("保护比例必须是数字")
    if not isfinite(guard) or not 0 < guard < 0.25:
        raise ValueError("保护比例必须在 0 与 0.25 之间")
    if scales is not None:
        if len(scales) != len(regions):
            raise ValueError("缩放权重必须与区域一一对应")
        if any(type(value) not in (int, float) for value in scales):
            raise TypeError("缩放权重必须是数字")
        if any(not isfinite(value) or value <= 0 for value in scales):
            raise ValueError("缩放权重必须有限且为正")

    width, height = canvas_size
    weights = tuple(float(value) for value in scales) if scales is not None else None
    options = [_split_options(rect, max(2, ceil(size[0] * guard))) for rect in rects]
    total = sum(_area(rect) for rect in rects)
    candidates: list[tuple[float, float, tuple[tuple[Rect, float, Rect], ...]]] = []
    for groups in product(*options):
        pieces = tuple(
            (piece, float(weights[index]) if weights is not None else 1.0, parent)
            for index, (group, parent) in enumerate(zip(groups, rects))
            for piece in group
        )
        if sum(_area(piece) for piece, _, _ in pieces) > total * 1.3:
            continue
        area = sum(_area(piece) * weight * weight for piece, weight, _ in pieces)
        bound = max(
            sqrt(area / (width * height)),
            max(
                max(
                    (piece[2] - piece[0]) * weight / (width - 2 * TILE_GAP),
                    (piece[3] - piece[1]) * weight / (height - 2 * TILE_GAP),
                )
                for piece, weight, _ in pieces
            ),
        )
        candidates.append((bound, area, pieces))
    chosen = [entry[2] for entry in sorted(candidates)[:64]]
    uncut = tuple(
        (rect, float(weights[index]) if weights is not None else 1.0, rect)
        for index, rect in enumerate(rects)
    )
    if uncut not in chosen:
        chosen.append(uncut)

    best: list[Tile] | None = None
    best_score = (0.0, 0.0, 0)
    for pieces in chosen:
        orders = {
            tuple(sorted(pieces, key=lambda value: (-_area(value[0]) * value[1] ** 2, value))),
            tuple(
                sorted(
                    pieces,
                    key=lambda value: (
                        -max(value[0][2] - value[0][0], value[0][3] - value[0][1]) * value[1],
                        -_area(value[0]),
                        value,
                    ),
                )
            ),
            tuple(
                sorted(
                    pieces,
                    key=lambda value: (
                        -(value[0][2] - value[0][0]) * value[1],
                        -(value[0][3] - value[0][1]),
                        value,
                    ),
                )
            ),
            tuple(
                sorted(
                    pieces,
                    key=lambda value: (
                        -(value[0][3] - value[0][1]) * value[1],
                        -(value[0][2] - value[0][0]),
                        value,
                    ),
                )
            ),
        }
        for order in sorted(orders):
            low = 0.0
            high = min(
                min(
                    (width - 2 * TILE_GAP) / ((piece[2] - piece[0]) * weight),
                    (height - 2 * TILE_GAP) / ((piece[3] - piece[1]) * weight),
                )
                for piece, weight, _ in order
            )
            fitted: list[Tile] | None = None
            for _ in range(12):
                middle = (low + high) / 2
                placed = _place(
                    [piece for piece, _, _ in order],
                    middle,
                    canvas_size,
                    [weight for _, weight, _ in order],
                    [parent for _, _, parent in order],
                )
                if placed is None:
                    high = middle
                else:
                    low, fitted = middle, placed
            if fitted is None:
                continue
            score = (
                low,
                -sum(_area(piece) * weight * weight for piece, weight, _ in order),
                -len(order),
            )
            if score > best_score:
                best, best_score = fitted, score
    if best is None:
        raise ValueError("目标画布不能完整容纳所有裁片")
    return PackingPlan(size, best, canvas_size)


def render_packed(image: Image.Image, plan: PackingPlan) -> Image.Image:
    """按规划生成 RGB 拼图画布，灰底、双线性缩放且不拉伸。

    Args:
        image: 已打开的 RGB 原图。
        plan: 拼图规划。

    Returns:
        Image.Image: 固定画布的 RGB 拼图。
    """
    canvas = Image.new("RGB", plan.canvas_size, (114, 114, 114))
    for tile in plan.tiles:
        crop = image.crop(tile.source)
        if crop.size != tile.render_size:
            crop = crop.resize(tile.render_size, Image.Resampling.BILINEAR)
        canvas.paste(crop, (tile.x, tile.y))
    return canvas


def read_objects(label_path: Path, size: tuple[int, int]) -> list[SourceObject]:
    """读取同名 YOLO 标签，并把归一化坐标转换成原图像素框。

    Args:
        label_path: 标签路径；不存在时按无目标图片处理。
        size: 原图宽高。

    Returns:
        list[SourceObject]: 原图目标列表。

    Raises:
        ValueError: 标签行数、类别或坐标非法。
    """
    if not label_path.is_file():
        return []
    width, height = size
    objects: list[SourceObject] = []
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{label_path}:{line_number}: 每行必须包含类别和四个坐标")
        try:
            class_id = int(fields[0])
            values = tuple(float(value) for value in fields[1:])
        except ValueError as exc:
            raise ValueError(f"{label_path}:{line_number}: 类别或坐标不是有效数字") from exc
        if class_id < 0 or len(values) != 4 or not all(isfinite(value) for value in values):
            raise ValueError(f"{label_path}:{line_number}: 类别或坐标非法")
        cx, cy, box_width, box_height = values
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < box_width <= 1 and 0 < box_height <= 1):
            raise ValueError(f"{label_path}:{line_number}: 归一化坐标越界或框尺寸非正")
        box = (
            (cx - box_width / 2) * width,
            (cy - box_height / 2) * height,
            (cx + box_width / 2) * width,
            (cy + box_height / 2) * height,
        )
        objects.append(SourceObject(class_id, box))
    if len(objects) > MAX_OBJECTS_PER_IMAGE:
        raise ValueError(f"{label_path}: 目标数 {len(objects)} 超过上限 {MAX_OBJECTS_PER_IMAGE}")
    return objects


def _intersection(first: Box, second: Box) -> float:
    """计算两个非空矩形的交集面积。"""
    return max(0.0, min(first[2], second[2]) - max(first[0], second[0])) * max(
        0.0, min(first[3], second[3]) - max(first[1], second[1])
    )


def _iou(first: Box, second: Box) -> float:
    """计算两个非空矩形的交并比。"""
    intersection = _intersection(first, second)
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def _covers_fragment(whole: Box, fragment: Box) -> bool:
    """判断完整框是否覆盖残片自身至少 85% 的面积。"""
    return _intersection(whole, fragment) >= 0.85 * (fragment[2] - fragment[0]) * (fragment[3] - fragment[1])


def transform_objects(
    objects: Sequence[SourceObject], plan: PackingPlan
) -> tuple[list[tuple[int, Box]], dict[str, int]]:
    """把原图目标映射到拼图画布，并清理重叠切口产生的残片和副本。

    Args:
        objects: 原图目标。
        plan: 当前拼图规划。

    Returns:
        tuple[list[tuple[int, Box]], dict[str, int]]: 画布像素目标及清理统计。
    """
    safe: list[tuple[SourceObject, int]] = []
    border: list[tuple[SourceObject, int]] = []
    clipped: list[SourceObject] = []
    for obj in objects:
        for index, tile in enumerate(plan.tiles):
            # 实际检测只输入业务选区；跨界标签先截到选区，避免把选区外像素
            # 误判成切口残片，也避免训练模型学习区域外内容。
            region = tile.source_region
            region_box = (
                max(obj.box[0], float(region[0])),
                max(obj.box[1], float(region[1])),
                min(obj.box[2], float(region[2])),
                min(obj.box[3], float(region[3])),
            )
            if region_box[0] >= region_box[2] or region_box[1] >= region_box[3]:
                continue
            center_x, center_y = (region_box[0] + region_box[2]) / 2, (region_box[1] + region_box[3]) / 2
            if not (tile.source[0] <= center_x < tile.source[2]
                    and tile.source[1] <= center_y < tile.source[3]):
                continue
            projected = tile.project(region_box)
            left, top, right, bottom = tile.bounds
            crossing = projected[0] < left or projected[1] < top or projected[2] > right or projected[3] > bottom
            clipped_canvas = (
                max(projected[0], left),
                max(projected[1], top),
                min(projected[2], right),
                min(projected[3], bottom),
            )
            if clipped_canvas[0] >= clipped_canvas[2] or clipped_canvas[1] >= clipped_canvas[3]:
                continue
            restored = SourceObject(obj.class_id, tile.unproject(clipped_canvas))
            sx1, sy1, sx2, sy2 = tile.source
            ox1, oy1, ox2, oy2 = tile.source_region
            cut = (
                crossing
                or (sx1 > ox1 and clipped_canvas[0] <= left + 2)
                or (sy1 > oy1 and clipped_canvas[1] <= top + 2)
                or (sx2 < ox2 and clipped_canvas[2] >= right - 2)
                or (sy2 < oy2 and clipped_canvas[3] >= bottom - 2)
            )
            if cut:
                clipped.append(restored)
            elif (
                clipped_canvas[0] <= left + 2
                or clipped_canvas[1] <= top + 2
                or clipped_canvas[2] >= right - 2
                or clipped_canvas[3] >= bottom - 2
            ):
                border.append((restored, index))
            else:
                safe.append((restored, index))

    kept: list[tuple[SourceObject, int]] = []
    for obj, index in sorted(safe, key=lambda item: item[0].box):
        if any(
            index != old_index and obj.class_id == old.class_id and _iou(obj.box, old.box) >= DUPLICATE_IOU
            for old, old_index in kept
        ):
            continue
        kept.append((obj, index))
    for obj, index in border:
        if any(
            old.class_id == obj.class_id
            and (
                _iou(old.box, obj.box) >= DUPLICATE_IOU
                or (
                    old_index != index
                    and _covers_fragment(old.box, obj.box)
                    and _iou(old.box, obj.box) < DUPLICATE_IOU
                )
            )
            for old, old_index in kept
        ):
            continue
        kept.append((obj, index))

    stats = {"duplicates_removed": len(safe) + len(border) - len(kept), "clipped_removed": 0}
    output: list[tuple[int, Box]] = []
    for fragment in clipped:
        if any(old.class_id == fragment.class_id and _covers_fragment(old.box, fragment.box) for old, _ in kept):
            stats["duplicates_removed"] += 1
        else:
            stats["clipped_removed"] += 1
    output = [(obj.class_id, obj.box) for obj, _ in kept]
    return output, stats


def write_yolo_label(
    path: Path, objects: Sequence[tuple[int, Box]], canvas_size: tuple[int, int]
) -> None:
    """把画布像素目标写成 YOLO 归一化标签。

    Args:
        path: 输出标签路径。
        objects: 类别和画布像素框。
        canvas_size: 画布宽高。
    """
    width, height = canvas_size
    lines: list[str] = []
    for class_id, box in objects:
        cx = (box[0] + box[2]) / (2 * width)
        cy = (box[1] + box[3]) / (2 * height)
        box_width = (box[2] - box[0]) / width
        box_height = (box[3] - box[1]) / height
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {box_width:.6f} {box_height:.6f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _validate_configuration(input_image_dir: Path, input_label_dir: Path) -> None:
    """检查用户配置，防止覆盖原图或生成互相冲突的目录。

    Raises:
        ValueError: 目录不合法或区域配置无效。
    """
    input_images = input_image_dir.resolve()
    input_labels = input_label_dir.resolve()
    output_images = OUTPUT_IMAGE_DIR.resolve()
    output_labels = OUTPUT_LABEL_DIR.resolve()
    if not input_images.is_dir():
        raise ValueError(f"原始图片目录不存在：{input_images}")
    if output_images == input_images or output_images.is_relative_to(input_images):
        raise ValueError("输出图片目录不能等于或位于原始图片目录内部")
    if output_labels == input_labels or output_labels.is_relative_to(input_labels):
        raise ValueError("输出标签目录不能等于或位于原始标签目录内部")
    if output_images == output_labels:
        raise ValueError("输出图片目录和输出标签目录不能相同")
    if not PACKING_GROUPS:
        raise ValueError("PACKING_GROUPS 至少需要保留一组区域")
    names: set[str] = set()
    for group in PACKING_GROUPS:
        if not group.name or group.name in names:
            raise ValueError("每组区域的 name 必须非空且唯一")
        names.add(group.name)
        _source_rects((1284, 804), group.regions)
        if group.scales is not None:
            if len(group.scales) != len(group.regions):
                raise ValueError(f"{group.name}: scales 必须与 regions 等长")
            if any(not isfinite(value) or value <= 0 for value in group.scales):
                raise ValueError(f"{group.name}: scales 必须有限且为正")


def _find_images(directory: Path) -> list[Path]:
    """递归查找目录下支持的图片，并按相对路径排序。

    Args:
        directory: 图片根目录。

    Returns:
        list[Path]: 排序后的图片路径。
    """
    return sorted(
        (path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda path: path.relative_to(directory).as_posix(),
    )


def process_images(
    limit: int | None = None,
    dry_run: bool = False,
    input_image_dir: Path | None = None,
    input_label_dir: Path | None = None,
) -> dict[str, object]:
    """按配置处理图片和标签，并返回可写入报告的统计结果。

    Args:
        limit: 最多处理的原图数量；None 表示全部处理。
        dry_run: True 时只校验和统计，不写任何产物。

    Returns:
        dict[str, object]: 处理数量、输出数量、目标数量及错误列表。

    Raises:
        ValueError: 用户配置无效或 limit 非法。
    """
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("limit 必须是正整数")
    input_image_dir = input_image_dir or INPUT_IMAGE_DIR
    input_label_dir = input_label_dir or INPUT_LABEL_DIR
    if input_image_dir is None or input_label_dir is None:
        raise ValueError("必须指定原始图片目录和标签目录")
    _validate_configuration(input_image_dir, input_label_dir)
    images = _find_images(input_image_dir)
    if limit is not None:
        images = images[:limit]
    if not images:
        raise ValueError(f"目录下没有找到支持的图片：{input_image_dir}")

    errors: list[dict[str, str]] = []
    output_count = 0
    object_count = 0
    missing_labels = 0
    group_counts = {group.name: 0 for group in PACKING_GROUPS}
    cleanup_totals = {"duplicates_removed": 0, "clipped_removed": 0}
    if not dry_run:
        OUTPUT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUT_LABEL_DIR.mkdir(parents=True, exist_ok=True)

    for index, image_path in enumerate(images, 1):
        relative = image_path.relative_to(input_image_dir)
        label_path = input_label_dir / relative.with_suffix(".txt")
        try:
            with Image.open(image_path) as source:
                image = source.convert("RGB")
            objects = read_objects(label_path, image.size)
            if not label_path.is_file():
                missing_labels += 1
            for group in PACKING_GROUPS:
                plan = make_plan(image.size, group.regions, group.scales)
                packed_objects, stats = transform_objects(objects, plan)
                if len(packed_objects) > MAX_OBJECTS_PER_IMAGE:
                    raise ValueError(f"{group.name}: 变换后目标数超过上限 {MAX_OBJECTS_PER_IMAGE}")
                if not dry_run:
                    output_image = OUTPUT_IMAGE_DIR / relative.parent / f"{relative.stem}__{group.name}.png"
                    output_label = OUTPUT_LABEL_DIR / relative.parent / f"{relative.stem}__{group.name}.txt"
                    render_packed(image, plan).save(output_image)
                    write_yolo_label(output_label, packed_objects, plan.canvas_size)
                output_count += 1
                object_count += len(packed_objects)
                group_counts[group.name] += 1
                for key, value in stats.items():
                    cleanup_totals[key] += value
        except (OSError, ValueError) as exc:
            errors.append({"image": str(image_path), "error": str(exc)})
        if index % 20 == 0 or index == len(images):
            print(f"进度：{index}/{len(images)}，成功输出 {output_count} 张，失败 {len(errors)} 张", flush=True)

    report: dict[str, object] = {
        "input_image_dir": str(input_image_dir.resolve()),
        "input_label_dir": str(input_label_dir.resolve()),
        "output_image_dir": str(OUTPUT_IMAGE_DIR.resolve()),
        "output_label_dir": str(OUTPUT_LABEL_DIR.resolve()),
        "canvas_size": list(CANVAS_SIZE),
        "guard": GUARD,
        "tile_gap": TILE_GAP,
        "groups": {group.name: list(group.regions) for group in PACKING_GROUPS},
        "source_images": len(images),
        "output_images": output_count,
        "objects_written": object_count,
        "missing_label_files": missing_labels,
        "group_counts": group_counts,
        "cleanup": cleanup_totals,
        "errors": errors,
        "dry_run": dry_run,
    }
    if not dry_run:
        report_path = OUTPUT_IMAGE_DIR.resolve().parent / "packing_report.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"报告已保存：{report_path}")
    return report


def choose_directory(
    configured_path: Path | None,
    title: str,
    initial_dir: Path,
) -> Path | None:
    """Use a configured directory when valid; otherwise prompt for one."""
    if configured_path is not None:
        candidate = configured_path.expanduser()
        if not candidate.is_absolute():
            candidate = ROOT / candidate
        candidate = candidate.resolve()
        if candidate.is_dir():
            return candidate

    start_dir = initial_dir if initial_dir.is_dir() else ROOT
    picker_root = tk.Tk()
    picker_root.withdraw()
    selected = filedialog.askdirectory(
        parent=picker_root,
        title=title,
        initialdir=str(start_dir),
        mustexist=True,
    )
    picker_root.destroy()
    return Path(selected).resolve() if selected else None


def main() -> None:
    """解析命令行参数并执行批量拼图。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 张原图，便于试跑")
    parser.add_argument("--dry-run", action="store_true", help="只校验和统计，不输出图片或标签")
    args = parser.parse_args()

    input_image_dir = choose_directory(
        INPUT_IMAGE_DIR, "选择原始图片文件夹", ROOT
    )
    if input_image_dir is None:
        print("已取消，未处理图片。")
        return
    input_label_dir = choose_directory(
        INPUT_LABEL_DIR, "选择对应的 YOLO 标签文件夹", input_image_dir.parent
    )
    if input_label_dir is None:
        print("已取消，未处理图片。")
        return

    try:
        report = process_images(
            limit=args.limit,
            dry_run=args.dry_run,
            input_image_dir=input_image_dir,
            input_label_dir=input_label_dir,
        )
    except (OSError, ValueError) as exc:
        print(f"处理失败：{exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(
        f"完成：原图 {report['source_images']} 张，输出 {report['output_images']} 张，"
        f"目标 {report['objects_written']} 个，失败 {len(cast(list[object], report['errors']))} 张"
    )


if __name__ == "__main__":
    main()
