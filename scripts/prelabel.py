"""批量生成 YOLO 格式的预标注标签。"""
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]

# 运行前按需要修改以下配置。
MODEL_PATH = ROOT / "runs" / "detect" / "train23" / "weights" / "best.pt"  # 训练好的模型权重。
SOURCE_DIR = ROOT / "raw_data" / "call_01_input" /"images"  # 待预测图片所在文件夹。
OUTPUT_DIR = ROOT / "runs" / "detect" / "prelabel2"  # 预测图片和标签的输出目录。

CONFIDENCE = 0.6  # 置信度阈值，低于此值的预测会被丢弃。
IOU = 0.7  # NMS 的 IoU 阈值，用于过滤重叠预测框。
IMAGE_SIZE = (608, 960)  # 输入尺寸，顺序为（高，宽），与本项目训练尺寸一致。
DEVICE = 0  # 使用 GPU 0；改为 "cpu" 可使用 CPU 推理。
BATCH_SIZE = 16  # 每批处理的图片数量。
MAX_DETECTIONS = 300  # 每张图片最多保留的检测框数量。
SAVE_PREDICTION_IMAGES = True  # 是否保存画好预测框的图片。
SAVE_LABELS = True  # 是否保存 YOLO 格式的 txt 标签。
DRAW_LABELS = True  # 是否在保存的预测图片上绘制类别名称。


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"找不到模型权重文件：{MODEL_PATH}")
    if not SOURCE_DIR.is_dir():
        raise NotADirectoryError(f"找不到待预测图片文件夹：{SOURCE_DIR}")
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"输出目录已存在：{OUTPUT_DIR}。再次运行前请修改 OUTPUT_DIR，避免覆盖或混入旧标签。"
        )

    model = YOLO(str(MODEL_PATH))
    model.predict(
        source=str(SOURCE_DIR),
        project=str(OUTPUT_DIR.parent),
        name=OUTPUT_DIR.name,
        exist_ok=False,
        save=SAVE_PREDICTION_IMAGES,
        save_txt=SAVE_LABELS,
        save_conf=False,
        conf=CONFIDENCE,
        iou=IOU,
        imgsz=IMAGE_SIZE,
        device=DEVICE,
        batch=BATCH_SIZE,
        max_det=MAX_DETECTIONS,
        show_labels=DRAW_LABELS,
    )

    print(f"预测图片：{OUTPUT_DIR}")
    print(f"YOLO 标签：{OUTPUT_DIR / 'labels'}")


if __name__ == "__main__":
    main()
