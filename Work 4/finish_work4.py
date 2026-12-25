from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import yaml

from work4 import COMMONS_DIR, DATA_DIR, ROD_DIR, RUN_DIR, WORK_DIR, cone_labels, prepare_commons_split


MANUAL = DATA_DIR / "commons_manual"
AUTO_RUN = RUN_DIR / "commons_auto_278_yolov8s_lr0005"
MANUAL_RUN = RUN_DIR / "commons_manual_278_yolov8s_lr0005"
EVALUATION = WORK_DIR / "runs" / "evaluation"
METRICS = EVALUATION / "metrics.json"
DEMO_SOURCE = EVALUATION / "demo_source.mp4"
IMAGE_SIZE = 640
MATCH_IOU = 0.50
NMS_IOU = 0.70


def prepare_manual(export: Path = WORK_DIR / "cvat_traffic_cones.zip") -> Path:
    with prepare_commons_split().open(encoding="utf-8-sig", newline="") as file:
        split = {Path(row["file"]).name: row["split"] for row in csv.DictReader(file)}
    MANUAL.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(export) as archive, tempfile.TemporaryDirectory(dir=MANUAL.parent) as temp:
        names = yaml.safe_load(archive.read("data.yaml"))["names"]
        mapping = dict(enumerate(names)) if isinstance(names, list) else names
        cone_id, = [int(index) for index, name in mapping.items() if name == "traffic_cone"]
        listed = [PurePosixPath(line.strip()).name for line in archive.read("train.txt").decode("utf-8-sig").splitlines() if line.strip()]
        labels = [PurePosixPath(name) for name in archive.namelist() if "labels" in PurePosixPath(name).parts and name.endswith(".txt")]
        by_stem = {path.stem: str(path) for path in labels}
        if len(listed) != len(split) or set(listed) != set(split) or len(labels) != len(by_stem) or set(by_stem) != {Path(name).stem for name in split}:
            raise ValueError("CVAT frame and label names must match the Wikimedia split exactly")
        stats = {subset: {"images": 0, "boxes": 0} for subset in ("train", "val", "test")}
        if (MANUAL / "data.yaml").is_file():
            return MANUAL / "data.yaml"
        target = Path(temp) / "manual"
        for subset in stats:
            for kind in ("images", "labels"):
                (target / subset / kind).mkdir(parents=True)
        for name, subset in split.items():
            stem = Path(name).stem
            boxes = cone_labels(archive.read(by_stem[stem]).decode("utf-8-sig"), cone_id)
            shutil.copyfile(COMMONS_DIR / "images" / name, target / subset / "images" / name)
            (target / subset / "labels" / f"{stem}.txt").write_text("\n".join(boxes) + ("\n" if boxes else ""), encoding="ascii")
            stats[subset]["images"] += 1
            stats[subset]["boxes"] += len(boxes)
        (target / "statistics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        (target / "data.yaml").write_text(yaml.safe_dump({
            **{name: f"{name}/images" for name in stats}, "names": {0: "traffic_cone"},
        }, sort_keys=False), encoding="utf-8")
        target.rename(MANUAL)
    return MANUAL / "data.yaml"


def match_detections(boxes, targets, iou_threshold=MATCH_IOU):
    """Assign at most one unused ground-truth box per confidence-ordered prediction."""
    import numpy as np

    used = np.zeros(len(targets), dtype=bool)
    matches = np.zeros(len(boxes), dtype=bool)
    if not len(targets):
        return matches
    target_area = np.prod(targets[:, 2:] - targets[:, :2], axis=1)
    for index, box in enumerate(boxes):
        extent = np.minimum(box[2:], targets[:, 2:]) - np.maximum(box[:2], targets[:, :2])
        intersection = np.prod(extent.clip(min=0), axis=1)
        iou = intersection / (np.prod(box[2:] - box[:2]) + target_area - intersection)
        iou[used] = -1
        best = iou.argmax()
        if iou[best] >= iou_threshold:
            matches[index] = True
            used[best] = True
    return matches


def threshold_curve(checkpoint: Path, subset: str):
    import numpy as np
    import pandas as pd
    import torch
    from ultralytics import YOLO

    model = YOLO(str(checkpoint), task="detect")
    all_scores, all_matches = [], []
    target_count = 0
    for result in model.predict(MANUAL / subset / "images", stream=True, batch=1, imgsz=IMAGE_SIZE,
                                device=0 if torch.cuda.is_available() else "cpu",
                                rect=False, conf=0.0, iou=NMS_IOU, verbose=False):
        label = MANUAL / subset / "labels" / f"{Path(result.path).stem}.txt"
        xywh = np.array([line.split()[1:] for line in label.read_text().splitlines()], dtype=float).reshape(-1, 4)
        targets = np.column_stack((xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2))
        scores = result.boxes.conf.cpu().numpy().astype(float)
        order = np.argsort(-scores, kind="stable")
        boxes = result.boxes.xyxyn.cpu().numpy()[order]
        all_scores.append(scores[order])
        all_matches.append(match_detections(boxes, targets))
        target_count += len(targets)
    scores, matches = np.concatenate(all_scores), np.concatenate(all_matches)
    order = np.argsort(-scores, kind="stable")
    thresholds = np.linspace(0, 1, 1001)
    counts = np.searchsorted(-scores[order], -thresholds, side="right")
    tp = np.r_[0, matches[order].cumsum()][counts]
    fp, fn = counts - tp, target_count - tp
    precision = np.divide(tp, counts, out=np.zeros_like(thresholds), where=counts > 0)
    recall = tp / target_count
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(thresholds), where=(2 * tp + fp + fn) > 0)
    return pd.DataFrame(dict(confidence=thresholds, precision=precision, recall=recall, f1=f1, tp=tp, fp=fp, fn=fn))


def evaluate_checkpoint(checkpoint: Path, device, dataset: Path = MANUAL / "data.yaml"):
    from ultralytics import YOLO

    EVALUATION.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=EVALUATION) as temp:
        metrics = YOLO(str(checkpoint), task="detect").val(
            data=str(dataset), split="test", imgsz=IMAGE_SIZE, rect=False, workers=0,
            batch=1, plots=False, device=device, verbose=False, project=temp,
        )
    return {"map50": float(metrics.box.map50), "map50_95": float(metrics.box.map), "map75": float(metrics.box.map75)}


def evaluate(device=0):
    import pandas as pd

    checkpoint = MANUAL_RUN / "weights" / "best.pt"
    comparison = []
    for training, weights in (("Grounding DINO", AUTO_RUN / "weights" / "best.pt"), ("CVAT", checkpoint)):
        comparison.append({"training_labels": training, **evaluate_checkpoint(weights, device=device)})
    rod = evaluate_checkpoint(RUN_DIR / "rod_yolov8s" / "weights" / "best.pt", device=device,
                              dataset=ROD_DIR / "data.yaml")
    return pd.DataFrame(comparison), pd.DataFrame([rod])


def best_f1(frame):
    return frame.sort_values(["f1", "precision", "confidence"], ascending=False).iloc[0]

def confidence_report(checkpoint: Path):
    import pandas as pd

    val = threshold_curve(checkpoint, "val")
    test = threshold_curve(checkpoint, "test")
    best_val, best_test = best_f1(val), best_f1(test)
    fixed_test = test.loc[(test.confidence - best_val.confidence).abs().idxmin()]
    operating_points = pd.DataFrame(
        [best_val, fixed_test, best_test], index=["val_max_f1", "test_at_val_threshold", "test_max_f1"],
    ).astype({"tp": int, "fp": int, "fn": int})
    targets = {}
    for constraint, objective in [("recall", "precision"), ("precision", "recall")]:
        rows = []
        for target in (.90, .95, .97):
            feasible = test[test[constraint] >= target].sort_values([objective, constraint, "confidence"], ascending=False)
            metrics = {name: None if feasible.empty else feasible.iloc[0][name] for name in ("confidence", "precision", "recall", "f1")}
            rows.append({"target": target, "achieved": not feasible.empty, **metrics})
        targets[constraint] = pd.DataFrame(rows)
    return test, operating_points, targets


def export_models():
    from ultralytics import YOLO

    output = EVALUATION / "exports"
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = MANUAL_RUN / "weights" / "best.pt"
    for format_name, device, half in (("onnx", "cpu", False), ("engine", 0, True)):
        destination = output / f"traffic_cone.{format_name}"
        if destination.is_file():
            continue
        with tempfile.TemporaryDirectory(dir=output) as temp:
            staged = Path(temp) / "traffic_cone.pt"
            shutil.copyfile(checkpoint, staged)
            precision_options = {"quantize": 16, "workspace": 2.0} if half else {}
            result = YOLO(str(staged), task="detect").export(format=format_name, imgsz=IMAGE_SIZE,
                                                            batch=1, dynamic=False, device=device,
                                                            opset=17, nms=False, **precision_options)
            Path(result).replace(destination)


def benchmark(confidence: float):
    import platform
    from importlib.metadata import version

    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_cpu_info

    checkpoint = MANUAL_RUN / "weights" / "best.pt"
    exports = EVALUATION / "exports"
    specs = [
        ("PyTorch CPU", checkpoint, "cpu", "FP32"),
        ("PyTorch NVIDIA GPU", checkpoint, 0, "FP32"),
        ("ONNX CPU", exports / "traffic_cone.onnx", "cpu", "FP32"),
        ("TensorRT NVIDIA GPU", exports / "traffic_cone.engine", 0, "FP16"),
    ]
    for _, weights, _, _ in specs:
        if not weights.is_file():
            raise FileNotFoundError(weights)
    images = [cv2.imread(str(path)) for path in sorted((MANUAL / "test" / "images").glob("*.jpg"))]
    if not images or any(image is None for image in images):
        raise ValueError("Every held-out image must decode")
    warmup, repeats = 10, 3
    rows = []
    for name, weights, device, precision in specs:
        metrics = evaluate_checkpoint(weights, device)
        model = YOLO(str(weights), task="detect")
        options = dict(imgsz=IMAGE_SIZE, batch=1, device=device, conf=float(confidence), iou=NMS_IOU,
                       rect=False, verbose=False)
        for image in images[:warmup]:
            model.predict(image, **options)
        timings = [model.predict(image, **options)[0].speed for _ in range(repeats) for image in images]
        inference = [record["inference"] for record in timings]
        backend = model.predictor.model.backend
        runtime = type(backend).__name__
        threads = None
        if name == "ONNX CPU":
            runtime = ", ".join(backend.session.get_providers())
            threads = backend.session.get_session_options().intra_op_num_threads
        elif name == "PyTorch CPU":
            threads = torch.get_num_threads()
        rows.append(dict(backend=name, precision=precision, **metrics, mean_inference_ms=float(np.mean(inference)),
                         p95_inference_ms=float(np.percentile(inference, 95)),
                         mean_pipeline_ms=float(np.mean([sum(record.values()) for record in timings])),
                         runtime=runtime, cpu_threads=threads, n=len(inference)))
        del model
        torch.cuda.empty_cache()
    hardware = {
        "platform": platform.platform(), "cpu": get_cpu_info(), "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "onnxruntime": version("onnxruntime"), "tensorrt": version("tensorrt-cu13"),
        "imgsz": IMAGE_SIZE, "batch": 1, "warmup": warmup, "repeats": repeats,
        "confidence": float(confidence),
    }
    return rows, hardware


def save_metrics(summary):
    EVALUATION.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=EVALUATION) as temp:
        pending = Path(temp) / METRICS.name
        pending.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        pending.replace(METRICS)


def demo(source: str | Path, save=False):
    source = Path(source).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Укажите путь к локальному изображению или видео. Файл не найден: {source}")

    import torch
    from ultralytics import YOLO

    checkpoint = MANUAL_RUN / "weights" / "best.pt"
    summary = json.loads(METRICS.read_text(encoding="utf-8")) if METRICS.is_file() else {}
    confidence = summary.get("confidence")
    if confidence is None:
        confidence = float(best_f1(threshold_curve(checkpoint, "val")).confidence)
    model = YOLO(str(checkpoint), task="detect")
    for _ in model.predict(source=source, conf=confidence,
                           imgsz=IMAGE_SIZE, rect=False, iou=NMS_IOU, device=0 if torch.cuda.is_available() else "cpu",
                           stream=True, show=not save, save=save, project=str(EVALUATION),
                           name="demo", exist_ok=True, verbose=False):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "eval", "export", "benchmark", "demo"])
    parser.add_argument("--source", type=Path, default=DEMO_SOURCE, help="Path to a local image or video")
    parser.add_argument("--save", action="store_true", help="Save annotated media in demo mode")
    args = parser.parse_args()
    if args.stage == "prepare":
        print(prepare_manual())
        print((MANUAL / "statistics.json").read_text(encoding="utf-8"))
    elif args.stage == "demo":
        demo(args.source, save=args.save)
    elif args.stage == "export":
        export_models()
    elif args.stage == "eval":
        comparison, rod = evaluate()
        _, operating_points, targets = confidence_report(MANUAL_RUN / "weights" / "best.pt")
        for table in (comparison, rod, operating_points, *targets.values()):
            print(table.to_string())
    else:
        from pandas import DataFrame

        confidence = float(best_f1(threshold_curve(MANUAL_RUN / "weights" / "best.pt", "val")).confidence)
        rows, hardware = benchmark(confidence)
        summary = json.loads(METRICS.read_text(encoding="utf-8")) if METRICS.is_file() else {}
        save_metrics({**summary, "confidence": confidence, "benchmark": rows, "hardware": hardware})
        print(DataFrame(rows).to_string(index=False))
