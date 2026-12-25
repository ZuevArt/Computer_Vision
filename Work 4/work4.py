from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import shutil
import tempfile
from pathlib import Path
from typing import Callable
from zipfile import ZipFile

import yaml


WORK_DIR = Path(__file__).resolve().parent
DATA_DIR = WORK_DIR / "datasets"
MODELS_DIR = WORK_DIR / "models"
RUN_DIR = WORK_DIR / "runs" / "detect"
ROD_ARCHIVE = DATA_DIR / "rod-kaggle.zip"
ROD_DIR = DATA_DIR / "rod_traffic_cones"
COMMONS_DIR = WORK_DIR / "traffic_cones_commons"
SEED = 42

os.environ.setdefault("YOLO_CONFIG_DIR", str(WORK_DIR / ".ultralytics"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")


def read_zip_csv(archive: ZipFile, name: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig"))))


def cone_labels(text: str, class_id: int) -> list[str]:
    boxes = []
    for line in text.splitlines():
        if not line.strip():
            continue
        category, x, y, w, h = line.split()
        if int(category) != class_id:
            continue
        x, y, w, h = map(float, (x, y, w, h))
        left, right = max(0, x - w / 2), min(1, x + w / 2)
        top, bottom = max(0, y - h / 2), min(1, y + h / 2)
        if right > left and bottom > top:
            boxes.append(
                f"0 {(left + right) / 2:.7f} {(top + bottom) / 2:.7f} "
                f"{right - left:.7f} {bottom - top:.7f}"
            )
    return list(dict.fromkeys(boxes))


def prepare_rod(archive_path: Path = ROD_ARCHIVE, output: Path = ROD_DIR) -> Path:
    """Extract the cone subset, keeping the published holdout splits."""
    data_yaml = output / "data.yaml"
    if data_yaml.is_file():
        return data_yaml
    output.parent.mkdir(parents=True, exist_ok=True)
    stats = {}
    seen_sources = set()
    seen_images = set()
    selected_images = []
    split_names = {"test": "test", "valid": "val", "train": "train"}

    with ZipFile(archive_path) as archive, tempfile.TemporaryDirectory(dir=output.parent) as temp_dir:
        dataset_yaml, = [name for name in archive.namelist() if name.endswith("/data.yaml")]
        root = dataset_yaml.removesuffix("data.yaml")
        classes = yaml.safe_load(archive.read(dataset_yaml))["names"]
        cone_id = classes.index("Traffic Cone")
        barrel_id = next(index for index, name in enumerate(classes) if "barrel" in name.lower())
        manifest = read_zip_csv(archive, root + "images_manifest.csv")
        origins = {
            (row["split"], row["new_stem"]): row["old_stem"].split(".rf.", 1)[0].casefold()
            for row in read_zip_csv(archive, root + "rename_map.csv")
        }
        prepared = Path(temp_dir) / output.name

        for source_split, split in split_names.items():
            positives, negatives = [], []
            for row in manifest:
                if row["split"] != source_split:
                    continue
                ids = {int(word) for word in row["classes_present"].replace(",", " ").replace(";", " ").replace("|", " ").split()}
                if cone_id in ids:
                    positives.append(row)
                elif barrel_id in ids:
                    negatives.append(row)
            random.Random(SEED).shuffle(negatives)
            image_dir = prepared / split / "images"
            label_dir = prepared / split / "labels"
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            counts = {"positive_images": 0, "negative_images": 0, "boxes": 0}
            candidates = [(row, True) for row in positives] + [(row, False) for row in negatives]
            for row, is_positive in candidates:
                if not is_positive and counts["negative_images"] >= counts["positive_images"] // 5:
                    break
                filename = row["image_filename"]
                source = origins[(source_split, Path(filename).stem)]
                if source in seen_sources:
                    continue
                prefix = root + source_split + "/"
                boxes = cone_labels(archive.read(prefix + "labels/" + row["label_filename"]).decode(), cone_id)
                if bool(boxes) != is_positive:
                    continue
                image = archive.read(prefix + "images/" + filename)
                digest = hashlib.sha256(image).hexdigest()
                if digest in seen_images:
                    continue
                seen_sources.add(source)
                seen_images.add(digest)
                (image_dir / filename).write_bytes(image)
                (label_dir / row["label_filename"]).write_text("\n".join(boxes) + ("\n" if boxes else ""), encoding="ascii")
                counts["positive_images" if boxes else "negative_images"] += 1
                counts["boxes"] += len(boxes)
                selected_images.append((split, filename, source, digest, len(boxes)))
            if not counts["positive_images"]:
                raise ValueError(f"No images with traffic cones in the {source_split!r} split")
            stats[split] = counts

        (prepared / "statistics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        with (prepared / "source_images.csv").open("w", encoding="utf-8", newline="") as file:
            csv_writer = csv.writer(file)
            csv_writer.writerow(["split", "file", "source_stem", "sha256", "cones"])
            csv_writer.writerows(selected_images)
        (prepared / "data.yaml").write_text(
            yaml.safe_dump(
                {"train": "train/images", "val": "val/images", "test": "test/images", "names": {0: "traffic_cone"}},
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        prepared.rename(output)

    return data_yaml


def prepare_commons_split() -> Path:
    """Keep the same holdout for the automatic and manually corrected labels."""
    split_file = DATA_DIR / "commons_split.csv"
    if split_file.is_file():
        return split_file
    with (COMMONS_DIR / "sources.csv").open(encoding="utf-8-sig", newline="") as manifest:
        records = list(csv.DictReader(manifest))
    groups = {False: [], True: []}
    for row in records:
        groups["lying" in row["pose"]].append(row)

    assignment = []
    rng = random.Random(SEED)
    for group in groups.values():
        group.sort(key=lambda row: row["file"])
        rng.shuffle(group)
        test_end = round(0.20 * len(group))
        val_end = test_end + round(0.20 * (len(group) - test_end))
        for split, rows in (("test", group[:test_end]), ("val", group[test_end:val_end]), ("train", group[val_end:])):
            assignment.extend((row["file"], split, row["pose"], row["source_url"]) for row in rows)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pending = split_file.with_suffix(".csv.part")
    with pending.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["file", "split", "pose", "source_url"])
        writer.writerows(sorted(assignment))
    pending.replace(split_file)
    return split_file


def prepare_commons_auto(predict_labels: Callable[[Path], list[str]], output: Path = DATA_DIR / "commons_auto") -> Path:
    """Make the YOLO training set from pseudo-labels and leave the manual test split aside."""
    split_file = prepare_commons_split()
    data_yaml = output / "data.yaml"
    if data_yaml.is_file():
        return data_yaml
    with split_file.open(encoding="utf-8", newline="") as file:
        assignment = list(csv.DictReader(file))

    stats = {split: {"images": 0, "boxes": 0} for split in ("train", "val")}
    with tempfile.TemporaryDirectory(dir=output.parent) as temp_dir:
        prepared = Path(temp_dir) / output.name
        for split in stats:
            (prepared / split / "images").mkdir(parents=True)
            (prepared / split / "labels").mkdir(parents=True)
        for row in assignment:
            split = row["split"]
            if split == "test":
                continue
            image = COMMONS_DIR / row["file"]
            boxes = predict_labels(image)
            shutil.copyfile(image, prepared / split / "images" / image.name)
            (prepared / split / "labels" / f"{image.stem}.txt").write_text(
                "\n".join(boxes) + ("\n" if boxes else ""), encoding="ascii",
            )
            stats[split]["images"] += 1
            stats[split]["boxes"] += len(boxes)
        if any(not counts["boxes"] for counts in stats.values()):
            raise ValueError("Both training and validation need at least one annotated box")
        (prepared / "statistics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        (prepared / "data.yaml").write_text(
            yaml.safe_dump({"train": "train/images", "val": "val/images", "names": {0: "traffic_cone"}}),
            encoding="utf-8",
        )
        prepared.rename(output)
    return data_yaml


def train_yolov8(
    dataset: Path,
    name: str,
    *,
    epochs: int = 50,
    batch: int = 16,
    imgsz: int = 640,
    initial_weights: Path = MODELS_DIR / "yolov8s.pt",
    learning_rate: float | None = None,
) -> Path:
    import torch
    from ultralytics import YOLO, settings

    settings.update({"tensorboard": True, "sync": False})
    model = YOLO(str(initial_weights))
    optimizer = {} if learning_rate is None else {"optimizer": "AdamW", "lr0": learning_rate}
    model.train(
        data=str(dataset.resolve()),
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=0 if torch.cuda.is_available() else "cpu",
        workers=0,
        seed=SEED,
        deterministic=True,
        patience=15,
        project=str(RUN_DIR),
        name=name,
        plots=False,
        **optimizer,
    )
    run = Path(model.trainer.save_dir)
    if (run / "weights" / "best.pt").is_file():
        (run / "weights" / "last.pt").unlink(missing_ok=True)
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and train the Work 4 traffic cone detector")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--name", default="rod_yolov8s")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--lr0", type=float, help="Use AdamW with an explicit initial learning rate")
    args = parser.parse_args()
    dataset = args.dataset or prepare_rod()
    print(f"Dataset: {dataset}", flush=True)
    statistics = dataset.parent / "statistics.json"
    if statistics.exists():
        print(statistics.read_text(encoding="utf-8"), flush=True)
    if not args.prepare_only:
        run = train_yolov8(
            dataset, args.name, epochs=args.epochs, batch=args.batch, imgsz=args.imgsz, learning_rate=args.lr0
        )
        print(f"Run: {run}")


if __name__ == "__main__":
    main()

