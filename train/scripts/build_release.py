"""검수를 마친 v3 작업본으로 학습 전달용 데이터셋을 만든다.

- 검수에서 제외한 이미지를 뺀다.
- 검수를 마친 train 이미지와 valid/test 이미지를 교환해 no-helmet을 고르게 한다.
- train의 no-helmet 원본만 증강한다.
- 결과를 검증한 뒤 zip으로 묶는다.
"""
import collections
import csv
import hashlib
import random
import shutil
import sys
import zipfile
from pathlib import Path

import albumentations as A
import cv2
import imagehash
import numpy as np
import yaml
from PIL import Image

BASE = Path(__file__).resolve().parents[2]
SOURCE = BASE / "data" / "processed" / "construction safety.v3-review.yolov8"
RELEASE_NAME = "construction safety.v3-release.yolov8"
OUTPUT = BASE / "data" / "processed" / RELEASE_NAME
ZIP_PATH = BASE / "construction-safety-v3-processed.zip"
PROGRESS = BASE / "data" / "review" / "review_progress.csv"
CHANGES = BASE / "data" / "review" / "label_changes.csv"

SEED = 42
SPLITS = ("train", "valid", "test")
NAMES = ["person", "helmet", "vest", "no-helmet", "no-vest"]
NO_HELMET = 3
TARGET_NO_HELMET_IMAGES = {"valid": 13, "test": 13}
PHASH_THRESHOLD = 5
AUG_COPIES = 4


def read_labels(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            parts = line.split()
            rows.append((int(parts[0]), *map(float, parts[1:])))
    return rows


def load_status():
    status = {}
    with open(PROGRESS, encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            status[(row["split"], row["stem"])] = row["status"]
    return status


def load_records(status):
    records = []
    for split in SPLITS:
        for label in sorted((SOURCE / split / "labels").glob("*.txt")):
            if status.get((split, label.stem)) == "excluded":
                continue
            image = SOURCE / split / "images" / f"{label.stem}.jpg"
            boxes = read_labels(label)
            records.append({
                "stem": label.stem, "source": split, "split": split, "image": image, "label": label,
                "counts": collections.Counter(box[0] for box in boxes),
                "reviewed": split != "train" or status.get((split, label.stem)) == "done",
            })
    return records


def add_neighbors(records):
    hashes = np.array([imagehash.phash(Image.open(r["image"])).hash.flatten() for r in records])
    for index, record in enumerate(records):
        distance = (hashes != hashes[index]).sum(axis=1)
        record["neighbors"] = {int(i) for i in np.flatnonzero(distance <= PHASH_THRESHOLD) if i != index}
    return hashes


def similarity(a, b):
    return sum(abs(a["counts"][c] - b["counts"][c]) for c in (0, 1, 2, 4))


def rebalance(records):
    rng = random.Random(SEED)
    moved = []
    pool = [r for r in records if r["split"] == "train" and r["reviewed"] and 1 <= r["counts"][NO_HELMET] <= 2 and not r["neighbors"]]
    rng.shuffle(pool)
    for split, target in TARGET_NO_HELMET_IMAGES.items():
        need = target - sum(r["split"] == split and r["counts"][NO_HELMET] > 0 for r in records)
        for _ in range(max(need, 0)):
            if not pool:
                raise RuntimeError("no-helmet 이동 후보가 부족합니다")
            incoming = pool.pop()
            options = [r for r in records if r["split"] == split and not r["counts"][NO_HELMET] and not r["neighbors"]]
            outgoing = min(options, key=lambda r: (similarity(r, incoming), r["stem"]))
            incoming["split"], outgoing["split"] = split, "train"
            moved.append((incoming["stem"], "train", split))
            moved.append((outgoing["stem"], split, "train"))
    return moved


def copy_records(records):
    if OUTPUT.exists():
        raise SystemExit(f"이미 있습니다: {OUTPUT}")
    for split in SPLITS:
        (OUTPUT / split / "images").mkdir(parents=True)
        (OUTPUT / split / "labels").mkdir(parents=True)
    for record in records:
        shutil.copy2(record["image"], OUTPUT / record["split"] / "images" / record["image"].name)
        shutil.copy2(record["label"], OUTPUT / record["split"] / "labels" / record["label"].name)


def augment_train(records):
    transform = A.Compose([
        A.RandomBrightnessContrast(p=0.8),
        A.HueSaturationValue(p=0.5),
        A.Rotate(limit=8, p=0.5, border_mode=cv2.BORDER_REPLICATE),
        A.MotionBlur(blur_limit=3, p=0.2),
        A.RandomShadow(p=0.3),
    ], bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"], clip=True, min_visibility=0.3), seed=SEED)
    created = 0
    for record in records:
        if record["split"] != "train" or not record["counts"][NO_HELMET]:
            continue
        image = cv2.imdecode(np.fromfile(str(record["image"]), np.uint8), cv2.IMREAD_COLOR)
        rows = read_labels(record["label"])
        boxes = [list(row[1:]) for row in rows]
        classes = [row[0] for row in rows]
        for copy in range(AUG_COPIES):
            result = transform(image=image, bboxes=boxes, class_labels=classes)
            stem = f'{record["stem"]}_aug{copy}'
            ok, encoded = cv2.imencode(".jpg", result["image"], [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise RuntimeError(stem)
            encoded.tofile(str(OUTPUT / "train" / "images" / f"{stem}.jpg"))
            lines = [f"{int(c)} " + " ".join(f"{float(v):.6f}" for v in box) for c, box in zip(result["class_labels"], result["bboxes"])]
            (OUTPUT / "train" / "labels" / f"{stem}.txt").write_text("".join(x + "\n" for x in lines), encoding="utf-8", newline="\n")
            created += 1
    return created


def collect_stats():
    stats = {}
    for split in SPLITS:
        labels = sorted((OUTPUT / split / "labels").glob("*.txt"))
        for group, files in (("all", labels), ("original", [p for p in labels if "_aug" not in p.stem])):
            boxes, images = collections.Counter(), collections.Counter()
            for path in files:
                counts = collections.Counter(row[0] for row in read_labels(path))
                boxes.update(counts)
                images.update(counts.keys())
            stats[(split, group)] = {"files": len(files), "boxes": boxes, "images": images}
    return stats


def validate(records, hashes):
    errors = []
    seen = {}
    digests = {}
    for split in SPLITS:
        images = {p.stem for p in (OUTPUT / split / "images").glob("*.jpg")}
        labels = {p.stem for p in (OUTPUT / split / "labels").glob("*.txt")}
        if images != labels:
            errors.append(f"{split}: 이미지와 라벨 짝 불일치")
        if split != "train" and any("_aug" in stem for stem in images):
            errors.append(f"{split}: 증강본 포함")
        for stem in images:
            base = stem.split("_aug")[0]
            if seen.setdefault(base, split) != split:
                errors.append(f"분할 중복: {base}")
        for path in (OUTPUT / split / "images").glob("*.jpg"):
            if "_aug" in path.stem:
                continue
            digest = hashlib.md5(path.read_bytes()).hexdigest()
            if digests.setdefault(digest, split) != split:
                errors.append(f"동일 이미지가 여러 분할에 있음: {path.name}")
        for path in (OUTPUT / split / "labels").glob("*.txt"):
            for cls, x, y, w, h in read_labels(path):
                if cls not in range(5) or w <= 0 or h <= 0 or x - w / 2 < -1e-4 or y - h / 2 < -1e-4 or x + w / 2 > 1 + 1e-4 or y + h / 2 > 1 + 1e-4:
                    errors.append(f"라벨 범위 오류: {split}/{path.name}")
    leaks = sum(records[i]["split"] != records[j]["split"] for i, r in enumerate(records) for j in r["neighbors"] if i < j)
    if leaks:
        errors.append(f"분할 간 유사 이미지 {leaks}쌍")
    unreviewed = [r["stem"] for r in records if r["split"] != "train" and not r["reviewed"]]
    if unreviewed:
        errors.append(f"미검수 이미지가 valid/test에 있음: {len(unreviewed)}")
    return errors


def table(stats, group):
    lines = ["| 분할 | 이미지 | " + " | ".join(NAMES) + " |", "| --- | ---: | " + " | ".join(["---:"] * 5) + " |"]
    for split in SPLITS:
        s = stats[(split, group)]
        lines.append(f'| {split} | {s["files"]} | ' + " | ".join(str(s["boxes"][i]) for i in range(5)) + " |")
    return "\n".join(lines)


def write_docs(records, moved, status, stats, augmented):
    (OUTPUT / "data.yaml").write_text(yaml.safe_dump({
        "train": "train/images", "val": "valid/images", "test": "test/images", "nc": 5, "names": NAMES,
    }, sort_keys=False), encoding="utf-8", newline="\n")
    with open(OUTPUT / "split_manifest.csv", "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "v2_split", "v3_split"])
        for record in sorted(records, key=lambda r: r["stem"]):
            writer.writerow([record["stem"], record["source"], record["split"]])
    with open(CHANGES, encoding="utf-8-sig", newline="") as file:
        edits = sum(row["오류 유형"] == "라벨 수정" for row in csv.DictReader(file))
    excluded = sorted(f"{s}/{stem.split('_jpg')[0]}" for (s, stem), value in status.items() if value == "excluded")
    no_helmet = {s: stats[(s, "original")]["images"][NO_HELMET] for s in SPLITS}
    text = f"""# Construction Safety v3

작업자 안전장비 탐지용 YOLO 데이터셋입니다.

## v2에서 바뀐 점

- valid와 test는 전수 검수했습니다.
- train은 자동 검사로 뽑은 후보를 검수했습니다. 나머지 train 이미지는 검수하지 않았습니다.
- 라벨 수정 기록은 {edits}건입니다.
- 기준에 맞지 않는 이미지 {len(excluded)}장을 제외했습니다.
- valid와 test의 no-helmet 이미지가 각각 {no_helmet["valid"]}장, {no_helmet["test"]}장이 되도록 검수 완료 이미지 {len(moved) // 2}쌍을 교환했습니다.
- 증강은 train의 no-helmet 원본에만 적용했고 {augmented}장입니다.
- 보조 데이터셋은 넣지 않았습니다.
- test가 바뀌었으므로 v2 점수와 직접 비교하면 안 됩니다.

## 분할별 수량 (증강 포함)

{table(stats, "all")}

## 분할별 수량 (원본만)

{table(stats, "original")}

## 제외한 이미지

{", ".join(excluded)}

## 출처

원본: construction safety, Roboflow Universe, CC BY 4.0
https://universe.roboflow.com/roboflow-100/construction-safety-gsnvb

이 데이터셋은 원본의 클래스 순서, 라벨, 이미지 구성과 분할을 수정한 버전입니다.
"""
    (OUTPUT / "README.md").write_text(text, encoding="utf-8", newline="\n")


def make_zip():
    temp = ZIP_PATH.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_STORED) as archive:
        for path in sorted(OUTPUT.rglob("*")):
            if path.is_file():
                archive.write(path, Path(RELEASE_NAME) / path.relative_to(OUTPUT))
    temp.replace(ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"zip 손상: {bad}")
        return len(archive.namelist())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if ZIP_PATH.exists():
        raise SystemExit(f"이미 있습니다: {ZIP_PATH}")
    status = load_status()
    records = load_records(status)
    hashes = add_neighbors(records)
    moved = rebalance(records)
    copy_records(records)
    augmented = augment_train(records)
    errors = validate(records, hashes)
    if errors:
        print("\n".join(errors[:30]))
        raise SystemExit(f"검증 실패: {len(errors)}건")
    stats = collect_stats()
    write_docs(records, moved, status, stats, augmented)
    entries = make_zip()
    print(f"교환 {len(moved) // 2}쌍, 증강 {augmented}장, zip 항목 {entries}개")
    print(table(stats, "all"))
    print(table(stats, "original"))
    for split in SPLITS:
        counts = sorted((r["counts"][NO_HELMET] for r in records if r["split"] == split and r["counts"][NO_HELMET]), reverse=True)
        print(split, "no-helmet 이미지별 박스", counts)


if __name__ == "__main__":
    main()
