"""v3 전달본의 train에 확인한 Construction-PPE 이미지를 더해 v4를 만든다."""
import collections
import csv
import filecmp
import shutil
import sys
import zipfile
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parents[2]
PROCESSED = BASE / "data" / "processed"
REVIEW = BASE / "data" / "review"
V3 = PROCESSED / "construction safety.v3-release.yolov8"
AUX = PROCESSED / "construction-ppe-review.yolov8" / "train"
RELEASE_NAME = "construction safety.v4-release.yolov8"
OUTPUT = PROCESSED / RELEASE_NAME
ZIP_PATH = BASE / "construction-safety-v4-processed.zip"
SPLITS = ("train", "valid", "test")
NAMES = ["person", "helmet", "vest", "no-helmet", "no-vest"]
PHASH_THRESHOLD = 5


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def selected_aux():
    status = {row["stem"]: row["status"] for row in read_csv(REVIEW / "aux_progress.csv")}
    passed = {row["stem"] for row in read_csv(REVIEW / "aux_prescreen.csv") if row["result"] == "통과"}
    stems = []
    for row in read_csv(REVIEW / "aux_list.csv"):
        stem = row["stem"]
        if status.get(stem) == "done" or (stem not in status and stem in passed):
            stems.append(stem)
    return stems, sum(status.get(s) == "done" for s in stems)


def read_boxes(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            parts = line.split()
            rows.append((int(parts[0]), *map(float, parts[1:])))
    return rows


def stats(filter_stem=lambda stem: True):
    result = {}
    for split in SPLITS:
        boxes = collections.Counter()
        files = [p for p in (OUTPUT / split / "labels").glob("*.txt") if filter_stem(p.stem)]
        for path in files:
            boxes.update(row[0] for row in read_boxes(path))
        result[split] = (len(files), boxes)
    return result


def table(data):
    lines = ["| 분할 | 이미지 | " + " | ".join(NAMES) + " |", "| --- | ---: | " + " | ".join(["---:"] * 5) + " |"]
    for split in SPLITS:
        count, boxes = data[split]
        lines.append(f"| {split} | {count} | " + " | ".join(str(boxes[i]) for i in range(5)) + " |")
    return "\n".join(lines)


def validate(stems):
    errors = []
    for split in SPLITS:
        images = {p.stem for p in (OUTPUT / split / "images").glob("*.jpg")}
        labels = {p.stem for p in (OUTPUT / split / "labels").glob("*.txt")}
        if images != labels:
            errors.append(f"{split}: 이미지와 라벨 짝 불일치")
        for path in (OUTPUT / split / "labels").glob("*.txt"):
            for cls, x, y, w, h in read_boxes(path):
                if cls not in range(5) or w <= 0 or h <= 0 or x - w / 2 < -1e-4 or y - h / 2 < -1e-4 or x + w / 2 > 1 + 1e-4 or y + h / 2 > 1 + 1e-4:
                    errors.append(f"라벨 범위 오류: {split}/{path.name}")
    for split in ("valid", "test"):
        for kind in ("images", "labels"):
            a = sorted(p.name for p in (V3 / split / kind).iterdir())
            b = sorted(p.name for p in (OUTPUT / split / kind).iterdir())
            if a != b or not all(filecmp.cmp(V3 / split / kind / n, OUTPUT / split / kind / n, shallow=False) for n in a):
                errors.append(f"{split}/{kind}: v3와 다름")
    held_out = [p for split in ("valid", "test") for p in (OUTPUT / split / "images").glob("*.jpg")]
    known = np.array([imagehash.phash(Image.open(p)).hash.flatten() for p in held_out])
    for stem in stems:
        value = imagehash.phash(Image.open(OUTPUT / "train" / "images" / f"{stem}.jpg")).hash.flatten()
        if int((known != value).sum(axis=1).min()) <= PHASH_THRESHOLD:
            errors.append(f"valid/test와 유사: {stem}")
    return errors


def write_docs(stems, confirmed):
    shutil.copy2(V3 / "data.yaml", OUTPUT / "data.yaml")
    with open(OUTPUT / "split_manifest.csv", "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "source", "split"])
        for row in read_csv(V3 / "split_manifest.csv"):
            writer.writerow([row["image"], "construction safety", row["v3_split"]])
        for stem in stems:
            writer.writerow([stem, "Ultralytics Construction-PPE", "train"])
    aux_boxes = collections.Counter()
    for stem in stems:
        aux_boxes.update(row[0] for row in read_boxes(OUTPUT / "train" / "labels" / f"{stem}.txt"))
    added = " · ".join(f"{NAMES[i]} {aux_boxes[i]}" for i in range(5))
    text = f"""# Construction Safety v4

v3에 Ultralytics Construction-PPE 이미지 {len(stems)}장을 train에만 추가한 YOLO 데이터셋입니다.

## v3에서 바뀐 점

- 추가 대상은 no-helmet이 포함된 이미지입니다.
- 사람이 확인한 이미지 {confirmed}장과 장면을 썸네일로 선별한 이미지 {len(stems) - confirmed}장입니다.
- 추가 박스: {added}
- 원본 12개 클래스 중 5개만 사용했습니다. Person, helmet, vest, no_helmet, no_vest를 person, helmet, vest, no-helmet, no-vest로 변환했습니다.
- 보조 이미지는 증강하지 않았습니다.
- valid와 test는 v3와 동일하므로 v3와 점수를 비교할 수 있습니다.
- 보조 데이터에는 생성 이미지가 포함되어 있습니다.

## 분할별 수량

{table(stats())}

## 주 데이터 원본 수량 (보조 데이터와 증강 제외)

{table(stats(lambda stem: "_aug" not in stem and not stem.startswith("cppe_")))}

## 출처

주 데이터: construction safety, Roboflow Universe, CC BY 4.0
https://universe.roboflow.com/roboflow-100/construction-safety-gsnvb

보조 데이터: Ultralytics Construction-PPE Dataset, Ultralytics team, November 2026, CC BY 4.0
https://platform.ultralytics.com/ultralytics/datasets/construction-ppe

라이선스: https://creativecommons.org/licenses/by/4.0/

두 데이터 모두 이미지 선별, 클래스 변환, 라벨 수정, 분할 구성을 변경했습니다.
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
        if archive.testzip():
            raise RuntimeError("zip 손상")
        return len(archive.namelist())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if OUTPUT.exists() or ZIP_PATH.exists():
        raise SystemExit("v4가 이미 있습니다")
    stems, confirmed = selected_aux()
    shutil.copytree(V3, OUTPUT)
    for stem in stems:
        shutil.copy2(AUX / "images" / f"{stem}.jpg", OUTPUT / "train" / "images" / f"{stem}.jpg")
        shutil.copy2(AUX / "labels" / f"{stem}.txt", OUTPUT / "train" / "labels" / f"{stem}.txt")
    errors = validate(stems)
    if errors:
        print("\n".join(errors[:30]))
        raise SystemExit(f"검증 실패: {len(errors)}건")
    write_docs(stems, confirmed)
    print("보조", len(stems), "사람 확인", confirmed, "zip 항목", make_zip())
    print(table(stats()))


if __name__ == "__main__":
    main()
