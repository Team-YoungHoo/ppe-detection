"""Construction-PPE에서 5개 클래스 보조 데이터 후보를 만든다.

원본 zip은 수정하지 않는다. 후보는 사람이 확인한 뒤에만 학습 데이터에 넣는다.
"""
import collections
import csv
import io
import itertools
import re
import statistics
import sys
import zipfile
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parents[2]
ZIP_PATH = BASE / "data" / "raw" / "construction-ppe.zip"
MAIN = BASE / "data" / "processed" / "construction safety.v3-review.yolov8"
OUTPUT = BASE / "data" / "processed" / "construction-ppe-review.yolov8"
LIST_PATH = BASE / "data" / "review" / "aux_list.csv"
CLASS_MAP = {5: 0, 0: 1, 2: 2, 6: 3, 11: 4}
NAMES = ["person", "helmet", "vest", "no-helmet", "no-vest"]
LABEL_RE = re.compile(r"^construction-ppe/labels/(train|val)/([A-Za-z0-9._-]+)\.txt$")
PHASH_THRESHOLD = 5
MIN_PERSON_HEIGHT = 0.12
NOTE = "창고, 공사와 무관한 장소, 부자연스러운 사진이면 사진 제외를 누르세요"


def area(box):
    return max(box[3] - box[1], 0) * max(box[4] - box[2], 0)


def overlap(a, b):
    return max(min(a[3], b[3]) - max(a[1], b[1]), 0) * max(min(a[4], b[4]) - max(a[2], b[2]), 0)


def iou(a, b):
    shared = overlap(a, b)
    union = area(a) + area(b) - shared
    return shared / union if union else 0


def covered(a, b):
    return overlap(a, b) / area(a) if area(a) else 0


def center_inside(box, person):
    x, y = (box[1] + box[3]) / 2, (box[2] + box[4]) / 2
    return person[1] <= x <= person[3] and person[2] <= y <= person[4]


def has_problem(boxes):
    people = [b for b in boxes if b[0] == 0]
    heads = [b for b in boxes if b[0] in (1, 3)]
    torsos = [b for b in boxes if b[0] in (2, 4)]
    if not people:
        return True
    for a, b in itertools.combinations(boxes, 2):
        if a[0] == b[0] and iou(a, b) >= 0.6:
            return True
    for group, first, second in ((torsos, 2, 4), (heads, 1, 3)):
        for a, b in itertools.product([x for x in group if x[0] == first], [x for x in group if x[0] == second]):
            small, large = (a, b) if area(a) < area(b) else (b, a)
            if iou(a, b) >= 0.4 or covered(small, large) >= 0.7:
                return True
    if max(len(heads), len(torsos)) - len(people) >= 2:
        return True
    for head in heads:
        owners = [p for p in people if center_inside(head, p)]
        if not owners:
            return True
        owner = max(owners, key=lambda p: covered(head, p))
        if owner[2] - head[2] > 0.35 * (head[4] - head[2]) or area(head) / area(owner) >= 0.3:
            return True
    for torso in torsos:
        for person in people:
            if center_inside(torso, person) and area(torso) / area(person) < 0.02:
                return True
    return any(not any(center_inside(x, p) for x in heads + torsos) for p in people)


def read_mapped(text):
    boxes, lines = [], []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 5 or int(parts[0]) not in CLASS_MAP:
            continue
        cls = CLASS_MAP[int(parts[0])]
        x, y, w, h = map(float, parts[1:])
        if w <= 0 or h <= 0 or x - w / 2 < -1e-4 or y - h / 2 < -1e-4 or x + w / 2 > 1 + 1e-4 or y + h / 2 > 1 + 1e-4:
            return None, None
        boxes.append((cls, x - w / 2, y - h / 2, x + w / 2, y + h / 2))
        lines.append(" ".join([str(cls), *parts[1:]]))
    return boxes, lines


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if OUTPUT.exists() or LIST_PATH.exists():
        raise SystemExit("보조 데이터 후보가 이미 있습니다")
    reference = [imagehash.phash(Image.open(p)).hash.flatten() for p in MAIN.glob("*/images/*.jpg")]
    known = np.array(reference)
    reasons = collections.Counter()
    candidates = []
    with zipfile.ZipFile(ZIP_PATH) as archive:
        for name in archive.namelist():
            match = LABEL_RE.match(name)
            if not match:
                continue
            boxes, lines = read_mapped(archive.read(name).decode("utf-8"))
            if boxes is None:
                reasons["좌표 오류"] += 1
                continue
            people = [b[4] - b[2] for b in boxes if b[0] == 0]
            if not people or statistics.median(people) < MIN_PERSON_HEIGHT:
                reasons["사람 없음 또는 너무 작음"] += 1
                continue
            if has_problem(boxes):
                reasons["라벨 일관성 문제"] += 1
                continue
            image_name = f"construction-ppe/images/{match[1]}/{match[2]}.jpg"
            data = archive.read(image_name)
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                value = imagehash.phash(image).hash.flatten()
            if int((known != value).sum(axis=1).min()) <= PHASH_THRESHOLD:
                reasons["주 데이터와 유사"] += 1
                continue
            counts = collections.Counter(b[0] for b in boxes)
            candidates.append({"stem": f"cppe_{match[2]}", "data": data, "lines": lines, "hash": value, "counts": counts})
    candidates.sort(key=lambda c: (-(c["counts"][3] > 0), -(c["counts"][4] > 0), -(c["counts"][2] > 0), c["stem"]))
    selected, hashes = [], []
    for candidate in candidates:
        if hashes and int((np.array(hashes) != candidate["hash"]).sum(axis=1).min()) <= PHASH_THRESHOLD:
            reasons["보조 데이터 내 유사"] += 1
            continue
        hashes.append(candidate["hash"])
        selected.append(candidate)
    (OUTPUT / "train" / "images").mkdir(parents=True)
    (OUTPUT / "train" / "labels").mkdir(parents=True)
    with open(LIST_PATH, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "image", "stem", "note"])
        for item in selected:
            (OUTPUT / "train" / "images" / f'{item["stem"]}.jpg').write_bytes(item["data"])
            (OUTPUT / "train" / "labels" / f'{item["stem"]}.txt').write_text("".join(x + "\n" for x in item["lines"]), encoding="utf-8", newline="\n")
            writer.writerow(["train", item["stem"], item["stem"], NOTE])
    boxes, images = collections.Counter(), collections.Counter()
    for item in selected:
        boxes.update(item["counts"])
        images.update(item["counts"].keys())
    print("후보", len(selected), "제외 사유", dict(reasons))
    print({NAMES[i]: (boxes[i], images[i]) for i in range(5)}, "(boxes, images)")
    print("파일 종류", collections.Counter(item["stem"][5:].split("-")[0] for item in selected))


if __name__ == "__main__":
    main()
