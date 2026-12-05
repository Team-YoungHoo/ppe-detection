"""PPE 라벨 검수 도구.

v3 작업본의 YOLO 라벨을 이미지 위에서 확인하고 수정한다.
작업 순서: test -> valid -> train 후보(label_scan.csv의 high, medium)
수정 내용과 진행 상황은 data/review 폴더에 자동으로 기록한다.
"""
import argparse
import collections
import copy
import csv
import ctypes
import datetime
import os
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import messagebox

from PIL import Image, ImageTk

DATASET_NAME = "construction safety.v3-review.yolov8"
AUX_DATASET_NAME = "construction-ppe-review.yolov8"
CLASSES = [
    ("person", "사람 전체", "#2F6BFF"),
    ("helmet", "안전모", "#19B34A"),
    ("vest", "안전조끼", "#E5383B"),
    ("no-helmet", "안전모 없는 머리", "#F2C200"),
    ("no-vest", "조끼 없는 상체", "#D633D6"),
]
RULE_TEXT = {
    "vest_conflict": "vest와 no-vest가 겹침",
    "head_conflict": "helmet과 no-helmet이 겹침",
    "duplicate": "같은 박스가 중복됨",
    "tiny_torso": "상체 박스가 너무 작음",
    "no_person": "장비는 있는데 person이 없음",
    "person_short": "장비 수보다 person이 적음",
    "head_outside_person": "person 밖에 머리 박스가 있음",
    "head_above_person": "머리 박스가 사람 위로 밀림",
    "person_no_gear": "장비 라벨이 없는 person이 있음",
    "persons_no_head": "머리 라벨이 없는 person이 여러 명",
    "torso_on_head": "상체 박스가 머리 위치에 있음",
    "head_too_big": "머리 박스가 너무 큼",
}
STATUS_TEXT = {"done": "확인 완료", "excluded": "제외", "unsure": "보류"}
PROGRESS_FIELDS = ["split", "image", "stem", "status", "updated"]
LOG_FIELDS = ["분할", "이미지", "오류 유형", "수정 내용", "작업자", "교차 검수자"]


@dataclass
class Box:
    cls: int
    x1: float
    y1: float
    x2: float
    y2: float
    raw: str | None = None

    def line(self):
        if self.raw is not None:
            return self.raw
        cx = (self.x1 + self.x2) / 2
        cy = (self.y1 + self.y2) / 2
        return f"{self.cls} {cx:.6f} {cy:.6f} {self.x2 - self.x1:.6f} {self.y2 - self.y1:.6f}"

    def area(self):
        return (self.x2 - self.x1) * (self.y2 - self.y1)

    def contains(self, x, y):
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


@dataclass
class Item:
    split: str
    stem: str
    hint: str = ""

    @property
    def key(self):
        return f"{self.split}/{self.stem}"

    @property
    def image(self):
        return self.stem.split("_jpg")[0]


def parse_labels(text):
    boxes = []
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{number}번째 줄의 라벨 형식이 잘못되었습니다: {line}")
        cls = int(parts[0])
        if not 0 <= cls < len(CLASSES):
            raise ValueError(f"{number}번째 줄의 클래스 번호가 잘못되었습니다: {cls}")
        cx, cy, w, h = map(float, parts[1:])
        boxes.append(Box(cls, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, line))
    return boxes


def summarize_change(old_lines, new_lines):
    old = collections.Counter(old_lines)
    new = collections.Counter(new_lines)
    removed = collections.Counter(int(x.split()[0]) for x in (old - new).elements())
    added = collections.Counter(int(x.split()[0]) for x in (new - old).elements())
    parts = []
    for cls, (name, _, _) in enumerate(CLASSES):
        moved = min(removed[cls], added[cls])
        if moved:
            parts.append(f"{name} 위치 수정 {moved}")
        if added[cls] > moved:
            parts.append(f"{name} 추가 {added[cls] - moved}")
        if removed[cls] > moved:
            parts.append(f"{name} 삭제 {removed[cls] - moved}")
    return ", ".join(parts)


def write_text_atomic(path, text):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temp, path)


def append_csv(path, fields, row):
    new_file = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8-sig" if new_file else "utf-8") as file:
        writer = csv.writer(file)
        if new_file:
            writer.writerow(fields)
        writer.writerow(row)


def build_queue(base):
    dataset = base / "data" / "processed" / DATASET_NAME
    queue = []
    for split in ("test", "valid"):
        for path in sorted((dataset / split / "labels").glob("*.txt")):
            queue.append(Item(split, path.stem))
    groups = {"high": [], "no_helmet": [], "medium": []}
    with open(base / "data" / "review" / "label_scan.csv", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["split"] != "train" or row["tier"] not in ("high", "medium"):
                continue
            names = [part.split(":")[0].strip() for part in row["rules"].split(" ; ")]
            hint = "\n".join(f"- {RULE_TEXT.get(name, name)}" for name in names)
            item = Item("train", row["stem"], hint)
            if row["tier"] == "high":
                groups["high"].append(item)
            elif row["train_no_helmet_aug_source"] == "True":
                groups["no_helmet"].append(item)
            else:
                groups["medium"].append(item)
    return queue + groups["high"] + groups["no_helmet"] + groups["medium"]


def build_recheck_queue(base, filename="recheck_list.csv"):
    with open(base / "data" / "review" / filename, encoding="utf-8-sig", newline="") as file:
        return [Item(row["split"], row["stem"], row["note"]) for row in csv.DictReader(file)]


def load_progress(path):
    if not path.exists():
        return {}
    with open(path, encoding="utf-8-sig", newline="") as file:
        return {f'{r["split"]}/{r["stem"]}': r["status"] for r in csv.DictReader(file)}


class ReviewApp:
    HANDLE = 9

    def __init__(self, root, base, recheck=False, aux=False):
        self.root = root
        self.recheck = recheck
        self.aux = aux
        self.base = Path(base)
        self.dataset = self.base / "data" / "processed" / (AUX_DATASET_NAME if aux else DATASET_NAME)
        self.review = self.base / "data" / "review"
        self.main_progress_path = self.review / "review_progress.csv"
        if aux:
            self.progress_path = self.review / "aux_progress.csv"
            self.log_path = self.review / "aux_changes.csv"
            self.queue = build_recheck_queue(self.base, "aux_list.csv")
        else:
            self.progress_path = self.review / "recheck_progress.csv" if recheck else self.main_progress_path
            self.log_path = self.review / "label_changes.csv"
            self.queue = build_recheck_queue(self.base) if recheck else build_queue(self.base)
        self.progress = load_progress(self.progress_path)
        self.index = 0
        self.current_class = 0
        self.boxes = []
        self.saved_lines = []
        self.undo = []
        self.selected = None
        self.drag = None
        self.pan = None
        self.show_boxes = True
        self.zoom = 1.0
        self.ox = self.oy = 0.0
        self.photo = None
        self.image = None
        self._build_ui()
        self.index = self._first_open()
        self.root.after(50, lambda: self.load(self.index))

    # ---------- 화면 구성 ----------
    def _build_ui(self):
        self.root.title("PPE 라벨 검수")
        self.root.geometry("1100x700+20+20")
        self.root.state("zoomed")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        font = ("Malgun Gothic", 10)
        bold = ("Malgun Gothic", 11, "bold")
        scale = self.root.winfo_fpixels("1i") / 96
        side = tk.Frame(self.root, width=round(360 * scale), padx=12, pady=10)
        side.pack(side="right", fill="y")
        side.pack_propagate(False)
        bottom = tk.Frame(side)
        bottom.pack(side="bottom", fill="x")
        self.canvas = tk.Canvas(self.root, bg="#202020", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.title_var = tk.StringVar()
        self.status_var = tk.StringVar()
        self.count_var = tk.StringVar()
        self.hint_var = tk.StringVar()
        tk.Label(side, textvariable=self.title_var, font=bold, justify="left", anchor="w").pack(fill="x")
        tk.Label(side, textvariable=self.status_var, font=font, justify="left", anchor="w", fg="#555").pack(fill="x", pady=(0, 8))
        tk.Label(side, text="라벨 종류 (숫자 키 1~5)", font=bold, anchor="w").pack(fill="x")
        self.class_buttons = []
        for index, (name, korean, color) in enumerate(CLASSES):
            button = tk.Button(side, text=f"{index + 1}  {name}  ({korean})", font=font, anchor="w", bg="white",
                               fg="black", activebackground=color, takefocus=0,
                               command=lambda value=index: self.choose_class(value))
            button.pack(fill="x", pady=1)
            self.class_buttons.append(button)
        tk.Label(side, textvariable=self.count_var, font=font, justify="left", anchor="w").pack(fill="x", pady=8)
        tk.Label(side, textvariable=self.hint_var, font=font, justify="left", anchor="w", fg="#B00020", wraplength=round(330 * scale)).pack(fill="x")
        tk.Label(side, text="확인 순서", font=bold, anchor="w").pack(fill="x", pady=(6, 0))
        tk.Label(side, font=font, justify="left", anchor="w",
                 text="1. 쓸 수 없는 사진이면 제외\n2. 작업자마다 person 1개\n3. 머리: helmet 또는 no-helmet\n4. 상체: vest 또는 no-vest\n5. 안 보이면 붙이지 않기\n6. 틀린 박스 수정·삭제").pack(fill="x")
        tk.Button(bottom, text="확인 완료, 다음 사진 (Enter)", font=bold, bg="#1F7A3D", fg="white", height=2,
                  takefocus=0, command=lambda: self.finish("done")).pack(fill="x", pady=2)
        row = tk.Frame(bottom)
        row.pack(fill="x")
        tk.Button(row, text="보류", font=font, takefocus=0, command=lambda: self.finish("unsure")).pack(side="left", fill="x", expand=True)
        tk.Button(row, text="사진 제외", font=font, takefocus=0, command=lambda: self.finish("excluded")).pack(side="left", fill="x", expand=True)
        row = tk.Frame(bottom)
        row.pack(fill="x", pady=2)
        tk.Button(row, text="이전 사진", font=font, takefocus=0, command=self.previous).pack(side="left", fill="x", expand=True)
        tk.Button(row, text="되돌리기", font=font, takefocus=0, command=self.undo_last).pack(side="left", fill="x", expand=True)
        tk.Button(row, text="박스 삭제", font=font, takefocus=0, command=self.delete_selected).pack(side="left", fill="x", expand=True)
        row = tk.Frame(bottom)
        row.pack(fill="x")
        tk.Button(row, text="박스 숨기기/보이기 (H)", font=font, takefocus=0, command=self.toggle_boxes).pack(side="left", fill="x", expand=True)
        tk.Button(row, text="화면 맞춤 (0)", font=font, takefocus=0, command=self.fit).pack(side="left", fill="x", expand=True)

        self.canvas.bind("<Configure>", lambda _: self.fit())
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<ButtonPress-3>", self.on_pan_start)
        self.canvas.bind("<B3-Motion>", self.on_pan)
        self.canvas.bind("<MouseWheel>", self.on_wheel)
        for index in range(len(CLASSES)):
            self.root.bind(str(index + 1), lambda _, value=index: self.choose_class(value))
        self.root.bind("<Return>", lambda _: self.finish("done"))
        self.root.bind("<Delete>", lambda _: self.delete_selected())
        self.root.bind("<BackSpace>", lambda _: self.delete_selected())
        self.root.bind("<Escape>", lambda _: self.select(None))
        self.root.bind("<Control-z>", lambda _: self.undo_last())
        self.root.bind("<Control-Z>", lambda _: self.undo_last())
        self.root.bind("h", lambda _: self.toggle_boxes())
        self.root.bind("H", lambda _: self.toggle_boxes())
        self.root.bind("0", lambda _: self.fit())
        self.root.bind("<Left>", lambda _: self.previous())

    # ---------- 사진 이동 ----------
    def _first_open(self):
        for index, item in enumerate(self.queue):
            if item.key not in self.progress:
                return index
        return 0

    def _next_open(self):
        for index in range(self.index + 1, len(self.queue)):
            if self.queue[index].key not in self.progress:
                return index
        for index in range(0, self.index):
            if self.queue[index].key not in self.progress:
                return index
        return None

    def item(self):
        return self.queue[self.index]

    def label_path(self, item):
        return self.dataset / item.split / "labels" / f"{item.stem}.txt"

    def load(self, index):
        self.index = index
        item = self.item()
        matches = list((self.dataset / item.split / "images").glob(f"{item.stem}.*"))
        if not matches:
            messagebox.showerror("이미지 없음", f"이미지를 찾을 수 없습니다.\n{item.key}")
            return
        with Image.open(matches[0]) as image:
            self.image = image.convert("RGB")
        try:
            self.boxes = parse_labels(self.label_path(item).read_text(encoding="utf-8"))
        except ValueError as error:
            messagebox.showerror("라벨 오류", f"{item.key}\n{error}")
            self.boxes = []
            return
        self.saved_lines = [box.line() for box in self.boxes]
        self.undo = []
        self.selected = None
        self.drag = None
        self.fit()
        self.update_panel()

    def save_edits(self):
        lines = [box.line() for box in self.boxes]
        if lines == self.saved_lines:
            return True
        item = self.item()
        summary = summarize_change(self.saved_lines, lines)
        try:
            write_text_atomic(self.label_path(item), "".join(line + "\n" for line in lines))
            append_csv(self.log_path, LOG_FIELDS, [item.split, item.image, "라벨 수정", summary, "", ""])
        except OSError as error:
            messagebox.showerror("저장 실패", f"파일을 저장하지 못했습니다. 엑셀에서 열려 있으면 닫아 주세요.\n{error}")
            return False
        self.saved_lines = lines
        return True

    def finish(self, status):
        if self.image is None or not self.save_edits():
            return
        item = self.item()
        now = datetime.datetime.now().isoformat(timespec="seconds")
        try:
            append_csv(self.progress_path, PROGRESS_FIELDS, [item.split, item.image, item.stem, status, now])
            if self.recheck:
                append_csv(self.main_progress_path, PROGRESS_FIELDS, [item.split, item.image, item.stem, status, now])
            if status != "done":
                append_csv(self.log_path, LOG_FIELDS, [item.split, item.image, STATUS_TEXT[status], "", "", ""])
        except OSError as error:
            messagebox.showerror("저장 실패", f"진행 기록을 저장하지 못했습니다. 엑셀에서 열려 있으면 닫아 주세요.\n{error}")
            return
        self.progress[item.key] = status
        target = self._next_open()
        if target is None:
            self.update_panel()
            unsure = sum(value == "unsure" for value in self.progress.values())
            messagebox.showinfo("검수 완료", f"모든 사진을 확인했습니다.\n보류: {unsure}장")
            return
        self.load(target)

    def previous(self):
        if self.index > 0 and self.save_edits():
            self.load(self.index - 1)

    def close(self):
        if self.image is None or self.save_edits():
            self.root.destroy()

    # ---------- 편집 ----------
    def remember(self):
        self.undo.append((copy.deepcopy(self.boxes), self.selected))
        del self.undo[:-100]

    def undo_last(self):
        if self.undo:
            self.boxes, self.selected = self.undo.pop()
            self.render()
            self.update_panel()

    def select(self, index):
        self.selected = index
        self.render()

    def choose_class(self, value):
        self.current_class = value
        if self.selected is not None and self.boxes[self.selected].cls != value:
            self.remember()
            box = self.boxes[self.selected]
            box.cls = value
            box.raw = None
        self.render()
        self.update_panel()

    def delete_selected(self):
        if self.selected is None:
            return
        self.remember()
        del self.boxes[self.selected]
        self.selected = None
        self.render()
        self.update_panel()

    def toggle_boxes(self):
        self.show_boxes = not self.show_boxes
        self.render()

    def to_screen(self, x, y):
        return x * self.image.width * self.zoom + self.ox, y * self.image.height * self.zoom + self.oy

    def to_image(self, sx, sy):
        x = (sx - self.ox) / (self.image.width * self.zoom)
        y = (sy - self.oy) / (self.image.height * self.zoom)
        return min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)

    def corner_at(self, sx, sy):
        if self.selected is None:
            return None
        box = self.boxes[self.selected]
        corners = ((box.x1, box.y1, box.x2, box.y2), (box.x2, box.y1, box.x1, box.y2),
                   (box.x1, box.y2, box.x2, box.y1), (box.x2, box.y2, box.x1, box.y1))
        for x, y, fixed_x, fixed_y in corners:
            px, py = self.to_screen(x, y)
            if abs(px - sx) <= self.HANDLE and abs(py - sy) <= self.HANDLE:
                return fixed_x, fixed_y
        return None

    def on_press(self, event):
        if self.image is None:
            return
        x, y = self.to_image(event.x, event.y)
        corner = self.corner_at(event.x, event.y)
        if corner:
            self.remember()
            self.drag = {"mode": "resize", "fixed": corner}
        elif self.selected is not None and self.boxes[self.selected].contains(x, y):
            self.remember()
            box = self.boxes[self.selected]
            self.drag = {"mode": "move", "x": x, "y": y, "start": (box.x1, box.y1, box.x2, box.y2)}
        else:
            self.drag = {"mode": "new", "x": x, "y": y, "sx": event.x, "sy": event.y, "moved": False}

    def on_drag(self, event):
        if not self.drag:
            return
        x, y = self.to_image(event.x, event.y)
        mode = self.drag["mode"]
        if mode == "new":
            self.drag["moved"] = abs(event.x - self.drag["sx"]) >= 5 or abs(event.y - self.drag["sy"]) >= 5
            self.drag["cur"] = (x, y)
        elif mode == "resize":
            fx, fy = self.drag["fixed"]
            box = self.boxes[self.selected]
            box.x1, box.x2 = sorted((fx, x))
            box.y1, box.y2 = sorted((fy, y))
            box.raw = None
        else:
            x1, y1, x2, y2 = self.drag["start"]
            dx = min(max(x - self.drag["x"], -x1), 1 - x2)
            dy = min(max(y - self.drag["y"], -y1), 1 - y2)
            box = self.boxes[self.selected]
            box.x1, box.y1, box.x2, box.y2 = x1 + dx, y1 + dy, x2 + dx, y2 + dy
            box.raw = None
        self.render()

    def on_release(self, event):
        if not self.drag:
            return
        drag, self.drag = self.drag, None
        if drag["mode"] == "new":
            x, y = self.to_image(event.x, event.y)
            if drag["moved"]:
                x1, x2 = sorted((drag["x"], x))
                y1, y2 = sorted((drag["y"], y))
                if (x2 - x1) * self.image.width >= 2 and (y2 - y1) * self.image.height >= 2:
                    self.remember()
                    self.boxes.append(Box(self.current_class, x1, y1, x2, y2))
                    self.selected = None
            else:
                hits = [i for i, box in enumerate(self.boxes) if box.contains(x, y)]
                self.selected = min(hits, key=lambda i: self.boxes[i].area()) if hits else None
                if self.selected is not None:
                    self.current_class = self.boxes[self.selected].cls
        else:
            box = self.boxes[self.selected]
            if (box.x2 - box.x1) * self.image.width < 2 or (box.y2 - box.y1) * self.image.height < 2:
                self.undo_last()
                return
        self.render()
        self.update_panel()

    def on_pan_start(self, event):
        self.pan = (event.x, event.y, self.ox, self.oy)

    def on_pan(self, event):
        if self.pan:
            sx, sy, ox, oy = self.pan
            self.ox, self.oy = ox + event.x - sx, oy + event.y - sy
            self.render()

    def on_wheel(self, event):
        if self.image is None:
            return
        factor = 1.2 if event.delta > 0 else 1 / 1.2
        zoom = min(max(self.zoom * factor, self.fit_zoom * 0.5), self.fit_zoom * 12)
        scale = zoom / self.zoom
        self.ox = event.x - (event.x - self.ox) * scale
        self.oy = event.y - (event.y - self.oy) * scale
        self.zoom = zoom
        self.render()

    # ---------- 그리기 ----------
    def fit(self):
        if self.image is None:
            return
        width, height = max(self.canvas.winfo_width(), 2), max(self.canvas.winfo_height(), 2)
        self.fit_zoom = self.zoom = min(width / self.image.width, height / self.image.height)
        self.ox = (width - self.image.width * self.zoom) / 2
        self.oy = (height - self.image.height * self.zoom) / 2
        self.render()

    def render(self):
        canvas = self.canvas
        canvas.delete("all")
        if self.image is None:
            return
        width, height = canvas.winfo_width(), canvas.winfo_height()
        left, upper = max(0, -self.ox / self.zoom), max(0, -self.oy / self.zoom)
        right = min(self.image.width, (width - self.ox) / self.zoom)
        lower = min(self.image.height, (height - self.oy) / self.zoom)
        if right > left and lower > upper:
            size = (max(1, round((right - left) * self.zoom)), max(1, round((lower - upper) * self.zoom)))
            method = Image.Resampling.NEAREST if self.zoom >= 3 else Image.Resampling.BILINEAR
            view = self.image.resize(size, method, box=(left, upper, right, lower))
            self.photo = ImageTk.PhotoImage(view)
            canvas.create_image(left * self.zoom + self.ox, upper * self.zoom + self.oy, image=self.photo, anchor="nw")
        if self.show_boxes:
            for index, box in enumerate(self.boxes):
                self.draw_box(index, box)
        if self.drag and self.drag["mode"] == "new" and self.drag.get("moved"):
            x, y = self.drag["cur"]
            a = self.to_screen(self.drag["x"], self.drag["y"])
            b = self.to_screen(x, y)
            canvas.create_rectangle(*a, *b, outline=CLASSES[self.current_class][2], width=2, dash=(4, 3))

    def draw_box(self, index, box):
        name, _, color = CLASSES[box.cls]
        x1, y1 = self.to_screen(box.x1, box.y1)
        x2, y2 = self.to_screen(box.x2, box.y2)
        chosen = index == self.selected
        self.canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=4 if chosen else 2)
        text = self.canvas.create_text(x1 + 2, max(y1 - 2, 12), text=name, fill="black", anchor="sw", font=("Malgun Gothic", 9, "bold"))
        area = self.canvas.bbox(text)
        back = self.canvas.create_rectangle(area, fill=color, outline=color)
        self.canvas.tag_lower(back, text)
        if chosen:
            for x, y in ((x1, y1), (x2, y1), (x1, y2), (x2, y2)):
                self.canvas.create_rectangle(x - 5, y - 5, x + 5, y + 5, fill="white", outline=color, width=2)

    def update_panel(self):
        item = self.item()
        in_split = [entry for entry in self.queue if entry.split == item.split]
        finished = sum(entry.key in self.progress for entry in in_split)
        total_done = sum(entry.key in self.progress for entry in self.queue)
        self.title_var.set(f"{item.split} / {item.image}")
        state = STATUS_TEXT.get(self.progress.get(item.key), "아직 확인 전")
        self.status_var.set(f"{item.split} {finished}/{len(in_split)}장 · 전체 {total_done}/{len(self.queue)}장\n이 사진: {state}")
        counts = collections.Counter(box.cls for box in self.boxes)
        self.count_var.set(
            f"현재 박스: person {counts[0]}\n"
            f"helmet {counts[1]} · no-helmet {counts[3]}\n"
            f"vest {counts[2]} · no-vest {counts[4]}"
        )
        heading = "확인할 내용" if self.aux else "다시 볼 내용" if self.recheck else "자동 검사 참고"
        self.hint_var.set(f"{heading}\n{item.hint}" if item.hint else "")
        for index, button in enumerate(self.class_buttons):
            active = index == self.current_class
            button.configure(bg=CLASSES[index][2] if active else "white", relief="sunken" if active else "raised")


def enable_dpi_awareness():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass


def main():
    parser = argparse.ArgumentParser(description="PPE 라벨 검수 도구")
    parser.add_argument("--base", default=str(Path(__file__).resolve().parents[2]), help="프로젝트 폴더")
    parser.add_argument("--recheck", action="store_true", help="재확인 목록만 열기")
    parser.add_argument("--aux", action="store_true", help="보조 데이터 후보 열기")
    args = parser.parse_args()
    enable_dpi_awareness()
    root = tk.Tk()
    ReviewApp(root, args.base, recheck=args.recheck, aux=args.aux)
    root.mainloop()


if __name__ == "__main__":
    main()
