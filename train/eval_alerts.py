"""EVL-03 작업자 단위 경고 정확도 평가 스크립트.

safety_app이 남긴 경고 기록(events.csv)을 사람이 만든 정답 파일과 비교해 precision·recall을 구합니다.
경고가 정답 구간과 아래 3가지를 모두 만족하면 일치(TP)로 봅니다.
  (a) 항목(helmet / vest)이 같음
  (b) 경고 시각이 [start_sec, end_sec + time_margin_sec] 안에 있음
  (c) 경고 시점 작업자 박스와 정답 박스의 IoU가 match_iou 이상 (--track-log를 줄 때만 확인)
경고 하나는 정답 하나에만, 정답 하나는 경고 하나에만 일치시킵니다.
일치하지 않은 경고는 FP, 일치되지 않은 정답은 FN입니다.

정답 파일(CSV) 열: video_file, item, start_sec, end_sec, x1, y1, x2, y2
  - video_file은 파일 이름만 비교합니다(폴더 경로는 무시).
  - x1~y2는 미착용 구간 동안 작업자가 있던 대략의 위치(원본 프레임 픽셀 좌표)입니다.

사용 예 (저장소 루트에서 실행):
    # 1. 평가할 영상을 돌려 경고 기록과 추적 기록을 남김
    out\\build\\my-release\\safety_app.exe --input C:\\videos\\a.mp4 --no-display --output output\\eval_a --track-log output\\eval_a\\tracks.csv
    # 2. 정답과 비교
    python train/eval_alerts.py --gt data/eval/alerts_gt.csv --events output/eval_a/events.csv --track-log output/eval_a/tracks.csv

    # JDG-05 단일 프레임 방식과 비교: 같은 영상을 아래 설정으로 한 번 더 돌린 뒤 같은 방법으로 평가
    #   --set judge.window_frames=1 --set judge.min_valid=1

참고: events.csv는 실행할 때마다 뒤에 이어 쓰므로, 평가할 때는 --output 폴더를 실행마다 새로 지정합니다.
"""

import argparse
import csv
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"

GT_COLUMNS = ["video_file", "item", "start_sec", "end_sec", "x1", "y1", "x2", "y2"]
EVENT_COLUMNS = ["video_file", "frame_idx", "time_sec", "track_id", "item"]
TRACK_COLUMNS = ["frame", "id", "x", "y", "w", "h"]
ITEMS = ("helmet", "vest")


class EvalError(Exception):
    """입력 파일 오류. 메시지를 출력하고 종료 코드 1로 끝냅니다."""


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="작업자 단위 경고 정확도 평가 (EVL-03)")
    p.add_argument("--gt", required=True, help="정답 파일 (CSV)")
    p.add_argument("--events", required=True, help="safety_app 경고 기록 (events.csv)")
    p.add_argument("--track-log", help="safety_app --track-log 파일. 주면 박스 IoU (c)도 확인합니다")
    p.add_argument("--videos", nargs="+",
                   help="평가할 영상 파일 이름 (기본: 정답과 경고 기록에 나오는 영상 전부)")
    p.add_argument("--config", default=str(DEFAULT_CONFIG), help="설정 파일 경로 (eval.match_iou, eval.time_margin_sec)")
    p.add_argument("--match-iou", type=float, help="설정값 대신 쓸 IoU 기준")
    p.add_argument("--time-margin", type=float, help="설정값 대신 쓸 시간 여유(초)")
    p.add_argument("--details", action="store_true", help="경고·정답별 일치 결과를 모두 출력")
    return p.parse_args(argv)


def read_csv(path, required, label):
    """CSV를 읽어 dict 목록으로 반환합니다. 필요한 열이 없으면 빠진 열 이름과 함께 오류를 냅니다."""
    path = Path(path)
    if not path.is_file():
        raise EvalError(f"{label} 파일이 없습니다: {path}")
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        columns = [c.strip() for c in (reader.fieldnames or [])]
        missing = [c for c in required if c not in columns]
        if missing:
            raise EvalError(f"{label} 파일에 필요한 열이 없습니다: {', '.join(missing)} ({path})")
        return [{k.strip(): (v or "").strip() for k, v in row.items() if k is not None} for row in reader]


def to_float(row, key, label, line):
    try:
        return float(row[key])
    except ValueError:
        raise EvalError(f"{label} {line}번째 줄의 {key} 값이 숫자가 아닙니다: {row[key]!r}") from None


def video_name(path_text):
    # events.csv는 Windows 전체 경로를 쓰므로 \\와 / 모두 구분자로 봄
    return path_text.replace("\\", "/").rsplit("/", 1)[-1]


def load_gt(path):
    rows = read_csv(path, GT_COLUMNS, "정답")
    gt = []
    for i, r in enumerate(rows, start=2):  # 1번째 줄은 열 이름
        item = r["item"].lower()
        if item not in ITEMS:
            raise EvalError(f"정답 {i}번째 줄의 item은 helmet 또는 vest여야 합니다: {r['item']!r}")
        start, end = to_float(r, "start_sec", "정답", i), to_float(r, "end_sec", "정답", i)
        if end < start:
            raise EvalError(f"정답 {i}번째 줄의 end_sec가 start_sec보다 작습니다")
        box = tuple(to_float(r, k, "정답", i) for k in ("x1", "y1", "x2", "y2"))
        gt.append({"line": i, "video": video_name(r["video_file"]), "item": item,
                   "start": start, "end": end, "box": box})
    return gt


def load_events(path):
    # safety_app은 경고가 한 건도 없으면 events.csv를 만들지 않음 -> 경고 0건으로 봄
    if not Path(path).is_file():
        print(f"[경고] 경고 기록 파일이 없어 경고 0건으로 봅니다: {path}")
        return []
    rows = read_csv(path, EVENT_COLUMNS, "경고 기록")
    events = []
    for i, r in enumerate(rows, start=2):
        events.append({"line": i, "video": video_name(r["video_file"]), "item": r["item"].lower(),
                       "time": to_float(r, "time_sec", "경고 기록", i),
                       "frame": int(to_float(r, "frame_idx", "경고 기록", i)),
                       "track": int(to_float(r, "track_id", "경고 기록", i))})
    return events


def load_track_boxes(path):
    """(frame, id) -> (x1, y1, x2, y2). track-log는 x, y, w, h로 저장되어 있습니다."""
    rows = read_csv(path, TRACK_COLUMNS, "추적 기록")
    boxes = {}
    for i, r in enumerate(rows, start=2):
        x, y = to_float(r, "x", "추적 기록", i), to_float(r, "y", "추적 기록", i)
        w, h = to_float(r, "w", "추적 기록", i), to_float(r, "h", "추적 기록", i)
        boxes[(int(to_float(r, "frame", "추적 기록", i)), int(to_float(r, "id", "추적 기록", i)))] = (x, y, x + w, y + h)
    return boxes


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(gt, events, boxes, match_iou, time_margin):
    """경고와 정답을 일대일로 맞춥니다.

    가능한 (경고, 정답) 쌍을 모두 구한 뒤 IoU가 높은 쌍부터, 같으면 경고 시각이 정답 시작에 가까운 쌍부터 확정합니다.
    boxes가 None이면 박스 조건 (c)를 확인하지 않고 IoU는 None으로 둡니다.
    반환: (pairs, 일치하지 않은 경고 목록, 일치되지 않은 정답 목록). pairs 원소는 (경고, 정답, IoU).
    """
    candidates = []
    for ei, e in enumerate(events):
        box = boxes.get((e["frame"], e["track"])) if boxes is not None else None
        for gi, g in enumerate(gt):
            if e["video"] != g["video"] or e["item"] != g["item"]:
                continue
            if not (g["start"] <= e["time"] <= g["end"] + time_margin):
                continue
            if boxes is not None:
                if box is None:
                    continue  # 경고 시점의 박스를 찾지 못하면 위치를 확인할 수 없으므로 일치로 보지 않음
                overlap = iou(box, g["box"])
                if overlap < match_iou:
                    continue
            else:
                overlap = None
            candidates.append((-(overlap or 0.0), e["time"] - g["start"], ei, gi, overlap))

    candidates.sort()
    used_e, used_g, pairs = set(), set(), []
    for _, _, ei, gi, overlap in candidates:
        if ei in used_e or gi in used_g:
            continue
        used_e.add(ei)
        used_g.add(gi)
        pairs.append((events[ei], gt[gi], overlap))

    fp = [e for i, e in enumerate(events) if i not in used_e]
    fn = [g for i, g in enumerate(gt) if i not in used_g]
    return pairs, fp, fn


def summarize(pairs, fp, fn):
    """전체와 항목별 TP·FP·FN, precision, recall. 분모가 0이면 None."""
    def stats(tp, fp_, fn_):
        precision = tp / (tp + fp_) if tp + fp_ else None
        recall = tp / (tp + fn_) if tp + fn_ else None
        return {"tp": tp, "fp": fp_, "fn": fn_, "precision": precision, "recall": recall}

    result = {"all": stats(len(pairs), len(fp), len(fn))}
    for item in ITEMS:
        result[item] = stats(sum(1 for e, _, _ in pairs if e["item"] == item),
                             sum(1 for e in fp if e["item"] == item),
                             sum(1 for g in fn if g["item"] == item))
    return result


def fmt(value):
    return "N/A" if value is None else f"{value:.3f}"


def load_eval_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    ev = cfg.get("eval") or {}
    return float(ev.get("match_iou", 0.3)), float(ev.get("time_margin_sec", 2.0))


def main(argv=None):
    args = parse_args(argv)
    try:
        match_iou, time_margin = load_eval_config(args.config)
        if args.match_iou is not None:
            match_iou = args.match_iou
        if args.time_margin is not None:
            time_margin = args.time_margin

        gt = load_gt(args.gt)
        events = load_events(args.events)
        boxes = load_track_boxes(args.track_log) if args.track_log else None
    except EvalError as e:
        print(f"[오류] {e}", file=sys.stderr)
        return 1

    # 평가할 영상: --videos로 고르거나, 정답과 경고 기록에 나오는 영상 전부
    # (경고가 0건인 영상도 정답 구간은 FN으로 세야 하므로 정답 쪽 영상도 포함)
    all_videos = {e["video"] for e in events} | {g["video"] for g in gt}
    evaluated = sorted({video_name(v) for v in args.videos}) if args.videos else sorted(all_videos)
    gt = [g for g in gt if g["video"] in evaluated]
    events = [e for e in events if e["video"] in evaluated]
    gt_videos = {g["video"] for g in gt}
    no_gt = [v for v in evaluated if v not in gt_videos]
    # track-log에는 영상 이름이 없어 (프레임, ID)가 영상끼리 겹침 -> 박스 확인은 한 번에 영상 하나만
    if boxes is not None and len(evaluated) > 1:
        print("[오류] --track-log를 쓸 때는 영상 하나만 평가할 수 있습니다. --videos로 하나를 고르세요.", file=sys.stderr)
        return 1

    print(f"[설정] match_iou = {match_iou}, time_margin_sec = {time_margin}")
    print(f"[입력] 경고 {len(events)}건, 정답 구간 {len(gt)}개, 영상 {', '.join(evaluated) or '-'}")
    if boxes is None:
        print("[경고] --track-log가 없어 박스 IoU 조건 (c)를 확인하지 않습니다.")
    if no_gt:
        print(f"[참고] 정답 구간이 없는 영상 (미착용이 없는 영상이면 정상, 이 영상의 경고는 모두 FP): {', '.join(no_gt)}")
    skipped = sorted(all_videos - set(evaluated))
    if skipped:
        print(f"[참고] --videos에 없어 평가하지 않은 영상: {', '.join(skipped)}")

    pairs, fp, fn = match(gt, events, boxes, match_iou, time_margin)
    result = summarize(pairs, fp, fn)

    print()
    print("| 항목 | TP | FP | FN | precision | recall |")
    print("| --- | --- | --- | --- | --- | --- |")
    for key, name in (("helmet", "안전모"), ("vest", "조끼"), ("all", "전체")):
        r = result[key]
        print(f"| {name} | {r['tp']} | {r['fp']} | {r['fn']} | {fmt(r['precision'])} | {fmt(r['recall'])} |")

    if args.details:
        print()
        for e, g, overlap in pairs:
            print(f"TP  경고 {e['line']}줄 (ID {e['track']}, {e['item']}, {e['time']:.2f}s) = 정답 {g['line']}줄"
                  f" ({g['start']:.1f}~{g['end']:.1f}s, IoU {fmt(overlap)})")
        for e in fp:
            print(f"FP  경고 {e['line']}줄 (ID {e['track']}, {e['item']}, {e['time']:.2f}s, {e['video']})")
        for g in fn:
            print(f"FN  정답 {g['line']}줄 ({g['item']}, {g['start']:.1f}~{g['end']:.1f}s, {g['video']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
