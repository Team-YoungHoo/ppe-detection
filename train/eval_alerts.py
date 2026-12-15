"""EVL-03 작업자 단위 경고 정확도 평가.

시스템이 낸 경고(output/events.csv)가 사람이 만든 정답(미착용 구간)과 얼마나 맞는지
정밀도(precision)와 재현율(recall)로 계산한다. 목표는 각각 0.80 이상 (NFR-03).

사용법:
    python train/eval_alerts.py --gt <정답.csv> --case <영상 파일 이름> <결과 폴더> [--case ...]
                                [--iou 0.3] [--margin 2.0] [--out <일치 결과.csv>]
    예) python train/eval_alerts.py --gt train/eval/evalset_gt.csv \
            --case evalA.mp4 results/evalA --case evalB.mp4 results/evalB

    결과 폴더: safety_app --output <폴더> --track-log <폴더>/track.csv 로 만든 폴더
               (events.csv: 경고 기록, track.csv: 프레임별 작업자 박스)
    경고가 0건인 영상도 --case로 넣어야 오경보가 없다는 것이 평가에 들어간다.

정답 파일 (CSV, 미착용 구간 하나가 한 줄):
    video_file, item, start_sec, end_sec, x1, y1, x2, y2
    x1~y2: 구간 안에서 그 작업자의 대략적인 위치 (원본 프레임 픽셀)

일치 기준 (기능 명세 EVL-03):
    경고가 정답과 (a) 영상과 항목이 같고, (b) 경고 시각이 [start_sec, end_sec + margin] 안이고,
    (c) 경고 순간 작업자 박스와 정답 박스의 IoU가 iou 이상이면 일치(TP)
    정답 하나에는 경고 하나만 일치시킨다. 같은 구간에 경고가 또 나면(ID가 바뀐 중복 경고 등) 오경보(FP)
    일치하지 않은 경고 = FP, 일치되지 않은 정답 = FN
    precision = TP / (TP + FP), recall = TP / (TP + FN)

종료 코드: 0 정상, 2 입력 파일 오류 (없음, 열 누락, 값 오류)
"""
import argparse
import csv
import os
import sys

GT_COLUMNS = ["video_file", "item", "start_sec", "end_sec", "x1", "y1", "x2", "y2"]
EVENT_COLUMNS = ["event_id", "video_file", "frame_idx", "time_sec", "track_id", "item"]
TRACK_COLUMNS = ["frame", "id", "x", "y", "w", "h"]


class InputError(Exception):
    pass


def read_csv(path, required, what):
    if not os.path.exists(path):
        raise InputError(f"{what} 파일이 없음: {path}")
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        missing = [c for c in required if c not in header]
        if missing:
            raise InputError(f"{what} 파일에 열이 없음: {', '.join(missing)} ({path})")
        return list(reader)


def number(row, key, path):
    try:
        return float(row[key])
    except (TypeError, ValueError):
        raise InputError(f"숫자가 아닌 값: {key}={row.get(key)!r} ({path})")


def base_name(path):
    return os.path.basename(path.replace("\\", "/"))


def iou(a, b):
    """a, b = (x1, y1, x2, y2)"""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def load_gt(path):
    rows = []
    for r in read_csv(path, GT_COLUMNS, "정답"):
        start, end = number(r, "start_sec", path), number(r, "end_sec", path)
        if end < start:
            raise InputError(f"end_sec가 start_sec보다 작음: {r} ({path})")
        rows.append({
            "video": base_name(r["video_file"]), "item": r["item"].strip(), "start": start, "end": end,
            "box": tuple(number(r, k, path) for k in ("x1", "y1", "x2", "y2")),
        })
    return rows


def load_track_boxes(path):
    """(frame, track_id) -> (x1, y1, x2, y2)"""
    boxes = {}
    for r in read_csv(path, TRACK_COLUMNS, "추적 기록"):
        x, y, w, h = (number(r, k, path) for k in ("x", "y", "w", "h"))
        boxes[(int(number(r, "frame", path)), int(number(r, "id", path)))] = (x, y, x + w, y + h)
    return boxes


def find_box(boxes, frame, track_id, search=15):
    """경고 프레임의 작업자 박스. 그 프레임에 없으면 가까운 프레임에서 찾음"""
    for d in range(search + 1):
        for f in (frame - d, frame + d):
            if (f, track_id) in boxes:
                return boxes[(f, track_id)]
    return None


def load_alerts(video, result_dir):
    events_path = os.path.join(result_dir, "events.csv")
    track_path = os.path.join(result_dir, "track.csv")
    if not os.path.exists(events_path):
        # safety_app은 경고가 하나도 없으면 events.csv를 만들지 않을 수 있음
        print(f"[INFO] {video}: events.csv 없음 → 경고 0건으로 봄 ({events_path})")
        return []
    events = read_csv(events_path, EVENT_COLUMNS, "경고 기록")
    boxes = load_track_boxes(track_path) if events else {}
    alerts = []
    for e in events:
        frame, track_id = int(number(e, "frame_idx", events_path)), int(number(e, "track_id", events_path))
        box = find_box(boxes, frame, track_id)
        if box is None:
            print(f"[WARN] {video}: 경고 {e['event_id']}의 작업자 박스를 추적 기록에서 못 찾음 (IoU 0으로 계산)")
        alerts.append({
            "video": video, "event_id": e["event_id"], "time": number(e, "time_sec", events_path),
            "frame": frame, "track_id": track_id, "item": e["item"].strip(), "box": box,
        })
    return alerts


def match(gt, alerts, iou_min, margin):
    """경고를 시간 순서로 보며, 조건을 만족하는 아직 일치되지 않은 정답 중 IoU가 가장 큰 것과 짝지음"""
    used = set()
    results = []
    for a in sorted(alerts, key=lambda a: (a["video"], a["time"])):
        best, best_iou, reason = None, -1.0, "같은 영상·항목의 정답 구간 없음"
        for i, g in enumerate(gt):
            if g["video"] != a["video"] or g["item"] != a["item"]:
                continue
            if not (g["start"] <= a["time"] <= g["end"] + margin):
                reason = "정답 구간 밖의 시각" if best is None else reason
                continue
            v = iou(a["box"], g["box"]) if a["box"] else 0.0
            if v < iou_min:
                reason = f"위치 불일치 (IoU {v:.2f})" if best is None else reason
                continue
            if i in used:
                reason = "같은 정답에 이미 경고가 있음 (중복 경고)" if best is None else reason
                continue
            if v > best_iou:
                best, best_iou = i, v
        if best is not None:
            used.add(best)
            results.append({**a, "result": "TP", "gt_index": best, "iou": best_iou, "reason": ""})
        else:
            results.append({**a, "result": "FP", "gt_index": None, "iou": None, "reason": reason})
    missed = [i for i in range(len(gt)) if i not in used]
    return results, missed


def ratio(a, b):
    return a / b if b else float("nan")


def summarize(gt, results, missed, videos):
    rows = []
    for v in list(videos) + ["전체"]:
        sel = (lambda x: True) if v == "전체" else (lambda x, v=v: x == v)
        tp = sum(1 for r in results if sel(r["video"]) and r["result"] == "TP")
        fp = sum(1 for r in results if sel(r["video"]) and r["result"] == "FP")
        fn = sum(1 for i in missed if sel(gt[i]["video"]))
        rows.append((v, tp, fp, fn, ratio(tp, tp + fp), ratio(tp, tp + fn)))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description="EVL-03 작업자 단위 경고 정확도 평가")
    p.add_argument("--gt", required=True)
    p.add_argument("--case", nargs=2, action="append", metavar=("VIDEO", "RESULT_DIR"), required=True)
    p.add_argument("--iou", type=float, default=0.3, help="eval.match_iou (기본 0.3)")
    p.add_argument("--margin", type=float, default=2.0, help="eval.time_margin_sec (기본 2.0)")
    p.add_argument("--out", help="경고별 일치 결과를 저장할 CSV")
    args = p.parse_args(argv)

    try:
        gt = load_gt(args.gt)
        videos = [base_name(v) for v, _ in args.case]
        alerts = []
        for v, d in args.case:
            alerts += load_alerts(base_name(v), d)
    except InputError as e:
        print(f"[ERROR] {e}")
        return 2

    unknown = sorted({g["video"] for g in gt} - set(videos))
    if unknown:
        print(f"[WARN] 정답에는 있지만 --case로 넣지 않은 영상: {', '.join(unknown)} (평가에서 뺌)")
        gt = [g for g in gt if g["video"] in videos]

    results, missed = match(gt, alerts, args.iou, args.margin)

    print(f"\n일치 기준: IoU >= {args.iou}, 시간 여유 {args.margin}초\n")
    print("경고별 결과")
    for r in results:
        g = gt[r["gt_index"]] if r["gt_index"] is not None else None
        detail = (f"정답 {g['start']:.1f}~{g['end']:.1f}s, IoU {r['iou']:.2f}" if g else r["reason"])
        print(f"  {r['result']}  {r['video']} {r['time']:7.1f}s  ID {r['track_id']:<3} {r['item']:<6}  {detail}")
    for i in missed:
        g = gt[i]
        print(f"  FN  {g['video']} {g['start']:7.1f}s~{g['end']:.1f}s  {g['item']:<6}  경고 없음")

    print("\n영상별 요약")
    print(f"  {'영상':<12}{'TP':>4}{'FP':>4}{'FN':>4}{'정밀도':>9}{'재현율':>9}")
    for v, tp, fp, fn, pr, rc in summarize(gt, results, missed, videos):
        fmt = lambda x: "  -  " if x != x else f"{x:.3f}"
        print(f"  {v:<12}{tp:>4}{fp:>4}{fn:>4}{fmt(pr):>9}{fmt(rc):>9}")

    if args.out:
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["result", "video_file", "event_id", "time_sec", "track_id", "item", "gt_start", "gt_end",
                        "iou", "reason"])
            for r in results:
                g = gt[r["gt_index"]] if r["gt_index"] is not None else None
                w.writerow([r["result"], r["video"], r["event_id"], f"{r['time']:.3f}", r["track_id"], r["item"],
                            f"{g['start']:.3f}" if g else "", f"{g['end']:.3f}" if g else "",
                            f"{r['iou']:.3f}" if r["iou"] is not None else "", r["reason"]])
            for i in missed:
                g = gt[i]
                w.writerow(["FN", g["video"], "", "", "", g["item"], f"{g['start']:.3f}", f"{g['end']:.3f}", "",
                            "경고 없음"])
        print(f"\n[INFO] 저장: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
