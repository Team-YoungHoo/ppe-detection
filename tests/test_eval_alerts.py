"""EVL-03 평가 스크립트(train/eval_alerts.py) 테스트.

손으로 만든 짧은 정답·경고 예제로 TP·FP·FN과 precision·recall이 기대값과 같은지 확인합니다.
실행 (저장소 루트에서): python tests/test_eval_alerts.py   (pytest로도 실행됩니다)
"""

import contextlib
import io
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))

import eval_alerts as ea  # noqa: E402

GT_HEADER = "video_file,item,start_sec,end_sec,x1,y1,x2,y2\n"
EV_HEADER = "event_id,video_file,frame_idx,time_sec,track_id,item,not_wearing_ratio,capture_path\n"
TR_HEADER = "frame,id,state,x,y,w,h\n"


def write(folder, name, text):
    path = Path(folder) / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def run(argv):
    """main()을 실행하고 (종료 코드, 표준 출력, 표준 오류)를 반환합니다."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = ea.main(argv)
    return code, out.getvalue(), err.getvalue()


def make_case(folder):
    """정답 3개(a.mp4 조끼 2, b.mp4 안전모 1), 경고 4개.

    - 경고 1: a.mp4 조끼 5.0s, ID 1 -> 정답 1 (2~6s, 왼쪽 사람)과 일치 (TP)
    - 경고 2: a.mp4 조끼 13.5s, ID 2 -> 정답 2 (8~12s) 끝 + 여유 2s 안, 오른쪽 사람 (TP)
    - 경고 3: a.mp4 안전모 5.0s, ID 1 -> 항목이 다른 정답만 있음 (FP)
    - 경고 4: a.mp4 조끼 5.5s, ID 3 -> 시간은 정답 1과 맞지만 위치가 다름 (IoU 0, 박스 확인 시 FP)
    - 정답 3: b.mp4 안전모 -> b.mp4는 경고가 없음 (FN)
    """
    gt = write(folder, "gt.csv", GT_HEADER
               + "C:/videos/a.mp4,vest,2,6,0,0,100,200\n"
               + "a.mp4,vest,8,12,300,0,400,200\n"
               + "b.mp4,helmet,1,3,0,0,50,50\n")
    events = write(folder, "events.csv", EV_HEADER
                   + "1,C:\\videos\\a.mp4,125,5.000,1,vest,1.000,cap1.jpg\n"
                   + "2,C:\\videos\\a.mp4,337,13.500,2,vest,0.800,cap2.jpg\n"
                   + "3,C:\\videos\\a.mp4,125,5.000,1,helmet,1.000,cap3.jpg\n"
                   + "4,C:\\videos\\a.mp4,137,5.500,3,vest,0.900,cap4.jpg\n")
    tracks = write(folder, "tracks.csv", TR_HEADER
                   + "125,1,CONFIRMED,5,5,90,190\n"       # 정답 1 박스와 거의 같음
                   + "337,2,CONFIRMED,310,10,90,190\n"    # 정답 2 박스와 거의 같음
                   + "137,3,CONFIRMED,600,0,100,200\n")   # 어떤 정답과도 안 겹침
    return gt, events, tracks


def test_iou():
    assert ea.iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert ea.iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert abs(ea.iou((0, 0, 10, 10), (5, 0, 15, 10)) - 50 / 150) < 1e-9


def test_with_boxes():
    with tempfile.TemporaryDirectory() as d:
        gt, events, tracks = make_case(d)
        code, out, _ = run(["--gt", gt, "--events", events, "--track-log", tracks, "--videos", "a.mp4"])
        assert code == 0, out
        # a.mp4만 평가: 정답 2개, 경고 4개 -> TP 2 (경고 1, 2), FP 2 (경고 3, 4), FN 0
        assert "| 조끼 | 2 | 1 | 0 | 0.667 | 1.000 |" in out, out
        assert "| 안전모 | 0 | 1 | 0 | 0.000 | N/A |" in out, out
        assert "| 전체 | 2 | 2 | 0 | 0.500 | 1.000 |" in out, out


def test_without_boxes_all_videos():
    with tempfile.TemporaryDirectory() as d:
        gt, events, _ = make_case(d)
        code, out, _ = run(["--gt", gt, "--events", events])
        assert code == 0, out
        assert "박스 IoU 조건 (c)를 확인하지 않습니다" in out
        # 박스를 안 보면 경고 1과 4가 정답 1을 두고 경쟁 -> 하나만 TP (일대일), 나머지 FP
        # b.mp4 정답은 경고가 없어 FN
        assert "| 조끼 | 2 | 1 | 0 | 0.667 | 1.000 |" in out, out
        assert "| 안전모 | 0 | 1 | 1 | 0.000 | 0.000 |" in out, out
        assert "| 전체 | 2 | 2 | 1 | 0.500 | 0.667 |" in out, out


def test_time_margin():
    with tempfile.TemporaryDirectory() as d:
        gt, events, tracks = make_case(d)
        # 여유를 1초로 줄이면 경고 2 (13.5s, 정답 끝 12s)가 FP가 되고 정답 2는 FN
        code, out, _ = run(["--gt", gt, "--events", events, "--track-log", tracks, "--videos", "a.mp4",
                            "--time-margin", "1"])
        assert code == 0, out
        assert "| 조끼 | 1 | 2 | 1 | 0.333 | 0.500 |" in out, out


def test_missing_events_file_means_no_alerts():
    with tempfile.TemporaryDirectory() as d:
        gt, _, _ = make_case(d)
        code, out, _ = run(["--gt", gt, "--events", str(Path(d) / "none.csv")])
        assert code == 0, out
        assert "경고 0건으로 봅니다" in out
        assert "| 전체 | 0 | 0 | 3 | N/A | 0.000 |" in out, out


def test_missing_gt_column():
    with tempfile.TemporaryDirectory() as d:
        _, events, _ = make_case(d)
        gt = write(d, "gt_bad.csv", "video_file,item,start_sec,x1,y1,x2,y2\na.mp4,vest,1,0,0,1,1\n")
        code, _, err = run(["--gt", gt, "--events", events])
        assert code == 1
        assert "end_sec" in err, err


def test_missing_gt_file():
    with tempfile.TemporaryDirectory() as d:
        _, events, _ = make_case(d)
        code, _, err = run(["--gt", str(Path(d) / "none.csv"), "--events", events])
        assert code == 1
        assert "정답 파일이 없습니다" in err, err


def test_track_log_needs_one_video():
    with tempfile.TemporaryDirectory() as d:
        gt, events, tracks = make_case(d)
        code, _, err = run(["--gt", gt, "--events", events, "--track-log", tracks])
        assert code == 1
        assert "영상 하나만" in err, err


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"OK  {t.__name__}")
    print(f"{len(tests)} tests passed")
