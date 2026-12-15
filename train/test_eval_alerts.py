"""EVL-03 평가 스크립트 검증: 손으로 만든 작은 정답·경고 예제로 기대값이 나오는지 확인한다.

실행: python train/test_eval_alerts.py
"""
import contextlib
import io
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_alerts as ev  # noqa: E402

GT = """video_file,item,start_sec,end_sec,x1,y1,x2,y2
v1.mp4,helmet,10,20,100,100,200,400
v1.mp4,vest,30,40,100,100,200,400
v1.mp4,helmet,50,60,100,100,200,400
v2.mp4,helmet,10,20,400,100,500,400
"""

EVENTS_HEADER = "event_id,video_file,frame_idx,time_sec,track_id,item,not_wearing_ratio,capture_path\n"
TRACK_HEADER = "frame,id,state,x,y,w,h\n"


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


class EvalAlertsTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="evl03_")
        self.gt = os.path.join(self.dir, "gt.csv")
        write(self.gt, GT)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def case(self, name, events, tracks):
        d = os.path.join(self.dir, name)
        write(os.path.join(d, "events.csv"), EVENTS_HEADER + events)
        write(os.path.join(d, "track.csv"), TRACK_HEADER + tracks)
        return d

    def run_eval(self, *cases, **kw):
        argv = ["--gt", self.gt]
        for v, d in cases:
            argv += ["--case", v, d]
        for k, v in kw.items():
            argv += [f"--{k}", str(v)]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = ev.main(argv)
        return code, out.getvalue()

    def test_iou(self):
        self.assertAlmostEqual(ev.iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertAlmostEqual(ev.iou((0, 0, 10, 10), (5, 0, 15, 10)), 50 / 150)
        self.assertEqual(ev.iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)

    def test_counts(self):
        # v1: 경고 6건
        #   1  12s helmet ID1 맞는 위치          → TP (정답 1)
        #   2  13s helmet ID5 같은 사람 중복 경고 → FP (정답 1은 이미 일치)
        #   3  31s helmet ID1 항목이 다름         → FP
        #   4  41.5s vest ID1 끝 + 2초 여유 안    → TP (정답 2)
        #   5  52s helmet ID2 위치가 다른 사람    → FP (IoU 0)
        #   6  70s helmet ID1 구간 밖            → FP
        #   정답 3 (50~60 helmet)은 맞는 위치의 경고가 없음 → FN
        # v2: 경고 없음 → 정답 1개 FN
        # v3: 정답 없는 영상(계속 착용)의 경고 1건 → FP
        v1 = self.case("v1",
            "1,C:/x/v1.mp4,120,12.0,1,helmet,1.0,a.jpg\n"
            "2,C:/x/v1.mp4,130,13.0,5,helmet,1.0,b.jpg\n"
            "3,C:/x/v1.mp4,310,31.0,1,helmet,1.0,c.jpg\n"
            "4,C:/x/v1.mp4,415,41.5,1,vest,1.0,d.jpg\n"
            "5,C:/x/v1.mp4,520,52.0,2,helmet,1.0,e.jpg\n"
            "6,C:/x/v1.mp4,700,70.0,1,helmet,1.0,f.jpg\n",
            "120,1,CONFIRMED,105,95,100,300\n"
            "130,5,CONFIRMED,100,100,100,300\n"
            "310,1,CONFIRMED,100,100,100,300\n"
            "414,1,CONFIRMED,100,100,100,300\n"    # 경고 프레임(415)에 없으면 가까운 프레임을 씀
            "520,2,CONFIRMED,400,100,100,300\n"
            "700,1,CONFIRMED,100,100,100,300\n")
        v2 = os.path.join(self.dir, "v2_empty")   # events.csv가 없는 폴더
        v3 = self.case("v3", "1,v3.mp4,50,5.0,1,vest,1.0,g.jpg\n", "50,1,CONFIRMED,0,0,50,50\n")
        out_csv = os.path.join(self.dir, "match.csv")
        code, text = self.run_eval(("v1.mp4", v1), ("v2.mp4", v2), ("v3.mp4", v3), out=out_csv)
        self.assertEqual(code, 0, text)

        gt = ev.load_gt(self.gt)
        alerts = ev.load_alerts("v1.mp4", v1) + ev.load_alerts("v2.mp4", v2) + ev.load_alerts("v3.mp4", v3)
        results, missed = ev.match(gt, alerts, 0.3, 2.0)
        self.assertEqual([r["result"] for r in results if r["video"] == "v1.mp4"],
                         ["TP", "FP", "FP", "TP", "FP", "FP"])
        rows = {r[0]: r[1:] for r in ev.summarize(gt, results, missed, ["v1.mp4", "v2.mp4", "v3.mp4"])}
        self.assertEqual(rows["v1.mp4"][:3], (2, 4, 1))
        self.assertEqual(rows["v2.mp4"][:3], (0, 0, 1))
        self.assertEqual(rows["v3.mp4"][:3], (0, 1, 0))
        tp, fp, fn, pr, rc = rows["전체"]
        self.assertEqual((tp, fp, fn), (2, 5, 2))
        self.assertAlmostEqual(pr, 2 / 7)
        self.assertAlmostEqual(rc, 2 / 4)
        self.assertTrue(os.path.exists(out_csv))

    def test_margin_option(self):
        # 끝 + 2초를 넘는 경고는 기본값에서는 FP, 여유를 늘리면 TP
        d = self.case("m", "1,v1.mp4,230,23.0,1,helmet,1.0,a.jpg\n", "230,1,CONFIRMED,100,100,100,300\n")
        gt = [g for g in ev.load_gt(self.gt) if g["video"] == "v1.mp4"]
        alerts = ev.load_alerts("v1.mp4", d)
        self.assertEqual(ev.match(gt, alerts, 0.3, 2.0)[0][0]["result"], "FP")
        self.assertEqual(ev.match(gt, alerts, 0.3, 5.0)[0][0]["result"], "TP")

    def test_missing_column(self):
        write(self.gt, "video_file,item,start_sec,x1,y1,x2,y2\nv1.mp4,helmet,1,0,0,1,1\n")
        code, text = self.run_eval(("v1.mp4", self.dir))
        self.assertEqual(code, 2)
        self.assertIn("end_sec", text)

    def test_missing_gt_file(self):
        os.remove(self.gt)
        code, text = self.run_eval(("v1.mp4", self.dir))
        self.assertEqual(code, 2)
        self.assertIn("정답 파일이 없음", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
