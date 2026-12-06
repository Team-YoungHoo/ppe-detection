// ALM-01~04 단위 테스트 (src/alert/AlertManager, CaptureWriter, EventLogger)
//
// 사용법: test_alert
// 가짜 경고 이벤트로 중복 처리, 배너, 캡처 저장, CSV 기록을 검사함 (모델·카메라 불필요)
// 임시 폴더에 ppe_test_alert 폴더를 만들었다가 끝나면 지움

#include "alert/AlertManager.h"
#include "alert/CaptureWriter.h"
#include "alert/EventLogger.h"

#include <opencv2/imgcodecs.hpp>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_failed = 0;

void check(bool ok, const std::string& name)
{
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << name << "\n";
    if (!ok) ++g_failed;
}

const JudgeState OK = JudgeState::OK, V = JudgeState::VIOLATION, S = JudgeState::SUSPECT,
                 U = JudgeState::UNKNOWN;

AlertEvent event(int event_id, int track_id, const std::string& item, double time_sec = 1.0)
{
    return { event_id, track_id, item, static_cast<int>(time_sec * 10), time_sec, 0.9f };
}

std::vector<std::string> readLines(const fs::path& path)
{
    std::ifstream in(path, std::ios::binary);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) lines.push_back(line);
    return lines;
}

void testMessage()
{
    check(AlertManager::message(event(1, 3, "helmet")) == "[ALERT] ID 3: No helmet", "message: helmet");
    check(AlertManager::message(event(1, 12, "vest")) == "[ALERT] ID 12: No vest", "message: vest");
}

void testDuplicate()
{
    AlertManager m;
    check(m.update({ event(1, 1, "helmet") }, { { 1, V, OK } }, 1.0).size() == 1, "first alert is accepted");
    check(m.update({ event(2, 1, "helmet") }, { { 1, V, OK } }, 2.0).empty(), "same id and item is ignored");
    check(m.update({ event(3, 1, "vest") }, { { 1, V, V } }, 2.1).size() == 1, "same id, other item is accepted");
    check(m.update({ event(4, 2, "helmet") }, { { 1, V, V }, { 2, V, OK } }, 2.2).size() == 1,
        "other id, same item is accepted");
    check(m.update({ event(5, 3, "helmet"), event(6, 3, "helmet") }, { { 3, V, OK } }, 2.3).size() == 1,
        "two same events in one frame: one is accepted");
    check(m.history().size() == 4, "history keeps accepted alerts only");
}

void testRelease()
{
    AlertManager m;
    m.update({ event(1, 1, "helmet") }, { { 1, V, OK } }, 1.0);
    m.update({}, { { 1, V, OK } }, 5.0);
    check(m.update({ event(2, 1, "helmet") }, { { 1, V, OK } }, 6.0).empty(), "still VIOLATION: no new alert");

    m.update({}, { { 1, OK, OK } }, 7.0);
    check(m.update({ event(3, 1, "helmet") }, { { 1, V, OK } }, 9.0).size() == 1,
        "back to OK then off again: new alert");

    // 다른 항목의 상태는 해제에 영향을 주지 않음
    AlertManager v;
    v.update({ event(1, 1, "vest") }, { { 1, OK, V } }, 1.0);
    v.update({}, { { 1, OK, V } }, 2.0);
    check(v.update({ event(2, 1, "vest") }, { { 1, OK, V } }, 3.0).empty(), "helmet OK does not release vest");

    // UNKNOWN·SUSPECT는 상태 머신이 VIOLATION을 빠져나온 뒤에만 나옴
    AlertManager u;
    u.update({ event(1, 1, "helmet") }, { { 1, V, OK } }, 1.0);
    u.update({}, { { 1, U, OK } }, 2.0);
    check(u.update({ event(2, 1, "helmet") }, { { 1, V, OK } }, 3.0).size() == 1, "UNKNOWN releases");
    AlertManager s;
    s.update({ event(1, 1, "helmet") }, { { 1, V, OK } }, 1.0);
    s.update({}, { { 1, S, OK } }, 2.0);
    check(s.update({ event(2, 1, "helmet") }, { { 1, V, OK } }, 3.0).size() == 1, "SUSPECT releases");

    // 트랙이 삭제되면 해제됨
    AlertManager d;
    d.update({ event(1, 1, "helmet") }, { { 1, V, OK } }, 1.0);
    d.update({}, {}, 2.0);
    check(d.update({ event(2, 1, "helmet") }, { { 1, V, OK } }, 3.0).size() == 1, "deleted track releases");

    d.reset();
    check(d.history().empty() && d.activeBanners(3.0).empty(), "reset clears everything");
}

void testBanner()
{
    AlertManager m;
    m.update({ event(1, 1, "helmet") }, { { 1, V, OK } }, 10.0);
    check(m.activeBanners(10.0) == std::vector<std::string>{ "[ALERT] ID 1: No helmet" }, "banner: shown at once");
    check(m.activeBanners(12.9).size() == 1, "banner: still shown at 2.9 s");
    check(m.activeBanners(13.0).empty(), "banner: gone after 3.0 s");
    check(m.activeBanners(9.0).empty(), "banner: not shown before it started");

    AlertOptions few;
    few.max_banners = 2;
    AlertManager many(few);
    many.update({ event(1, 1, "helmet"), event(2, 2, "helmet"), event(3, 3, "vest") },
        { { 1, V, OK }, { 2, V, OK }, { 3, OK, V } }, 1.0);
    const auto shown = many.activeBanners(1.0);
    check(shown.size() == 2 && shown[0] == "[ALERT] ID 2: No helmet" && shown[1] == "[ALERT] ID 3: No vest",
        "banner: only the newest max_banners");

    AlertOptions off;
    off.banner_sec = 0.0;
    AlertManager none(off);
    check(none.update({ event(1, 1, "helmet") }, { { 1, V, OK } }, 1.0).size() == 1
            && none.activeBanners(1.0).empty(),
        "banner_sec 0: alert is accepted but no banner");

    // 오래된 배너는 update 때 지워짐
    AlertManager old;
    old.update({ event(1, 1, "helmet") }, { { 1, V, OK } }, 1.0);
    old.update({}, { { 1, V, OK } }, 100.0);
    check(old.activeBanners(1.5).empty(), "banner: removed after it expired");

    const cv::Mat black(240, 320, CV_8UC3, cv::Scalar(0, 0, 0));
    const cv::Mat drawn = drawAlertBanners(black, { "[ALERT] ID 1: No helmet" });
    check(cv::countNonZero(black.reshape(1)) == 0, "draw: original frame is not changed");
    check(drawn.size() == black.size() && drawn.at<cv::Vec3b>(50, 300)[2] > 100
            && drawn.at<cv::Vec3b>(10, 300) == cv::Vec3b(0, 0, 0) && drawn.at<cv::Vec3b>(120, 300) == cv::Vec3b(0, 0, 0),
        "draw: red band below the FPS text only");
    check(drawAlertBanners(black, {}).size() == black.size(), "draw: no banner returns the frame");
    check(drawAlertBanners(cv::Mat(), { "x" }).empty(), "draw: empty frame is safe");
    check(drawAlertBanners(cv::Mat(20, 20, CV_8UC3), { "x", "y" }).size() == cv::Size(20, 20),
        "draw: tiny frame is safe");
    check(drawAlertBanners(cv::Mat(240, 320, CV_8UC1, cv::Scalar(0)), { "x" }).channels() == 3,
        "draw: gray frame becomes color");
}

void testSourceName()
{
    check(CaptureWriter::sourceName("C:/videos/site 1.mp4") == "site_1", "source name: space becomes _");
    check(CaptureWriter::sourceName("C:\\videos\\pexels_20109885.mp4") == "pexels_20109885",
        "source name: windows path");
    check(CaptureWriter::sourceName("0") == "camera0", "source name: camera number");
    check(CaptureWriter::sourceName(u8"현장_1.avi") == "___1", "source name: each korean letter becomes one _");
    check(CaptureWriter::sourceName("") == "video" && CaptureWriter::sourceName("C:/v/.mp4") == "_mp4",
        "source name: never empty");
}

void testCapture(const fs::path& root)
{
    AlertOptions o;
    o.capture_dir = (root / "captures").u8string();
    const CaptureWriter w(o, "site1");
    const AlertEvent e = event(1, 4, "helmet", 12.34);
    check(w.fileName(e) == "site1_12.3s_ID4_helmet.jpg", "capture: file name");

    const cv::Mat frame(120, 160, CV_8UC3, cv::Scalar(0, 128, 255));
    const std::string path = w.save(frame, e);
    check(!path.empty() && fs::exists(fs::u8path(path)), "capture: folder is made and file is saved");

    std::ifstream in(fs::u8path(path), std::ios::binary);
    const std::vector<uchar> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const cv::Mat back = cv::imdecode(bytes, cv::IMREAD_COLOR);
    check(back.size() == frame.size(), "capture: saved file is a readable JPEG");

    check(w.save(cv::Mat(), e).empty(), "capture: empty frame returns empty path");

    // 저장 폴더 자리에 파일이 있으면 실패하지만 멈추지 않음
    std::ofstream(root / "blocked").put('x');
    AlertOptions bad;
    bad.capture_dir = (root / "blocked").u8string();
    check(CaptureWriter(bad, "site1").save(frame, e).empty(), "capture: failure returns empty path");
}

void testLogger(const fs::path& root)
{
    AlertOptions o;
    o.csv_path = (root / "logs" / "events.csv").u8string();
    {
        EventLogger log(o, "C:/videos/a,b.mp4");
        check(log.log(event(1, 4, "helmet", 3.7), "output/captures/x.jpg"), "log: first row is written");
        check(log.log(event(2, 5, "vest", 4.25), ""), "log: second row is written");
    }
    auto lines = readLines(fs::u8path(o.csv_path));
    check(lines.size() == 3 && lines[0] == EventLogger::header(), "log: header once and one line per alert");
    check(lines.size() == 3 && lines[1] == "1,\"C:/videos/a,b.mp4\",37,3.700,4,helmet,0.900,output/captures/x.jpg",
        "log: columns and quoting");
    check(lines.size() == 3 && lines[2].substr(lines[2].size() - 1) == ",", "log: failed capture leaves path empty");

    {
        EventLogger again(o, "0");
        again.log(event(1, 1, "helmet"), "");
    }
    lines = readLines(fs::u8path(o.csv_path));
    check(lines.size() == 4 && lines[3].rfind("1,0,", 0) == 0, "log: next run appends without a new header");

    // 열 수 없으면 메모리에 두었다가 다시 시도함
    std::ofstream(root / "stuck").put('x');
    AlertOptions blocked;
    blocked.csv_path = (root / "stuck" / "events.csv").u8string();
    {
        EventLogger log(blocked, "v.mp4");
        check(!log.log(event(1, 1, "helmet"), "") && log.pending() == 1, "log: failure keeps the row in memory");
        check(!log.log(event(2, 2, "vest"), "") && log.pending() == 2, "log: rows keep piling up");
        fs::remove(root / "stuck");
        check(log.close() && log.pending() == 0, "log: close saves the kept rows");
    }
    lines = readLines(fs::u8path(blocked.csv_path));
    check(lines.size() == 3 && lines[1].rfind("1,", 0) == 0 && lines[2].rfind("2,", 0) == 0,
        "log: kept rows are saved in order");
}

void testValidate()
{
    std::string error;
    check(AlertOptions().validate(error), "options: defaults are valid");
    AlertOptions o;
    o.banner_sec = -1.0;
    check(!o.validate(error), "options: negative banner_sec is rejected");
    o = AlertOptions();
    o.jpeg_quality = 101;
    check(!o.validate(error), "options: jpeg_quality above 100 is rejected");
    o = AlertOptions();
    o.csv_path.clear();
    check(!o.validate(error), "options: empty csv_path is rejected");
    o = AlertOptions();
    o.max_banners = 0;
    check(!o.validate(error), "options: max_banners 0 is rejected");
}

}  // namespace 끝

int main()
{
    // 사용자 폴더 이름이 한글이어도 되는지 함께 검사됨
    const fs::path root = fs::temp_directory_path() / "ppe_test_alert";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root, ec);

    testMessage();
    testDuplicate();
    testRelease();
    testBanner();
    testSourceName();
    testCapture(root);
    testLogger(root);
    testValidate();

    fs::remove_all(root, ec);
    std::cout << (g_failed == 0 ? "\nALL PASSED\n" : "\nFAILED: " + std::to_string(g_failed) + "\n");
    return g_failed == 0 ? 0 : 1;
}
