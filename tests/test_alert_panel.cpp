// UI-03 단위 테스트 (src/ui/AlertPanel)
//
// 사용법:
//   test_alert_panel   코드로 만든 경고 기록으로 전체 검사 (모델 파일 불필요)

#include "ui/AlertPanel.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_failed = 0;

const cv::Vec3b kPanel(40, 40, 40);  // AlertPanel 배경색

void check(bool ok, const std::string& name)
{
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << name << "\n";
    if (!ok) ++g_failed;
}

AlertEvent alert(int event_id, int track_id, const std::string& item, double time_sec)
{
    return { event_id, track_id, item, 0, time_sec, 1.0f };
}

// 영역 안에서 패널 배경과 다른 픽셀 수 (글자가 그려졌는지 확인)
int textPixels(const cv::Mat& image, const cv::Rect& area)
{
    int count = 0;
    for (int y = area.y; y < area.y + area.height; ++y) {
        for (int x = area.x; x < area.x + area.width; ++x) {
            if (image.at<cv::Vec3b>(y, x) != kPanel) ++count;
        }
    }
    return count;
}

void testLine()
{
    check(alertLine(alert(1, 3, "helmet", 83.7)) == "[01:23] ID 3 No helmet", "line: [mm:ss] ID n No helmet");
    check(alertLine(alert(1, 12, "vest", 5.0)) == "[00:05] ID 12 No vest", "line: vest -> No vest");
    check(alertLine(alert(1, 1, "helmet", 0.0)) == "[00:00] ID 1 No helmet", "line: time 0 -> 00:00");
    check(alertLine(alert(1, 1, "helmet", 59.99)) == "[00:59] ID 1 No helmet", "line: seconds are cut, not rounded");
    check(alertLine(alert(1, 1, "helmet", 3725.0)) == "[62:05] ID 1 No helmet", "line: over 1 hour -> minutes keep counting");
    check(alertLine(alert(1, 1, "helmet", -3.0)) == "[00:00] ID 1 No helmet", "line: negative time -> 00:00");
    check(alertLine(alert(1, 1, "helmet", std::numeric_limits<double>::quiet_NaN())) == "[00:00] ID 1 No helmet",
        "line: NaN time -> 00:00");
}

void testLines()
{
    const std::vector<std::string> empty = alertPanelLines({}, 10);
    check(empty.size() == 1 && empty[0] == "No alerts", "lines: no alerts -> 'No alerts'");

    // 경고 12건: 최근 10건만, 최신순
    std::vector<AlertEvent> history;
    for (int i = 1; i <= 12; ++i) history.push_back(alert(i, i, "helmet", i * 10.0));
    const std::vector<std::string> lines = alertPanelLines(history, 10);
    check(lines.size() == 10, "lines: 12 alerts -> 10 rows (max_rows)");
    check(lines.front() == "[02:00] ID 12 No helmet", "lines: newest alert on top");
    check(lines.back() == "[00:30] ID 3 No helmet", "lines: oldest 2 alerts dropped (ID 1, 2)");

    // 경고가 max_rows보다 적으면 전부
    check(alertPanelLines({ alert(1, 5, "vest", 1.0) }, 10).size() == 1, "lines: 1 alert -> 1 row");
    // max_rows 설정을 따름
    check(alertPanelLines(history, 3).size() == 3, "lines: max_rows 3 -> 3 rows");
    check(alertPanelLines(history, 0).empty(), "lines: max_rows 0 -> no rows");
}

void testFit()
{
    const double scale = 0.6;
    const std::string text = "[01:23] ID 3 No helmet";
    check(fitText(text, 1000, scale) == text, "fit: short text unchanged");

    const std::string cut = fitText(text, 120, scale);
    check(cut.size() > 3 && cut.substr(cut.size() - 3) == "..." && cut.size() < text.size() + 3,
        "fit: long text ends with '...'");
    check(text.compare(0, cut.size() - 3, cut, 0, cut.size() - 3) == 0, "fit: keeps the beginning of the text");

    int baseline = 0;
    const int width = cv::getTextSize(cut, cv::FONT_HERSHEY_SIMPLEX, scale, 1, &baseline).width;
    check(width <= 120, "fit: result fits in the width");
    check(fitText(text, 5, scale).empty(), "fit: no room even for '...' -> empty");
}

// 영역 안 글자 픽셀 중 가장 밝은 픽셀 (글자는 부드럽게 그려져 정확한 색이 거의 없으므로 가장 진한 점을 봄)
cv::Vec3b brightest(const cv::Mat& image, const cv::Rect& area)
{
    cv::Vec3b best = kPanel;
    for (int y = area.y; y < area.y + area.height; ++y) {
        for (int x = area.x; x < area.x + area.width; ++x) {
            const cv::Vec3b p = image.at<cv::Vec3b>(y, x);
            if (p[0] + p[2] > best[0] + best[2]) best = p;
        }
    }
    return best;
}

// 핑크(255,0,255): 파랑·빨강은 높고 초록은 배경(40) 이하
bool isPink(const cv::Vec3b& p) { return p[0] > 150 && p[2] > 150 && p[1] <= 45; }
// 밝은 파랑(255,170,0): 파랑이 높고 초록은 중간, 빨강은 배경(40) 이하
bool isBrightBlue(const cv::Vec3b& p) { return p[0] > 150 && p[1] > 70 && p[2] <= 45; }

void testColors()
{
    const RenderOptions options;
    const auto pixel = [](const cv::Scalar& c) {
        return cv::Vec3b(static_cast<uchar>(c[0]), static_cast<uchar>(c[1]), static_cast<uchar>(c[2]));
    };
    check(pixel(alertColor(alert(1, 1, "helmet", 0.0), options)) == cv::Vec3b(255, 0, 255), "color: No helmet -> pink");
    check(pixel(alertColor(alert(1, 1, "vest", 0.0), options)) == cv::Vec3b(255, 170, 0), "color: No vest -> bright blue");
    check(pixel(alertColor(alert(1, 1, "other", 0.0), options)) == cv::Vec3b(255, 255, 255), "color: unknown item -> white");

    // 실제 그림: 최신(맨 위) 줄은 조끼라 밝은 파랑, 둘째 줄은 안전모라 핑크
    const cv::Mat frame(240, 320, CV_8UC3, cv::Scalar(10, 20, 30));
    const cv::Mat view = drawAlertPanel(frame, { alert(1, 1, "helmet", 1.0), alert(2, 2, "vest", 2.0) }, options);
    int baseline = 0;
    const int text_h = cv::getTextSize("[00:00] ID 0", cv::FONT_HERSHEY_SIMPLEX, options.font_scale, 1, &baseline).height;
    const int row_h = text_h + baseline + 10;
    const cv::Rect row1(frame.cols, 0, options.panel_w, 10 + text_h + baseline);
    const cv::Rect row2(frame.cols, row1.height, options.panel_w, row_h);
    check(isBrightBlue(brightest(view, row1)), "color: first row (newest, vest) drawn in bright blue");
    check(isPink(brightest(view, row2)), "color: second row (helmet) drawn in pink");
}

void testPanel()
{
    const cv::Mat frame(240, 320, CV_8UC3, cv::Scalar(10, 20, 30));
    const cv::Mat original = frame.clone();
    const RenderOptions options;

    std::vector<AlertEvent> history;
    for (int i = 1; i <= 3; ++i) history.push_back(alert(i, i, "helmet", i * 10.0));
    const cv::Mat view = drawAlertPanel(frame, history, options);

    check(cv::norm(frame, original, cv::NORM_INF) == 0.0, "panel: input frame is not changed");
    check(view.cols == frame.cols + options.panel_w && view.rows == frame.rows && view.type() == frame.type(),
        "panel: width + panel_w(320), same height and type");
    check(cv::norm(view(cv::Rect(0, 0, frame.cols, frame.rows)), frame, cv::NORM_INF) == 0.0,
        "panel: left part is the original frame");

    const cv::Rect panel_area(frame.cols, 0, options.panel_w, frame.rows);
    check(textPixels(view, panel_area) > 0, "panel: alert text drawn");
    // 글자는 여백 안에만 그려짐 (오른쪽 끝 여백 10px는 비어 있음)
    check(textPixels(view, cv::Rect(view.cols - 10, 0, 10, view.rows)) == 0, "panel: text stays inside the margin");

    // 경고가 없을 때도 패널은 붙고 "No alerts"가 그려짐
    const cv::Mat empty = drawAlertPanel(frame, {}, options);
    check(empty.cols == frame.cols + options.panel_w && textPixels(empty, panel_area) > 0,
        "panel: no alerts -> panel with 'No alerts'");

    // 아주 긴 줄도 패널 밖으로 나가지 않음 (ID가 아주 큼)
    const cv::Mat narrow = drawAlertPanel(frame, { alert(1, 2000000000, "helmet", 999999.0) }, options);
    check(textPixels(narrow, cv::Rect(narrow.cols - 10, 0, 10, narrow.rows)) == 0, "panel: long line cut with '...'");

    // panel_w 설정을 따름
    RenderOptions wide;
    wide.panel_w = 400;
    check(drawAlertPanel(frame, history, wide).cols == frame.cols + 400, "panel: uses ui.panel_w setting");
}

void testHighlight()
{
    RenderOptions options;
    const cv::Vec3b kNew(0, 0, 120);  // RenderOptions 기본 color_alert_new
    const AlertEvent old_alert = alert(1, 1, "helmet", 1.0);
    const AlertEvent new_alert = alert(2, 2, "vest", 10.0);

    // 판정: 생긴 지 3초 미만만
    check(alertIsNew(new_alert, 10.0, options) && alertIsNew(new_alert, 12.9, options), "new: 0~3 s after the alert -> new");
    check(!alertIsNew(new_alert, 13.0, options) && !alertIsNew(old_alert, 12.0, options), "new: 3 s or more -> not new");
    check(!alertIsNew(new_alert, 9.0, options), "new: alert time after now -> not new");
    check(!alertIsNew(new_alert, -1.0, options), "new: negative now (not given) -> not new");
    RenderOptions off = options;
    off.alert_highlight_sec = 0.0;
    check(!alertIsNew(new_alert, 10.0, off), "new: alert_highlight_sec 0 -> never new");

    // 그림: 최신 줄(조끼, 10초)만 배경 강조, 오래된 줄(안전모, 1초)은 그대로
    const cv::Mat frame(240, 320, CV_8UC3, cv::Scalar(10, 20, 30));
    const std::vector<AlertEvent> history = { old_alert, new_alert };
    int baseline = 0;
    const int text_h = cv::getTextSize("[00:00] ID 0", cv::FONT_HERSHEY_SIMPLEX, options.font_scale, 1, &baseline).height;
    const int row_h = text_h + baseline + 10;
    const int x = frame.cols + 6;  // 줄 왼쪽 끝 (글자보다 왼쪽, 배경만 있는 자리)
    const int row1_y = 6;          // 첫 줄 배경 위쪽
    const int row2_y = row1_y + row_h;

    const cv::Mat view = drawAlertPanel(frame, history, options, 11.0);
    check(view.at<cv::Vec3b>(row1_y, x) == kNew, "highlight: newest row (1 s old) has the highlight background");
    check(view.at<cv::Vec3b>(row2_y, x) == kPanel, "highlight: old row (10 s old) keeps the panel background");
    check(isBrightBlue(brightest(view, cv::Rect(frame.cols + 10, 0, options.panel_w - 20, row_h))),
        "highlight: text color stays the same (bright blue)");

    check(drawAlertPanel(frame, history, options, 20.0).at<cv::Vec3b>(row1_y, x) == kPanel,
        "highlight: after 3 s -> highlight gone");
    check(drawAlertPanel(frame, history, options).at<cv::Vec3b>(row1_y, x) == kPanel,
        "highlight: now not given -> no highlight");
    check(drawAlertPanel(frame, {}, options, 11.0).at<cv::Vec3b>(row1_y, x) == kPanel,
        "highlight: 'No alerts' is never highlighted");
}

void testEdgeCases()
{
    const RenderOptions options;
    check(drawAlertPanel(cv::Mat(), {}, options).empty(), "edge: empty frame -> empty result");

    // 낮은 프레임: 들어가는 줄까지만 그리고 오류 없음
    std::vector<AlertEvent> history;
    for (int i = 1; i <= 10; ++i) history.push_back(alert(i, i, "vest", i * 1.0));
    const cv::Mat low(40, 100, CV_8UC3, cv::Scalar(0, 0, 0));
    const cv::Mat view = drawAlertPanel(low, history, options);
    check(view.rows == 40 && view.cols == 100 + options.panel_w, "edge: short frame -> drawn without error");
    check(textPixels(view, cv::Rect(100, 30, options.panel_w, 10)) == 0, "edge: short frame -> rows that don't fit are skipped");
}

}  // namespace 끝

int main()
{
    testLine();
    testLines();
    testFit();
    testColors();
    testPanel();
    testHighlight();
    testEdgeCases();

    std::cout << (g_failed == 0 ? "[INFO] All tests passed\n" : "[INFO] Some tests failed\n");
    return g_failed == 0 ? 0 : 1;
}
