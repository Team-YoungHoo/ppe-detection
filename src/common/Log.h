// SYS-04 로그 출력
//
// 한 줄씩 "[INFO] ...", "[WARN] ...", "[ERROR] ..." 형식으로 출력함 (별도 라이브러리 없음)
//   INFO          -> 표준 출력
//   WARN, ERROR   -> 표준 에러 (바로 flush해서 프로그램이 비정상 종료돼도 남김)
//   ALERT         -> 표준 출력. 글자에 이미 "[ALERT] ..."가 들어 있음 (AlertManager::message)
//
// 사용 예: Log::info() << "Video: " << path << " (" << w << "x" << h << ")";
// 줄 끝 개행은 자동으로 붙음

#pragma once

#include <iostream>
#include <sstream>
#include <string>

namespace Log {

class Line {
public:
    Line(std::ostream& out, const char* prefix, bool flush) : out_(out), flush_(flush) { text_ << prefix; }
    Line(const Line&) = delete;
    Line& operator=(const Line&) = delete;

    // 줄을 한 번에 출력해 다른 출력과 섞이지 않게 함
    ~Line()
    {
        text_ << '\n';
        out_ << text_.str();
        if (flush_) out_.flush();
    }

    template <typename T>
    Line& operator<<(const T& value)
    {
        text_ << value;
        return *this;
    }

private:
    std::ostream& out_;
    bool flush_;
    std::ostringstream text_;
};

inline Line info() { return Line(std::cout, "[INFO] ", false); }
inline Line warn() { return Line(std::cerr, "[WARN] ", true); }
inline Line error() { return Line(std::cerr, "[ERROR] ", true); }
inline Line alert() { return Line(std::cout, "", true); }

}  // namespace Log
