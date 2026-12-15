# 건설현장 작업자 안전장비 미착용 감지 시스템

CCTV 영상에서 작업자의 안전모·안전조끼 미착용을 감지하고 경고하는 C++ 프로그램입니다.
(숙명여자대학교 2026-2 컴퓨터비전 캡스톤디자인, 팀 영후)

---

## 1. 필요한 것

| 항목 | 내용 |
| --- | --- |
| 운영체제 | Windows (Mac·Linux는 [6. 참고](#6-참고-maclinux에서-빌드) 참고) |
| Visual Studio | **"C++를 사용한 데스크톱 개발"** 워크로드 설치 ("Windows용 C++ CMake 도구" 포함) |
| CMake | 3.21 이상 (Visual Studio에 포함된 CMake 사용) |
| OpenCV | OpenCV 4.x Windows 배포판. **설치 위치는 자유** |

---

## 2. 처음 한 번만: OpenCV 위치 알려주기

OpenCV 설치 위치는 사람마다 다르므로, 아래 **A, B 중 하나**를 골라 한 번만 설정합니다.
지정할 경로는 `OpenCVConfig.cmake` 파일이 있는 폴더입니다. (보통 `<OpenCV 설치 위치>/opencv/build`)

### 방법 A (권장): `CMakeUserPresets.json` 만들기

이 프로젝트에만 적용되고, 시스템 설정을 바꾸지 않습니다.

1. 저장소 루트(`CMakePresets.json`이 있는 폴더)에 `CMakeUserPresets.json` 파일을 만듭니다.
2. 아래 내용을 붙여 넣고, `OpenCV_DIR` 두 곳을 **본인 경로**로 바꿉니다. 경로 구분자는 `/`를 씁니다.

```json
{
  "version": 3,
  "configurePresets": [
    {
      "name": "my-debug",
      "displayName": "My Debug",
      "inherits": "x64-debug",
      "cacheVariables": { "OpenCV_DIR": "C:/본인경로/opencv/build" }
    },
    {
      "name": "my-release",
      "displayName": "My Release",
      "inherits": "x64-release",
      "cacheVariables": { "OpenCV_DIR": "C:/본인경로/opencv/build" }
    }
  ]
}
```

> 이 파일은 개인 설정이라 `.gitignore`에 들어 있습니다. **커밋하지 마세요.**

### 방법 B: 사용자 환경 변수 `OpenCV_DIR` 설정

1. Windows 검색 → "시스템 환경 변수 편집" → **환경 변수**
2. 위쪽 **사용자 변수**에서 **새로 만들기**
   - 변수 이름: `OpenCV_DIR`
   - 변수 값: `C:\본인경로\opencv\build`
3. Visual Studio를 **다시 시작**합니다.

---

## 3. 빌드

1. 저장소를 clone 합니다.
   ```bash
   git clone https://github.com/Team-YoungHoo/<저장소 이름>.git
   ```
2. Visual Studio → **파일 → 열기 → 폴더** → clone한 폴더를 엽니다.
3. 상단 구성 드롭다운에서 구성을 고릅니다.
   - 방법 A: **My Release** (디버깅할 때는 My Debug)
   - 방법 B: **x64 Release** (디버깅할 때는 x64 Debug)
4. **빌드 → 모두 빌드**

빌드가 끝나면 `out/build/<구성 이름>/` 폴더에 `safety_app.exe`와 OpenCV DLL이 함께 생깁니다.
DLL은 빌드할 때 자동으로 복사되므로 `PATH` 설정이 필요 없습니다.

> 처리 속도(FPS) 측정은 반드시 **Release** 구성으로 합니다. Debug는 훨씬 느립니다.

---

## 4. 실행

### 4-1. 모델 파일 준비 (처음 한 번만)

`models/` 폴더에 아래 3개 파일이 있어야 합니다.

| 파일 | 내용 | git |
| --- | --- | --- |
| `models/best.onnx` | 학습한 탐지 모델 | **포함 안 됨** (용량이 커서 `.gitignore`, 릴리스에서 받음) |
| `models/classes.txt` | 클래스 이름 5개 (순서 변경 금지) | 포함 |
| `models/model.yaml` | 모델 입력 크기·전처리 정보 | 포함 |

`best.onnx`는 GitHub 릴리스 [`v1.0-model`](https://github.com/Team-YoungHoo/ppe-detection/releases/tag/v1.0-model)에서 받아 `models/`에 넣습니다.
저장소 루트에서 아래 명령으로 바로 받을 수도 있습니다 (PowerShell).

```powershell
Invoke-WebRequest https://github.com/Team-YoungHoo/ppe-detection/releases/download/v1.0-model/best.onnx -OutFile models/best.onnx
```

받은 파일이 맞는지는 SHA-256 해시를 릴리스 설명에 적힌 값과 비교해 확인합니다.

```powershell
Get-FileHash models/best.onnx -Algorithm SHA256
```

학습 원본 가중치 `best.pt`도 같은 릴리스에 있습니다. `train/export_onnx.py`로 `best.onnx`를 직접 만들 수도 있습니다.
다른 위치의 모델을 쓰려면 실행할 때 `--model <경로>`로 지정합니다.

### 4-2. 터미널에서 실행

**저장소 루트 폴더에서** 실행합니다. 설정 파일(`configs/default.yaml`)과 모델 경로가 저장소 루트 기준입니다.

```bash
# 영상 파일
out\build\my-release\safety_app.exe --input C:\videos\test.mp4

# 웹캠 (카메라 번호 0)
out\build\my-release\safety_app.exe --input 0

# 창 없이 처리만, 결과를 다른 폴더에 저장
out\build\my-release\safety_app.exe --input C:\videos\test.mp4 --no-display --output results\test1
```

| 옵션 | 설명 |
| --- | --- |
| `--input <경로\|번호>` | **필수.** 영상 파일 경로 또는 카메라 번호 |
| `--config <yaml>` | 설정 파일 (기본 `configs/default.yaml`) |
| `--model <onnx>` | 모델 파일 (기본 `models/best.onnx`) |
| `--output <폴더>` | 경고 캡처·기록을 저장할 폴더 (기본 `output`) |
| `--no-display` | 화면 창 없이 실행 |
| `--debug-draw` | 탐지 박스 원본과 FPS를 화면에 표시 (점검용) |
| `--set <키>=<값>` | 설정값 하나를 바꿔서 실행. 예) `--set judge.enter_ratio=0.8` |
| `--track-log <csv>`, `--judge-log <csv>` | 프레임별 추적·판단 결과 저장 (점검용) |
| `--help` | 사용법 출력 |

- 설정값은 `configs/default.yaml`에서 바꿉니다. 실행할 때 쓴 최종 설정값은 시작할 때 로그에 모두 출력됩니다.
- 실행 옵션이 설정 파일 값보다 우선합니다.

**화면 조작**

- 종료: `ESC` 또는 `q` 키, 창 닫기, 영상 끝
- 일시정지: `Space`

### 4-3. 결과물

| 위치 | 내용 |
| --- | --- |
| 콘솔 | `[ALERT] ID 3: No helmet at 12.4 s ...` 경고, 종료 시 처리 프레임 수·경고 수·평균 FPS·단계별 시간 |
| `output/captures/` | 경고가 난 순간의 화면 캡처 (작업자 박스·ID 포함) |
| `output/events.csv` | 경고 기록 (영상, 프레임, 시간, 작업자 ID, 항목, 캡처 경로). 실행할 때마다 뒤에 이어 씀 |

> `output/`은 `.gitignore`에 들어 있습니다. 커밋하지 마세요.

**종료 코드**

| 코드 | 의미 |
| --- | --- |
| `0` | 정상 종료 |
| `1` | 알 수 없는 오류 (탐지 연속 실패, 예상하지 못한 예외) |
| `2` | 입력 영상 오류 (`--input` 없음, 영상·카메라를 열 수 없음) |
| `3` | 모델 오류 (모델 파일 없음·형식 오류, 이 빌드에서 쓸 수 없는 엔진) |
| `4` | 설정 오류 (설정 파일 오류, 값 범위 오류, 잘못된 실행 옵션) |

### 4-4. Visual Studio에서 실행

1. 상단 시작 항목에서 `safety_app.exe` 선택
2. 시작 항목 옆 메뉴 → **디버그 및 시작 설정** → 열리는 `launch.vs.json`의 해당 항목에 추가
   ```json
   "args": [ "--input", "C:/videos/test.mp4" ],
   "currentDir": "${workspaceRoot}"
   ```
   `currentDir`은 설정 파일과 모델을 저장소 루트 기준으로 찾게 합니다.
3. 실행 (F5 또는 Ctrl+F5)

> 영상 경로에는 한글·공백이 없는 것이 안전합니다.

### 4-5. 테스트

```bash
ctest --test-dir out/build/my-release --output-on-failure
```

모듈별 단위 테스트와 `safety_app` 종료 코드 테스트가 실행됩니다.

### 4-6. 추론 엔진 선택과 GPU 실행 (DET-05)

| 엔진 (`model.engine`) | 용도 | 필요한 것 |
| --- | --- | --- |
| `opencv` | **설정 파일 기본값.** ONNX Runtime이 없는 PC에서도 빌드·실행됨 (비교용) | OpenCV만 |
| `ort-cuda` | **시연·FPS 측정용 (최종 엔진)** | ONNX Runtime GPU를 넣어 빌드 + NVIDIA GPU + CUDA 12·cuDNN 9 DLL |
| `ort-cpu` | GPU가 없는 PC에서 쓸 때 | ONNX Runtime을 넣어 빌드 |

기본값은 `opencv`로 두고, 시연과 FPS 측정 때는 실행 옵션으로 엔진을 바꿉니다.

```bash
out\build\my-release\safety_app.exe --input C:\videos\test.mp4 --set model.engine=ort-cuda
```

시작 로그에 `Device: CUDA (TF32 off)`가 찍히면 GPU로 실행 중입니다. CUDA를 쓸 수 없으면 CPU로 넘어가지 않고 종료 코드 3으로 끝납니다.

**ONNX Runtime을 넣어 빌드하기**

1. ONNX Runtime **1.20.0 GPU** NuGet 패키지를 받아 압축을 풉니다 (`.nupkg`는 zip 파일). 풀어 둔 폴더 안에 `buildTransitive/native/include/onnxruntime_cxx_api.h`와 `runtimes/win-x64/native/onnxruntime.lib`, `onnxruntime_providers_cuda.dll`이 있어야 합니다.
2. `CMakeUserPresets.json`의 `cacheVariables`에 그 폴더를 추가하고 다시 구성·빌드합니다.
   ```json
   "cacheVariables": { "OpenCV_DIR": "...", "ONNXRUNTIME_ROOT": "C:/본인경로/onnxruntime-gpu-1.20.0" }
   ```
   `onnxruntime*.dll` 3개는 빌드할 때 exe 폴더로 복사됩니다.

**GPU로 실행하는 PC에 필요한 것**

- NVIDIA 드라이버: CUDA 12를 지원하는 버전 (527.41 이상)
- CUDA 12 런타임·cuBLAS·cuFFT와 cuDNN 9 DLL. CUDA Toolkit을 설치하지 않아도 pip로 받을 수 있습니다 (관리자 권한 불필요).
  ```powershell
  python -m pip install --target C:\Users\<사용자>\cuda12 "nvidia-cuda-runtime-cu12<13" "nvidia-cublas-cu12<13" nvidia-cufft-cu12 "nvidia-cudnn-cu12>=9,<10"
  ```
  실행할 PowerShell 창에서 먼저 PATH에 추가합니다 (그 창에서만 유지됨).
  ```powershell
  $env:PATH = ((Get-ChildItem C:\Users\<사용자>\cuda12\nvidia -Recurse -Directory -Filter bin).FullName -join ';') + ';' + $env:PATH
  ```
- Visual Studio가 없는 PC에서는 다른 PC에서 빌드한 `out\build\my-release` 폴더를 통째로 복사해 저장소의 같은 위치에 두고 실행합니다 (DLL이 모두 그 폴더에 있음).

**처리 속도 (EVL-02, 실습실 GPU PC, Release, 영상 4개 3회 평균)**

| 엔진 | 4K (3840×2160) | 1080p (1920×1080) |
| --- | --- | --- |
| `ort-cuda`, 화면 출력 포함 (공식 값) | 10.6 FPS | 18.6 FPS |
| `ort-cuda`, `--no-display` | 29.1 FPS | 59.1 FPS |
| `ort-cpu`, `--no-display` | 9.7 FPS | 11.0 FPS |
| `opencv`, `--no-display` | 5.9 FPS | 7.0 FPS |

측정 PC: RTX 3060 12GB, i5-12400F, 드라이버 610.88, ONNX Runtime 1.20.0 (CUDA 12.9, cuDNN 9.29). 세 엔진의 탐지·경고 결과는 같고 속도만 다릅니다.
FPS를 잴 때는 Release 구성, 같은 영상으로 3회 실행해 종료 로그의 `Average FPS` 평균을 씁니다. 공식 값은 화면 출력을 포함해 잽니다.

---

## 5. 문제 해결

| 증상 | 확인할 것 |
| --- | --- |
| 구성 단계에서 `Could not find a package configuration file provided by "OpenCV"` | 2단계 설정 확인. 경로가 `OpenCVConfig.cmake`가 있는 폴더인지, 방법 A라면 My 구성을 골랐는지, 방법 B라면 Visual Studio를 다시 시작했는지 |
| 구성 단계에서 CMake 버전 오류 | Visual Studio를 업데이트해서 CMake 3.21 이상 사용 |
| 실행 시 `opencv_world*.dll`이 없다는 오류 | 실행하는 exe와 같은 폴더에 DLL이 있는지 확인. 없으면 다시 빌드 |
| `[ERROR] Cannot open video` | 영상 경로 확인(한글·공백 제외). exe 폴더에 `opencv_videoio_ffmpeg*.dll`이 있는지 확인 |
| `[ERROR] Cannot read config file: configs/default.yaml` | 저장소 루트 폴더에서 실행했는지 확인. 다른 곳에서 실행하면 `--config`로 경로 지정 |
| `[ERROR] Cannot load model: models/best.onnx` (종료 코드 3) | `models/best.onnx`를 넣었는지 확인 ([4-1](#4-1-모델-파일-준비-처음-한-번만)) |
| `[ERROR] Engine not available in this build: ort-cpu` (또는 `ort-cuda`) | ONNX Runtime 없이 빌드한 경우. `ONNXRUNTIME_ROOT`를 지정해 다시 빌드하거나 `--set model.engine=opencv`로 실행 ([4-6](#4-6-추론-엔진-선택과-gpu-실행-det-05)) |
| `[ERROR] CUDA is not available: ...` (종료 코드 3) | CUDA 12·cuDNN 9 DLL을 찾지 못함. 같은 PowerShell 창에서 PATH를 추가했는지, `nvidia-smi`로 드라이버가 CUDA 12 이상을 지원하는지 확인 ([4-6](#4-6-추론-엔진-선택과-gpu-실행-det-05)) |
| `[ERROR] CUDA is not available in this ONNX Runtime build` | CPU 전용 ONNX Runtime 패키지로 빌드한 경우. GPU 패키지로 다시 빌드 ([4-6](#4-6-추론-엔진-선택과-gpu-실행-det-05)) |
| Release 빌드에서 OpenCV 함수 링크 오류 (`LNK2019`) | OpenCV에 Release 라이브러리(`opencv_world4xx.lib`, 이름 끝에 `d` 없음)가 있는지 확인. 소스에서 Debug만 빌드했다면 OpenCV 공식 배포판 경로를 `my-release`에 지정 |

---

## 6. 참고: Mac·Linux에서 빌드

OpenCV를 패키지 관리자로 설치한 경우 별도 경로 설정 없이 빌드됩니다.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/safety_app --input <영상 경로>
```