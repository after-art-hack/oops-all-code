# oops-all-code

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/after-art-hack/oops-all-code/blob/main/colab_studio.ipynb)

> **현실 사진 → 컬러 에지 글리치 → 1-bit BSOD → 픽셀 기반 아스키/코드(형태 왜곡 스파이크) → 5종 AI 역사 대표 코드 피날레**
>
> 딥러닝/생성형 AI 없이 순수 2D 이미지프로세싱(**OpenCV + NumPy + Pillow**)만으로 작동하는 전시 영상·시퀀스 VFX 툴킷입니다.

---

## 1. 30초 만에 내 이미지 돌려보기

### 환경 설치 (최초 1회, macOS / Windows / Linux 공통)
```bash
git clone https://github.com/after-art-hack/oops-all-code.git
cd oops-all-code
pip install -r requirements.txt
```

### 방법 A. 브라우저 드래그&드롭 스튜디오 (비개발자·디자이너 추천, 추가 설치 0)
```bash
python3 app.py
```
- 자동으로 `http://127.0.0.1:7860` 이 열립니다.
- 사진을 드래그&드롭하고 **전시 피날레(1~5) / 왜곡 스파이크 스타일 / 프레임 수 / 재생 속도(FPS)** 를 고른 뒤 **풀렌더링 시작**을 누르면 **MP4 · GIF · 24컷 시트 · 무손실 PNG ZIP**을 바로 미리보고 다운로드할 수 있습니다.

### 방법 B. 1줄 CLI 실행 (개발자·배치 작업 추천)
```bash
# 기본 96프레임 풀렌더링 (6fps 16초 & 12fps 8초 MP4 + GIF + 무손실 PNG 96장 + 24컷 시트)
python3 render.py photo.jpg --piece 4

# 빠른 32프레임 테스트 (15~30초 내외 완료)
python3 render.py photo.jpg --piece 3 --preset structure --fast --fps 6

# 특정 왜곡 스파이크 스타일 고정 (예: pixel-stretch)
python3 render.py photo.jpg --piece 5 --warp-style pixel-stretch --fps 6 8
```

### 방법 C. 무설치 Google Colab
- 로컬 Python 설치가 번거로우면 [`colab_studio.ipynb`](./colab_studio.ipynb) 를 Google Colab에서 열어 **셀 1 → 2 → 3** 순서대로 실행하면 브라우저에서 바로 MP4/GIF를 다운로드할 수 있습니다.

---

## 2. 전시 5작품 피날레 바리에이션 (`--piece 1..5`)

전시할 5개 작품이 마지막 씬에서 서로 반복되지 않도록, **AI 역사 핵심 논문 5종**과 **완전히 다른 5가지 공간 배치·프로세싱 구조**를 1:1로 매칭했습니다. 모든 피날레는 직전 `code_level=1.00 + 빈공간 채움` 픽셀 코드화 화면을 흐리지 않고 **100% 생생하게 계승**한 위에 BSOD 텍스트 글리치 방식으로 직접 합성됩니다.

![전시 5작품 피날레 바리에이션 비교](./docs/assets/exhibition_5_preview.jpg)

| `--piece` | AI 이론 & 논문 | 배치 구조 (`--layout`) | 시각적 특징 |
| :---: | :--- | :--- | :--- |
| **`1`** | **Genesis** (1943 McCulloch-Pitts · 1957 Perceptron) | `stream-tear` | 줄바꿈·들여쓰기 없는 전폭 연속 ROM 덤프 스트림 + 수평 메모리 티어링 & 드롭아웃 |
| **`2`** | **Backprop** (1986 Rumelhart, Hinton & Williams) | `edge-cascade` | 직전 프레임의 엣지·에너지 밀도를 따라 3단 등고선으로 역전파되는 XOR/Screen 코드 파동 |
| **`3`** | **CNN & ResNet** (1998 LeNet-5 · 2015 ResNet) | `block-patch` | 다중 스케일 수용장 패치 덮어쓰기 + 미변환 직전 화면을 그대로 통과시키는 `+ x` 스킵 격자 |
| **`4`** | **Transformer** (2017 *Attention Is All You Need*) | `diagonal-matrix` | `-19°` / `+15°` 대각선 Self-Attention 리본과 수평 밴드가 교차하며 일으키는 XOR 매트릭스 간섭 |
| **`5`** | **Diffusion DDPM** (2020 Ho, Jain & Abbeel) | `radial-dissolve` | 확률적 노이즈 필드에서 3단 스케일(초소형~초대형) 수식이 산란·침전하는 확산 구조 |

---

## 3. 형태 왜곡 스파이크 바리에이션 (`--warp-style`)

아스키·코드 전환 도중 형태가 정직하게 고정된 느낌을 깨고, 중간중간 **발작하듯 형태가 크게 일그러졌다가 코드로 재정렬되는 2D 왜곡 스파이크**를 삽입합니다 (`cv2.remap` + `INTER_NEAREST`로 1-bit 선명도 유지 + R/G/B 채널 차등 변위).

![4종 형태 왜곡 스파이크 스타일 비교](./docs/assets/warp_styles_preview.jpg)

| `--warp-style` | 왜곡 방식 | 추천 연출 느낌 |
| :--- | :--- | :--- |
| **`auto`** *(기본)* | 96프레임 내 6회 발작 구간마다 아래 5종을 교차 배정 | 가장 역동적이고 예측 불가능한 전시용 기본 리듬 |
| **`combo`** | `wave-shear` + `pixel-stretch` + `vortex-buckle` 결합 | 가장 강한 복합 신호 붕괴 스파이크 |
| **`wave-shear`** | 다중 주파수 S자 파형 굴곡 + CRT 수평 싱크 로스 점프 | 전선·기둥 등 직선 구조가 번개처럼 휘어질 때 |
| **`pixel-stretch`** | 고에너지 전경 픽셀 수평 데이터모싱 / 픽셀소트 스트릭 | 네온 시안/화이트 광선 잔상이 길게 찢어질 때 |
| **`vortex-buckle`** | 2~3개 국소 중심점 소용돌이·핀치 왜곡 + 대형 블록 이탈 | 공간 자체가 비틀리며 무너지는 느낌 |
| **`slit-shatter`** | 수직/수평 슬릿스캔 계단 오프셋 + 편향 코일 반전 | 피사체가 시차 조각으로 산산이 어긋날 때 |

---

## 4. 96프레임 발작·스파이크 타임라인 & 촬영 팁

기본 `96프레임` 시퀀스는 단조로운 선형 전환 대신 **5막 6발작(플래시포워드 · 역행 스태터 · 3연타 형태 왜곡 · 서브리미널 피날레 섬광 · 보색 네거티브 스트로브)** 으로 구성되어 있습니다.

![96프레임 중 핵심 24컷 컨택트 시트](./docs/assets/timeline_24_preview.jpg)

### 사진 유형별 `--preset` 선택 팁 및 현재 테스트 범위
> **참고 (협업 안내)**: 현재까지는 **전신주·하늘 사진**과 **숲·나무 사진** 두 가지 샘플로만 테스트를 진행한 상태입니다. 야경·실내·인물 클로즈업 등 **다른 종류의 사진에 대한 결과물은 아직 별도 검증·튜닝이 되어 있지 않습니다.** 새 이미지를 테스트하실 때는 `--fast`(32프레임)로 `shadow` / `structure` 두 프리셋을 먼저 가볍게 비교해 보시고, 의도와 다르게 나오는 사진이 있으면 공유해 주세요.

- **`--preset shadow`** *(기본)*: **전신주·하늘 사진**처럼 밝은 배경 위에 어두운 선·실루엣이 있는 이미지에서 테스트·조정됨
- **`--preset structure`**: **숲·나무 사진**처럼 어둡고 복잡한 질감이 넓게 분포한 이미지에서 `#0132D5` 블루 대비를 살리기 위해 테스트·조정됨
- **`--fps` 선택 가이드**: 천천히 감상하는 전시 톤은 `6` (16초) / `8` (12초), 빠르고 자극적인 컷감은 `12` (8초) / `24` (4초)

---

## 5. 고급 CLI & 테스트 (개발자용)

단일 정지 컷, 6단계 브릿지 비교 시트, 5작품 전시 비교 시트 등 세부 실험은 [`run_bsod_vfx.py`](./run_bsod_vfx.py) 에서 모두 지원합니다.

```bash
# 단일 사진으로 5종 피날레 한눈에 비교 (2x3)
python3 run_bsod_vfx.py --input photo.jpg --output outputs/ex5.png --compare-exhibition-5 --preset shadow

# 4종 왜곡 스파이크 비교 (2x2)
python3 run_bsod_vfx.py --input photo.jpg --output outputs/warps.png --compare-warp-styles --preset shadow

# 전체 자동화 단위 테스트 실행 (14 tests)
python3 -m unittest discover -s tests -v
```
