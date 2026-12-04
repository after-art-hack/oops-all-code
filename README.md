# oops-all-code

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/after-art-hack/oops-all-code/blob/main/colab_studio.ipynb)

> **원본 영상 끝 2.0초 전부터 24fps로 동기화되어 물려 들어가는 1-Bit BSOD · Optical-Flow 데이터모쉬 · AI 코드 승천/커서 밀어내기 VFX 파이프라인 (v12)**
>
> 딥러닝/생성형 AI 없이 순수 2D 이미지프로세싱(**OpenCV + NumPy + Pillow**)만으로 작동합니다.

---

## 1. 빠른 시작 (영상 `.mp4/.mov` 및 사진 `.jpg/.png` 모두 지원)

### 환경 설치 (최초 1회, macOS / Windows / Linux 공통)
```bash
git clone https://github.com/after-art-hack/oops-all-code.git
cd oops-all-code
pip install -r requirements.txt
```

### 방법 A. 브라우저 드래그&드롭 스튜디오 (비개발자·디자이너 추천)
```bash
python3 app.py
```
- 자동으로 `http://127.0.0.1:7860` 이 열립니다.
- **영상(`.mp4`/`.mov`) 또는 사진(`.jpg`/`.png`)** 을 드래그&드롭하고 아래 옵션을 선택하면 **Full Stitched MP4 · VFX Tail MP4 · GIF · 24컷 시트**를 바로 미리보고 다운로드할 수 있습니다.
  - **최종 피날레 후보**: `Candidate A (particle)` vs `Candidate B (cursor-push)`
  - **피날레 코드 배치**: `1번 stream-tear` vs `5번 radial-dissolve` (크로스선 제거)
  - **B/D 데이터모쉬 비교 토글**: `Datamosh ON (Optical Flow)` vs `Datamosh OFF (Clean Warp)`

### 방법 B. 1줄 CLI 실행
```bash
# Candidate A: 3-Layer 파티클 코드 승천 -> 순수 #0132D5 블루스크린 (Datamosh ON, 기본 24fps / 2.0초 중첩)
python3 render.py footage.mp4 --ending particle --finale stream-tear --datamosh

# Candidate B: 라이브 커서(█) 줄바꿈 밀어내기 -> 블루스크린 + 간헐적 신호잡음 스파이크
python3 render.py footage.mp4 --ending cursor-push --finale stream-tear --datamosh

# 5번 피날레(radial-dissolve) + 데이터모쉬 OFF (A/B 비교용)
python3 render.py footage.mp4 --ending particle --finale radial-dissolve --no-datamosh

# 사진 파일도 동일하게 v12 24fps 파이프라인으로 실행 가능
python3 render.py photo.jpg --preset shadow --ending particle --finale stream-tear
```

---

## 2. v12 회의 확정 반영 사항

1. **원본 영상 끝 2.0초 중첩 (`24fps` 동기화, `src/video_pipeline.py`)**
   - 입력 영상의 마지막 `2.0초`(48프레임 @ 24fps)를 정확한 타임스탬프 기준으로 리샘플링하여 원본 움직임에 싱크를 맞춰 코드화가 물려 들어갑니다.
   - 움직이는 실사 프레임에서 엣지 깜빡임을 줄이기 위한 **EMA 엣지 스무딩(`α=0.65`)** 과 **12Hz(2프레임 홀드) 글리프 케이던스**를 적용했습니다.
   - 출력 시 원본 앞부분과 자연스럽게 이어 붙인 `full_stitched_24fps.mp4` 와 편집 툴(Premiere/AE)용 `vfx_tail_24fps.mp4` 를 동시에 생성합니다.
2. **초기 삼원색(RGB) 구간 엣지·배경 코드 출현 (`Frame D / F`)**
   - 삼원색 글리치가 번지는 초기 구간부터 감지된 엣지를 따라 코드 문자가 나타나고, 배경에도 랜덤하게 코드 토큰이 흩어집니다.
3. **B (`pixel-stretch`) & D (`slit-shatter`) Optical-Flow 데이터모쉬 + ON/OFF 비교 토글**
   - Farneback Optical Flow로 실제 영상의 움직임 벡터를 계산해 16×16 MPEG 매크로블록 P-frame 번짐(datamosh)을 구현했습니다.
   - `--datamosh` / `--no-datamosh` 옵션으로 적용 버전과 미적용 버전을 동일 입력에서 바로 비교할 수 있습니다.
4. **피날레 모션 1번(`stream-tear`) & 5번(`radial-dissolve`) 확정 · 크로스선 삭제**
   - `main` 브랜치는 회의에서 확정된 **1번(`stream-tear`)** 과 **5번(`radial-dissolve`)** 에 집중하며, 대각선 크로스선(`diagonal-matrix`)을 제거했습니다.
   - 기존 5종 피날레 바리에이션 전체(2·3·4번 포함)는 GitHub의 **`archive/v11-all-variations`** 브랜치에 그대로 보존되어 있습니다 (`git checkout archive/v11-all-variations`).
5. **최최종 피날레 엔딩 후보 2종 (`--ending particle | cursor-push`)**
   - **Candidate A (`particle`, `src/flying_code.py`)**: Frame G에서 휘어진 형태가 고정되지 않고 흩날리며 스스로 지워진 뒤, 화면을 빼곡히 채운 코드가 3단 깊이 시차(Parallax)와 2D 컬(Curl) 바람결을 타고 위로 승천·소멸하며 100% 순수 `#0132D5` 블루스크린으로 끝납니다.
   - **Candidate B (`cursor-push`, `src/terminal_push_finale.py`)**: 살아있는 깜빡이는 터미널 블록 포인터(`█`)가 하단에 유지된 상태에서 줄바꿈(Enter)이 가속되며 코드 전체가 위로 밀려 사라지고, `#0132D5` 블루스크린만 남은 뒤 4차례 간헐적 신호잡음 스파이크(`지지직`)가 튀고 블루화면으로 마무리됩니다.

---

## 3. 프리셋 선택 팁 및 현재 테스트 범위

> **참고 (협업 안내)**: 현재까지는 **전신주·하늘 사진(및 이를 팬/줌으로 만든 30fps 테스트 영상)** 과 **숲·나무 사진** 위주로 테스트를 진행한 상태입니다. 다양한 실사 촬영본(야경·실내·인물 클로즈업·빠른 카메라 무빙 등)에 대한 결과물은 아직 별도 튜닝이 되어 있지 않으므로, 실제 촬영 영상을 넣었을 때 엣지 강도나 데이터모쉬 강도 조정이 필요하면 공유해 주세요.

- **`--preset shadow`** *(기본)*: 밝은 하늘·배경 위에 어두운 선·실루엣이 있는 장면 기준 조정
- **`--preset structure`**: 숲·나무 등 어둡고 복잡한 질감이 넓게 분포한 장면 기준 조정
- **`--overlap 2.0`**: 원본 영상 끝에서 몇 초 전부터 코드화가 물릴지 조정 (기본 `2.0`초)

---

## 4. 테스트 & 브랜치 안내 (개발자용)

```bash
# 전체 자동화 단위 테스트 실행 (18 tests)
python3 -m unittest discover -s tests -v

# 기존 v11 5종 바리에이션 전체 확인이 필요할 때
git checkout archive/v11-all-variations
```
