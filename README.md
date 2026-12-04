# oops-all-code

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/after-art-hack/oops-all-code/blob/main/colab_studio.ipynb)

> **원본 영상 끝 2.0초 전부터 네이티브 FPS(24fps)로 끊김 없이 물려 들어가는 단일-테이크 1-Bit BSOD · Optical-Flow 데이터모쉬 · 4꺼풀 타버린 재 승천 / 라이브 커서 밀어내기 VFX 파이프라인 (v13)**
>
> 딥러닝/생성형 AI 없이 순수 2D 이미지프로세싱(**OpenCV + NumPy + Pillow**)만으로 작동합니다. 울트라와이드(`3.0:1 ~ 3.4:1` 열차 창문, 향후 `15:1` 전체 열차 미디어월 포함) 및 일반 `16:9`·`4:3` 비율을 모두 지원합니다.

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
- **영상(`.mp4`/`.mov`) 또는 사진(`.jpg`/`.png`)** 을 드래그&드롭하고 **엔딩 후보(A: 4꺼풀 타버린 재 승천 / B: 파티클 0% 라이브 커서 밀어내기), 피날레 레이아웃(1번/5번), 코드화 직후 호흡(`calm`/`spike`), 데이터모쉬 ON/OFF**를 선택해 바로 렌더·다운로드할 수 있습니다.

### 방법 B. 1줄 CLI 실행
```bash
# Candidate A: 단일-테이크 연속 코드화 -> 4꺼풀 타버린 재 나풀나풀 승천 -> 순수 #0132D5 (고정 카메라, 네이티브 FPS 자동 매칭)
python3 render.py footage.mp4 --preset structure --ending particle --finale stream-tear --pre-finale-breath calm --datamosh

# Candidate A (코드화 완료 직후 마지막 스파이크 1회 포함 버전 비교)
python3 render.py footage.mp4 --preset structure --ending particle --finale stream-tear --pre-finale-breath spike --datamosh

# Candidate B: 파티클 0% 직접 계승 라이브 커서(█) 줄바꿈 밀어내기 + 블루 신호잡음 스파이크
python3 render.py footage.mp4 --preset structure --ending cursor-push --finale stream-tear --datamosh

# Datamosh OFF 비교본 & 긴 영상 빠른 리뷰(앞부분 3초만 포함)
python3 render.py footage.mp4 --preset structure --ending particle --no-datamosh --preview-pre-sec 3.0
```

---

## 2. v13 단일-테이크 연속 파이프라인 구조 (`src/video_pipeline.py`)

중간 파티클 끊김이나 빈 화면 리셋 없이, **고정 카메라 원본 프레임에서 최종 `#0132D5` 블루스크린까지 단 한 번의 끊김도 없는 연속 변형**으로 이어집니다 (`24fps` 실제 재생 기준 총 VFX 약 `11초`).

1. **Act 1 (`T - 2.0s → T`, 48프레임 = `2.0초`) — 원본 끝 2초 중첩 & 초기 코드 출현**
   - 고정 카메라 실사 영상 위로 삼원색(RGB) 엣지 글리치 → 짧은 원형 복귀 → 1차 B(`pixel-stretch`) 스파이크(`8프레임 = 0.33초`) → 엣지 및 배경 랜덤 코드 출현이 자연스럽게 물려 들어갑니다.
2. **Act 2 (`T → T + 3.5s`, 84프레임 = `3.5초`) — 점진 BSOD & 초미세 제자리 픽셀 코드화**
   - `E(slit-shatter)` 코드 스파이크(`10프레임 = 0.42초`) → `#0132D5` 1-bit BSOD 락 → 56프레임 초미세 픽셀 코드화(`code_level: 0.04 → 1.00`, `void_fill: 0.00 → 0.85`)가 원본 픽셀 좌표 그대로 진행됩니다(중반 `10프레임` B/D 왜곡 웨이브 포함).
3. **Act 3 (`1.5초`) — 직접 계승 AI 코드 장악 (`1번 stream-tear` / `5번 radial-dissolve`, 크로스선 0%)**
   - 직전 픽셀 코드 화면을 100% 라이브로 유지한 위에 AI 소스 코드가 `coverage: 0% → 100%`로 서서히 덮어쓰며 통합됩니다.
   - 직후 호흡을 `--pre-finale-breath calm` (`0.6초` 고요한 정적) 또는 `spike` (마지막 날카로운 B/D 전율) 중 선택해 비교할 수 있습니다.
4. **Act 4 (`5.5초`) — 최종 엔딩 후보 2종 (직전 프레임 100% 픽셀 계승, 이음새 0%)**
   - **Candidate A (`particle`, `src/flying_code.py`)**: 화면 속 실제 코드 문자들이 한 번에 날아가지 않고 **4꺼풀(배경 → 그림자 → 건축 구조 → 핵심 피사체 잔상)** 로 나풀나풀 타버린 재처럼 서서히 승천·소멸하며 순수 `#0132D5` 블루스크린 여운으로 끝납니다.
   - **Candidate B (`cursor-push`, `src/terminal_push_finale.py`)**: **파티클 0%**. 직전 코드 화면 자체가 하단 라이브 블록 포인터(`█`)의 가속 `Enter` 줄바꿈에 밀려 한 줄씩 위로 사라진 뒤, `#0132D5` 블루스크린 위에서 4회 간헐적 신호잡음 스파이크가 튀고 순수 블루스크린으로 마무리됩니다.

---

## 3. 프리셋 선택 팁 및 현재 테스트 범위

> **참고 (협업 안내)**: 현재 **전신주·하늘 사진(`shadow`)**, **숲·나무 사진(`structure`)**, 그리고 **실제 열차 창문용 3:1 울트라와이드 실사 영상(`유년의 집`, `2172×724 · 24fps`, `structure`)** 기준으로 검증·튜닝되어 있습니다. 나머지 창문 실사 영상(해변·놀이터 등)이나 15:1 전체 열차 컷을 테스트할 때 톤/강도 조정이 필요하면 공유해 주세요.

- **`--preset structure`** *(기본)*: 주택·벽돌·숲·인물·실내 등 중간톤과 질감이 풍부한 실사 영상에 적합
- **`--preset shadow`**: 밝은 하늘·구름 배경 위에 어두운 전선·철탑·실루엣이 있는 장면에 적합
- **`--max-width 1440`** *(기본)*: 3:1 울트라와이드에서 `1440×480`으로 빠르게 렌더 (`--max-width 0` 입력 시 원본 네이티브 해상도 그대로 출력)
- **이전 5종 바리에이션 보존 브랜치**: v12 직전 GitHub 최종본(5종 피날레 전체)은 `archive/v11-all-variations` 브랜치에 보존되어 있습니다.

---

## 4. 테스트 (개발자용)

```bash
# 전체 자동화 단위 테스트 실행 (19 tests)
python3 -m unittest discover -s tests -v
```
