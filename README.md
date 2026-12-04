# oops-all-code

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/after-art-hack/oops-all-code/blob/main/colab_studio.ipynb)

> **원본 영상 끝 2.0초 전부터 네이티브 FPS(24fps)로 끊김 없이 물려 들어가는 단일-테이크 1-Bit BSOD · 국소 Optical-Flow 데이터모쉬 · AI 코드 피날레 VFX 파이프라인 (v14.1)**
>
> 딥러닝/생성형 AI 없이 순수 2D 컴퓨터 비전·이미지프로세싱(**OpenCV + NumPy + Pillow**)만으로 작동합니다.

---

> ### 협업 작업자 필독 — 비전·이미지프로세싱 특성 및 샷별 파인튜닝(Fine-Tuning) 안내
>
> 본 파이프라인은 학습된 신경망이 아니라 **규칙 기반 2D 컴퓨터 비전 알고리즘**(2-Pass Bilateral 대구조 엣지 추출, Lab 색대비 살리언시, 시간차 모션 마스크, Farneback Optical Flow, Atkinson 1-bit 디더링)으로 동작합니다.
>
> 이러한 기술 특성상 **입력하는 영상·이미지의 시각 조건에 따라 동일한 기본값이라도 결과물의 밀도와 인상이 크게 달라집니다.**
> - **휘도·명암 분포**: 밝은 하늘·역광 실루엣(`shadow`) vs 따뜻한 벽돌·실내·숲 등 중간톤 복합 장면(`structure`)
> - **고주파 텍스처 밀도**: 벽돌 줄눈·자갈·잔물결·나뭇잎 등 미세 질감의 비중
> - **움직임 패턴**: 고정 카메라 내 국소 움직임(인물·동물·그림자) vs 화면 전체 이동(파도·카메라 패닝)
> - **해상도 및 화면비**: `3.0~3.4:1` 열차 창문 컷, `16:9` 일반 컷, `15:1` 전체 열차 미디어월
>
> 따라서 본 툴은 한 번의 기본 실행으로 모든 샷을 확정하는 원클릭 필터가 아니라, **새로운 영상·이미지를 투입할 때마다 짧은 테스트 렌더(`--preview-pre-sec 3.0`)를 몇 차례 반복하며 아래 4가지 연출 큐(Cue)와 파라미터를 샷 특성에 맞게 파인튜닝하는 작업 흐름**을 전제로 설계되어 있습니다:
> 1. **톤·엣지 추출 프리셋 (`--preset`)**: `structure`(중간톤·복합 질감) / `shadow`(밝은 배경·어두운 실루엣) / `wireframe`(선화 강조)
> 2. **장면 핵심 요소 침식 순서 (`--progression-order`)**: `arch-first`(건축 개구부·외곽 우선, 움직이는 피사체 최후 보존) / `subject-first`(움직이는 피사체 우선 확산)
> 3. **연출 큐 & 템포 (`--overlap`, `--duration-scale`, `--pre-finale-breath`)**: 원본 끝 중첩 시작 시점, 단계별 진행 호흡, 완전 코드화 직후 정적(`calm`) vs 전율(`spike`)
> 4. **데이터모쉬 & 피날레 조합 (`--datamosh` / `--no-datamosh`, `--finale`, `--ending`)**: 레벨 1 국소 데이터모쉬 적용 여부(OFF는 0% 완전 무왜곡), 1번(`stream-tear`) vs 5번(`radial-dissolve`), Candidate A(4꺼풀 타버린 재 승천) vs Candidate B(라이브 커서 밀어내기 + 블루 신호잡음)
>
> **현재 검증 완료 범위**: `나) 유년의 집` 실사 영상(`2172×724 · 24fps`, 3:1 고정 카메라, `structure`), 전신주·하늘 사진(`shadow`), 숲·나무 사진(`structure`) 기준으로 1차 튜닝을 마친 상태입니다. 해변·놀이터 등 다른 창문 영상이나 `15:1` 열차 전체 컷은 실소스 투입 후 위 파라미터의 샷별 튜닝이 필요합니다.

---

## 1. 버전 및 브랜치 관리 (구버전 열람 방법)

GitHub의 **브랜치(Branches)**, **태그(Tags)**, **커밋 히스토리(Commits)** 에서 최신 v14.1과 이전 v11 구버전을 언제든 별도로 확인·복원할 수 있습니다.

| 구분 | Git 참조 (Branch / Tag) | 포함 내용 |
| :--- | :--- | :--- |
| **최신 버전 (권장)** | `main` 브랜치 · `v14.1` 태그 | 단일-테이크 24fps 영상 중첩, 장면 핵심 요소 기반 절제된 코드 카빙(`Option A`), 비-재귀 레벨 1 국소 데이터모쉬, `순서 1(arch-first)` / `순서 2(subject-first)`, 진짜 `0% Datamosh OFF`, Candidate A(4꺼풀 타버린 재) & B(파티클 0% 커서 밀어내기) |
| **구버전 보존본** | `archive/v11-all-variations` 브랜치 · `v11.0` 태그 | v12 개편 직전 GitHub 최종 정지이미지 시퀀스 버전 (기존 5종 AI 피날레 레이아웃 전체 보존 — 2·3·4번 포함) |

```bash
# 구버전(v11 5종 바리에이션 전체) 확인이 필요할 때
git checkout archive/v11-all-variations
# 또는 태그로 읽기 전용 확인
git checkout v11.0

# 다시 최신 버전으로 복귀
git checkout main
```

---

## 2. 빠른 시작 (영상 `.mp4/.mov` 및 사진 `.jpg/.png` 모두 지원)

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
- **영상(`.mp4`/`.mov`) 또는 사진(`.jpg`/`.png`)** 을 드래그&드롭하고 **엔딩 후보(A/B), 피날레 레이아웃(1번/5번), 침식 순서(`arch-first` / `subject-first`), 코드화 직후 호흡(`calm` / `spike`), 데이터모쉬 ON/OFF**를 선택해 바로 렌더·미리보기·다운로드할 수 있습니다.

### 방법 B. 1줄 CLI 실행
```bash
# [기본 추천] 순서 1(건축 개구부·윤곽 우선 -> 움직이는 피사체 최후 보존) + Candidate A(4꺼풀 타버린 재 승천) + 레벨 1 DM ON
python3 render.py footage.mp4 --preset structure --progression-order arch-first --ending particle --finale stream-tear --datamosh --preview-pre-sec 3.0

# 진짜 0% Datamosh OFF 비교본 (공간 왜곡·픽셀 늘림 0%)
python3 render.py footage.mp4 --preset structure --progression-order arch-first --ending particle --finale stream-tear --no-datamosh --preview-pre-sec 3.0

# 순서 2(움직이는 피사체 우선 확산) 비교본
python3 render.py footage.mp4 --preset structure --progression-order subject-first --ending particle --finale stream-tear --datamosh --preview-pre-sec 3.0

# Candidate B(파티클 0% 직접 계승 라이브 커서 밀어내기 + 블루 신호잡음 스파이크)
python3 render.py footage.mp4 --preset structure --progression-order arch-first --ending cursor-push --finale stream-tear --datamosh --preview-pre-sec 3.0

# 5번 피날레(radial-dissolve) + 코드화 완료 직후 마지막 스파이크 포함 버전
python3 render.py footage.mp4 --preset structure --ending particle --finale radial-dissolve --pre-finale-breath spike --datamosh
```

---

## 3. v14.1 단일-테이크 연속 파이프라인 구조 (`src/video_pipeline.py`)

중간 파티클 끊김이나 빈 화면 리셋 없이, **고정 카메라 원본 프레임에서 최종 `#0132D5` 블루스크린까지 단 한 번의 끊김도 없는 연속 변형**으로 이어집니다 (`24fps` 실제 재생 기준 총 VFX 약 `13초`).

1. **Act 1 (`T - 2.0s → T`, 48프레임 = `2.0초`) — 원본 끝 중첩 & 장면 핵심 요소 카빙**
   - `src/scene_anchors.py`가 2-Pass Bilateral 평활화로 벽돌·모래 노이즈를 제거한 **대구조 윤곽선(`macro_edges`)**, **건축 개구부(`aperture_mask`)**, **시간차 움직임(`motion_mask`)** 을 분리합니다.
   - 대구조선에만 `1~2px` 절제된 RGB 분절을 주고, 원색 스티커 글자 대신 **`#0132D5` 딥블루 미세 틈새 + 순백 단색 1-bit 코드**를 선택한 순서(`arch-first` 또는 `subject-first`)에 따라 새겨 넣습니다.
   - 1차 스파이크(`Act 1-B`)는 `--datamosh` 시 화면 면적 `11~14%` 이내의 핵심 구역에만 비-재귀 True-Color P-frame 매크로블록 밀림을 적용합니다 (`--no-datamosh` 시 0% 완전 무왜곡).
2. **Act 2 (`T → T + 3.5s`, 84프레임 = `3.5초`) — 파동 브릿지 & 56프레임 초미세 제자리 픽셀 코드화**
   - 지정한 침식 순서(`arch-first`는 피사체를 마지막까지 실사로 보호)를 따라 1-bit BSOD로 부드럽게 잠식된 뒤, 원본 픽셀 좌표 그대로 `code_level: 0.04 → 1.00`, `void_fill: 0.00 → 0.85`가 촘촘하게 진행됩니다.
3. **Act 3 (`1.5초`) — 직접 계승 AI 코드 장악 (`1번 stream-tear` / `5번 radial-dissolve`, 크로스선 0%)**
   - 직전 픽셀 코드 화면을 100% 라이브로 유지한 위에 AI 소스 코드가 `coverage: 0% → 100%`로 서서히 덮어쓰며 통합되고, 직후 `calm`(0.6초 정적) 또는 `spike` 호흡을 거칩니다.
4. **Act 4 (`5.5초`) — 최종 엔딩 후보 2종 (직전 프레임 100% 픽셀 계승, 이음새 0%)**
   - **Candidate A (`particle`, `src/flying_code.py`)**: 화면 속 실제 코드 문자들이 한 번에 날아가지 않고 **4꺼풀(배경 → 그림자 → 건축 구조 → 핵심 잔상)** 로 나풀나풀 타버린 재처럼 서서히 승천·소멸하며 순수 `#0132D5` 블루스크린으로 종료됩니다.
   - **Candidate B (`cursor-push`, `src/terminal_push_finale.py`)**: **파티클 0%**. 직전 코드 화면 자체가 하단 라이브 블록 포인터(`█`)의 가속 `Enter` 줄바꿈에 밀려 한 줄씩 위로 사라진 뒤, `#0132D5` 블루스크린 위에서 4회 간헐적 신호잡음 스파이크가 튀고 순수 블루스크린으로 마무리됩니다.

---

## 4. 개발자 참고 & 테스트

- 전체 프로젝트 설계·시놉시스·기술 노트는 [`docs/PROJECT_HANDOFF.md`](./docs/PROJECT_HANDOFF.md) 에 정리되어 있습니다.
- 자동화 단위 테스트 실행 (**21 tests**):

```bash
python3 -m unittest discover -s tests -v
```
