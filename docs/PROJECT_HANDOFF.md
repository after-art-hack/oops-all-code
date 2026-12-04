# oops-all-code — 프로젝트 인수인계서 (Fresh Thread Handoff, v14.1)

> **새 스레드에서 이어서 작업할 때 가장 먼저 이 문서를 읽으세요.**
> 이 파일 하나로 전시 기획·기술 스택·확정 연출 룰·브랜치 구조·실사 영상 스펙·현재 완료 상태·다음 작업을 100% 복원할 수 있습니다.

---

## 1. 프로젝트 개요 & 리포지토리 구조
- **GitHub 원격 저장소**: `https://github.com/after-art-hack/oops-all-code` (Public)
- **기술 스택**: 순수 2D 이미지프로세싱 (**OpenCV + NumPy + Pillow**, 딥러닝/생성형 AI 0%, `ffmpeg` 미설치 환경에서도 OpenCV `avc1`/`mp4v` MP4 + Pillow GIF 네이티브 출력)
- **Git 브랜치 규칙**:
  - **`main`**: 최신 v14.1 단일-테이크 시네마틱 파이프라인 (회의 확정 1번 `stream-tear` & 5번 `radial-dissolve` 집중, 크로스선 제거, 구식 VS Code IDE UI 없음)
  - **`archive/v11-all-variations`** (`8452ceb`): v12 개편 직전 GitHub 마지막 v11 상태(기존 5종 피날레 바리에이션 전체 보존)

---

## 2. 전시 마스터 시놉시스 (`15:1` 미디어월)
- **최종 전체 화면**: `3840 × 256px` (`15:1` 울트라와이드)
- **열차 창문 1칸**: 약 `560 × 164px` (`3.4:1`, 테스트 실사 영상은 `2172 × 724` `3.00:1`, **`24.000fps` 네이티브**, **고정 카메라**)
- **확정 타임라인 (`0–70초`)**:
  - `0–8초`: 은회색 기차가 오른쪽 → 왼쪽으로 진입
  - `8–16초`: 5개 창문(`가, 나, 다, 라, 마`)이 열리며 각기 다른 풍경 재생
  - `17초`: `라) 해변` 아스키/코드화 (총 9초)
  - `24초`: `다) 놀이터` (총 16초)
  - `32초`: `마) 숲` (총 24초)
  - `34초`: `가) 하늘` (총 26초)
  - `40초`: `나) 유년의 집` (`주택_엄마+고양이_32초_1080p_2172x724.mp4`, 총 32초, 현재 기준 테스트 영상!)
  - `41–50초`: 9초 동안 은회색 기차 안에서 다섯 아스키/코드 풍경이 함께 움직임
  - `61–66초`: 기관차에서 객차 끝을 향해 창틀과 차체까지 문자로 변환
  - `67–70초`: 기차 전체가 아스키/코드로 바뀐 모습으로 마무리

---

## 3. 확정 연출 & 기술 규칙 (절대 깨뜨리지 말아야 할 불변 원칙)
1. **고정 카메라 100% 유지**: 임의 줌인/팬 절대 금지. 입력은 열차 창문 내부 직사각형 영상 그대로.
2. **네이티브 FPS 자동 매칭 (`--fps 0`)**: 실사 영상(`24.000fps`) 그대로 1:1 싱크, 원본 끝 `2.0초` 전(`T - 2.0s`)부터 코드화 중첩 시작.
3. **단일-테이크 100% 연속성 (중간 파티클·빈 화면 리셋 절대 금지!)**:
   - `Act 1(원본 끝 2.0초 중첩)` → `Act 2(3.5초 초미세 제자리 픽셀 코드화)` → `Act 3(1.5초 직접 계승 AI 코드 coverage 0→100%)` → `Breath(calm 0.6s 정적 또는 spike)` → `Act 4(5.5초 최종 엔딩, Frame 0은 Act 3 마지막 프레임과 픽셀 100% 동일!)`
4. **촌스러운 글리치 탈피 3원칙 (v14.1 확정: `Option A + 레벨 1 + 순서 1 & 순서 2 비교`)**:
   - **Option A (색상 절제)**: 형광 그린·핫마젠타 랜덤 스티커 글자 전면 금지! 대구조 윤곽선(`macro_edges`, 2-pass Bilateral 평활화로 벽돌·모래 노이즈 100% 제거)에만 `1~2px` 얇은 RGB 분절 + `#0132D5` 딥블루 틈새 + 순백(`#F8FBFF`) 단색 1-bit 코드 카빙.
   - **레벨 1 비-재귀 데이터모쉬 (`11~16%` 면적 하드캡)**:
     - **주의 (과거 버그 교훈)**: 스파이크 루프 안에서 왜곡된 프레임을 다시 다음 프레임 입력으로 넣으면(`prev_rendered = frame`) 10중 재귀 누적되어 무지개 뭉개짐으로 폭발함 → 반드시 스파이크 직전 깨끗한 앵커 프레임(`shock_anchor`) 1장을 고정해 비-재귀 단일 변위만 계산할 것!
     - **주의 (`_warp_pixel_stretch` 교훈)**: 원래 `#0132D5` 위 얇은 흰 전선(15%)용으로 만든 함수라, 갈색 벽돌 실사에서는 화면 100%가 `#0132D5`와 멀어져 전체가 과하게 찢어짐. **`--no-datamosh` (Datamosh OFF)** 시에는 공간 워프/픽셀 늘림을 **0%로 완전히 끌 것!**
     - Reality 단계(Shock 1)는 `preserve_natural_color=True`(무지개 색변조 금지, 순수 실사 원색 P-frame 블록 드래그).
   - **침식 순서 2종 비교 지원 (`--progression-order`)**:
     - `arch-first` (**순서 1, 기본값**): 열린 문·창문·마루 밑 건축 개구부 & 대구조선부터 코드화 시작 → `motion_mask`로 탐지된 **아이·고양이 등 살아 움직이는 피사체를 마지막까지 실사로 보호** (상실감 극대화!).
     - `subject-first` (**순서 2**): 움직이는 피사체(아이·고양이)부터 먼저 코드화 시작 후 외곽으로 확산.
5. **최최종 피날레 후보 2종 (`--ending`) — 둘 다 100% 순수 `#0132D5` 블루스크린 종료**:
   - **Candidate A (`particle`, `src/flying_code.py::render_inherited_ash_peel_sequence`)**: Act 3 마지막 화면의 실제 코드 픽셀 자체가 한 번에 날아가지 않고 **4꺼풀(배경 → 그림자 → 건축 구조 → 핵심 잔상)** 로 나풀나풀 타버린 재처럼 서서히 승천·소멸.
   - **Candidate B (`cursor-push`, `src/terminal_push_finale.py::render_inherited_cursor_push_sequence`)**: **파티클 0%**. Act 3 마지막 코드 화면 자체가 하단 라이브 블록 포인터(`█`)의 가속 줄바꿈(`Enter`)에 밀려 통째로 위로 사라진 뒤 `#0132D5` 블루 공백 + 4회 간헐적 신호잡음 스파이크.

---

## 4. 핵심 모듈 맵
| 파일 | 핵심 역할 |
| :--- | :--- |
| `src/scene_anchors.py` | 순수 OpenCV 장면 핵심 요소 추출 (`macro_edges`, `motion_mask`, `aperture_mask`, `subject_protect`, `arch-first`/`subject-first` 파동, 레벨1 `11~16%` 마스크) |
| `src/edge_glitch.py` | `apply_restrained_macro_rgb` (1~2px 대구조 RGB), `carve_semantic_early_code` (`#0132D5`/순백 단색 카빙) |
| `src/bsod_bridge.py` | `render_color_to_bsod_bridge` (실사 → 1-bit BSOD 파동 침식) |
| `src/pixel_warp.py` | `compute_optical_flow`, `apply_optical_flow_datamosh` (레벨1 하드캡 + `preserve_natural_color`) |
| `src/pixel_ascii.py` | `pixel_bsod_to_code_ascii` (제자리 픽셀 기반 코드화 + `void_fill`) |
| `src/vscode_finale.py` | `render_bsod_code_finale(..., coverage=0..1)` (1번 `stream-tear` / 5번 `radial-dissolve` 점진 직접 계승) |
| `src/flying_code.py` | `render_inherited_ash_peel_sequence` (Candidate A: 4꺼풀 타버린 재 승천) |
| `src/terminal_push_finale.py` | `render_inherited_cursor_push_sequence` (Candidate B: 파티클 0% 커서 밀어내기 + 블루 스파이크) |
| `src/video_pipeline.py` | 단일-테이크 24fps 통합 파이프라인 + `export_datamosh_ab_videos` (실시간 24fps & `0.5×` 슬로우모션) |
| `render.py` / `app.py` | 1줄 CLI 및 로컬 브라우저 드래그&드롭 스튜디오 (`http://127.0.0.1:7860`) |
| `tests/test_pipeline.py` | 전체 21개 자동화 단위 테스트 (`python3 -m unittest discover -s tests -v`) |

---

## 5. 자주 쓰는 CLI 실행 명령
```bash
# 순서 1 (건축 개구부 우선 -> 아이·고양이 최후 보존) + Candidate A (4꺼풀 재 승천) + 레벨 1 DM ON
python3 render.py footage.mp4 --preset structure --progression-order arch-first --ending particle --finale stream-tear --datamosh --preview-pre-sec 3.0

# 진짜 0% Datamosh OFF 비교본 (공간 왜곡 0%)
python3 render.py footage.mp4 --preset structure --progression-order arch-first --ending particle --finale stream-tear --no-datamosh --preview-pre-sec 3.0

# 순서 2 (아이·고양이 우선 확산) 비교본
python3 render.py footage.mp4 --preset structure --progression-order subject-first --ending particle --finale stream-tear --datamosh --preview-pre-sec 3.0

# Candidate B (파티클 0% 라이브 커서 밀어내기 + 블루 신호잡음 스파이크)
python3 render.py footage.mp4 --preset structure --progression-order arch-first --ending cursor-push --finale stream-tear --datamosh --preview-pre-sec 3.0
```

---

## 6. 다음 스레드에서 이어서 할 작업 (Roadmap)
1. **v14.1 `순서 1 (arch-first)` vs `순서 2 (subject-first)` 및 진짜 `Datamosh OFF vs ON` 비교 피드백 반영** (`outputs/v14_1_order1_and_true_dm_off/` 검토 결과 기준).
2. **나머지 4개 창문 실사 영상 적용 & 프리셋 튜닝**: `라) 해변` · `다) 놀이터` · `마) 숲` · `가) 하늘` (각 창문마다 1번 `stream-tear` / 5번 `radial-dissolve` 및 `shadow`/`structure` 최적 매칭).
3. **최종 `15:1` (`3840×256`) 열차 전체 샷(`61–70초`) 코드화 지원**: 기관차(좌) → 객차 끝(우) 방향성 `wavefront_seed` 옵션 추가 및 15:1 초광폭 폰트·가독성 검증.
4. **팀 최종 채택안 확정 후 `archive/v11-all-variations` 정리 및 최종 릴리즈 태깅**.
