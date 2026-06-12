# Black Hole — Schwarzschild Geodesic Renderer

우주 한가운데의 블랙홀을 GPU에서 **광자 측지선(null geodesic)을 픽셀마다 적분**해
실시간으로 렌더링하는 시뮬레이션입니다. Python + GLSL (moderngl).

![preview](frame.png)

## 실행

```
pip install -r requirements.txt
python main.py
```

첫 실행 시 ESO 밀키웨이 360° 파노라마(© ESO/S. Brunier, CC BY 4.0)를 한 번
다운로드해 `assets/`에 캐시합니다. 다운로드가 불가능하면 절차적 별하늘을
생성해 항상 실행됩니다.

## 물리

기하 단위계 `Rs = 1` (사건지평선 r=1, 광자구 r=1.5, ISCO r=3).

- **중력 렌즈**: 각 픽셀의 광선을 `d²x/dλ² = -3/2 h² x / r⁵` (h = |x×v| 보존)
  로 RK4 적분 — Schwarzschild 광자 편향의 정확한 형태. 적응적 스텝
  (광자구 근처에서 미세, 원거리에서 큼).
- **사건지평선 / 광자 링**: r < 1 포획 → 검정. 광자구를 맴도는 광선이
  자연스럽게 밝은 광자 링을 만듭니다.
- **강착원반**: 적도면 교차 검출. Shakura–Sunyaev 온도분포
  `T ∝ r^{-3/4}(1-√(r_in/r))^{1/4}`, Planckian locus 흑체 색.
- **상대론 효과**: Keplerian 궤도속도 `v = 1/√(2(r-1))` (ISCO에서 0.5c),
  도플러 빔잉(다가오는 쪽 밝고 푸르게), 중력 적색편이 `√(1-1/r)`.
- **난류**: 차등회전(Keplerian ω ∝ r^{-3/2})으로 전단되는 FBM 노이즈.
- **후처리**: HDR → 브라이트패스 + 가우시안 블룸 → ACES 톤매핑 → 디더링.

## 조작

| 입력 | 동작 |
|---|---|
| 드래그 / 휠 | 카메라 회전 / 줌 |
| **H** 또는 우상단 버튼 | **모든 UI 숨기기/보이기** |
| Space | 자동 궤도 on/off |
| ↑ / ↓ | 노출 |
| ← / → | 원반 시간 배속 |
| B | 블룸 on/off |
| R | 렌더 해상도 스케일 (1.0 / 0.75 / 0.5 — 성능용) |
| F | 전체화면 |
| Esc | 종료 |

## 파일

- `main.py` — 창, 렌더 패스 오케스트레이션, 입력
- `shaders/blackhole.frag` — 측지선 적분 + 원반 + 렌즈 (핵심)
- `shaders/bright.frag`, `blur.frag`, `composite.frag` — 블룸/톤매핑
- `camera.py` — 부드러운 궤도 카메라
- `hud.py` — PIL 기반 최소 HUD + Hide UI 버튼
- `assets.py` — 파노라마 다운로드/캐시 + 절차적 폴백
- `test_render.py` — 창 없이 한 프레임 렌더 (검증용)
