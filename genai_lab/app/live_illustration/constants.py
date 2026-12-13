"""살아 있는 일러스트 공통 값. 실험(experiments/live2d, 11/07~11/08)에서 14장으로 정한 값이다."""

CW, CH = 720, 760            # 작업 캔버스(상반신 자르기를 이 크기로 맞춤)
OUT_W, OUT_H = 640, 676      # 기본 출력 창(원본 픽셀이 충분하면 최대 1024까지 키움)
MAX_OUT_W = 1024
FPS = 24
BASE_SECONDS = 5.0           # 숨쉬기·머리카락·고개·카메라 주기(한 바퀴)
FACE_POINTS = 24             # DWPose openpose 순서에서 얼굴 68점 시작 번호(몸 18 + 발 6)
FACE_SCALE_REF = 125.0       # 움직임 픽셀 크기를 정한 기준 얼굴 폭

# 깜빡임: 5초 구간마다 시점을 바꾼다(10초 영상이 5초 반복으로 보이지 않게). 첫 구간은 예전 5초 영상과 같다.
# 2026-11-13 사용자 결정: 깜빡임을 기본에서 뺀다. 앱에서 만든 영상에서 눈을 감을 때마다 눈 주위에 밝은 색 경계선이 선명하게 보였다
# (FLUX로 따로 그린 감은 눈을 붙이는 방식의 한계). 몸 움직임만으로 충분하다. 끄면 eyes·paste 단계가 돌지 않아 GPU를 쓰지 않는다.
# 코드는 지우지 않았다 — True로 바꾸면 예전처럼 감은 눈을 그려 붙인다.
CLOSED_EYES = False
BLINK_PATTERNS = ((1.40, 3.85), (0.75, 3.10), (1.90, 4.15))
BLINK_HOLD_FRAMES = 4        # 감은 상태 프레임 수(약 0.17초), 중간 프레임 없이 바로 감음

# 움직임 크기(얼굴 폭 125px 기준 픽셀, 각도는 도)
BREATH_PX = 3.0
HAIR_PX = 7.0
HAIR_LIFT_PX = 1.5
BANGS_PX = 2.5
CLOTH_PX = 4.0
HEAD_TILT_DEG = 1.6
EARRING_DEG = (8.0, 3.0)
ZOOM = (1.045, 0.035)        # 1.01~1.08배
CAMERA_DRIFT = (18.0, 8.0)
BACKGROUND_FOLLOW = 0.45     # 배경은 카메라 움직임의 45%만 → 깊이감

MEMORY_CAP_GIB = 6.5         # 앱과 같은 GPU 상한
ANIME_SEG = "models--skytnt--anime-seg/snapshots/493cb60893f47441b26ec4fb9a306bce9e342982/isnetis.onnx"
TAG_REL = "hf"               # (참고) 모델 폴더 안 WD 태거 위치 — 실제 경로는 request.json의 model_cache
