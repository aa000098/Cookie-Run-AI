"""(선택) 달리는 중 화면의 Jump/Slide 버튼 템플릿 다시 만들기.

templates/ 에 기본 템플릿(play, pause, jump, slide, confirm)이 이미 들어 있어서 보통은 필요 없습니다.
'달리는 중' 판별은 우상단 일시정지 버튼(pause)이 주로 담당하고, Jump/Slide는 보조입니다.
주의: 하단의 "위로"/"아래에" 작은 표시는 BlueStacks 키 안내 오버레이이므로 드래그 영역에 넣지 마세요.

1. 로비 화면에서 실행하면 티켓을 확인하고 PLAY(↓)를 눌러 게임을 시작합니다. (티켓이 소모됩니다)
2. 몇 초 뒤 달리는 화면을 찍어 debug/running.png 로 저장합니다.
3. 뜨는 창에서 좌하단 '점프 버튼'을 드래그 -> Enter, 이어서 우하단 '슬라이드 버튼'을 드래그 -> Enter.

이미 찍어둔 화면으로 다시 고르기:  python calibrate.py --from debug/running.png
"""
import os
import sys
import time

import cv2

from common import Grabber, bring_to_front
from game_state import AutoStarter, Detector, save_template

WAIT_AFTER_PLAY = 6.0   # PLAY 누른 뒤 달리기 화면이 나올 때까지 기다리는 시간


def select(img, title):
    h, w = img.shape[:2]
    scale = min(1.0, 1400 / w, 800 / h)
    view = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setWindowProperty(title, cv2.WND_PROP_TOPMOST, 1)
    x, y, bw, bh = cv2.selectROI(title, view, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(title)
    if bw == 0 or bh == 0:
        return None
    return int(x / scale), int(y / scale), int(bw / scale), int(bh / scale)


if "--from" in sys.argv:
    frame = cv2.imread(sys.argv[sys.argv.index("--from") + 1])
    if frame is None:
        raise SystemExit("이미지를 읽지 못했습니다.")
else:
    g = Grabber()
    bring_to_front(g.hwnd)
    g.refresh()
    lobby = g.grab_full()
    det = Detector()
    state = det.detect(lobby)
    if state != "lobby":
        raise SystemExit("로비 화면(PLAY 버튼이 보이는 화면)에서 실행해 주세요. "
                         f"(PLAY 일치도 {det.score(lobby, 'play'):.2f})")
    result = AutoStarter(g.hwnd).on_lobby(lobby)
    if result != "started":
        raise SystemExit({"no_tickets": "티켓이 부족합니다.",
                          "ocr_failed": "티켓 수를 읽지 못했습니다."}.get(result, result))
    print(f"{WAIT_AFTER_PLAY:.0f}초 뒤 달리는 화면을 찍습니다...")
    time.sleep(WAIT_AFTER_PLAY)
    frame = g.grab_full()
    os.makedirs("debug", exist_ok=True)
    cv2.imwrite("debug/running.png", frame)
    print("debug/running.png 저장")

for name, label in (("jump", "JUMP button (bottom-left) - drag, ENTER"),
                    ("slide", "SLIDE button (bottom-right) - drag, ENTER")):
    box = select(frame, label)
    if box is None:
        print(f"{name}: 건너뜀")
        continue
    save_template(name, frame, box)
    print(f"{name}: 저장 {box}")

det = Detector()
print("확인 -> 이 화면 판별 결과:", det.detect(frame),
      "| jump", round(det.score(frame, "jump"), 2), "slide", round(det.score(frame, "slide"), 2))
