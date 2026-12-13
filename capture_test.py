"""확인용: 캡처 영역/FPS, 현재 화면 상태(로비/달리는 중/팝업 등), 티켓 읽기, 모델 입력 미리보기.
--keys : 달리는 중일 때만 점프/슬라이드 키 테스트 (로비에서 ↓는 PLAY 버튼이라 건너뜀)

저장: debug/full.png (게임 화면 전체), debug/model_input.png (모델이 보는 영역을 확대)
"""
import os
import sys
import time

import cv2

from common import VK_DOWN, VK_UP, Grabber, bring_to_front, is_foreground, key_down, key_up, preprocess, tap
from game_state import Detector, read_cost, read_tickets
from settings import ROI

g = Grabber()
bring_to_front(g.hwnd)
g.refresh()
print("캡처 영역:", g.region)
if not is_foreground(g.hwnd):
    print("경고: BlueStacks 창을 맨 앞으로 가져오지 못했습니다. 다른 창이 찍힐 수 있으니 BlueStacks를 클릭해 두세요.")

os.makedirs("debug", exist_ok=True)
full = g.grab_full()
h, w = full.shape[:2]
boxed = full.copy()
cv2.rectangle(boxed, (int(w * ROI[0]), int(h * ROI[1])), (int(w * ROI[2]) - 1, int(h * ROI[3]) - 1), (0, 255, 0), 2)
cv2.imwrite("debug/full.png", boxed)
small = preprocess(full)
cv2.imwrite("debug/model_input.png", cv2.resize(small, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))
print("debug/full.png (초록 상자 = 모델이 보는 영역), debug/model_input.png 저장")

det = Detector()
state = det.detect(full)
print(f"화면 상태: {state}  (play {det.score(full, 'play'):.2f}, pause {det.score(full, 'pause'):.2f}, "
      f"popup X {det.find_close(full)[0]:.2f}, 확인 {det.find_confirm(full)[0]:.2f})")
if state == "lobby":
    print("티켓:", read_tickets(full), " PLAY 필요 티켓:", read_cost(full))

n, t0 = 0, time.time()
while time.time() - t0 < 3:
    preprocess(g.grab_full())
    n += 1
print(f"캡처+전처리 속도: {n / 3:.1f} fps")

if "--keys" in sys.argv:
    if state == "lobby":
        print("키 테스트 건너뜀: 로비에서는 ↓가 PLAY 버튼입니다.")
    else:
        print("키 테스트: 점프 (↑)")
        tap(VK_UP)
        time.sleep(1)
        print("슬라이드 1초 (↓ 유지)")
        key_down(VK_DOWN)
        time.sleep(1)
        key_up(VK_DOWN)
        print("끝. 쿠키가 점프/슬라이드 했으면 성공!")
