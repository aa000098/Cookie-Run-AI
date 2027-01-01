"""젤리 따라가기 규칙 (play.py 에서 사용).

jelly.pt 로 화면에서 젤리/아이템/쿠키 위치를 찾고:
  - 앞쪽 위에 아이템이 있으면 → 점프
  - 지금 높이로 젤리 줄이 이어지면 → 그대로 (점프 안 함)
  - 지금 높이엔 없고 앞쪽 위에만 젤리가 있으면 → 점프 (훨씬 높으면 2단 점프 강도)
  - 앞에 젤리가 없거나 쿠키를 못 찾으면 → None (play.py 가 기존 모델 판단을 씀)
좌표는 모두 기준 해상도 882x496.

사람 플레이 라벨 52장 분석 (앞 100~240px 젤리 높이 - 쿠키 높이):
  -40px 보다 높으면 대부분 곧 점프, 0 이상이면 대부분 점프 안 함.
"""
import time

import cv2
import numpy as np
import torch

from jelly_model import BASE_H, BASE_W, STRIDE, load_jelly, to_tensor

HUD_Y = 64           # 이 위는 점수/체력 UI
COOKIE_TH = 0.15     # 쿠키 히트맵 점수가 이 이상이어야 쿠키로 인정
#   (0.3 이었을 때 라벨에 없던 캐릭터는 점수가 0.2 대라 구멍 앞에서 판단을 못 하고 떨어졌음)
COOKIE_X = (160, 290)   # 쿠키는 항상 이 가로 범위에서 달림 (라벨 10~90%: 219~260). 밖이면 잘못 찾은 것
JELLY_TH = 0.4
JUMP_NEAR, JUMP_FAR = 80, 230    # 점프 판단: 쿠키 앞 이 범위(px)의 젤리
JUMP_UP = 40         # 앞 젤리가 쿠키보다 이만큼(px) 위면 점프
DOUBLE_UP = 110      # 땅에서 점프할 때 목표가 이만큼 위면 처음부터 2단 점프 계획
AIR_DOUBLE_UP = 60   # 첫 점프 중(공중)인데도 앞 젤리가 아직 이만큼 위면 2단 점프 (안 하면 다시 떨어짐)
#   예전엔 공중에서도 130 기준이라, 높은 발판으로 넘어가는 구멍에서 한 번만 뛰고 빠졌음
LEVEL_NEAR, LEVEL_FAR = 30, 150   # 이 범위에
LEVEL_TOL = 30       #   쿠키 높이 ±30px (또는 아래) 젤리가 있으면 '지금 줄을 따라가는 중' → 점프 안 함
ITEM_NEAR, ITEM_FAR = 40, 260     # 아이템은 조금 더 멀리서부터 노림
MIN_JELLY = 2        # 점프 판단에 필요한 최소 위쪽 젤리 수
# 슬라이드는 젤리 높이로 판단하지 않음 (사람 기록과 비교하니 거의 안 맞았음) → play.py 의 슬라이드 감지기
CROP_W = 512        # 화면 왼쪽 이 폭만 봄 (쿠키 x~230 + 앞 230px 까지면 충분)


class JellyPolicy:
    def __init__(self, path="jelly.pt"):
        self.model = load_jelly(path)
        if self.model.head[-1].out_channels < 3:
            raise RuntimeError(f"{path} 는 쿠키를 모르는 예전 모델입니다 (python jelly_model.py 로 다시 학습)")
        self.last = {}

    def reset(self):
        self.last = {}

    @torch.no_grad()
    def step(self, full_bgr, sliding=False):
        """반환: (행동 0/1 또는 None, 목표 높이 = 노리는 젤리가 쿠키보다 몇 px 위인지 (점프일 때))
        2단 점프 여부는 play.py 가 이 높이로 정함 (땅에서 DOUBLE_UP 이상 / 공중에서 AIR_DOUBLE_UP 이상)"""
        img = cv2.resize(full_bgr, (BASE_W, BASE_H), interpolation=cv2.INTER_AREA)[:, :CROP_W]   # 쿠키~앞쪽만 (속도 2배)
        h = torch.sigmoid(self.model(to_tensor([img])))[0]
        # 쿠키: 화면 왼쪽(쿠키는 x 200~260)에서 최고점
        c = h[2, :, : 400 // STRIDE]
        k = int(torch.argmax(c))
        cyi, cxi = divmod(k, c.shape[1])
        cs = float(c[cyi, cxi])
        cx, cy = (cxi + 0.5) * STRIDE, (cyi + 0.5) * STRIDE
        # 젤리/아이템 점 (x, y, 종류)
        hj, kind = h[:2].max(0)
        peak = (hj == torch.nn.functional.max_pool2d(hj[None], 3, 1, 1)[0]) & (hj > JELLY_TH)
        ys, xs = torch.nonzero(peak, as_tuple=True)
        pts = (np.stack([(xs.numpy() + 0.5) * STRIDE, (ys.numpy() + 0.5) * STRIDE, kind[ys, xs].numpy()], 1)
               if len(xs) else np.zeros((0, 3)))
        pts = pts[pts[:, 1] > HUD_Y]
        self.last = dict(cookie=(cx, cy, cs), pts=pts)
        if cs < COOKIE_TH or not COOKIE_X[0] <= cx <= COOKIE_X[1]:
            return None, 0.0

        def ahead(a, b):
            return pts[(pts[:, 0] > cx + a) & (pts[:, 0] < cx + b)]

        # 1) 아이템이 앞쪽 위에 있으면 먹으러 점프 (젤리 줄보다 우선)
        items = ahead(ITEM_NEAR, ITEM_FAR)
        items = items[(items[:, 2] == 1) & (cy - items[:, 1] >= JUMP_UP)]
        if len(items):
            return 1, float(cy - items[np.argmin(items[:, 0]), 1])
        # 2) 지금 높이(또는 아래)로 젤리 줄이 이어지면 그대로 달림
        #    (예전엔 앞쪽 젤리 전체의 중앙값을 써서, 바닥 줄 + 위쪽 동전이 섞이면 괜히 점프/2단 점프 했음)
        level = ahead(LEVEL_NEAR, LEVEL_FAR)
        if (level[:, 1] >= cy - LEVEL_TOL).sum() >= 1:
            return 0, 0.0
        # 3) 지금 높이엔 젤리가 없고 앞쪽 위에 있으면 점프. 높이는 가장 가까운 위쪽 젤리 몇 개 기준
        far = ahead(JUMP_NEAR, JUMP_FAR)
        high = far[cy - far[:, 1] >= JUMP_UP]
        if len(high) >= MIN_JELLY:
            nearest = high[np.argsort(high[:, 0])[:3]]
            up = cy - np.median(nearest[:, 1])
            # 한 번 점프로 닿는 높이에도 젤리가 있으면 그쪽을 목표로 (땅에서부터 2단 점프를 계획하지 않게)
            mid = ((cy - far[:, 1] >= JUMP_UP) & (cy - far[:, 1] < DOUBLE_UP)).sum()
            return 1, float(min(up, DOUBLE_UP - 1) if mid else up)
        if len(far) + len(level) == 0:
            return None, 0.0                       # 앞에 젤리가 없음 → 모델에 맡김
        return 0, 0.0


class AsyncJelly:
    """JellyPolicy 를 별도 스레드에서 돌림 (한 번에 ~80ms 라 play 루프를 막지 않게).
    play 는 매 프레임 submit 하고, 가장 최근 결과를 받아 씀. 결과가 MAX_AGE 보다 오래되면 None."""
    MAX_AGE = 0.35
    MIN_PERIOD = 0.15   # 최소 이 간격으로만 계산 (쉬지 않고 돌면 다른 모델과 CPU 를 다퉈 fps 가 20 → 9 로 떨어졌음)

    def __init__(self, path="jelly.pt"):
        import threading
        self.policy = JellyPolicy(path)
        self.cv = threading.Condition()
        self.frame = None
        self.result = (None, 0.0, 0.0, 0.0)   # (행동, 점프 강도, 계산 끝난 시각, 그 화면을 받은 시각)
        self.do_reset = False
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            wait = self.MIN_PERIOD - (time.perf_counter() - self.result[2])
            if wait > 0:
                time.sleep(wait)
            with self.cv:
                while self.frame is None:
                    self.cv.wait()
                f, sliding, tf = self.frame
                self.frame = None
                if self.do_reset:
                    self.policy.reset()
                    self.do_reset = False
            try:
                a, up = self.policy.step(f, sliding)
            except Exception as e:   # 스레드가 죽으면 조용히 꺼지므로 출력만
                print("젤리 판단 오류:", e)
                a, up = None, 0.0
            self.result = (a, up, time.perf_counter(), tf)

    def reset(self):
        with self.cv:
            self.do_reset = True
            self.result = (None, 0.0, 0.0, 0.0)

    def step(self, full_bgr, sliding=False):
        """반환: (행동 또는 None, 점프 강도, 이 판단에 쓴 화면을 받은 시각)"""
        with self.cv:
            self.frame = (full_bgr, sliding, time.perf_counter())   # 밀린 프레임은 버리고 최신 것만
            self.cv.notify()
        a, up, t, tf = self.result
        if time.perf_counter() - t > self.MAX_AGE:
            return None, 0.0, 0.0
        return a, up, tf
