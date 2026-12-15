"""게임 상태 판별 (로비 / 달리는 중 / 기타) + 티켓 OCR + 자동 시작.

템플릿은 templates/ 폴더에 있고, calibrate.py 로 만듭니다.
  play.png  : 로비 우하단 PLAY 버튼 글자
  pause.png : 달리는 중 우상단 일시정지 버튼 안쪽 (가장 확실한 '달리는 중' 표시)
  jump.png  : 달리는 중 좌하단 "Jump" 글자 (보조)
  slide.png : 달리는 중 우하단 "Slide" 글자 (보조)
  confirm.png: 결과 화면/보상 팝업의 노란 버튼 "확인" 글자 (찾아서 마우스로 클릭 -> 로비로)
  close.png  : 광고/이벤트 팝업의 노란 X 버튼 안쪽 (찾아서 클릭해 닫음. 광고 '열기'는 누르지 않음)
  skip.png   : 스토리(대화) 화면 오른쪽 위 '건너뛰기' 버튼 (찾아서 클릭)
  bomb.png   : 배 타기 스킬 때 오른쪽 아래 폭탄 버튼 (↓로 발사. 파란색=발사 가능, 회색=충전 중)
주의: 하단의 "위로"/"아래에" 작은 표시는 BlueStacks 키 안내 오버레이라 항상 떠 있으므로 템플릿에 넣지 않습니다.
좌표는 모두 '기준 해상도'(meta.json 의 base) 기준이며, 창 크기가 바뀌어도 비율로 맞춥니다.
"""
import json
import os
import re
import time

import cv2
import numpy as np

from common import VK_DOWN, bring_to_front, click, client_rect, is_foreground, tap  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
TPL_DIR = os.path.join(HERE, "templates")
META_PATH = os.path.join(TPL_DIR, "meta.json")

MATCH_THRESHOLD = 0.75
RUNNING_TEMPLATES = ("pause", "jump", "slide")
REQUIRED_TEMPLATES = ("play", "pause")
CONFIRM_SCALES = (0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6)
CLOSE_SCALES = (0.8, 0.9, 1.0, 1.1, 1.25)
CLOSE_THRESHOLD = 0.85   # X 버튼: 실제 1.00, 다른 화면 최대 0.69
SKIP_THRESHOLD = 0.8     # 건너뛰기 버튼: 실제 1.00, 다른 화면 최대 0.37
SHIP_THRESHOLD = 0.7     # 배 타기 폭탄 버튼: 배 탈 때 0.88~1.00 (회색 충전 중 포함), 평소 0.29 이하
SLIDE_VISIBLE = 0.5      # 오른쪽 아래 "Slide" 글자 일치도가 이보다 낮으면 스킬 구간 (버튼이 다른 모양으로 바뀜)
SEARCH_MARGIN = 0.03   # 템플릿 위치 주변 몇 %까지 찾을지
RUNNING_HOLD = 1.0     # 버튼이 잠깐 안 보여도(눌림 효과 등) 이 시간 동안은 '달리는 중' 유지

# OCR 영역 (기준 해상도 882x496 에서 측정한 비율: x0, y0, x1, y1)
TICKET_AREA = (0.55, 0.0, 1.0, 0.068)                       # 상단 오른쪽 바의 숫자 줄 ("13/30" 이 있는 곳, 아래 충전 타이머 제외)
COST_BOX = (660 / 882, 410 / 496, 700 / 882, 455 / 496)    # PLAY 버튼 왼쪽 티켓 수 "3"


# ---------------- 템플릿 ----------------
def load_meta():
    if os.path.exists(META_PATH):
        with open(META_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {"base": None, "templates": {}}


def save_template(name, frame, box):
    """frame(전체 게임 화면)에서 box=(x, y, w, h) 영역을 템플릿으로 저장."""
    os.makedirs(TPL_DIR, exist_ok=True)
    meta = load_meta()
    h, w = frame.shape[:2]
    if meta["base"] and meta["base"] != [w, h]:
        # 기준 해상도가 다르면 기존 템플릿 기준에 맞춰 변환
        bw, bh = meta["base"]
        frame = cv2.resize(frame, (bw, bh), interpolation=cv2.INTER_AREA)
        sx, sy = bw / w, bh / h
        box = (int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy))
    else:
        meta["base"] = [w, h]
    x, y, bw_, bh_ = box
    cv2.imwrite(os.path.join(TPL_DIR, f"{name}.png"), frame[y:y + bh_, x:x + bw_])
    meta["templates"][name] = list(box)
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


class Detector:
    def __init__(self):
        meta = load_meta()
        self.base = meta["base"]
        self.tpls = {}
        for name, box in meta["templates"].items():
            img = cv2.imread(os.path.join(TPL_DIR, f"{name}.png"), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                self.tpls[name] = (img, box)
        self.last_running = 0.0

    def has(self, *names):
        return all(n in self.tpls for n in names)

    def _norm(self, frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.base and (g.shape[1], g.shape[0]) != tuple(self.base):
            g = cv2.resize(g, tuple(self.base), interpolation=cv2.INTER_AREA)
        return g

    def score(self, frame, name, gray=None):
        if name not in self.tpls:
            return 0.0
        g = self._norm(frame) if gray is None else gray
        tpl, (x, y, w, h) = self.tpls[name]
        H, W = g.shape
        mx, my = int(W * SEARCH_MARGIN), int(H * SEARCH_MARGIN)
        x0, y0 = max(0, x - mx), max(0, y - my)
        x1, y1 = min(W, x + w + mx), min(H, y + h + my)
        area = g[y0:y1, x0:x1]
        if area.shape[0] < h or area.shape[1] < w:
            return 0.0
        return float(cv2.matchTemplate(area, tpl, cv2.TM_CCOEFF_NORMED).max())

    def find_anywhere(self, name, frame, scales, top_frac=0.0, bottom_frac=1.0, gray=None):
        """템플릿을 위치/크기 상관없이 찾기. 반환: (일치도, (x, y) 기준 해상도 좌표의 중심)"""
        if name not in self.tpls:
            return 0.0, None
        g = self._norm(frame) if gray is None else gray
        top = int(g.shape[0] * top_frac)
        area = g[top:int(g.shape[0] * bottom_frac)]
        tpl = self.tpls[name][0]
        best = (0.0, None)
        for s in scales:
            t = cv2.resize(tpl, None, fx=s, fy=s)
            if t.shape[0] > area.shape[0] or t.shape[1] > area.shape[1]:
                continue
            _, v, _, loc = cv2.minMaxLoc(cv2.matchTemplate(area, t, cv2.TM_CCOEFF_NORMED))
            if v > best[0]:
                best = (float(v), (loc[0] + t.shape[1] / 2, top + loc[1] + t.shape[0] / 2))
        return best

    def find_confirm(self, frame, gray=None):
        """화면 아래쪽 절반에서 노란 버튼의 '확인' 글자를 크기 상관없이 찾기.
        결과 화면/보상 팝업마다 버튼 위치와 크기가 달라서 위치 고정 대신 전체 검색합니다."""
        return self.find_anywhere("confirm", frame, CONFIRM_SCALES, top_frac=0.5, gray=gray)

    def skill_state(self, frame, gray=None):
        """스킬 구간인지 + ↓(스킬 발사) 가능 여부. 캐릭터와 상관없이 동작하도록 일반화.
        반환: None (평소) | 'ready' (발사 가능) | 'cooldown' (회색, 충전 중)
        - 구간 판별: 오른쪽 아래 "Slide" 글자가 안 보이면 스킬 구간
          (배 타기 → 폭탄 버튼, 비트 쿠키 → 석궁 버튼 등으로 바뀜. 평소/악마 변신 때는 Slide 가 보임)
        - 발사 가능: 그 버튼 자리의 채도 (닻 쿠키 폭탄: 파란색 약 170 / 회색 약 18, 비트 석궁: 항상 분홍)"""
        if "slide" not in self.tpls or "bomb" not in self.tpls:
            return self.ship_state(frame, gray)
        if self.score(frame, "slide", gray) >= SLIDE_VISIBLE:
            return None
        return self._button_ready(frame)

    def _button_ready(self, frame):
        h, w = frame.shape[:2]
        bw, bh = self.base
        x, y, tw, th = self.tpls["bomb"][1]   # 오른쪽 아래 버튼 가운데 자리
        roi = frame[int(y * h / bh):int((y + th) * h / bh), int(x * w / bw):int((x + tw) * w / bw)]
        sat = float(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1].mean())
        return "ready" if sat > 100 else "cooldown"

    def ship_state(self, frame, gray=None):
        """배 타기 스킬(닻 쿠키 등) 구간인지 + 폭탄(↓) 발사 가능 여부.
        반환: None (배 타는 중 아님) | 'ready' (폭탄 버튼 파란색) | 'cooldown' (회색, 충전 중)
        - 구간 판별: 오른쪽 아래 폭탄 버튼 모양 (배 탈 때 0.88~1.00, 평소 0.29 이하)
        - 발사 가능: 버튼 색의 채도 (파란색 약 170, 회색 약 18)"""
        if "bomb" not in self.tpls:
            return None
        if self.score(frame, "bomb", gray) < SHIP_THRESHOLD:
            return None
        h, w = frame.shape[:2]
        bw, bh = self.base
        x, y, tw, th = self.tpls["bomb"][1]
        roi = frame[int(y * h / bh):int((y + th) * h / bh), int(x * w / bw):int((x + tw) * w / bw)]
        sat = float(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1].mean())
        return "ready" if sat > 100 else "cooldown"

    def find_skip(self, frame, gray=None):
        """스토리 화면 오른쪽 위 '건너뛰기' 버튼 찾기 (화면 위쪽 25%)."""
        return self.find_anywhere("skip", frame, CLOSE_SCALES, bottom_frac=0.25, gray=gray)

    def find_close(self, frame, gray=None):
        """광고/이벤트 팝업의 노란 X(닫기) 버튼 찾기 (화면 전체)."""
        return self.find_anywhere("close", frame, CLOSE_SCALES, gray=gray)

    def detect(self, frame):
        """'lobby' | 'running' | 'story' | 'popup' | 'result' | 'other'"""
        g = self._norm(frame)
        now = time.time()
        # 우상단 일시정지 버튼(항상 보임) 또는 Jump/Slide 버튼(보너스타임 등에는 스킬 버튼으로 바뀜)
        if max(self.score(frame, n, g) for n in RUNNING_TEMPLATES) > MATCH_THRESHOLD:
            self.last_running = now
            return "running"
        if now - self.last_running >= RUNNING_HOLD and self.find_skip(frame, g)[0] > SKIP_THRESHOLD:
            return "story"
        # 팝업(광고 등)은 로비보다 먼저 확인: 팝업 뒤로 PLAY 버튼이 비쳐서 로비로 착각할 수 있음
        if now - self.last_running >= RUNNING_HOLD and self.find_close(frame, g)[0] > CLOSE_THRESHOLD:
            return "popup"
        if self.score(frame, "play", g) > MATCH_THRESHOLD:
            self.last_running = 0.0
            return "lobby"
        if now - self.last_running >= RUNNING_HOLD and self.find_confirm(frame, g)[0] > MATCH_THRESHOLD:
            self.last_running = 0.0
            return "result"
        if now - self.last_running < RUNNING_HOLD:
            return "running"
        return "other"


# ---------------- 티켓 OCR (Windows 내장 OCR) ----------------
def _crop(frame, box):
    h, w = frame.shape[:2]
    return frame[int(box[1] * h):int(box[3] * h), int(box[0] * w):int(box[2] * w)]


def _white_text(img, scale):
    """흰 글씨만 남겨 '흰 바탕 검은 글씨'로 만들기."""
    m = 255 - (img.min(axis=2) > 190).astype(np.uint8) * 255
    ys, xs = np.where(m == 0)
    if len(xs) == 0:
        return None
    m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return cv2.resize(m, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def _ocr(gray, pad=20):
    import winocr  # 로비에서만 쓰므로 필요할 때 불러오기
    img = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    for lang in ("ko", "en"):
        try:
            return winocr.recognize_cv2_sync(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), lang)["text"]
        except Exception:
            continue
    return ""


def read_tickets(frame):
    """(보유, 최대) 또는 None.
    상단바 구성이 바뀔 수 있어서(다른 티켓 아이콘이 앞에 추가되는 등) 위치 고정 대신
    상단 오른쪽 영역 전체를 읽고 '숫자/숫자' 형태를 찾습니다.
    공백은 지우지 않습니다 ("10 80/30" 이 "1080/30" 으로 붙지 않게)."""
    # 티켓이 최대치보다 적으면 숫자 바로 아래에 충전 타이머(예: 24:40, 흰 글씨)가 생겨서 숫자와 섞임
    #   → 아래쪽을 잘라 숫자 줄만 읽음. 실패하면 높이를 조금씩 바꿔 다시 시도.
    #   (로비 화면 5장으로 확인: 높이 0.065~0.07 에서 전부 성공, 0.06 이하는 숫자가 잘림, 0.09 는 타이머와 섞임)
    x0, y0, x1, _ = TICKET_AREA
    for y1 in (0.068, 0.075, 0.062, 0.09):
        m = _white_text(_crop(frame, (x0, y0, x1, y1)), 3)
        if m is None:
            continue
        hit = re.search(r"(\d+)\s*/\s*(\d+)", _ocr(m))
        if hit:
            return int(hit.group(1)), int(hit.group(2))
    return None


def read_cost(frame):
    """PLAY 버튼에 적힌 필요 티켓 수 또는 None.
    숫자 하나만 있으면 Windows OCR이 못 읽어서, 같은 숫자를 3번 이어 붙여 읽은 뒤 1/3만 씁니다."""
    m = _white_text(_crop(frame, COST_BOX), 3)
    if m is None:
        return None
    gap = np.full((m.shape[0], max(4, m.shape[1] // 2)), 255, np.uint8)
    digits = re.sub(r"\D", "", _ocr(np.hstack([m, gap, m, gap, m])))
    if not digits or len(digits) % 3:
        return None
    return int(digits[:len(digits) // 3])


# ---------------- 자동 시작 ----------------
class AutoStarter:
    """로비에서 티켓을 확인하고 PLAY(↓)를 눌러 게임을 시작합니다."""

    START_TIMEOUT = 15.0   # PLAY 누른 뒤 이 시간 안에 달리기가 시작 안 되면 다시 시도
    OCR_RETRIES = 3

    RESULT_CLICK_INTERVAL = 3.0

    def __init__(self, hwnd, render_hwnd=None, detector=None, ticketless_ok=False):
        """ticketless_ok: 티켓이 없는 모드(탈출/이어달리기 등)에서도 PLAY 를 누름.
        이런 모드는 순위표가 있어서 사람이 직접 하는 녹화(record)에서만 켭니다."""
        self.ticketless_ok = ticketless_ok
        self.hwnd = hwnd
        self.render_hwnd = render_hwnd or hwnd
        self.det = detector
        self.clicked_at = 0.0
        self.pressed_at = 0.0
        self.ocr_fail = 0
        self.runs_started = 0

    def on_lobby(self, frame):
        """로비일 때 호출. 'started' | 'waiting' | 'no_tickets' | 'ocr_failed'"""
        if time.time() - self.pressed_at < self.START_TIMEOUT:
            return "waiting"
        tickets = read_tickets(frame)
        if tickets is None and self.ticketless_ok:
            # 상단에 'N/M' 티켓 표시가 없음 = 티켓 없는 모드 -> 바로 PLAY
            return self._press_play("티켓 없는 모드")
        cost = read_cost(frame)
        if tickets is None or cost is None:
            self.ocr_fail += 1
            print(f"  티켓 읽기 실패 ({self.ocr_fail}/{self.OCR_RETRIES}) tickets={tickets} cost={cost}")
            if self.ocr_fail >= self.OCR_RETRIES:
                return "ocr_failed"
            self.pressed_at = time.time() - self.START_TIMEOUT + 1.0  # 1초 뒤 재시도
            return "waiting"
        self.ocr_fail = 0
        have, mx = tickets
        print(f"  티켓 {have}/{mx}, 필요 {cost}")
        if have < cost:
            return "no_tickets"
        return self._press_play()

    def _press_play(self, note=""):
        if not is_foreground(self.hwnd):
            bring_to_front(self.hwnd)
        tap(VK_DOWN, hold=0.08)
        self.pressed_at = time.time()
        self.runs_started += 1
        print(f"  ▶ PLAY 누름 (이번 실행 {self.runs_started}판째){' - ' + note if note else ''}")
        return "started"

    def on_running(self):
        self.pressed_at = 0.0

    def _click_base(self, center):
        if not is_foreground(self.hwnd):
            bring_to_front(self.hwnd)
        x, y, w, h = client_rect(self.render_hwnd)
        bw, bh = self.det.base
        click(x + center[0] * w / bw, y + center[1] * h / bh)

    def on_story(self, frame):
        """스토리 화면일 때 호출: '건너뛰기' 클릭 (2초에 한 번까지)."""
        if self.det is None or time.time() - self.clicked_at < 2.0:
            return
        score, center = self.det.find_skip(frame)
        if center is None or score <= SKIP_THRESHOLD:
            return
        self._click_base(center)
        self.clicked_at = time.time()
        print("  스토리 -> '건너뛰기' 클릭")

    def on_popup(self, frame):
        """광고/이벤트 팝업일 때 호출: X 버튼 클릭 (2초에 한 번까지)."""
        if self.det is None or time.time() - self.clicked_at < 2.0:
            return
        score, center = self.det.find_close(frame)
        if center is None or score <= CLOSE_THRESHOLD:
            return
        self._click_base(center)
        self.clicked_at = time.time()
        self.pressed_at = 0.0   # 팝업 때문에 PLAY가 안 눌렸을 수 있으니 로비에서 다시 시도
        print("  팝업 -> X 클릭")

    def on_result(self, frame):
        """결과 화면/보상 팝업일 때 호출: '확인' 버튼을 찾아 클릭 (3초에 한 번까지)."""
        if self.det is None or time.time() - self.clicked_at < self.RESULT_CLICK_INTERVAL:
            return
        score, center = self.det.find_confirm(frame)
        if center is None or score <= MATCH_THRESHOLD:
            return
        if not is_foreground(self.hwnd):
            bring_to_front(self.hwnd)
        x, y, w, h = client_rect(self.render_hwnd)
        bw, bh = self.det.base
        click(x + center[0] * w / bw, y + center[1] * h / bh)
        self.clicked_at = time.time()
        print("  결과 화면 -> '확인' 클릭")
