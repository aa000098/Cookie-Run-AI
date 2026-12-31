"""젤리 위치 라벨 도구.

  python jelly_label.py --sample [N]   녹화에서 프레임 N장(기본 240)을 뽑아 jelly_labels/frames/ 에 저장
  python jelly_label.py                라벨 수정 창 열기 (안 끝낸 프레임부터)
  python jelly_label.py --cookie       쿠키 모드: 끝낸 프레임마다 쿠키 몸 가운데 한 번 클릭 → 자동으로 다음 장
  python jelly_label.py --sample-items [N]   아이템 라벨용 프레임 N장(기본 150, 최근 녹화에서)
  python jelly_label.py --items        아이템 모드: 아이템만 클릭 (젤리는 안 찍음, 없으면 Space)
  python jelly_label.py --sample-cookie [N]  쿠키 라벨용 프레임 N장(기본 120, 최근 녹화 60개에서 = 여러 캐릭터)
  python jelly_label.py --cookie-new   새 쿠키 모드: 쿠키 몸 가운데만 한 번 클릭 → 다음 장 (안 보이면 N)
  python jelly_label.py --sample-obstacles [N]  장애물 라벨용 프레임 N장(기본 200, 사람이 점프/슬라이드하기 직전 장면 위주)
  python jelly_label.py --obstacles    장애물 모드: 1 바닥 장애물(왼쪽 위 모서리) / 2 위 장애물(왼쪽 아래 모서리)
                                       / 3 구멍(바닥이 끝나는 모서리). 쿠키 앞에 보이는 것 모두, 없으면 Space

라벨은 먹을 수 있는 것의 '중심점' 목록 [x, y, 종류]. 상자가 아니라 점이라 클릭 한 번이면 됨.
  종류 0 젤리: 콩/곰/날개곰/코인(큰·작은) 등 점수용
  종류 1 아이템: 부스터, 자석, 생명 등 효과 아이템
  1/2 키 또는 Tab 으로 지금 찍을 종류 전환. 이미 찍힌 점 위를 클릭하면 종류만 바뀜.
  템플릿도 아이템 모드에서 만들면 아이템으로 찍힘 (파일 이름 끝 _item).
템플릿: Shift+드래그로 젤리 하나를 감싸면 템플릿으로 저장되고, 이후 새 프레임마다 비슷한 걸 자동으로 찍어줌.

조작
  왼쪽 클릭        점 추가
  오른쪽 클릭      가까운 점 삭제
  오른쪽 드래그    상자 안 점 모두 삭제
  Shift+왼쪽 드래그  젤리 하나 감싸서 템플릿 추가 (현재 프레임에 바로 적용)
  Space / D        저장하고 다음      A  이전
  F                템플릿 후보 다시 찍기 (지금 점에 추가)
  Z                되돌리기           C  점 모두 지우기
  X                방금 만든 템플릿 삭제 (엉뚱한 걸 잔뜩 찍을 때)
  K                이 프레임 건너뜀 표시 (전환 화면 등 쓸모없는 장면)
  H                도움말 표시/숨김    Q / Esc  저장하고 종료
"""
import glob
import json
import os
import random
import sys

import cv2
import numpy as np

BASE_W, BASE_H = 882, 496
ROOT = "jelly_labels"
FRAMES = os.path.join(ROOT, "frames")
LABELS = os.path.join(ROOT, "labels")
TEMPL = os.path.join(ROOT, "templates")
SCALE = 1.5                      # 화면 표시 배율
CLS_NAME = ["젤리", "아이템", "쿠키", "바닥 장애물", "위 장애물", "구멍"]
# 0: 젤리/코인 (점수), 1: 부스터/자석/생명 등, 2: 쿠키 몸 중심 (장면당 1개)
# 3: 바닥 장애물 왼쪽 위 모서리 (점프), 4: 위에 걸린 장애물 왼쪽 아래 모서리 (슬라이드), 5: 구멍 시작 = 바닥이 끝나는 모서리
CLS_COLOR = [(0, 255, 0), (255, 0, 255), (0, 140, 255), (0, 0, 255), (255, 255, 0), (0, 255, 255)]
OBS = [3, 4, 5]
MATCH_TH = 0.72
MATCH_SCALES = (0.65, 0.75, 0.85, 1.0, 1.15)
# 자동 후보를 찍지 않을 UI 영역 (기준 해상도 비율): 상단 체력바, 하단 아이템 칸
# (점프/슬라이드 버튼은 반투명이라 그 뒤 바닥 젤리가 보이므로 제외하지 않음)
UI_MASKS = [(0.0, 0.0, 1.0, 0.13), (0.0, 0.0, 0.12, 0.30), (0.0, 0.89, 1.0, 1.0)]


# ---------------------------------------------------------------- 프레임 뽑기
def sample(n_total):
    from danger_data import scan_video
    os.makedirs(FRAMES, exist_ok=True)
    vids = sorted(glob.glob("recordings/*.mp4"))
    random.seed(0)
    per = max(1, n_total // len(vids) + 1)
    picks = []
    for v in vids:
        base = v[:-4]
        try:
            _, running, skill, _ = scan_video(base)
        except Exception as e:
            print("건너뜀", base, e)
            continue
        idx_run = np.where(running & ~skill)[0]
        idx_skill = np.where(running & skill)[0]
        idx_run = idx_run[30:]  # 시작 직후 제외
        if len(idx_run) == 0:
            continue
        # 대부분 일반 달리기, 일부 스킬 구간
        k_skill = 1 if len(idx_skill) and random.random() < 0.2 else 0
        chosen = list(np.random.default_rng(len(picks)).choice(idx_run, min(per - k_skill, len(idx_run)), replace=False))
        if k_skill:
            chosen.append(int(random.choice(list(idx_skill))))
        picks += [(v, int(i)) for i in chosen]
    random.shuffle(picks)
    picks = picks[:n_total]
    picks.sort()
    cur, cap = None, None
    for v, i in picks:
        if v != cur:
            cap, cur = cv2.VideoCapture(v), v
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok:
            continue
        name = f"{os.path.basename(v)[:-4]}_{i:05d}.png"
        cv2.imwrite(os.path.join(FRAMES, name), cv2.resize(f, (BASE_W, BASE_H), interpolation=cv2.INTER_AREA))
    print(f"{len(picks)}장 저장 → {FRAMES}")


def sample_items(n_total, recent=40, only=1, prefix="it_", step=60):
    """한 종류만 찍는 라벨용 프레임: 최근 녹화 recent 개에서 고르게 n_total 장.
    only=1 아이템 (it_, 3초 간격), only=2 쿠키 (ck_, 여러 캐릭터/맵을 고르게)."""
    from danger_data import scan_video
    os.makedirs(FRAMES, exist_ok=True)
    os.makedirs(LABELS, exist_ok=True)
    vids = sorted(glob.glob("recordings/*.mp4"), key=os.path.getmtime)[-recent:]
    cands = []
    for v in vids:
        try:
            _, running, skill, _ = scan_video(v[:-4])
        except Exception as e:
            print("건너뜀", v, e)
            continue
        idx = np.where(running & ~skill)[0][30:]
        cands += [(v, int(i)) for i in idx[::step]]
    random.seed(1)
    picks = sorted(random.sample(cands, min(n_total, len(cands))))
    cur, cap, n = None, None, 0
    for v, i in picks:
        name = f"{prefix}{os.path.basename(v)[:-4]}_{i:05d}"
        if os.path.exists(os.path.join(FRAMES, name + ".png")):
            continue
        if v != cur:
            cap, cur = cv2.VideoCapture(v), v
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok:
            continue
        cv2.imwrite(os.path.join(FRAMES, name + ".png"), cv2.resize(f, (BASE_W, BASE_H), interpolation=cv2.INTER_AREA))
        with open(os.path.join(LABELS, name + ".json"), "w", encoding="utf-8") as fp:
            json.dump({"only": only}, fp)
        n += 1
    print(f"{CLS_NAME[only]} 라벨용 {n}장 저장 → {FRAMES}")


def sample_obstacles(n_total=200, lead=(6, 14)):
    """장애물 라벨용 프레임 (ob_): 사람 판에서 점프/슬라이드를 누르기 0.3~0.7초 전 장면 위주 (장애물이 앞에 보임)
    + 일부 아무 장면. 여러 판에서 고르게. 위 장애물은 드물어서 슬라이드 직전 장면을 많이 뽑음."""
    from danger_data import EXCLUDE, scan_video
    from dataset import list_recordings
    os.makedirs(FRAMES, exist_ok=True)
    os.makedirs(LABELS, exist_ok=True)
    rng = random.Random(2)
    pre_slide, pre_jump, other = [], [], []
    for base, d in list_recordings("human"):
        if os.path.basename(base) in EXCLUDE:
            continue
        try:
            _, running, skill, _ = scan_video(base)
        except Exception as e:
            print("건너뜀", base, e)
            continue
        keys = np.asarray(d["labels"]).astype(np.int64)
        n = min(len(keys), len(running))
        ok = running[:n].astype(bool) & ~skill[:n].astype(bool)
        ok[:40] = False
        v = base + ".mp4"
        for t in range(1, n):
            if keys[t] != keys[t - 1] and keys[t] in (1, 2):   # 누르기 시작
                s = t - rng.randint(*lead)
                if s > 0 and ok[s]:
                    (pre_slide if keys[t] == 2 else pre_jump).append((v, s))
        other += [(v, int(i)) for i in np.where(ok)[0][::80]]
    k_slide = min(len(pre_slide), int(n_total * 0.4))
    k_jump = min(len(pre_jump), int(n_total * 0.4))
    picks = rng.sample(pre_slide, k_slide) + rng.sample(pre_jump, k_jump)
    picks += rng.sample(other, min(len(other), n_total - len(picks)))
    picks = sorted(set(picks))
    print(f"슬라이드 직전 {k_slide}, 점프 직전 {k_jump}, 그 외 {len(picks) - k_slide - k_jump}")
    cur, cap, cnt = None, None, 0
    for v, i in picks:
        name = f"ob_{os.path.basename(v)[:-4]}_{i:05d}"
        if os.path.exists(os.path.join(FRAMES, name + ".png")):
            continue
        if v != cur:
            cap, cur = cv2.VideoCapture(v), v
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok:
            continue
        cv2.imwrite(os.path.join(FRAMES, name + ".png"), cv2.resize(f, (BASE_W, BASE_H), interpolation=cv2.INTER_AREA))
        with open(os.path.join(LABELS, name + ".json"), "w", encoding="utf-8") as fp:
            json.dump({"only": OBS}, fp)
        cnt += 1
    print(f"장애물 라벨용 {cnt}장 저장 → {FRAMES}")


def only_of(lab):
    """이 라벨이 일부 종류만 찍는 프레임이면 그 종류 (1 아이템, 2 쿠키, [3,4,5] 장애물), 아니면 None"""
    return lab.get("only", 1 if lab.get("items_only") else None)


def only_list(only):
    return None if only is None else list(only) if isinstance(only, list) else [only]


# ---------------------------------------------------------------- 템플릿 후보
def load_templates():
    os.makedirs(TEMPL, exist_ok=True)
    return [(p, cv2.imread(p)) for p in sorted(glob.glob(os.path.join(TEMPL, "*.png")))]


def template_cls(path):
    """템플릿 파일 이름 끝이 _item 이면 아이템, 아니면 젤리."""
    return 1 if os.path.basename(path).endswith("_item.png") else 0


def in_ui(x, y):
    fx, fy = x / BASE_W, y / BASE_H
    return any(a <= fx <= c and b <= fy <= d for a, b, c, d in UI_MASKS)


_MODEL = []


def model_points(img, th=0.4):
    """학습된 jelly.pt 가 있으면 그 예측을 후보로 (템플릿보다 훨씬 잘 찾음)."""
    if not _MODEL:
        if not os.path.exists("jelly.pt"):
            _MODEL.append(None)
        else:
            from jelly_model import load_jelly
            _MODEL.append(load_jelly("jelly.pt"))
    if _MODEL[0] is None:
        return []
    from jelly_model import detect
    return [[round(x, 1), round(y, 1), c] for x, y, c, _ in detect(_MODEL[0], [img], th)[0] if not in_ui(x, y)]


def propose(img, templates):
    """모델 예측 + 템플릿 매칭 → [x, y, 종류] 목록 (겹치는 건 하나로)."""
    pts = model_points(img)
    for q in propose_templates(img, templates):
        if all((q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 > 10 ** 2 for p in pts):
            pts.append(q)
    return pts


def propose_templates(img, templates):
    """여러 템플릿 × 여러 크기로 매칭 → [x, y, 종류] 목록 (겹치는 건 하나로)."""
    cands = []
    variants = [(t, template_cls(p)) for p, t in templates] + \
               [(cv2.flip(t, 1), template_cls(p)) for p, t in templates]   # 좌우 반전도 (기울어진 콩 젤리)
    for t, c in variants:
        for s in MATCH_SCALES:
            tw, th = int(t.shape[1] * s), int(t.shape[0] * s)
            if tw < 8 or th < 8:
                continue
            ts = cv2.resize(t, (tw, th), interpolation=cv2.INTER_AREA)
            r = cv2.matchTemplate(img, ts, cv2.TM_CCOEFF_NORMED)
            ys, xs = np.where(r > MATCH_TH)
            for y, x in zip(ys, xs):
                cands.append((float(r[y, x]), x + tw / 2, y + th / 2, min(tw, th), c))
    cands.sort(reverse=True)
    pts = []
    for sc, x, y, sz, c in cands:
        if in_ui(x, y):
            continue
        if all((x - px) ** 2 + (y - py) ** 2 > (0.6 * sz) ** 2 for px, py, _, _ in pts):
            pts.append((x, y, sz, c))
    return [[round(x, 1), round(y, 1), c] for x, y, _, c in pts]


# ---------------------------------------------------------------- 라벨 창
class Labeler:
    def __init__(self, cookie_mode=False, items_mode=False, cookie_new=False, obs_mode=False):
        os.makedirs(LABELS, exist_ok=True)
        self.items_mode = items_mode
        self.obs_mode = obs_mode
        # 일부 종류만 찍는 프레임(it_ 아이템, ck_ 쿠키, ob_ 장애물)은 그 모드에서만, 나머지는 일반/쿠키 모드에서만
        self.only = OBS if obs_mode else 1 if items_mode else 2 if cookie_new else None
        self.files = [f for f in sorted(glob.glob(os.path.join(FRAMES, "*.png")))
                      if only_of(self.label_of(f)) == self.only]
        if not self.files:
            sys.exit("프레임이 없습니다. 먼저: python jelly_label.py "
                     + ("--sample-obstacles" if obs_mode else "--sample-items" if items_mode
                        else "--sample-cookie" if cookie_new else "--sample"))
        self.cookie_mode = cookie_mode or cookie_new
        if cookie_mode and not cookie_new:
            # 쿠키 모드: 젤리 라벨을 끝낸 프레임만, 쿠키를 아직 안 찍은 것부터
            self.files = [f for f in self.files if self.label_of(f).get("done") and not self.label_of(f).get("skip")]
            if not self.files:
                sys.exit("젤리 라벨을 끝낸 프레임이 없습니다.")
        self.templates = load_templates()
        if self.cookie_mode:
            self.i = next((k for k, f in enumerate(self.files) if not self.has_cookie(f)), 0)
        else:
            self.i = next((k for k, f in enumerate(self.files) if not self.label_of(f).get("done")), 0)
        self.help = True
        self.drag = None   # (버튼, 시작점, shift)
        self.last_template = None
        self.cls = 3 if obs_mode else 2 if self.cookie_mode else 1 if items_mode else 0  # 종류 번호는 CLS_NAME
        self.mouse = (0, 0)
        self.count_done()
        self.load()

    def label_path(self, f):
        return os.path.join(LABELS, os.path.basename(f)[:-4] + ".json")

    def label_of(self, f):
        p = self.label_path(f)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fp:
                return json.load(fp)
        return {}

    def has_cookie(self, f):
        lab = self.label_of(f)
        return lab.get("no_cookie") or any(len(p) == 3 and p[2] == 2 for p in lab.get("points", []))

    def load(self):
        f = self.files[self.i]
        self.img = cv2.imread(f)
        lab = self.label_of(f)
        if "points" in lab:
            self.points = [p if len(p) == 3 else [p[0], p[1], 0] for p in lab["points"]]   # 예전 라벨은 젤리
            self.skip = lab.get("skip", False)
            self.no_cookie = lab.get("no_cookie", False)
        elif self.only is not None:
            # 아이템 모드: 모델이 아이템이라고 본 것만 후보 (낮은 기준값, 틀리면 오른쪽 클릭으로 삭제)
            # 장애물 모드: 모델이 장애물을 배운 뒤라면 그 예측을 후보로 (처음엔 없음)
            # 새 쿠키 모드: 후보 없이 바로 클릭
            if self.only == 1:
                self.points = [p for p in model_points(self.img, 0.25) if p[2] == 1]
            elif self.obs_mode:
                self.points = [p for p in model_points(self.img, 0.3) if p[2] in OBS]
            else:
                self.points = []
            self.skip = False
            self.no_cookie = False
        else:
            self.points = propose(self.img, self.templates)   # 처음 여는 프레임은 자동 후보
            self.skip = False
            self.no_cookie = False
        self.history = []

    def save(self, done=True):
        with open(self.label_path(self.files[self.i]), "w", encoding="utf-8") as fp:
            lab = {"points": self.points, "skip": self.skip, "done": done, "no_cookie": self.no_cookie}
            if self.only is not None:
                lab["only"] = self.only
                lab["points"] = [p for p in self.points if p[2] in only_list(self.only)]
            json.dump(lab, fp)
        self.count_done()

    def count_done(self):
        # 화면 그릴 때마다 240개 파일을 읽지 않도록 저장할 때만 셈
        if self.cookie_mode:
            self.done_count = sum(1 for f in self.files if self.has_cookie(f))
        else:
            self.done_count = sum(1 for f in self.files if self.label_of(f).get("done"))

    def next_cookie(self):
        """쿠키 모드: 저장하고 쿠키 안 찍은 다음 프레임으로."""
        self.save(done=True)
        nxt = next((k for k in range(self.i + 1, len(self.files)) if not self.has_cookie(self.files[k])), None)
        if nxt is None:
            nxt = min(self.i + 1, len(self.files) - 1)
        self.i = nxt
        self.load()

    def push(self):
        self.history.append([p[:] for p in self.points])

    # 좌표 변환
    def to_base(self, x, y):
        return x / SCALE, y / SCALE

    def on_mouse(self, ev, x, y, flags, _):
        self.mouse = (x, y)
        bx, by = self.to_base(x, y)
        shift = bool(flags & cv2.EVENT_FLAG_SHIFTKEY)
        if ev in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            self.drag = (ev, (bx, by), shift)
        elif ev in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP) and self.drag:
            kind, (sx, sy), sh = self.drag
            self.drag = None
            moved = abs(bx - sx) > 4 or abs(by - sy) > 4
            if kind == cv2.EVENT_LBUTTONDOWN:
                if sh and moved and not self.obs_mode:
                    self.add_template(sx, sy, bx, by)
                elif not moved and self.cls == 2:
                    # 쿠키는 한 장에 하나: 기존 쿠키 점을 바꿈. 쿠키 모드면 바로 다음 장으로
                    self.push()
                    self.points = [p for p in self.points if p[2] != 2] + [[round(bx, 1), round(by, 1), 2]]
                    self.no_cookie = False
                    if self.cookie_mode:
                        self.next_cookie()
                elif not moved:
                    self.push()
                    # 이미 찍힌 점 위를 다른 종류로 클릭하면 종류만 바꿈 (예전 라벨의 아이템 고치기)
                    near = [k for k, p in enumerate(self.points) if (p[0] - bx) ** 2 + (p[1] - by) ** 2 < 10 ** 2]
                    if near and self.points[near[0]][2] != self.cls:
                        self.points[near[0]][2] = self.cls
                    else:
                        self.points.append([round(bx, 1), round(by, 1), self.cls])
            else:
                self.push()
                if moved:
                    x0, x1 = sorted((sx, bx))
                    y0, y1 = sorted((sy, by))
                    self.points = [p for p in self.points if not (x0 <= p[0] <= x1 and y0 <= p[1] <= y1)]
                elif self.points:
                    d = [(p[0] - bx) ** 2 + (p[1] - by) ** 2 for p in self.points]
                    k = int(np.argmin(d))
                    if d[k] < 20 ** 2:
                        self.points.pop(k)

    def add_template(self, x0, y0, x1, y1):
        x0, x1 = sorted((int(x0), int(x1)))
        y0, y1 = sorted((int(y0), int(y1)))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return
        t = self.img[y0:y1, x0:x1].copy()
        k = 0
        while glob.glob(os.path.join(TEMPL, f"t{k:03d}*.png")):
            k += 1
        p = os.path.join(TEMPL, f"t{k:03d}" + ("_item" if self.cls == 1 else "") + ".png")
        cv2.imwrite(p, t)
        self.templates.append((p, t))
        self.last_template = p
        self.push()
        new = propose(self.img, [(p, t)])
        self.points += [q for q in new if all((q[0] - a[0]) ** 2 + (q[1] - a[1]) ** 2 > 64 for a in self.points)]
        print(f"템플릿 추가: {p} ({x1 - x0}x{y1 - y0}), 후보 {len(new)}개")

    def draw(self):
        v = cv2.resize(self.img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_LINEAR)
        if self.skip:
            v = (v * 0.4).astype(np.uint8)
        for x, y, k in self.points:
            k = int(k)
            c = (int(x * SCALE), int(y * SCALE))
            if k in OBS:
                mk = {3: cv2.MARKER_TRIANGLE_UP, 4: cv2.MARKER_TRIANGLE_DOWN, 5: cv2.MARKER_DIAMOND}[k]
                cv2.drawMarker(v, c, (0, 0, 0), mk, 26, 5)
                cv2.drawMarker(v, c, CLS_COLOR[k], mk, 26, 2)
                cv2.circle(v, c, 2, CLS_COLOR[k], -1)
                continue
            r = 12 if k == 2 else 6
            cv2.circle(v, c, r, (0, 0, 0), 3)
            cv2.circle(v, c, r, CLS_COLOR[k], 2)
            if k == 2:
                cv2.drawMarker(v, c, CLS_COLOR[k], cv2.MARKER_CROSS, 30, 2)
        if self.drag:
            kind, (sx, sy), sh = self.drag
            col = (255, 200, 0) if sh else (0, 0, 255)
            cv2.rectangle(v, (int(sx * SCALE), int(sy * SCALE)), self.mouse, col, 2)
        n_item = sum(1 for p in self.points if p[2] == 1)
        n_jelly = sum(1 for p in self.points if p[2] == 0)
        if self.obs_mode:
            cnt = "  ".join(f"{CLS_NAME[c]} {sum(1 for p in self.points if p[2] == c)}" for c in OBS)
            status = f"[장애물 모드] {self.i + 1}/{len(self.files)}  완료 {self.done_count}  {cnt}" \
                     f"   ▶ 지금 찍는 종류: {CLS_NAME[self.cls]}" + ("  [건너뜀]" if self.skip else "")
            lines = [status]
            if self.help:
                lines += ["1 바닥 장애물(빨강): 왼쪽 위 모서리 | 2 위 장애물(하늘): 왼쪽 아래 모서리"
                          " | 3 구멍(노랑): 바닥이 끝나는 모서리 | Tab 전환",
                          "쿠키 앞(오른쪽)에 보이는 것 모두 | 없으면 그냥 Space | R클릭 삭제 | Z 되돌리기"
                          " | A 이전 | K 건너뜀 | H 도움말 | Q 종료"]
            put_text(v, lines)
            return v
        if self.cookie_mode:
            status = f"[쿠키 모드] {self.i + 1}/{len(self.files)}  쿠키 찍은 장면 {self.done_count}" \
                     + ("  [쿠키 안 보임]" if self.no_cookie else "")
            lines = [status, "쿠키 몸 가운데를 클릭하면 저장하고 다음 장면 | N 쿠키 안 보임 | A 이전 | Q 종료"]
            put_text(v, lines)
            return v
        if self.items_mode:
            status = f"[아이템 모드] {self.i + 1}/{len(self.files)}  완료 {self.done_count}  이 장면 아이템 {n_item}"
            lines = [status, "아이템(물약 방울, 자석, 부스터, 생명 등) 가운데 클릭 | R클릭 삭제 | Space 저장·다음 (없으면 그냥 Space)"
                             " | A 이전 | K 건너뜀 | Q 종료"]
            put_text(v, lines)
            return v
        status = f"{self.i + 1}/{len(self.files)}  완료 {self.done_count}  젤리 {n_jelly}  아이템 {n_item}" \
                 f"  템플릿 {len(self.templates)}   ▶ 지금 찍는 종류: {CLS_NAME[self.cls]}" \
                 + ("  [건너뜀]" if self.skip else "")
        lines = [status]
        if self.help:
            lines += ["1 젤리(초록) / 2 아이템(보라) / 3 쿠키(주황, 한 장에 1개) / Tab 전환 | 찍힌 점 위 클릭 = 지금 종류로 바꿈",
                      "L클릭 추가 | R클릭 삭제 | R드래그 영역삭제 | Shift+L드래그 템플릿",
                      "Space/D 다음 | A 이전 | F 후보 | Z 되돌리기 | X 방금 템플릿 삭제 | C 전체삭제 | K 건너뜀 | H 도움말 | Q 종료"]
        put_text(v, lines)
        return v

    def run(self):
        win = "jelly label"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win, self.on_mouse)
        while True:
            cv2.imshow(win, self.draw())
            k = cv2.waitKey(20) & 0xFF
            if k == 255:
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    self.save(done=self.label_of(self.files[self.i]).get("done", False))
                    break
                continue
            ch = chr(k).lower() if k < 128 else ""
            if self.obs_mode and ch in ("1", "2", "3"):
                self.cls = OBS[int(ch) - 1]
            elif self.obs_mode and k == 9:
                self.cls = OBS[(OBS.index(self.cls) + 1) % len(OBS)]
            elif self.obs_mode and ch in ("f", "x", "c"):
                pass   # 템플릿/전체삭제는 장애물 모드에서 안 씀 (실수 방지)
            elif ch == "1":
                self.cls = 0
            elif ch == "2":
                self.cls = 1
            elif ch == "3":
                self.cls = 2
            elif k == 9:   # Tab
                self.cls = (self.cls + 1) % 3
            elif ch == "n" and self.cookie_mode:
                self.no_cookie = True
                self.points = [p for p in self.points if p[2] != 2]
                self.next_cookie()
            elif ch in (" ", "d") and self.cookie_mode:
                self.next_cookie()
            elif ch in (" ", "d"):
                self.save()
                if self.i < len(self.files) - 1:
                    self.i += 1
                    self.load()
            elif ch == "a":
                self.save(done=self.label_of(self.files[self.i]).get("done", False))
                if self.i > 0:
                    self.i -= 1
                    self.load()
            elif ch == "f":
                self.push()
                new = propose(self.img, self.templates)
                self.points += [q for q in new if all((q[0] - a[0]) ** 2 + (q[1] - a[1]) ** 2 > 64 for a in self.points)]
            elif ch == "x" and self.last_template:
                # 방금 만든 템플릿이 엉뚱한 걸 잔뜩 찍으면: 템플릿 삭제 + 그때 찍힌 점도 되돌림
                os.remove(self.last_template)
                self.templates = [(p, t) for p, t in self.templates if p != self.last_template]
                print("템플릿 삭제:", self.last_template)
                self.last_template = None
                if self.history:
                    self.points = self.history.pop()
            elif ch == "z" and self.history:
                self.points = self.history.pop()
            elif ch == "c":
                self.push()
                self.points = []
            elif ch == "k":
                self.skip = not self.skip
            elif ch == "h":
                self.help = not self.help
            elif ch == "q" or k == 27:
                self.save(done=self.label_of(self.files[self.i]).get("done", False))
                break
        cv2.destroyAllWindows()
        self.count_done()
        print(f"{'쿠키 ' if self.cookie_mode else ''}완료 {self.done_count}/{len(self.files)}")


def put_text(img, lines):
    """한글 표시 (cv2.putText는 한글 불가 → PIL, 없으면 영어 없이 상태만)."""
    try:
        from PIL import Image, ImageDraw, ImageFont
        font = ImageFont.truetype("malgun.ttf", 16)
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        for j, s in enumerate(lines):
            y = 6 + j * 22
            d.text((9, y + 1), s, font=font, fill=(0, 0, 0))
            d.text((8, y), s, font=font, fill=(255, 255, 255))
        img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    except Exception:
        cv2.putText(img, lines[0], (8, 22), 0, 0.6, (255, 255, 255), 2)


if __name__ == "__main__":
    if "--sample-obstacles" in sys.argv:
        k = sys.argv.index("--sample-obstacles")
        sample_obstacles(int(sys.argv[k + 1]) if len(sys.argv) > k + 1 and sys.argv[k + 1].isdigit() else 200)
    elif "--sample-items" in sys.argv:
        k = sys.argv.index("--sample-items")
        sample_items(int(sys.argv[k + 1]) if len(sys.argv) > k + 1 and sys.argv[k + 1].isdigit() else 150)
    elif "--sample-cookie" in sys.argv:
        k = sys.argv.index("--sample-cookie")
        sample_items(int(sys.argv[k + 1]) if len(sys.argv) > k + 1 and sys.argv[k + 1].isdigit() else 120,
                     recent=60, only=2, prefix="ck_", step=40)
    elif "--sample" in sys.argv:
        k = sys.argv.index("--sample")
        n = int(sys.argv[k + 1]) if len(sys.argv) > k + 1 and sys.argv[k + 1].isdigit() else 240
        sample(n)
    else:
        Labeler(cookie_mode="--cookie" in sys.argv, items_mode="--items" in sys.argv,
                cookie_new="--cookie-new" in sys.argv, obs_mode="--obstacles" in sys.argv).run()
