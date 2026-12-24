"""위험 감지기용 데이터 뽑기: 녹화 영상에서 '부딪힘 직전' (위험) 과 '그냥 달려도 괜찮았던' (안전) 장면.

정답은 게임이 알려줌: 체력이 뚝 떨어지면 그 직전에 쿠키 앞에 있던 게 장애물.
  위험: 부딪히기 DANGER_LEAD 초 전 (쿠키 앞에 장애물이 다가오는 중)
  안전: 앞으로 SAFE_HORIZON 초 동안 ↑/↓ 를 안 눌렀는데(그냥 달림) 부딪히지 않은 장면
        (점프로 넘은 장애물은 '안전'이 아니므로, 키를 누른 장면은 안전에 넣지 않음)
  제외: 스킬 구간(Slide 글자 없음), 판 시작/끝, 악마 쿠키 판(변신 중 무적이라 장애물을 지나가도 안 깎임)

영상 1개 스캔 결과(체력/달리는 중/스킬 구간)는 recordings/<이름>.scan.npz 에 캐시.
"""
import os

import cv2
import numpy as np

from dataset import list_recordings
from game_state import MATCH_THRESHOLD, SLIDE_VISIBLE, Detector
from rewards import detect_hits, health_of, outcome_of, refine_outcome

FPS = 20
DANGER_LEAD = (0.15, 0.55)   # 부딪히기 이 시간(초) 전 장면이 '위험'
SAFE_HORIZON = 0.8           # 이 시간 동안 그냥 달렸는데 안 부딪히면 '안전'
SAFE_KEYFREE_BEFORE = 0.6    # 그리고 그 전 이 시간 동안도 키를 안 눌렀어야 함 (쿠키가 땅에 있는 상태)
FALL_MIN_HEALTH = 0.33       # FAIL 직전 체력 바가 이보다 길면 '떨어져 죽음' (바닥은 약 0.27)
# 악마 쿠키 판 (변신 중 무적): 위험/안전 판단이 틀어지므로 제외
EXCLUDE = {"human_20261205_225332", "human_20261205_225653", "human_20261205_225924", "human_20261205_230218"}


def scan_video(base):
    cache = base + ".scan.npz"
    video = base + ".mp4"
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(video):
        c = np.load(cache, allow_pickle=True)
        health, running, skill, outcome = c["health"], c["running"], c["skill"], str(c["outcome"])
        if not outcome and not os.path.exists(base + ".outcome_checked"):
            # 예전에 결과를 못 읽은 판('게임결과!' 화면 등)은 끝부분만 다시 읽음
            cap = cv2.VideoCapture(video)
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n - 10))
            tail = []
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                tail.append(f)
            outcome = outcome_of(tail) or ""
            if outcome:
                np.savez(cache, health=health, running=running, skill=skill, outcome=outcome)
            else:
                open(base + ".outcome_checked", "w").close()
        return health, running, skill, outcome
    det = Detector()
    cap = cv2.VideoCapture(video)
    health, running, skill, tail = [], [], [], []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        health.append(health_of(f))
        running.append(det.score(f, "pause") > MATCH_THRESHOLD)
        skill.append(det.score(f, "slide") < SLIDE_VISIBLE)
        tail = (tail + [f])[-10:]
    outcome = outcome_of(tail) or ""
    health, running, skill = np.array(health), np.array(running), np.array(skill)
    np.savez(cache, health=health, running=running, skill=skill, outcome=outcome)
    return health, running, skill, outcome


RESCUE_TH = 0.7
# 추락 위험 구간: 죽어서 화면이 멈춘 순간(부활 창 8~10프레임 전) 기준 이만큼 전 (영상 5개 확인:
#   쿠키가 구멍 아래로 사라지는 건 멈춤 8~20프레임 전, 점프해야 했던 건 그보다 앞)
FALL_DANGER = (14, 36)


def rescue_of(base):
    """프레임별 '쿠키 구출하기'(부활) 창이 보이나. 쿠키가 죽으면 뜸 (떨어져도 체력은 그대로라 체력으로는 못 잡음).
    recordings/<이름>.rescue.npz 에 캐시"""
    cache = base + ".rescue.npz"
    video = base + ".mp4"
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(video):
        return np.load(cache)["rescue"]
    det = Detector()
    cap = cv2.VideoCapture(video)
    out, prev = [], False
    i = 0
    while True:
        if i % 2:              # 2프레임에 한 번만 검사 (빠르게)
            if not cap.grab():
                break
            out.append(prev)
        else:
            ok, f = cap.read()
            if not ok:
                break
            prev = det.score(f, "rescue") > RESCUE_TH
            out.append(prev)
        i += 1
    r = np.array(out, bool)
    np.savez(cache, rescue=r)
    return r


def falls_of(base, health, n):
    """[(빠진 프레임, 창이 사라진 프레임)] - 창이 뜨기 직전 체력이 바닥보다 많았으면 '떨어져 죽음'"""
    r = rescue_of(base)[:n]
    d = np.diff(np.r_[0, r.astype(int), 0])
    out = []
    for st, en in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if en - st < 4:
            continue
        hb = health[max(0, st - 60):max(0, st - 40)]
        hb = hb[hb >= 0]
        if len(hb) and np.median(hb) > FALL_MIN_HEALTH:
            out.append((_freeze_before(base, st), en))
    return out


def _freeze_before(base, st):
    """부활 창(st) 직전, 화면 스크롤이 멈춘 첫 프레임 (= 쿠키가 죽은 순간)"""
    cap = cv2.VideoCapture(base + ".mp4")
    lo = max(0, st - 60)
    cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
    prev, motion = None, []
    for _ in range(lo, st + 1):
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        g = cv2.cvtColor(cv2.resize(f[int(h * .25):int(h * .8), :int(w * .8)], (160, 80)), cv2.COLOR_BGR2GRAY).astype(float)
        motion.append(np.abs(g - prev).mean() if prev is not None else 99.0)
        prev = g
    t = len(motion)
    while t > 0 and motion[t - 1] < 4:
        t -= 1
    return lo + t if t < len(motion) else max(0, st - 9)


def keys_of(kind, d):
    """프레임별 실제로 누른 키 (0 없음 / 1 ↑ / 2 ↓)"""
    if kind == "human":
        return d["labels"].astype(np.int64)
    a = d["actions"].astype(np.int64)
    if "human" in d:   # AI 판에서 사람이 조종한 구간은 사람 키
        a = np.where(d["human"].astype(bool), d["human_keys"].astype(np.int64), a)
    return a


def label_run(kind, base, d):
    """반환: (위험 프레임 목록, 안전 프레임 목록, 부딪힘 프레임 목록, 정보)"""
    health, running, skill, outcome = scan_video(base)
    keys = keys_of(kind, d)
    n = min(len(health), len(keys))
    valid = np.where(running[:n])[0]
    run_len = int(valid.max()) + 1 if len(valid) else 0
    outcome = refine_outcome(outcome, health, run_len)
    hits = np.where(detect_hits(health[:n], run_len, outcome))[0]
    if outcome == "success":   # 결승 깃발에서 체력 바가 사라지는 걸 부딪힘으로 잘못 세는 경우가 있어 마지막 3초 제외
        hits = hits[hits < run_len - 3 * FPS]
    # 떨어져 죽음: '쿠키 구출하기' 창이 떴는데 직전 체력이 남아 있었음 → 빠진 순간을 부딪힘처럼 취급
    falls = falls_of(base, health, n)      # [(죽어서 화면이 멈춘 프레임, 부활 창 끝)]
    fell = bool(falls)
    if falls and outcome == "quit":            # 떨어진 뒤 다시하기를 누른 판 = 죽은 판
        outcome = "fail"
    # 스킬 구간 앞뒤 1초도 제외 (전환 효과)
    sk = skill[:n].astype(bool)
    # (아주 짧은 판은 convolve 결과가 커널 길이가 되므로 [:n] 으로 맞춤)
    near_skill = (np.convolve(sk.astype(int), np.ones(2 * FPS + 1, int), mode="same") > 0)[:n]
    ok = running[:n].astype(bool) & ~near_skill
    ok[:2 * FPS] = False                      # 판 시작 2초
    ok[max(0, run_len - FPS):] = False        # 판 끝 1초
    for f, e in falls:                        # 빠지는 중 ~ 부활 창 끝: 화면이 멈춰 있어 '안전'으로 잘못 들어가지 않게
        ok[max(0, f - FALL_DANGER[0]):e + FPS] = False

    lo, hi = int(DANGER_LEAD[0] * FPS), int(DANGER_LEAD[1] * FPS)
    danger = set()
    for h in hits:
        for t in range(h - hi, h - lo + 1):
            if 0 <= t < n and ok[t]:
                danger.add(t)
    for f, _ in falls:                        # 추락 직전 = 위험 (점프했어야 함)
        for t in range(f - FALL_DANGER[1], f - FALL_DANGER[0] + 1):
            if 0 <= t < n and ok[t]:
                danger.add(t)
    hit_soon = np.zeros(n, bool)
    for f, e in falls:
        hit_soon[max(0, f - FALL_DANGER[1] - int(SAFE_HORIZON * FPS)):e + FPS] = True
    for h in hits:
        hit_soon[max(0, h - int(SAFE_HORIZON * FPS) - hi):h + 1] = True
    pressed = keys[:n] > 0
    win_after = int(SAFE_HORIZON * FPS)
    win_before = int(SAFE_KEYFREE_BEFORE * FPS)
    cum = np.r_[0, np.cumsum(pressed)]
    safe = [t for t in range(win_before, n - win_after)
            if ok[t] and not hit_soon[t] and cum[t + win_after] - cum[t - win_before] == 0]
    info = {"hits": len(hits), "outcome": outcome, "run_len": run_len, "fell": fell, "falls": len(falls)}
    return sorted(danger), safe, hits.tolist(), info


def collect(verbose=True):
    runs = []
    for kind in ("human", "ai"):
        for base, d in list_recordings(kind):
            name = os.path.basename(base)
            if name in EXCLUDE:
                continue
            danger, safe, hits, info = label_run(kind, base, d)
            runs.append({"name": name, "base": base, "kind": kind, "danger": danger, "safe": safe,
                         "hits": hits, "info": info})
            if verbose:
                print(f"  {name}: 부딪힘 {len(hits)}, 위험 {len(danger)}, 안전 {len(safe)}, 결과 {info['outcome'] or '?'}"
                      + (" ← 떨어짐" if info["fell"] else ""), flush=True)
    return runs


if __name__ == "__main__":
    runs = collect()
    print(f"합계: {len(runs)}판, 위험 {sum(len(r['danger']) for r in runs)}, 안전 {sum(len(r['safe']) for r in runs)}, "
          f"부딪힘 {sum(len(r['hits']) for r in runs)}")
