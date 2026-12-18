"""AI 플레이 영상(recordings/ai_*.mp4)에서 보상 계산.

영상 프레임 i 와 recordings/ai_*.npz 의 i 번째 값은 1:1로 대응합니다 (play.py 가 같이 기록).
  - 체력 바: 상단 주황색 바의 오른쪽 끝 위치. 깎인 만큼 감점, 회복한 만큼 가점 (HEALTH_W).
    0.5초 안에 크게 줄면 '장애물에 부딪힘'으로 따로 셈 (통계용. 자연 감소는 작은 계단식이라 구분됨)
  - 점수: 상단 가운데 숫자를 OCR (5프레임마다). 점수는 줄지 않으므로 이상한 값은 버림.
  - 결과: 영상 마지막 장면의 SUCCESS / FAIL 글자.
"""
import re

import cv2
import numpy as np

from game_state import _ocr, _white_text

# 화면 비율 좌표
HEALTH_ROW = 38 / 683                 # 체력 바 세로 위치
HEALTH_X = (300 / 1214, 1000 / 1214)  # 체력 바를 찾는 가로 범위
SCORE_BOX = (0.45, 0.13, 0.70, 0.21)  # 점수 숫자 (x0, y0, x1, y1)
HEADER_BOX = (0.25, 0.0, 0.75, 0.2)   # SUCCESS / FAIL 글자

HIT_DROP = 0.022      # 화면 너비의 2.2% 이상 줄어서 유지되면 부딪힘 (실제 부딪힘 2.8~3.7%, 자연 감소 계단은 약 1.8%)
HIT_WINDOW = 10       # 0.5초 (20fps)
SCORE_EVERY = 5       # 점수 OCR 간격 (프레임)
MAX_SCORE_JUMP = 3e7  # 5프레임 사이에 이보다 많이 오르면 OCR 오류로 봄

R_FAIL = -10.0
R_SUCCESS = 2.0
# 체력 변화 보상: 체력 바 전체(약 0.27~0.79 = 0.52)의 1%를 잃으면 -HEALTH_W/100.
#   한 번 부딪히면 약 18% 깎임 -> 약 -3.6 (평균 점수 약 3.6초어치). 물약 등으로 회복하면 +.
#   시간이 지나며 자연히 줄어드는 체력도 아주 작게 반영되지만(판 전체 약 -17, 초당 약 -0.12) 모든 행동에 비슷해서 판단엔 거의 영향 없음.
HEALTH_RANGE = 0.52
HEALTH_W = 20.0
HEALTH_STEP_CLIP = (-0.15, 0.10)   # 한 프레임 변화가 이보다 크면 화면 가림/깜빡임으로 보고 자름
SCORE_PER_SEC = 2.0   # 한 판의 평균 점수 상승 속도를 '초당 보상 2'로 맞춤 (스테이지마다 점수 규모가 달라서)
                      # 1 이었을 때 부딪힘(-3.6)에 비해 젤리 점수가 약해서 바닥으로만 달리고 공중 젤리를 안 먹었음 → 2
# 보상은 점수/체력/결과로 나눠 캐시에 저장하므로, 위 가중치(SCORE_PER_SEC, HEALTH_W, R_FAIL, R_SUCCESS)를
# 바꿔도 영상을 다시 분석하지 않고 combine() 으로 바로 다시 합칩니다.


def combine(parts):
    """캐시된 보상 성분 -> 현재 가중치로 합친 보상"""
    r = parts["r_score_unit"] * SCORE_PER_SEC + parts["r_health_unit"] * HEALTH_W
    r = r.astype(np.float32).copy()
    if len(r):
        if parts["outcome"] == "fail":
            r[-1] += R_FAIL
        elif parts["outcome"] == "success":
            r[-1] += R_SUCCESS
    return r


def health_of(frame):
    """체력 바 오른쪽 끝 (화면 너비 대비 비율). 바가 안 보이면 -1."""
    h, w = frame.shape[:2]
    y = int(h * HEALTH_ROW)
    x0, x1 = int(w * HEALTH_X[0]), int(w * HEALTH_X[1])
    row = frame[max(0, y - 3):y + 4, x0:x1].astype(np.int16)
    r, b = row[:, :, 2], row[:, :, 0]
    m = (r > 170) & (b < 110) & (r - b > 100)
    col = m.mean(0) > 0.5
    # 체력 바는 항상 왼쪽(하트 옆)에서 시작하는 한 덩어리. 왼쪽 시작점이 비어 있으면 바가 아님
    # (SUCCESS 글자 같은 다른 노란/주황색을 체력으로 착각하지 않도록)
    if not col[:max(3, int(len(col) * 0.06))].any():
        return -1.0
    gap = 0
    right = 0
    for k, c in enumerate(col):
        if c:
            right, gap = k, 0
        else:
            gap += 1
            if gap > len(col) * 0.02:   # 연속으로 비면 바 끝
                break
    return (right + x0) / w


def _score_mask(a, scale=2):
    """점수 글자(순수한 흰색)만 남겨 '흰 바탕 검은 글씨'로.
    밝은 배경(크림색/하늘색)까지 흰색으로 잡히지 않게 '아주 밝고 + 색이 거의 없는' 픽셀만 사용."""
    a = a.astype(np.int16)
    mn, mx = a.min(2), a.max(2)
    m = ((mn > 225) & (mx - mn < 30)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    ys, xs = np.where(m > 0)
    if len(xs) == 0:
        return None
    m = 255 - m[ys.min():ys.max() + 1, xs.min():xs.max() + 1] * 255
    return cv2.resize(m, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def score_of(frame):
    h, w = frame.shape[:2]
    a = frame[int(h * SCORE_BOX[1]):int(h * SCORE_BOX[3]), int(w * SCORE_BOX[0]):int(w * SCORE_BOX[2])]
    m = _score_mask(a)
    if m is None:
        return None
    # "96,720,705" 형식만 인정 (앞뒤 잡문자는 무시, 숫자를 한자 등으로 잘못 읽은 경우는 버림)
    t = _ocr(m).strip().strip("-_|.'` ")
    if not re.fullmatch(r"\d{1,3}(?:[,.]\d{3})+|\d{1,3}", t):
        return None
    return int(re.sub(r"\D", "", t))


def outcome_of(frames_tail):
    """마지막 몇 장면에서 'success' | 'fail' | None"""
    for f in reversed(frames_tail):
        h, w = f.shape[:2]
        a = cv2.cvtColor(f[0:int(h * HEADER_BOX[3]), int(w * HEADER_BOX[0]):int(w * HEADER_BOX[2])],
                         cv2.COLOR_BGR2GRAY)
        t = _ocr(a).upper()
        if "FAIL" in t:
            return "fail"
    # 탈출 모드 등: 결승이 없고 쿠키가 죽어야 끝나서 '게임결과!' 화면이 뜸 -> 실패와 같음
    #   (꾸민 노란 글씨라 OCR 이 못 읽어서 템플릿으로 찾음)
    from game_state import Detector
    det = Detector()
    for f in reversed(frames_tail):
        if det.score(f, "gameresult") > 0.7:
            return "fail"
        if "SUCC" in t or "CESS" in t:
            return "success"
    return None


def clean_scores(scores, max_rate_mult=8.0):
    """{프레임: 읽은 점수} -> 믿을 만한 (프레임 목록, 점수 목록).

    1) 점수는 줄지 않으므로 '줄지 않는 가장 긴 연결'만 남김 → 한 번 튀게 잘못 읽은 값(앞에 숫자가 더 붙는 등)은 빠짐
    2) 그래도 남은 것 중, 평소 상승 속도의 max_rate_mult 배보다 갑자기 더 오른 점은 버림 (끝부분 오독 등)
    """
    items = sorted(scores.items())
    if len(items) < 2:
        return [k for k, _ in items], [v for _, v in items]
    ks = [k for k, _ in items]
    vs = [v for _, v in items]
    n = len(vs)
    best = [1] * n
    prev = [-1] * n
    for i in range(n):
        for j in range(i):
            if vs[j] <= vs[i] and best[j] + 1 > best[i]:
                best[i], prev[i] = best[j] + 1, j
    i = int(np.argmax(best))
    chain = []
    while i != -1:
        chain.append(i)
        i = prev[i]
    chain.reverse()
    k = [ks[i] for i in chain]
    v = [vs[i] for i in chain]
    while len(k) >= 3:
        slopes = np.diff(v) / np.maximum(1, np.diff(k))
        med = float(np.median(slopes[slopes > 0])) if (slopes > 0).any() else 0.0
        if med <= 0:
            break
        bad = np.where(slopes > med * max_rate_mult)[0]
        if len(bad) == 0:
            break
        j = int(bad[np.argmax(slopes[bad])]) + 1   # 가장 심하게 튄 점 하나씩 제거
        del k[j], v[j]
    return k, v


def _median5(v, k=9):
    """체력 바 값 다듬기 (k 프레임 중앙값). 스킬 시작/체력 부족 경고 때 바가 0.3초쯤 깜빡여서
    5프레임으로는 '부딪힘'으로 잘못 잡혔음 → 9프레임(0.45초)."""
    v = v.astype(float).copy()
    v[v < 0] = np.nan
    pad = np.pad(v, k // 2, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, k)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(win, axis=1)


def refine_outcome(outcome, health, run_len):
    """'fail' 인데 사실은 사람이 일시정지 -> 그만하기/다시하기 로 끝낸 판이면 'quit'.
    그만두면 일시정지 화면(어두워져서 체력 바 -1)이 뜬 직후 화면이 멈추고 체력 바가 바닥 값으로 읽힘.
    진짜 죽음은 바닥까지 서서히 줄어든 뒤 죽는 연출이 이어짐."""
    if outcome != "fail" or run_len < 20:
        return outcome
    h = np.asarray(health[:run_len], dtype=float)
    inv = np.where(h < 0)[0]
    if len(inv) >= 5 and inv[-1] >= run_len - 45:
        after = h[inv[-1] + 1:run_len]
        before = h[max(0, inv[0] - 60):max(0, inv[-1] - 40)]
        before = before[before >= 0]
        # 일시정지 전 체력이 바닥보다 확실히 높았는데, 다시 보이자마자 바닥 = 그만둠
        if len(after) and np.all(after <= 0.285) and (len(before) == 0 or np.median(before) > 0.30):
            return "quit"
    return outcome


def detect_hits(health, run_len, outcome):
    """체력 바 값(프레임별, 안 보이면 -1) -> 부딪힌 프레임 표시 (bool 배열).
    '직전 0.5초' 와 '0.25~0.75초 뒤' 를 비교해서 내려간 채로 유지될 때만 부딪힘.
      직전은 낮은 쪽(25%), 직후는 높은 쪽(75%) 값으로 비교 → 스킬 시작 때 바 끝이 반짝여 잠깐 길어 보이는 것(위로 튐)과
      체력 부족 경고로 잠깐 짧아 보이는 것(아래로 튐)을 둘 다 무시. (실제 부딪힘은 0.028~0.037 내려가서 유지)"""
    import warnings
    health = np.asarray(health, dtype=float)
    n = len(health)
    hv_raw = health.copy()
    hv_raw[hv_raw < 0] = np.nan
    hits = np.zeros(n, bool)
    last = -100
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for t in range(HIT_WINDOW, n - 15):
            before = np.nanpercentile(hv_raw[t - HIT_WINDOW:t], 25)
            after = np.nanpercentile(hv_raw[t + 5:t + 15], 75)
            if before - after > HIT_DROP and t - last > HIT_WINDOW * 2:
                hits[t] = True
                last = t
    # 체력 바가 안 보이던 순간(보너스타임 시작/끝에 무지개 바로 바뀜, 일시정지 화면) 앞뒤 1초의 '하락'은 가짜
    #   (실제 부딪힘은 바가 계속 보이는 채로 줄어듦)
    invisible = np.convolve((health < 0).astype(int), np.ones(41, int), mode="same")[:n] > 0
    hits &= ~invisible
    # 맵 끝에 도착하면 체력 바가 사라지면서 '갑자기 줄어든 것'처럼 보이므로 마지막 0.5초 부딪힘은 무시
    if outcome == "success" and run_len:
        hits[max(0, run_len - HIT_WINDOW):] = False
    hits[run_len:] = False
    return hits


def analyze_video(path, verbose=False):
    """영상 하나를 분석해 프레임별 보상 등을 돌려줌."""
    from game_state import MATCH_THRESHOLD, Detector
    det = Detector()
    cap = cv2.VideoCapture(path)
    health, scores, tail, running = [], {}, [], []
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        health.append(health_of(f))
        running.append(det.score(f, "pause") > MATCH_THRESHOLD)
        if i % SCORE_EVERY == 0:
            s = score_of(f)
            if s is not None:
                scores[i] = s
        tail.append(f)
        tail = tail[-30:]
        i += 1
    n = i
    health = np.array(health)
    outcome = outcome_of(tail[-10:])

    # 실제로 달린 구간: 우상단 일시정지 버튼이 마지막으로 보인 프레임까지 (끝의 FAIL/결과 화면 제외)
    valid = np.where(running)[0]
    run_len = int(valid.max()) + 1 if len(valid) else 0
    outcome = refine_outcome(outcome, health, run_len)   # 사람이 그만둔 판은 'quit' (FAIL 벌점 없음)

    # --- 부딪힘 ---
    med = _median5(health)
    hits = detect_hits(health, run_len, outcome)

    # --- 점수 (잘못 읽은 값 걸러내기) ---
    good_idx, good_val = clean_scores(scores)
    if len(good_idx) >= 2:
        cum = np.interp(np.arange(n), good_idx, good_val)
    else:
        cum = np.zeros(n)
    dscore = np.diff(cum, prepend=cum[0])

    # --- 보상 ---
    rate = (cum[run_len - 1] - cum[0]) / max(1, run_len) if run_len else 0  # 프레임당 평균 점수
    r_score_unit = dscore / rate / 20 if rate > 0 else np.zeros(n)   # 평균 초당 1 기준

    # 체력 변화: 바가 안 보이는 프레임은 앞뒤 값으로 채우고, 깜빡임은 median 으로 다듬은 뒤 프레임별 변화량
    hv = med.copy()
    ok = ~np.isnan(hv)
    if ok.sum() >= 2:
        hv = np.interp(np.arange(n), np.where(ok)[0], hv[ok])
        dh = np.clip(np.diff(hv, prepend=hv[0]), *HEALTH_STEP_CLIP)
        if outcome == "success" and run_len:      # 맵 끝 도착 시 바가 사라지는 건 체력 손실이 아님
            dh[max(0, run_len - HIT_WINDOW):] = 0
        r_health_unit = dh / HEALTH_RANGE           # 체력 바 전체를 1 로 본 변화량
    else:
        r_health_unit = np.zeros(n)

    info = {"frames": n, "run_len": run_len, "hits": int(hits[:run_len].sum()), "outcome": outcome,
            "score_start": int(good_val[0]) if good_val else None,
            "score_end": int(good_val[-1]) if good_val else None,
            "score_reads": f"{len(good_val)}/{len(scores)}/{(n + SCORE_EVERY - 1) // SCORE_EVERY}"}
    if verbose:
        print(f"  {path}: {info}")
    parts = {"r_score_unit": r_score_unit[:run_len].astype(np.float32),
             "r_health_unit": r_health_unit[:run_len].astype(np.float32), "outcome": outcome}
    return {"reward": combine(parts), "parts": parts, "hits": hits[:run_len], "health": health[:run_len],
            "info": info}
