"""결정 모델 학습: 직접 플레이(+AI 판에서 사람이 고쳐 준 구간)에서 '결정한 순간' 을 뽑아 학습 -> decision.pt

정답 만들기 (사람 키 기록에서):
  한 번 점프: ↑를 새로 눌렀고 JUMP2_WINDOW 안에 다시 안 누름
  2단 점프 : ↑를 새로 눌렀고 JUMP2_WINDOW 안에 한 번 더 누름 (사람 2단 점프 간격 중간값 0.3초)
  슬라이드 : ↓를 새로 누름
  가만히   : 앞뒤 NONE_MARGIN 프레임 안에 아무 키도 새로 안 누른 순간 (무작위로 일부만)
  길게 누른 ↑(0.4초 넘게: 포신 조준/악마 이동)와 스킬 구간은 제외 (스킬은 규칙으로 처리)
  사람 반응 지연을 감안해 '누른 순간 1~3프레임 전' 화면을 결정 시점으로 씀

검증: 직접 플레이 판 중 20%는 학습에 안 쓰고, '사람이 결정한 순간 ±3프레임 안에 AI도 같은 결정을 했나'로 채점.
"""
import os
import time

import cv2
import numpy as np

from danger_data import keys_of, scan_video
from dataset import list_recordings
from decision_model import CLASSES, MOTION_GAP, VIEW_H, VIEW_W, DecisionNet, to_tensor, view_crop

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

JUMP2_WINDOW = 15      # 첫 점프 후 이 프레임 안에 다시 누르면 2단 점프
HOLD_MAX = 8           # 이보다 길게 누른 ↑ 는 '누르고 있기'(조준/이동)라 제외
DECIDE_OFFSETS = (1, 2, 3)
NONE_MARGIN = 8
NONE_PER_RUN = 900
EPOCHS, BATCH, LR = 6, 48, 3e-4
CACHE_DIR = "cache/decision"


def events_of(keys, skill, running):
    """프레임 -> 정답 클래스 (결정 시점만), 그리고 '가만히' 후보"""
    n = len(keys)
    up = keys == 1
    dn = keys == 2
    d_up = np.diff(np.r_[0, up.astype(int), 0])
    st, en = np.where(d_up == 1)[0], np.where(d_up == -1)[0]
    ok = running[:n].astype(bool) & ~np.convolve(skill[:n].astype(int), np.ones(41, int), mode="same").astype(bool)[:n]
    ev = {}
    for i, (s, e) in enumerate(zip(st, en)):
        if e - s > HOLD_MAX or s < 40:
            continue
        if i > 0 and s - st[i - 1] <= JUMP2_WINDOW:     # 이미 2단 점프의 두 번째 누름
            continue
        cls = 2 if (i + 1 < len(st) and st[i + 1] - s <= JUMP2_WINDOW) else 1
        for o in DECIDE_OFFSETS:
            if 0 <= s - o < n and ok[s - o]:
                ev[s - o] = cls
    d_dn = np.diff(np.r_[0, dn.astype(int), 0])
    for s in np.where(d_dn == 1)[0]:
        for o in DECIDE_OFFSETS:
            if 0 <= s - o < n and ok[s - o]:
                ev[s - o] = 3
    onset = np.zeros(n, bool)
    onset[st] = True
    onset[np.where(d_dn == 1)[0]] = True
    near = np.convolve(onset.astype(int), np.ones(2 * NONE_MARGIN + 1, int), mode="same") > 0
    none_cand = np.where(ok & ~near & (np.arange(n) > 40))[0]
    return ev, none_cand


def run_samples(kind, base, d, rng):
    health, running, skill, outcome = scan_video(base)
    keys = keys_of(kind, d)
    n = min(len(keys), len(running))
    keys = keys[:n]
    if kind == "ai":   # AI 판은 사람이 조종한 구간만
        hm = d["human"].astype(bool)[:n] if "human" in d else np.zeros(n, bool)
        keys = np.where(hm, keys, 0)
        running = running[:n] & hm
    ev, none_cand = events_of(keys, skill, running)
    nn_ = min(NONE_PER_RUN, len(none_cand))
    nones = rng.choice(none_cand, nn_, replace=False) if nn_ else []
    samples = dict(ev)
    for t in nones:
        samples.setdefault(int(t), 0)
    return samples


def extract(base, frames_needed):
    """영상에서 필요한 프레임만 view_crop 해서 {프레임: 이미지}"""
    out = {}
    cap = cv2.VideoCapture(base + ".mp4")
    t, last = 0, max(frames_needed) if frames_needed else -1
    while t <= last:
        ok, f = cap.read()
        if not ok:
            break
        if t in frames_needed:
            out[t] = view_crop(f)
        t += 1
    return out


def build(rng):
    os.makedirs(CACHE_DIR, exist_ok=True)
    runs = []
    for kind in ("human", "ai"):
        for base, d in list_recordings(kind):
            if kind == "ai" and ("human" not in d or d["human"].sum() < 20):
                continue
            name = os.path.basename(base)
            cache = os.path.join(CACHE_DIR, name + ".npz")
            if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(base + ".mp4"):
                c = np.load(cache)
                runs.append({"name": name, "kind": kind, "now": c["now"], "prev": c["prev"], "y": c["y"]})
                continue
            samples = run_samples(kind, base, d, rng)
            if not samples:
                continue
            ts = sorted(samples)
            need = set(ts) | {max(0, t - MOTION_GAP) for t in ts}
            imgs = extract(base, need)
            ts = [t for t in ts if t in imgs and max(0, t - MOTION_GAP) in imgs]
            now = np.stack([imgs[t] for t in ts])
            prev = np.stack([imgs[max(0, t - MOTION_GAP)] for t in ts])
            y = np.array([samples[t] for t in ts], np.int64)
            np.savez(cache, now=now, prev=prev, y=y)
            runs.append({"name": name, "kind": kind, "now": now, "prev": prev, "y": y})
            print(f"  {name}: {np.bincount(y, minlength=4).tolist()} (none/jump1/jump2/slide)", flush=True)
    return runs


def augment(a, b):
    """같은 샘플의 두 프레임에 같은 색 변화 (맵마다 색이 달라서)"""
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    for i in range(len(a)):
        if np.random.rand() < 0.5:
            p = np.random.permutation(3)
            a[i], b[i] = a[i][:, :, p], b[i][:, :, p]
        g = np.random.uniform(0.7, 1.3, size=3) * np.random.uniform(0.75, 1.25)
        a[i] *= g
        b[i] *= g
    return np.clip(a, 0, 255).astype(np.uint8), np.clip(b, 0, 255).astype(np.uint8)


def evaluate(model, runs):
    """결정 시점별 정확도 + '가만히' 장면에서 쓸데없이 행동하는 비율"""
    model.eval()
    conf = np.zeros((4, 4), int)
    with torch.no_grad():
        for r in runs:
            for b in range(0, len(r["y"]), 128):
                p = model(to_tensor(r["now"][b:b + 128]), to_tensor(r["prev"][b:b + 128])).argmax(1).numpy()
                for t, q in zip(r["y"][b:b + 128], p):
                    conf[t, q] += 1
    return conf


def main():
    rng = np.random.default_rng(0)
    runs = build(rng)
    human = [r for r in runs if r["kind"] == "human"]
    n_val = max(2, len(human) // 5)
    val = human[-n_val:]
    train = [r for r in runs if r not in val]
    X_now = np.concatenate([r["now"] for r in train])
    X_prev = np.concatenate([r["prev"] for r in train])
    Y = np.concatenate([r["y"] for r in train])
    counts = np.bincount(Y, minlength=4)
    print(f"학습 {len(Y)} {counts.tolist()} | 검증 판 {[r['name'] for r in val]}")
    w = torch.tensor(1.0 / np.sqrt(np.maximum(counts, 1)), dtype=torch.float32)
    w = w / w.mean()

    model = DecisionNet(pretrained=True)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best = -1
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = np.random.permutation(len(Y))
        tot, t0 = 0.0, time.time()
        for b in range(0, len(perm), BATCH):
            i = perm[b:b + BATCH]
            a, p = augment(X_now[i], X_prev[i])
            loss = F.cross_entropy(model(to_tensor(a), to_tensor(p)), torch.from_numpy(Y[i]), weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(i)
        conf = evaluate(model, val)
        acc = conf.diagonal() / np.maximum(conf.sum(1), 1)
        jump_rows = conf[1:3].sum()
        any_jump = (conf[1:3, 1:3].sum()) / max(1, jump_rows)          # 사람이 점프한 순간 AI도 (몇 단이든) 점프
        false_act = conf[0, 1:].sum() / max(1, conf[0].sum())            # 가만히 있어야 할 때 행동
        score = any_jump - false_act
        print(f"[{ep}] loss {tot / len(Y):.3f} | 검증: 사람이 점프한 순간 AI도 점프 {any_jump:.0%}, "
              f"한번/2단 맞힘 {acc[1]:.0%}/{acc[2]:.0%}, 쓸데없는 행동 {false_act:.0%} | {time.time() - t0:.0f}초", flush=True)
        if score > best:
            best = score
            torch.save(model.state_dict(), "decision.pt")
            print("     -> decision.pt 저장")
    print("혼동표 (행=사람, 열=AI, 순서 none/jump1/jump2/slide):")
    print(evaluate(load_best(), val))


def load_best():
    from decision_model import load_decision
    return load_decision("decision.pt")


if __name__ == "__main__":
    main()
