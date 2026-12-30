"""슬라이드 감지기 학습: 사람 플레이에서 '곧 ↓ 를 누르는/누르고 있는' 장면 -> slide.pt

정답 (사람 판만):
  슬라이드: LEAD 프레임 뒤에 사람이 ↓ 를 누르고 있음 (위에 걸린 장애물 밑을 지나가는 중/직전)
            단, 그 뒤 1초 안에 부딪혔으면 제외 (잘못된 슬라이드일 수 있음)
  아님:     앞뒤로 ↓ 를 안 누른 장면 (점프 중 포함)
  제외:     스킬 구간 앞뒤 1초, 판 시작 2초/끝 1초, 악마 쿠키 판
구조는 위험 감지기와 같음 (DangerNet, 넓은 시야). 검증은 판 단위 (마지막 20% 판).
현재 쓰는 slide.pt (= models/slide_v1.pt) 는 POS_EVERY 2, NEG_RATIO 2.5, LR 3e-4 의 1에폭 결과 (AUC 0.81).
지금 설정(v2, models/slide_v2.pt)은 AUC 0.79 로 비슷했음. 둘 다 1~2에폭 뒤 과적합 → 데이터가 더 필요.
"""
import os
import time

import cv2
import numpy as np

from danger_data import EXCLUDE, scan_video
from dataset import list_recordings
from rewards import detect_hits, refine_outcome
from danger_model import DangerNet, wide_crop, to_tensor
from danger_train import augment, auc

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

FPS = 20
LEAD = 3
ONSET = 6             # 슬라이드 (v3): 지금은 안 누르고 있고 0.3초 안에 ↓ 를 누르기 시작 → 지금 슬라이드 시작
#   v1/v2 는 '누르고 있는 중' 화면도 정답이라, 쿠키가 누운 모습을 보고 슬라이드를 계속하는 되먹임이 생겼음
#   (2026-12-24 대나무 맵: 프레임의 70% 슬라이드). play.py 는 시작만 이걸로 정하고 일정 시간 유지
NEG_CLEAR = (10, 10)  # 아님: 앞 0.5초 ~ 뒤 0.5초 동안 ↓ 안 누름
POS_EVERY, NEG_RATIO = 1, 4
EPOCHS, BATCH, LR = 4, 64, 1e-4   # 3e-4 는 1에폭 뒤 바로 과적합
CACHE = "cache/slide_ds_v3.npz"
OUT = "slide_v3.pt"


def label_run(base, labels):
    health, running, skill, outcome = scan_video(base)
    n = min(len(health), len(labels))
    keys = labels[:n].astype(np.int64)
    valid = np.where(running[:n])[0]
    run_len = int(valid.max()) + 1 if len(valid) else 0
    hits = np.where(detect_hits(health[:n], run_len, refine_outcome(outcome, health, run_len)))[0]
    sk = skill[:n].astype(bool)
    near_skill = (np.convolve(sk.astype(int), np.ones(2 * FPS + 1, int), mode="same") > 0)[:n]
    ok = running[:n].astype(bool) & ~near_skill
    ok[:2 * FPS] = False
    ok[max(0, run_len - FPS):] = False
    hit_soon = np.zeros(n, bool)
    for h in hits:
        hit_soon[max(0, h - FPS):h + 1] = True
    sl = keys == 2
    cum = np.r_[0, np.cumsum(sl)]
    pos, neg = [], []
    for t in range(NEG_CLEAR[0], n - max(LEAD, NEG_CLEAR[1]) - 1):
        if not ok[t]:
            continue
        if sl[t - 3:t + 1].any():
            continue   # 이미 슬라이드 중인 화면은 빼기 (쿠키가 누운 모습 = 정답 커닝 → AI가 자기 슬라이드를 보고 계속 슬라이드)
        if sl[t + 1:t + 1 + ONSET].any() and not hit_soon[t]:
            pos.append(t)
        elif cum[t + NEG_CLEAR[1] + 1] - cum[t - NEG_CLEAR[0]] == 0:
            neg.append(t)
    return pos, neg


def build_dataset():
    rng = np.random.default_rng(0)
    runs = [(b, d) for b, d in list_recordings("human") if os.path.basename(b) not in EXCLUDE]
    key = "|".join(os.path.basename(b) for b, _ in runs) + f"|{LEAD}|{POS_EVERY}|{NEG_RATIO}"
    if os.path.exists(CACHE):
        c = np.load(CACHE, allow_pickle=True)
        if str(c["key"]) == key:
            return c["x"], c["y"], c["run"], len(runs)
    xs, ys, rs = [], [], []
    for ri, (base, d) in enumerate(runs):
        pos, neg = label_run(base, d["labels"])
        pos = pos[::POS_EVERY]
        k = min(len(neg), max(int(len(pos) * NEG_RATIO), 30))
        neg = sorted(rng.choice(neg, k, replace=False).tolist()) if k else []
        want = {t: 1 for t in pos}
        want.update({t: 0 for t in neg})
        cap = cv2.VideoCapture(base + ".mp4")
        last = max(want) if want else -1
        t = 0
        while t <= last:
            ok, f = cap.read()
            if not ok:
                break
            if t in want:
                xs.append(wide_crop(f))
                ys.append(want[t])
                rs.append(ri)
            t += 1
        print(f"  {os.path.basename(base)}: 슬라이드 {len(pos)} / 아님 {len(neg)}", flush=True)
    x, y, run = np.stack(xs), np.array(ys, np.int64), np.array(rs, np.int64)
    os.makedirs("cache", exist_ok=True)
    np.savez(CACHE, x=x, y=y, run=run, key=key)
    return x, y, run, len(runs)


def main():
    torch.set_num_threads(os.cpu_count() or 4)
    x, y, run, n_runs = build_dataset()
    val_runs = list(range(int(n_runs * 0.8), n_runs))
    tr = np.where(~np.isin(run, val_runs))[0]
    va = np.where(np.isin(run, val_runs))[0]
    print(f"샘플 {len(y)} (슬라이드 {int(y.sum())}) | 학습 {len(tr)} / 검증 {len(va)} (슬라이드 {int(y[va].sum())})")
    model = DangerNet(pretrained=True, wide=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    pos_w = torch.tensor((y[tr] == 0).sum() / max(1, (y[tr] == 1).sum()), dtype=torch.float32)
    best = -1
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = np.random.permutation(tr)
        tot, t0 = 0.0, time.time()
        for b in range(0, len(perm), BATCH):
            idx = perm[b:b + BATCH]
            loss = F.binary_cross_entropy_with_logits(model(to_tensor(augment(x[idx]))),
                                                      torch.from_numpy(y[idx]).float(), pos_weight=pos_w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            s = np.concatenate([torch.sigmoid(model(to_tensor(x[va[b:b + 256]]))).numpy()
                                for b in range(0, len(va), 256)])
        a = auc(s, y[va])
        pos = y[va] == 1
        msg = []
        for th in (0.5, 0.7, 0.8, 0.9):
            msg.append(f"th{th}: 잡음 {(s[pos] >= th).mean():.0%} 헛슬라이드 {(s[~pos] >= th).mean():.0%}")
        print(f"[{ep}] loss {tot / len(tr):.4f} | 검증 AUC {a:.3f} | " + "  ".join(msg) + f" | {time.time() - t0:.0f}초",
              flush=True)
        if a > best:
            best = a
            torch.save(model.state_dict(), OUT)
            print(f"     -> {OUT} 저장", flush=True)
    print(f"완료. 최고 검증 AUC {best:.3f}")


if __name__ == "__main__":
    main()
