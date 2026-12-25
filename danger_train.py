"""위험 감지기 학습: danger_data.py 로 뽑은 '위험'/'안전' 장면 -> danger.pt

검증은 판 단위 (마지막 20% 판은 학습에 안 쓰고 성적 확인용).
"""
import os
import sys
import time

import cv2
import numpy as np

from danger_data import collect
from danger_model import DangerNet, crop_for, to_tensor

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

EPOCHS, BATCH, LR = 8, 64, 3e-4
WIDE = "--wide" in sys.argv          # 넓은 시야 버전 -> danger_wide.pt
CACHE = "cache/danger_ds_wide.npz" if WIDE else "cache/danger_ds.npz"
OUT = "danger_wide.pt" if WIDE else "danger.pt"
crop = crop_for(WIDE)


def build_dataset(runs):
    """판마다 필요한 프레임만 영상에서 잘라 모음 (캐시)"""
    key = "|".join(f"{r['name']}:{len(r['danger'])}:{len(r['safe'])}" for r in runs)
    if os.path.exists(CACHE):
        c = np.load(CACHE, allow_pickle=True)
        if str(c["key"]) == key:
            return c["x"], c["y"], c["run"]
    xs, ys, rs = [], [], []
    for ri, r in enumerate(runs):
        want = {t: 1 for t in r["danger"]}
        for t in r["safe"]:
            want.setdefault(t, 0)
        cap = cv2.VideoCapture(r["base"] + ".mp4")
        t = 0
        last = max(want) if want else -1
        while t <= last:
            ok, f = cap.read()
            if not ok:
                break
            if t in want:
                xs.append(crop(f))
                ys.append(want[t])
                rs.append(ri)
            t += 1
        print(f"  {r['name']}: {sum(1 for v in want.values() if v)} 위험 / {sum(1 for v in want.values() if not v)} 안전",
              flush=True)
    x, y, run = np.stack(xs), np.array(ys, np.int64), np.array(rs, np.int64)
    os.makedirs("cache", exist_ok=True)
    np.savez(CACHE, x=x, y=y, run=run, key=key)
    return x, y, run


def augment(x):
    """색/밝기 바꾸기 + 살짝 위아래 이동 (맵마다 색이 달라서). x: (B,H,W,3) uint8"""
    x = x.astype(np.float32)
    for i in range(len(x)):
        if np.random.rand() < 0.5:
            x[i] = x[i][:, :, np.random.permutation(3)]
        x[i] *= np.random.uniform(0.7, 1.3, size=3)
        x[i] *= np.random.uniform(0.75, 1.25)
        dy = np.random.randint(-4, 5)
        x[i] = np.roll(x[i], dy, axis=0)
    return np.clip(x, 0, 255).astype(np.uint8)


def auc(scores, labels):
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main():
    runs = collect(verbose=True)
    x, y, run = build_dataset(runs)
    n_runs = len(runs)
    # 검증: 5판에 1판 (예전엔 '마지막 20% 판' → 최근 떨어진 판이 전부 검증으로 빠져 학습에 못 들어갔음)
    val_runs = set(range(2, n_runs, 5))
    tr = np.where(~np.isin(run, list(val_runs)))[0]
    va = np.where(np.isin(run, list(val_runs)))[0]
    print(f"샘플 {len(y)} (위험 {int(y.sum())}) | 학습 {len(tr)} / 검증 {len(va)} "
          f"(검증용 판: {[runs[i]['name'] for i in sorted(val_runs)]})")

    model = DangerNet(pretrained=True, wide=WIDE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    pos_w = torch.tensor((y[tr] == 0).sum() / max(1, (y[tr] == 1).sum()), dtype=torch.float32)
    best = -1
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = np.random.permutation(tr)
        tot, t0 = 0.0, time.time()
        for b in range(0, len(perm), BATCH):
            idx = perm[b:b + BATCH]
            xb = to_tensor(augment(x[idx]))
            yb = torch.from_numpy(y[idx]).float()
            loss = F.binary_cross_entropy_with_logits(model(xb), yb, pos_weight=pos_w)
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
        # 위험 장면 중 80% 를 잡는 기준에서, 안전 장면을 위험으로 잘못 잡는 비율
        th80 = np.quantile(s[pos], 0.2) if pos.any() else 0.5
        fpr = float((s[~pos] >= th80).mean())
        print(f"[{ep}] loss {tot / len(tr):.4f} | 검증 AUC {a:.3f} | 위험 80% 잡을 때 안전을 위험으로 착각 {fpr:.1%} "
              f"| {time.time() - t0:.0f}초", flush=True)
        if a > best:
            best = a
            torch.save(model.state_dict(), OUT)
            print(f"     -> {OUT} 저장")
    print(f"완료. 최고 검증 AUC {best:.3f} (0.5 = 찍기, 1.0 = 완벽)")


if __name__ == "__main__":
    main()
