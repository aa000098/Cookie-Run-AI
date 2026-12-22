"""모방 학습: recordings/human_*.mp4 + .npz (직접 플레이) -> model.pt
           + recordings/ai_* 중 사람이 고쳐 준 구간 (play.py 에서 AI 플레이 중 직접 ↑/↓ 누른 부분)

영상에서 모델 입력 프레임을 만들어(cache/ 에 저장) 학습합니다.
  python train.py              : 처음부터 15번
  python train.py --finetune   : 지금 model.pt 에서 이어서 5번 (새 데이터 반영용, 이전 모델은 models/ 에 백업)
스테이지마다 색이 달라서, 학습 때 색조/채도/밝기를 랜덤하게 바꿔 '모양'으로 판단하게 합니다.
검증은 '판 단위'로 나눕니다: 판이 3개 이상이면 마지막 판(들)을 검증용으로 떼어 둠
(같은 판의 붙어 있는 프레임이 학습/검증에 섞이면 점수가 부풀려지기 때문).
"""
import os
import shutil
import sys
import time

import numpy as np

from dataset import labels_to_actions, list_recordings, video_frames
from settings import ACTIONS, CHANNELS, HISTORY
from vision import stack_at

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from model import Net, load_model, meta_path, save_meta  # noqa: E402

FINETUNE = "--finetune" in sys.argv   # 지금 model.pt 에서 이어서 짧게 학습 (데이터가 늘어도 빠르게)
EPOCHS, BATCH, LR = (5, 64, 3e-4) if FINETUNE else (15, 64, 1e-3)
LABEL_SHIFT = 2   # 사람 반응 지연 보정: 라벨을 2프레임(0.1초) 앞당김
MIN_VAL_SAMPLES = 30   # 검증에 이보다 적게 있는 행동은 모델 선택 점수에서 제외

recs = list_recordings("human")
if not recs:
    sys.exit("recordings/ 에 직접 플레이 녹화가 없습니다. 먼저 record 를 실행하세요.")

segments = []
for base, d in recs:
    labels = labels_to_actions(d["labels"])   # 점프 = ↑를 새로 누른 순간 (2단 점프 구분)
    frames = video_frames(base + ".mp4", limit=len(labels))
    n = min(len(frames), len(labels))
    f, l = frames[:n], labels[:n]
    if LABEL_SHIFT:
        f, l = f[:-LABEL_SHIFT], l[LABEL_SHIFT:]
    segments.append((os.path.basename(base), f, l))
    print(f"  {os.path.basename(base)}: {len(l)}프레임 ({len(l) / 20:.0f}초) "
          f"none/jump/slide {np.bincount(l, minlength=3).tolist()}")

n_val = 0 if len(segments) < 3 else max(1, len(segments) // 5)
train_segs = segments[:len(segments) - n_val]
val_segs = segments[len(segments) - n_val:]
train_idx = [(s, t) for s, (_, f, _) in enumerate(train_segs) for t in range(HISTORY - 1, len(f))]
if n_val:
    val_idx = [(s, t) for s, (_, f, _) in enumerate(val_segs) for t in range(HISTORY - 1, len(f))]
    val_from = val_segs
    print(f"검증용 판: {[s[0] for s in val_segs]}")
else:
    # 판이 적을 때: 각 판의 마지막 15%를 검증용으로
    val_idx, keep = [], []
    for s, (_, f, _) in enumerate(train_segs):
        idx = list(range(HISTORY - 1, len(f)))
        cut = int(len(idx) * 0.85)
        keep += [(s, t) for t in idx[:cut]]
        val_idx += [(s, t) for t in idx[cut:]]
    train_idx, val_from = keep, train_segs
    print("판이 3개 미만이라 각 판의 마지막 15%를 검증용으로 씁니다 (판이 늘면 판 단위로 나눔)")

# --- 사람 교정 데이터: AI 플레이 중 사람이 직접 조종한 구간 (play.py) ---
# AI가 실제로 틀리는 장면이라 특히 중요 → CORRECTION_REPEAT 배로 학습. 검증에는 안 씀.
CORRECTION_REPEAT = 2
n_corr = 0
for base, d in list_recordings("ai"):
    if "human" not in d or not d["human"].any():
        continue
    labels = labels_to_actions(d["human_keys"])
    mask = d["human"].astype(bool)
    frames = video_frames(base + ".mp4", limit=len(labels))
    n = min(len(frames), len(labels))
    f, l, m = frames[:n], labels[:n], mask[:n]
    if LABEL_SHIFT:
        f, l, m = f[:-LABEL_SHIFT], l[LABEL_SHIFT:], m[LABEL_SHIFT:]
    s = len(train_segs)
    train_segs.append((os.path.basename(base), f, l))
    ts = [t for t in range(HISTORY - 1, len(f)) if m[t]]
    train_idx += [(s, t) for t in ts] * CORRECTION_REPEAT
    n_corr += len(ts)
    print(f"  사람 교정 {os.path.basename(base)}: {len(ts)}프레임 ({len(ts) / 20:.1f}초) "
          f"none/jump/slide {np.bincount(l[ts], minlength=3).tolist()}")
if n_corr:
    print(f"사람 교정 데이터 {n_corr}프레임 (x{CORRECTION_REPEAT} 반영)")


def color_augment(x):
    """스테이지마다 배경/장애물 색이 크게 달라서, 색 대신 '모양'으로 판단하도록 색을 랜덤하게 바꿈.
    샘플마다 다르게, 같은 샘플의 겹친 프레임들에는 똑같이 적용. x: (B, STACK*C, H, W) uint8"""
    B = x.shape[0]
    C = CHANNELS
    v = x.float().view(B, -1, C, x.shape[2], x.shape[3])            # (B, STACK, C, H, W)
    if C == 3:
        if np.random.rand() < 0.5:                                   # 색 채널 순서 섞기 (색조가 크게 바뀜)
            v = v[:, :, torch.randperm(3)]
        gain = torch.empty(B, 1, 3, 1, 1).uniform_(0.7, 1.3)         # 채널별 세기 (색조 살짝)
        v = v * gain
        sat = torch.empty(B, 1, 1, 1, 1).uniform_(0.0, 0.5)          # 채도 낮추기
        v = v * (1 - sat) + v.mean(2, keepdim=True) * sat
    v = v * torch.empty(B, 1, 1, 1, 1).uniform_(0.75, 1.25)          # 밝기
    return v.clamp(0, 255).to(torch.uint8).view_as(x)


def batch(segs, sel, augment=False):
    x = np.stack([stack_at(segs[s][1], t) for s, t in sel])
    y = np.array([segs[s][2][t] for s, t in sel])
    x = torch.from_numpy(x)
    if augment:  # 색/밝기 변화 + 약간의 위치 흔들기
        x = color_augment(x)
        x = torch.roll(x, shifts=(np.random.randint(-2, 3), np.random.randint(-3, 4)), dims=(2, 3))
    return x, torch.from_numpy(y)


counts = np.bincount([train_segs[s][2][t] for s, t in train_idx], minlength=len(ACTIONS))
print("학습 샘플:", len(train_idx), "검증 샘플:", len(val_idx), "클래스별:", dict(zip(ACTIONS, counts.tolist())))
# 드문 행동일수록 크게 (빈도의 역수). sqrt 로 약하게 주면 '항상 none' 에서 못 벗어났음
weights = torch.tensor(1.0 / np.maximum(counts, 1), dtype=torch.float32)
weights = weights / weights.sum() * len(ACTIONS)


def best_threshold(p, y):
    """확률 p 와 정답(0/1) y 로 F1(정밀도·재현율 균형)이 가장 높은 기준값 찾기 -> (기준값, f1, 정밀도, 재현율)"""
    if y.sum() == 0:
        return 0.5, float("nan"), float("nan"), float("nan")
    best = (0.5, -1.0, 0.0, 0.0)
    for th in np.arange(0.05, 0.96, 0.025):
        pred = p >= th
        tp = float((pred & y).sum())
        prec = tp / max(1, pred.sum())
        rec = tp / y.sum()
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        if f1 > best[1]:
            best = (float(th), f1, prec, rec)
    return best


model = Net()
if FINETUNE:
    if not os.path.exists("model.pt"):
        sys.exit("--finetune: model.pt 가 없습니다. 처음엔 --finetune 없이 학습하세요.")
    model = load_model("model.pt")
    os.makedirs("models", exist_ok=True)
    backup = time.strftime("models/model_%Y%m%d_%H%M%S.pt")
    shutil.copy("model.pt", backup)
    if os.path.exists(meta_path("model.pt")):
        shutil.copy(meta_path("model.pt"), meta_path(backup))
    print(f"이어서 학습: model.pt 에서 시작 (이전 모델 백업: {backup}), {EPOCHS}번, 학습률 {LR}")
opt = torch.optim.Adam(model.parameters(), lr=LR)
loss_fn = nn.CrossEntropyLoss(weight=weights)

best = -1
for ep in range(1, EPOCHS + 1):
    model.train()
    perm = np.random.permutation(len(train_idx))
    total = 0.0
    t0 = time.time()
    for b in range(0, len(perm), BATCH):
        x, y = batch(train_segs, [train_idx[i] for i in perm[b:b + BATCH]], augment=True)
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        total += loss.item() * len(y)

    model.eval()
    probs, ys = [], []
    with torch.no_grad():
        for b in range(0, len(val_idx), 256):
            x, y = batch(val_from, val_idx[b:b + 256])
            probs.append(torch.softmax(model(x), 1).numpy())
            ys.append(y.numpy())
    probs, ys = np.concatenate(probs), np.concatenate(ys)
    res = {a: best_threshold(probs[:, k], ys == k) for k, a in ((1, "jump"), (2, "slide"))}
    # 검증 장면이 너무 적은 행동(예: 슬라이드 6프레임)은 점수가 우연히 0~1로 흔들려서 모델 선택에서 제외
    enough = {a: int((ys == k).sum()) >= MIN_VAL_SAMPLES for k, a in ((1, "jump"), (2, "slide"))}
    f1s = [r[1] for a, r in res.items() if not np.isnan(r[1]) and enough[a]]
    score = float(np.mean(f1s)) if f1s else 0.0
    print(f"[{ep:2d}] loss {total / len(train_idx):.4f} | 검증 "
          + " | ".join(f"{a}: 기준 {r[0]:.2f} 정밀도 {r[2]:.2f} 재현율 {r[3]:.2f}" if not np.isnan(r[1]) else f"{a}: 검증에 없음"
                       for a, r in res.items())
          + f" | F1 평균 {score:.3f} | {time.time() - t0:.0f}초")
    if score > best:
        best = score
        torch.save(model.state_dict(), "model.pt")
        save_meta("model.pt", thresholds={a: r[0] for a, r in res.items()},
                  val={a: {"f1": r[1], "precision": r[2], "recall": r[3]} for a, r in res.items()},
                  epoch=ep, recordings=[s[0] for s in segments])
        print("     -> model.pt + model.json(판단 기준값) 저장")

print("완료. 최고 F1 평균:", round(best, 3))
print("  정밀도 = AI가 그 행동을 했을 때 사람도 그랬던 비율 / 재현율 = 사람이 한 행동을 AI도 한 비율")
