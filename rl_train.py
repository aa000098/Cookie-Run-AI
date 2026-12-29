"""보상 가중 학습 (AWR) - '점수가 잘 오르는 행동' 위주로 model.pt 다듬기.

직접 플레이(recordings/human_*)와 AI 플레이(recordings/ai_*) 녹화를 모두 씁니다.
1. 영상에서 보상 계산 (rewards.py): 점수 상승(젤리/아이템) +, 장애물 부딪힘 -1, FAIL -5, SUCCESS +2
   점수 보상은 판마다 '평균 점수 상승 속도 = 초당 1' 로 맞춤 (스테이지마다 점수 규모가 달라서)
2. 각 순간의 '앞으로 받을 보상 합'(약 1초 앞까지) 계산
3. 가치 출력(value)이 그걸 예측하도록 학습 ("이 화면이면 보통 이 정도 점수를 얻는다")
4. 실제 결과가 예측보다 좋았던 행동(젤리 줄 따라 점프 등)은 더 강하게, 나빴던 행동(부딪히기 직전)은 약하게 따라 함
   → 사람 플레이도 '잘한 부분 위주로' 배움. AI 플레이는 스스로 해 본 것 중 잘 된 것을 배움
5. 학습 후 판단 기준값(model.json)을 다시 맞춤: AI의 점프/슬라이드 빈도가 사람과 비슷해지도록

model.pt 가 있어야 합니다 (train.py 로 먼저 모방 학습).
"""
import os
import sys
import time

import numpy as np

# 주의: rewards(→ win32gui)를 torch 보다 먼저 import 해야 합니다 (DLL 충돌)
from dataset import labels_to_actions, list_recordings, video_frames
from rewards import analyze_video, combine
from settings import ACTIONS, HISTORY
from vision import stack_at

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from model import load_model, load_thresholds, meta_path, save_meta  # noqa: E402

GAMMA = 0.95          # 할인율. 0.95^20 ≈ 0.36 → 약 1초 앞까지의 보상을 주로 반영
BETA = 1.0            # 가중치 온도 (작을수록 좋은 행동에 더 몰아줌)
MAX_WEIGHT = 20.0
VALUE_WARMUP_EPOCHS = 4
EPOCHS = 4
BATCH = 64
LR = 3e-4
LABEL_SHIFT = 2       # train.py 와 동일 (사람 반응 지연 보정)
MAX_SAMPLES = 12000   # 한 번(epoch)에 쓰는 샘플 수 상한. 녹화가 쌓여도 학습 시간이 계속 늘지 않게
                      # (상한을 넘으면 매번 다른 샘플을 랜덤으로 뽑음. AI 판은 모두 포함)


def rewards_of(base):
    """보상 성분(점수/체력/결과)은 캐시에 저장하고, 가중치는 매번 rewards.py 의 현재 값으로 합침."""
    video = base + ".mp4"
    cache = base + ".rew.npz"
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(video):
        c = np.load(cache, allow_pickle=True)
        if "r_score_unit" in c.files:
            info = c["info"].item()
            parts = {"r_score_unit": c["r_score_unit"], "r_health_unit": c["r_health_unit"],
                     "outcome": info["outcome"]}
            return combine(parts), info
    print(f"  보상 계산 중: {video} ...")
    r = analyze_video(video)
    np.savez(cache, r_score_unit=r["parts"]["r_score_unit"], r_health_unit=r["parts"]["r_health_unit"],
             info=np.array(r["info"], dtype=object))
    return r["reward"], r["info"]


def load_episodes(kind):
    eps = []
    for base, d in list_recordings(kind):
        name = os.path.basename(base)
        rew, info = rewards_of(base)
        if kind == "ai":
            acts, shift = d["actions"].astype(np.int64), 0
            if "human" in d and d["human"].any():   # 사람이 조종한 구간은 사람 키 기준 행동으로
                hm = d["human"].astype(bool)
                acts = np.where(hm, labels_to_actions(d["human_keys"]), acts)
        else:
            acts, shift = labels_to_actions(d["labels"]), LABEL_SHIFT
        n = min(len(rew), len(acts))
        frames = video_frames(base + ".mp4", limit=n)
        n = min(n, len(frames))
        # 사람: 화면 t 에는 t+2 의 키를 정답으로 (반응 지연 보정). 보상은 화면 기준 그대로
        frames, rew_n, acts = frames[:n - shift], rew[:n - shift], acts[shift:n]
        if len(acts) <= HISTORY:
            print(f"  건너뜀 (달린 구간 없음): {name} {info}")
            continue
        ret = np.zeros(len(acts), np.float32)
        g = 0.0
        for t in range(len(acts) - 1, -1, -1):
            g = rew_n[t] + GAMMA * g
            ret[t] = g
        eps.append({"kind": kind, "name": name, "frames": frames, "actions": acts, "ret": ret,
                    "info": info, "reward_sum": float(rew_n.sum())})
    return eps


def stack(frames, idx):
    return torch.from_numpy(np.stack([stack_at(frames, i) for i in idx]))


def main():
    eps = load_episodes("human") + load_episodes("ai")
    if not eps:
        sys.exit("녹화가 없습니다.")
    print("녹화별 결과:")
    for e in eps:
        i = e["info"]
        print(f"  [{'사람' if e['kind'] == 'human' else ' AI '}] {e['name']}: {i['outcome'] or '?'}, "
              f"부딪힘 {i['hits']}회, 점수 {i['score_end']}, {i['run_len'] / 20:.0f}초, 보상 합 {e['reward_sum']:.1f}")

    idx = [(k, t) for k, e in enumerate(eps) for t in range(HISTORY - 1, len(e["frames"]))]
    all_acts = np.concatenate([e["actions"][HISTORY - 1:] for e in eps])
    counts = np.bincount(all_acts, minlength=len(ACTIONS))
    # 드문 행동 가중치 (train.py 와 같은 이유: 없으면 '항상 none' 으로 쏠림)
    cls_w = torch.tensor(1.0 / np.maximum(counts, 1), dtype=torch.float32)
    cls_w = cls_w / cls_w.sum() * len(ACTIONS)
    print(f"샘플 {len(idx)} (none/jump/slide {counts.tolist()})")

    def get(sel):
        by = {}
        for k, t in sel:
            by.setdefault(k, []).append(t)
        xs, acts, rets = [], [], []
        for k, ts in by.items():
            e = eps[k]
            xs.append(stack(e["frames"], ts))
            acts.append(torch.from_numpy(e["actions"][ts]))
            rets.append(torch.from_numpy(e["ret"][ts]))
        return torch.cat(xs), torch.cat(acts), torch.cat(rets)

    ai_pos = [i for i, (k, _) in enumerate(idx) if eps[k]["kind"] == "ai"]
    hu_pos = [i for i, (k, _) in enumerate(idx) if eps[k]["kind"] != "ai"]

    def epoch_order():
        """샘플 순서. MAX_SAMPLES 를 넘으면 AI 판은 전부 + 직접 플레이는 남은 만큼 랜덤으로"""
        if len(idx) <= MAX_SAMPLES:
            return np.random.permutation(len(idx))
        n_hu = max(0, MAX_SAMPLES - len(ai_pos))
        pick = list(ai_pos[:MAX_SAMPLES]) + list(np.random.choice(hu_pos, min(n_hu, len(hu_pos)), replace=False))
        return np.random.permutation(pick)

    model = load_model("model.pt")
    old = load_model("model.pt")
    old.eval()

    # --- 1단계: 가치 출력만 학습 ("이 화면이면 보통 이 정도 보상") ---
    opt_v = torch.optim.Adam(model.value.parameters(), lr=1e-3)
    for ep in range(VALUE_WARMUP_EPOCHS):
        model.eval()   # 합성곱(BatchNorm 포함)은 그대로 두고 가치 출력만 학습
        perm = epoch_order()
        tot = 0.0
        for b in range(0, len(perm), BATCH):
            x, _, ret = get([idx[i] for i in perm[b:b + BATCH]])
            with torch.no_grad():
                f = model.features(x)
            loss = F.mse_loss(model.value(f).squeeze(1), ret)
            opt_v.zero_grad()
            loss.backward()
            opt_v.step()
            tot += loss.item() * len(ret)
        print(f"[가치 {ep + 1}/{VALUE_WARMUP_EPOCHS}] 오차 {tot / len(perm):.3f}")

    with torch.no_grad():
        advs = []
        sub = [idx[i] for i in np.random.choice(len(idx), min(4000, len(idx)), replace=False)]
        for b in range(0, len(sub), 256):
            x, _, ret = get(sub[b:b + 256])
            advs.append(ret - model.forward_all(x)[1])
        adv_std = float(torch.cat(advs).std()) + 1e-6

    # --- 2단계: 정책 + 가치 같이 학습 (결과가 좋았던 행동일수록 가중치 큼) ---
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    for ep in range(EPOCHS):
        model.train()
        perm = epoch_order()
        s_pi = s_v = s_w = 0.0
        nb = 0
        t0 = time.time()
        for b in range(0, len(perm), BATCH):
            x, a, ret = get([idx[i] for i in perm[b:b + BATCH]])
            logits, v = model.forward_all(x)
            adv = (ret - v).detach()
            w = torch.clamp(torch.exp(adv / (BETA * adv_std)), max=MAX_WEIGHT) * cls_w[a]
            loss_pi = -(w * F.log_softmax(logits, 1).gather(1, a[:, None]).squeeze(1)).mean()
            loss_v = F.mse_loss(v, ret)
            loss = loss_pi + 0.5 * loss_v
            opt.zero_grad()
            loss.backward()
            opt.step()
            s_pi += loss_pi.item()
            s_v += loss_v.item()
            s_w += w.mean().item()
            nb += 1
        print(f"[정책 {ep + 1}/{EPOCHS}] 정책 {s_pi / nb:.3f} | 가치 {s_v / nb:.3f} | 평균 가중치 {s_w / nb:.2f} | "
              f"{time.time() - t0:.0f}초")

    # --- 판단 기준값 다시 맞추기: 사람 녹화에서 AI의 점프/슬라이드 빈도가 사람과 같아지도록 ---
    model.eval()
    hu = [(k, t) for k, t in idx if eps[k]["kind"] == "human"] or idx
    sel = [hu[i] for i in np.random.choice(len(hu), min(4000, len(hu)), replace=False)]
    with torch.no_grad():
        probs, acts = [], []
        for b in range(0, len(sel), 256):
            x, a, _ = get(sel[b:b + 256])
            probs.append(torch.softmax(model(x), 1).numpy())
            acts.append(a.numpy())
    probs, acts = np.concatenate(probs), np.concatenate(acts)
    th = load_thresholds("model.pt")
    for k, a in ((1, "jump"), (2, "slide")):
        rate = float((acts == k).mean())
        if rate > 0:
            th[a] = float(np.quantile(probs[:, k], 1 - rate))
    print(f"판단 기준값: jump {th['jump']:.2f}, slide {th['slide']:.2f} (사람 빈도 jump {(acts == 1).mean():.1%}, "
          f"slide {(acts == 2).mean():.1%} 에 맞춤)")

    # --- 변화 요약 ---
    with torch.no_grad():
        x, _, _ = get(sel[:512])
        po, pn = old(x).argmax(1), model(x).argmax(1)
        print(f"행동(최고 확률 기준)이 바뀐 비율: {(po != pn).float().mean():.1%}")

    os.makedirs("models", exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup = f"models/model_{stamp}.pt"
    os.replace("model.pt", backup)
    if os.path.exists(meta_path("model.pt")):
        os.replace(meta_path("model.pt"), meta_path(backup))
    torch.save(model.state_dict(), "model.pt")
    save_meta("model.pt", thresholds=th, trained_by="rl_train (보상 가중)",
              episodes=[e["name"] for e in eps], backup=backup)
    print(f"저장: model.pt + model.json (이전 모델은 {backup})")


if __name__ == "__main__":
    main()
