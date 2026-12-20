import torch
import torch.nn as nn

from settings import ACTIONS, CHANNELS, IMG_H, IMG_W, STACK

IN_CH = STACK * CHANNELS


class Net(nn.Module):
    """CPU에서도 빠르게 도는 작은 CNN. 입력: (B, STACK*CHANNELS, IMG_H, IMG_W) uint8.

    head  : 행동 출력 (none/jump/slide 점수). 모방 학습과 강화학습이 같이 씀.
    value : 가치 출력 ("지금 상황에서 앞으로 받을 보상" 예측). 강화학습(AWR)에서만 씀.
    """

    def __init__(self):
        super().__init__()
        # BatchNorm: 학습을 빠르고 안정적으로 (없을 때 '항상 none' 상태에서 잘 못 벗어났음)
        self.conv = nn.Sequential(
            nn.Conv2d(IN_CH, 32, 5, 2, 2), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
        )
        with torch.no_grad():
            n = self.conv(torch.zeros(1, IN_CH, IMG_H, IMG_W)).numel()
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(n, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, len(ACTIONS)),
        )
        self.value = nn.Sequential(nn.Flatten(), nn.Linear(n, 256), nn.ReLU(), nn.Linear(256, 1))

    def features(self, x):
        return self.conv(x.float() / 255.0)

    def forward(self, x):
        return self.head(self.features(x))

    def forward_all(self, x):
        f = self.features(x)
        return self.head(f), self.value(f).squeeze(1)


def load_model(path="model.pt"):
    """모방 학습만 한 모델(가치 출력이 학습 안 된 상태)도 불러올 수 있게 strict=False."""
    m = Net()
    missing, _ = m.load_state_dict(torch.load(path, map_location="cpu"), strict=False)
    if missing and not all(k.startswith("value.") for k in missing):
        raise RuntimeError(f"모델 파일이 지금 설정과 맞지 않습니다: {missing}")
    return m


# ---------------- 판단 기준값 (model.json) ----------------
# 드문 행동(점프/슬라이드)에 가중치를 크게 줘서 학습하면 확률이 그쪽으로 부풀려지므로,
# 단순히 가장 높은 확률을 고르지 않고 검증 데이터로 찾은 기준값을 넘을 때만 그 행동을 함.
DEFAULT_THRESHOLDS = {"jump": 0.5, "slide": 0.5}


def meta_path(model_path):
    return model_path[:-3] + ".json" if model_path.endswith(".pt") else model_path + ".json"


def load_thresholds(model_path="model.pt"):
    import json
    import os
    p = meta_path(model_path)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return {**DEFAULT_THRESHOLDS, **json.load(f).get("thresholds", {})}
    return dict(DEFAULT_THRESHOLDS)


def save_meta(model_path, **meta):
    import json
    with open(meta_path(model_path), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


# 기준값 상한: 검증 판 하나로 정한 기준값이 지나치게 높게 나오는 경우가 있었음
#   (jump 0.80 → 장애물 앞에서 점프 확률 0.69 여도 안 뛰고 부딪힘). 이 이상 깐깐해지지 않게.
TH_MAX = {"jump": 0.5, "slide": 0.6}
# 누르기 시작한 뒤 유지 기준. 낮추면 깜빡임은 줄지만 '뗐다가 다시 누르기'(2단 점프)가 사라져서 꺼 둠
#   (녹화로 비교: 0.35 로 낮추면 누르는 횟수 0.71/초 → 0.32/초, 2단 점프 패턴 소실)
TH_HOLD = {"jump": 1.0, "slide": 1.0}


def decide(probs, th, prev=0):
    """확률 [none, jump, slide] -> 행동.
    점프/슬라이드 각각 기준값(상한 TH_MAX)을 넘으면 그 행동 (둘 다면 더 많이 넘은 쪽).
    prev(직전 행동)를 이어가는 중이면 TH_HOLD 까지는 유지."""
    tj = min(th["jump"], TH_MAX["jump"])
    ts = min(th["slide"], TH_MAX["slide"])
    if prev == 1:
        tj = min(tj, TH_HOLD["jump"])
    elif prev == 2:
        ts = min(ts, TH_HOLD["slide"])
    over_j = probs[1] - tj
    over_s = probs[2] - ts
    if over_j < 0 and over_s < 0:
        return 0
    return 1 if over_j >= over_s else 2
