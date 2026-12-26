"""결정 모델: 넓은 화면을 보고 '지금 무엇을 시작할지' 결정.

  0 가만히 / 1 한 번 점프 / 2 2단 점프 / 3 슬라이드
- 시야: 화면 가로 0~80%, 세로 10~93% (쿠키 + 멀리 오는 장애물 + 위쪽 발판/젤리. 리그 순위표/체력바/스킬아이콘 제외)
- 움직임: 현재 화면 + MOTION_GAP 프레임 전 화면을 같은 몸통에 넣고 특징을 이어 붙임
- 몸통: ImageNet 으로 미리 학습된 MobileNetV3-small (처음 보는 맵에도 통하도록)
"""
import cv2
import numpy as np
import torch
import torch.nn as nn

VIEW = (0.0, 0.10, 0.80, 0.93)
VIEW_W, VIEW_H = 192, 112
VIEW_MASKS = [(0.42, 0.10, 0.72, 0.22)]   # 점수 숫자 (계속 바뀌어 방해만 됨)
MOTION_GAP = 3                             # 0.15초 전 화면과 비교
CLASSES = ["none", "jump1", "jump2", "slide"]
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def view_crop(full_bgr):
    """게임 화면 전체(BGR) -> (VIEW_H, VIEW_W, 3) uint8 RGB"""
    h, w = full_bgr.shape[:2]
    x0, y0, x1, y1 = VIEW
    ox, oy = int(w * x0), int(h * y0)
    roi = full_bgr[oy:int(h * y1), ox:int(w * x1)].copy()
    for mx0, my0, mx1, my1 in VIEW_MASKS:
        roi[max(0, int(h * my0) - oy):max(0, int(h * my1) - oy), max(0, int(w * mx0) - ox):max(0, int(w * mx1) - ox)] = 0
    return cv2.cvtColor(cv2.resize(roi, (VIEW_W, VIEW_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def to_tensor(rgb_uint8_batch):
    x = torch.from_numpy(np.ascontiguousarray(rgb_uint8_batch)).float() / 255.0
    x = (x - torch.from_numpy(_MEAN)) / torch.from_numpy(_STD)
    return x.permute(0, 3, 1, 2).contiguous()


class DecisionNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
        m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        self.backbone = m.features
        with torch.no_grad():
            c, gh, gw = self.backbone(torch.zeros(1, 3, VIEW_H, VIEW_W)).shape[1:]
        self.reduce = nn.Sequential(nn.Conv2d(c, 24, 1), nn.ReLU())     # 프레임마다 (24, gh, gw)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(2 * 24 * gh * gw, 128), nn.ReLU(),
                                  nn.Linear(128, len(CLASSES)))

    def frame_features(self, x):
        """(B,3,H,W) -> (B,24,gh,gw). 실시간 실행 때는 지난 프레임 특징을 재사용."""
        return self.reduce(self.backbone(x))

    def decide(self, f_now, f_prev):
        return self.head(torch.cat([f_now, f_now - f_prev], 1))

    def forward(self, x_now, x_prev):
        return self.decide(self.frame_features(x_now), self.frame_features(x_prev))


def load_decision(path="decision.pt"):
    m = DecisionNet(pretrained=False)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.eval()
