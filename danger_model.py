"""위험 감지기: 쿠키 앞 '달리는 길' 화면을 보고 "곧(0.15~0.55초 뒤) 부딪힌다"를 판단.

- 입력: 게임 화면에서 LANE 영역(쿠키 + 앞쪽 길)을 잘라 LANE_W×LANE_H 컬러로
- 몸통: ImageNet 으로 미리 학습된 MobileNetV3-small (여러 맵의 처음 보는 장애물에도 잘 통하도록)
- 머리: 위치 정보를 살리기 위해 평균 내지 않고 작은 공간 지도를 그대로 사용 (장애물이 얼마나 가까운지가 중요)
numpy/cv2/torch 만 사용.
"""
import cv2
import numpy as np
import torch
import torch.nn as nn

LANE = (0.0, 0.25, 0.50, 0.95)   # 화면 비율 (x0, y0, x1, y1): 쿠키(왼쪽 끝)와 앞으로 0.5초쯤 거리의 길
LANE_W, LANE_H = 128, 96
# 넓은 시야 버전 (danger_wide.pt): 멀리 오는 장애물 + 위쪽 발판/젤리까지. 점수 숫자는 가림
WIDE = (0.0, 0.10, 0.80, 0.93)
WIDE_W, WIDE_H = 192, 112
WIDE_MASKS = [(0.42, 0.10, 0.72, 0.22),   # 점수 숫자
              (0.58, 0.89, 1.00, 0.93)]   # 예전 AI 녹화 영상의 위험도 막대 (정답 커닝 방지)
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def lane_crop(full_bgr):
    """게임 화면 전체(BGR) -> (LANE_H, LANE_W, 3) uint8 RGB"""
    h, w = full_bgr.shape[:2]
    x0, y0, x1, y1 = LANE
    roi = full_bgr[int(h * y0):int(h * y1), int(w * x0):int(w * x1)]
    return cv2.cvtColor(cv2.resize(roi, (LANE_W, LANE_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def wide_crop(full_bgr):
    """게임 화면 전체(BGR) -> (WIDE_H, WIDE_W, 3) uint8 RGB"""
    h, w = full_bgr.shape[:2]
    x0, y0, x1, y1 = WIDE
    ox, oy = int(w * x0), int(h * y0)
    roi = full_bgr[oy:int(h * y1), ox:int(w * x1)].copy()
    for mx0, my0, mx1, my1 in WIDE_MASKS:
        roi[max(0, int(h * my0) - oy):max(0, int(h * my1) - oy), max(0, int(w * mx0) - ox):max(0, int(w * mx1) - ox)] = 0
    return cv2.cvtColor(cv2.resize(roi, (WIDE_W, WIDE_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def crop_for(wide):
    return wide_crop if wide else lane_crop


def to_tensor(rgb_uint8_batch):
    """(B, H, W, 3) uint8 -> (B, 3, H, W) float 정규화"""
    x = torch.from_numpy(np.ascontiguousarray(rgb_uint8_batch)).float() / 255.0
    x = (x - torch.from_numpy(_MEAN)) / torch.from_numpy(_STD)
    return x.permute(0, 3, 1, 2).contiguous()


class DangerNet(nn.Module):
    def __init__(self, pretrained=True, wide=False):
        super().__init__()
        self.wide = wide
        H, W = (WIDE_H, WIDE_W) if wide else (LANE_H, LANE_W)
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
        m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        self.backbone = m.features                       # (B, 576, H/32, W/32) → 96x128 입력이면 3x4
        with torch.no_grad():
            c, gh, gw = self.backbone(torch.zeros(1, 3, H, W)).shape[1:]
        self.reduce = nn.Sequential(nn.Conv2d(c, 32, 1), nn.ReLU())
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(32 * gh * gw, 64), nn.ReLU(),
                                  nn.Linear(64, 1))

    def forward(self, x):
        return self.head(self.reduce(self.backbone(x))).squeeze(1)   # 위험 점수 (logit)


def load_danger(path="danger.pt"):
    """파일 이름에 wide 가 있으면 넓은 시야 버전. m.crop(full_bgr) 로 맞는 잘라내기 사용"""
    wide = "wide" in path
    m = DangerNet(pretrained=False, wide=wide)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    m.crop = crop_for(wide)
    return m.eval()
