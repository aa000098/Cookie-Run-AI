"""모델 입력 만들기 (numpy/cv2 만 사용 → train.py 등 torch 쪽에서도 안전하게 import 가능).

게임 화면 전체(BGR) -> ROI 잘라내기 -> IMG_W×IMG_H (컬러) -> 프레임 STACK장을 STRIDE 간격으로 겹치기
"""
import cv2
import numpy as np

from settings import CHANNELS, COLOR, IMG_H, IMG_W, MASKS, ROI, STACK, STRIDE


def preprocess(full_bgr):
    """게임 화면 전체 -> (IMG_H, IMG_W, CHANNELS) uint8"""
    h, w = full_bgr.shape[:2]
    x0, y0, x1, y1 = ROI
    ox, oy = int(w * x0), int(h * y0)
    roi = full_bgr[oy:int(h * y1), ox:int(w * x1)]
    if MASKS:
        roi = roi.copy()
        for mx0, my0, mx1, my1 in MASKS:
            roi[max(0, int(h * my0) - oy):max(0, int(h * my1) - oy),
                max(0, int(w * mx0) - ox):max(0, int(w * mx1) - ox)] = 0
    img = cv2.resize(roi, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    if not COLOR:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[:, :, None]
    return img


def stack_at(frames, t):
    """frames[t] 를 마지막으로 STRIDE 간격의 STACK장 -> (STACK*CHANNELS, IMG_H, IMG_W) uint8"""
    idx = [t - (STACK - 1 - k) * STRIDE for k in range(STACK)]
    sel = np.stack([frames[i] for i in idx])               # (STACK, H, W, C)
    return sel.transpose(0, 3, 1, 2).reshape(STACK * CHANNELS, IMG_H, IMG_W)


def stack_list(history):
    """최근 프레임 목록(오래된 것 -> 최신, 길이 HISTORY) -> 모델 입력 하나"""
    return stack_at(history, len(history) - 1)
