"""녹화 영상 -> 모델 입력 프레임 (캐시).

recordings/*.mp4 를 읽어 vision.preprocess 로 줄인 프레임 배열을 cache/ 에 저장해 두고 재사용.
전처리 설정(settings.ROI/크기/컬러)이 바뀌면 캐시 파일 이름이 달라져서 자동으로 새로 만듭니다.
numpy/cv2 만 사용 (torch 보다 먼저/나중 import 상관없음).
"""
import glob
import os

import cv2
import numpy as np

from recorder import REC_DIR
from settings import preprocess_tag
from vision import preprocess

CACHE_DIR = "cache"


def video_frames(video_path, limit=None):
    """영상의 모든 프레임을 모델 입력 크기로 -> (N, H, W, C) uint8 (캐시 사용)"""
    os.makedirs(CACHE_DIR, exist_ok=True)
    name = os.path.splitext(os.path.basename(video_path))[0]
    cache = os.path.join(CACHE_DIR, f"{name}_{preprocess_tag()}.npy")
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(video_path):
        arr = np.load(cache, mmap_mode="r")
    else:
        print(f"  영상 -> 입력 프레임 변환: {video_path}")
        cap = cv2.VideoCapture(video_path)
        out = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            out.append(preprocess(f))
        arr = np.stack(out) if out else np.zeros((0, 1, 1, 1), np.uint8)
        np.save(cache, arr)
    return np.asarray(arr[:limit] if limit else arr)


JUMP_WIDTH = 2   # 짧게 누른 ↑(점프): '누른 순간'부터 몇 프레임을 jump 로 줄지 (타이밍 오차 감안)
HOLD_MIN = 8     # ↑를 이 프레임(0.4초)보다 길게 누르면 '누르고 있기'(포신 조준 / 악마·보너스 위아래 이동)


def labels_to_actions(labels):
    """녹화의 키 상태(0 없음 / 1 ↑ 누르는 중 / 2 ↓ 누르는 중) -> 학습용 행동.

    ↑ 는 누른 길이로 의미가 갈림 (화면에서 스킬 구간을 따로 알아보지 않아도 되게):
      - 짧게 (≤ HOLD_MIN): 점프/2단 점프. '누른 순간'부터 JUMP_WIDTH 프레임만 jump.
        쿠키런 점프는 누를 때 발동하고, 2단 점프는 공중에서 한 번 더 누르는 것.
        키 상태 그대로 쓰면 빠른 2단 점프(0.05초 만에 다시 누름)가 '길게 한 번 누름'과 구분이 안 됨.
        (평소 점프는 보통 0.15초, 90%가 0.35초 이하)
      - 길게 (> HOLD_MIN): 배 타기 포신 조준(약 1초씩), 악마 변신/보너스 구간 위로 이동.
        누르고 있는 동안 계속 jump.
    ↓ 는 누르고 있는 동안 계속 slide (슬라이드 / 아래로 이동 / 배 타기 폭탄은 play.py 에서 규칙으로).
    play.py 는 'jump 판단이 나오는 동안 ↑를 누르고 있기' 로 실행하므로 두 경우 모두 그대로 재현됨.
    """
    labels = np.asarray(labels)
    out = np.where(labels == 2, 2, 0).astype(np.int64)
    up = (labels == 1).astype(np.int8)
    d = np.diff(np.r_[0, up, 0])
    for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if e - s > HOLD_MIN:
            out[s:e] = 1
        else:
            out[s:s + JUMP_WIDTH] = 1
    return out


def list_recordings(kind):
    """[(base 경로, npz 데이터)] - 영상과 npz 가 둘 다 있는 것만"""
    out = []
    for npz in sorted(glob.glob(os.path.join(REC_DIR, f"{kind}_*.npz"))):
        base = npz[:-4]
        if os.path.exists(base + ".mp4"):
            out.append((base, dict(np.load(npz))))
    return out
