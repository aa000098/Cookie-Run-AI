"""한 판 녹화: 영상(mp4, 원본 화면) + 프레임별 데이터(npz).

v2 부터는 모델 입력으로 줄인 화면이 아니라 '원본 영상'을 저장합니다.
→ 나중에 입력 방식(settings.ROI, 크기 등)을 바꿔도 다시 녹화할 필요 없이 영상에서 새로 만들 수 있음.

파일: recordings/<kind>_<시각>.mp4  +  recordings/<kind>_<시각>.npz
  kind = human (직접 플레이, npz 에 labels) / ai (AI 플레이, npz 에 actions/probs/explored)
영상 프레임 i 와 npz 배열의 i 번째 값이 1:1 대응합니다.
"""
import os
import time

import cv2
import numpy as np

REC_DIR = "recordings"


class RunRecorder:
    def __init__(self, kind, fps, tail_cut):
        self.kind, self.fps, self.tail_cut = kind, fps, tail_cut
        self.writer = None

    @property
    def active(self):
        return self.writer is not None

    def start(self, full):
        os.makedirs(REC_DIR, exist_ok=True)
        self.stamp = time.strftime("%Y%m%d_%H%M%S")
        self.base = os.path.join(REC_DIR, f"{self.kind}_{self.stamp}")
        h, w = full.shape[:2]
        self.writer = cv2.VideoWriter(self.base + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        self.size = (w, h)
        self.data = {}
        self.n = 0
        return self.base

    def add(self, frame_to_write, **values):
        """frame_to_write: 영상에 쓸 화면 (원본 또는 표시를 덧그린 화면, 크기는 start 때와 같아야 함)"""
        if frame_to_write.shape[1::-1] != self.size:
            frame_to_write = cv2.resize(frame_to_write, self.size)
        self.writer.write(frame_to_write)
        for k, v in values.items():
            self.data.setdefault(k, []).append(v)
        self.n += 1

    def stop(self, min_frames=20):
        """저장하고 (경로, 프레임 수) 반환. 너무 짧으면 지우고 None.
        판이 끝나도 tail_cut 프레임 동안은 '달리는 중'으로 보이므로 npz 에서는 그만큼 뺌 (영상은 그대로)."""
        if not self.active:
            return None
        self.writer.release()
        self.writer = None
        keep = max(0, self.n - self.tail_cut)
        if keep < min_frames:
            for ext in (".mp4", ".npz"):
                if os.path.exists(self.base + ext):
                    os.remove(self.base + ext)
            return None
        arrays = {k: np.array(v[:keep]) for k, v in self.data.items()}
        np.savez_compressed(self.base + ".npz", n_video_frames=self.n, **arrays)
        return self.base, keep
