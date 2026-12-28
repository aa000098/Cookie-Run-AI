"""젤리/아이템 위치 감지기 (점 위치를 히트맵으로 예측, CenterNet 방식).

  python jelly_model.py            jelly_labels/ 의 라벨로 학습 → jelly.pt, 검증 점수 출력
  python jelly_model.py --vis      검증 프레임에 예측(빨강)/정답(초록) 그려서 debug/jelly_vis.png

입력은 기준 해상도 882x496 전체 화면, 출력은 1/8 크기 히트맵 N_CLS 장.
"""
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_W, BASE_H = 882, 496
STRIDE = 8
N_CLS = 6              # 0 젤리, 1 아이템, 2 쿠키, 3 바닥 장애물, 4 위 장애물, 5 구멍 (jelly_label.CLS_NAME)
BASE_CLS = [0, 1, 2]   # 전체 라벨 프레임에서 찍은 종류 (장애물은 ob_ 프레임에만)
OBS = [3, 4, 5]
SIGMA = 1.2            # 히트맵 가우시안 폭 (셀 단위, 1셀 = 8px)
ITEM_FRAC = 0.3        # 학습 때 한 종류만 찍은 라벨 프레임(아이템/쿠키)을 뽑는 비율
OBS_FRAC = 0.3         # 장애물 라벨 프레임을 뽑는 비율
OBS_R = 24             # 장애물 평가: 이 거리(px) 안이면 맞춤 (모서리 위치는 젤리보다 덜 정확)
MATCH_R = 12          # 평가: 예측점이 정답점 이 거리(px) 안이면 맞춤
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


class JellyNet(nn.Module):
    def __init__(self, pretrained=True, n_cls=N_CLS):
        super().__init__()
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
        f = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None).features
        self.s8 = f[:4]      # 1/8, 24ch
        self.s16 = f[4:9]    # 1/16, 48ch
        self.head = nn.Sequential(
            nn.Conv2d(24 + 48, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, n_cls, 1))
        self.head[-1].bias.data.fill_(-2.2)   # 처음엔 대부분 '없음'으로 시작 (학습 안정)

    def forward(self, x):
        a = self.s8(x)
        b = self.s16(a)
        b = F.interpolate(b, size=a.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(torch.cat([a, b], 1))   # 로짓 (B, 종류 수, H/8, W/8)


def to_tensor(bgr_batch):
    x = (np.asarray(bgr_batch)[..., ::-1].astype(np.float32) / 255.0 - _MEAN) / _STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))


def load_jelly(path="jelly.pt"):
    sd = torch.load(path, map_location="cpu")
    m = JellyNet(pretrained=False, n_cls=sd["head.4.weight"].shape[0])   # 예전 모델은 2종류 (쿠키 없음)
    m.load_state_dict(sd)
    return m.eval()


@torch.no_grad()
def detect(model, frames_bgr, th=0.35):
    """frames: 기준 해상도 BGR 목록 → 프레임마다 [(x, y, 종류, 점수), ...]"""
    h = torch.sigmoid(model(to_tensor(frames_bgr)))
    peak = (h == F.max_pool2d(h, 3, 1, 1)) & (h > th)
    out = []
    for b in range(h.shape[0]):
        c, ys, xs = torch.nonzero(peak[b], as_tuple=True)
        out.append([((x.item() + 0.5) * STRIDE, (y.item() + 0.5) * STRIDE, c.item(), h[b, c, y, x].item())
                    for c, y, x in zip(c, ys, xs)])
    return out


# ---------------------------------------------------------------- 데이터
def load_labels(root="jelly_labels"):
    items = []
    for p in sorted(glob.glob(os.path.join(root, "labels", "*.json"))):
        with open(p, encoding="utf-8") as fp:
            lab = json.load(fp)
        if not lab.get("done") or lab.get("skip"):
            continue
        img = cv2.imread(os.path.join(root, "frames", os.path.basename(p)[:-5] + ".png"))
        pts = np.array([q if len(q) == 3 else [q[0], q[1], 0] for q in lab["points"]], np.float32).reshape(-1, 3)
        only = lab.get("only", 1 if lab.get("items_only") else None)   # 일부만 찍은 프레임 (1 아이템, 2 쿠키, [3,4,5] 장애물)
        if isinstance(only, list):
            only = tuple(only)
        if only == 2 and not lab.get("no_cookie") and not any(q[2] == 2 for q in lab["points"]):
            continue   # 쿠키 클릭도 'N(안 보임)'도 없이 넘긴 프레임: 정답을 모름
        items.append((os.path.basename(p)[:-5], img, pts, only))
    return items


def class_mask(only):
    """손실을 계산할 종류: 일부만 찍은 라벨은 그 칸만 (나머지는 안 찍었으므로). 전체 라벨은 젤리/아이템/쿠키."""
    m = np.zeros(N_CLS, np.float32)
    m[list(only) if isinstance(only, tuple) else BASE_CLS if only is None else [only]] = 1
    return m


def is_obs(it):
    return isinstance(it[3], tuple)


def heatmap_target(pts, w, h):
    gw, gh = w // STRIDE, h // STRIDE
    t = np.zeros((N_CLS, gh, gw), np.float32)
    gy, gx = np.mgrid[0:gh, 0:gw]
    for x, y, c in pts:
        cx, cy = x / STRIDE - 0.5, y / STRIDE - 0.5
        if not (-1 <= cx < gw + 1 and -1 <= cy < gh + 1):
            continue
        g = np.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / (2 * SIGMA ** 2))
        ix, iy = int(round(cx)), int(round(cy))
        if 0 <= ix < gw and 0 <= iy < gh:
            g[iy, ix] = 1.0                 # 중심 셀은 정확히 1 (focal loss 의 양성)
        t[int(c)] = np.maximum(t[int(c)], g)
    return t


def augment(img, pts, rng, cw=480, ch=320, flip=True):
    s = rng.uniform(0.8, 1.25)
    im = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
    p = pts.copy()
    p[:, :2] *= s
    H, W = im.shape[:2]
    x0 = rng.integers(0, max(1, W - cw + 1))
    y0 = rng.integers(0, max(1, H - ch + 1))
    im = im[y0:y0 + ch, x0:x0 + cw]
    if im.shape[0] < ch or im.shape[1] < cw:
        im = cv2.copyMakeBorder(im, 0, ch - im.shape[0], 0, cw - im.shape[1], cv2.BORDER_CONSTANT)
    p[:, 0] -= x0
    p[:, 1] -= y0
    if flip and rng.random() < 0.5:   # 장애물은 '왼쪽' 모서리를 찍으므로 뒤집으면 안 됨
        im = im[:, ::-1]
        p[:, 0] = cw - p[:, 0]
    # 색/밝기 흔들기 (맵마다 색감이 다르므로)
    hsv = cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[..., 0] = (hsv[..., 0] + rng.integers(-8, 9)) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.8, 1.2), 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * rng.uniform(0.75, 1.25), 0, 255)
    im = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return im, p


def focal_loss(logit, target, mask=None):
    """mask: (B, 종류) 1 = 이 종류 손실 계산, 0 = 무시"""
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    m = torch.ones_like(target) if mask is None else mask[:, :, None, None].expand_as(target)
    pos = target.eq(1).float() * m
    neg = (1 - target.eq(1).float()) * m
    pos_l = -(torch.log(p) * (1 - p) ** 2 * pos).sum()
    neg_l = -(torch.log(1 - p) * p ** 2 * (1 - target) ** 4 * neg).sum()
    return (pos_l + neg_l) / pos.sum().clamp(min=1)


# ---------------------------------------------------------------- 평가
def score(preds, gts, r=MATCH_R):
    """종류 무시하고 위치만: (맞춘 수, 예측 수, 정답 수)"""
    tp = 0
    used = set()
    for x, y, *_ in sorted(preds, key=lambda q: -q[3]):
        d = [(k, (x - g[0]) ** 2 + (y - g[1]) ** 2) for k, g in enumerate(gts) if k not in used]
        if d:
            k, dd = min(d, key=lambda q: q[1])
            if dd <= r * r:
                used.add(k)
                tp += 1
    return tp, len(preds), len(gts)


def evaluate(model, val, ths=(0.2, 0.3, 0.4, 0.5)):
    """젤리/아이템 점수 (쿠키 제외). 쿠키는 cookie_eval 로 따로."""
    model.eval()
    res = {}
    for th in ths:
        T = P = G = 0
        for _, img, pts, _io in val:
            pr = [q for q in detect(model, [img], th)[0] if q[2] < 2]
            t, p, g = score(pr, [q for q in pts.tolist() if q[2] < 2])
            T, P, G = T + t, P + p, G + g
        res[th] = (T / max(P, 1), T / max(G, 1))
    return res


@torch.no_grad()
def find_cookie(model, img):
    """쿠키 히트맵 최고점 (x, y, 점수). 모델이 쿠키를 모르면 None."""
    h = torch.sigmoid(model(to_tensor([img])))[0]
    if h.shape[0] < 3:
        return None
    c = h[2]
    k = int(torch.argmax(c))
    y, x = divmod(k, c.shape[1])
    return (x + 0.5) * STRIDE, (y + 0.5) * STRIDE, float(c[y, x])


def cookie_eval(model, val):
    """쿠키 있는 프레임: y 오차 중앙값/최대, 20px 안 비율. 쿠키 없는 프레임: 최고 점수."""
    model.eval()
    dy, dist, none_s = [], [], []
    for _, img, pts, _io in val:
        gt = [q for q in pts.tolist() if q[2] == 2]
        x, y, s = find_cookie(model, img)
        if gt:
            dy.append(abs(y - gt[0][1]))
            dist.append(np.hypot(x - gt[0][0], y - gt[0][1]))
        else:
            none_s.append(s)
    if not dy:
        return "쿠키 검증 없음"
    return (f"쿠키 y오차 중앙 {np.median(dy):.0f}px 최대 {max(dy):.0f}px, 20px안 {np.mean(np.array(dist) < 20):.2f}"
            + (f", 없는프레임 점수 {max(none_s):.2f}" if none_s else ""))


def split(items):
    """검증은 전체 라벨 프레임 중 5장에 1장. 아이템 전용 프레임은 모두 학습에 (젤리가 안 찍혀 있어 검증 점수가 틀어짐)
    쿠키 전용 프레임(여러 캐릭터)은 5장에 1장을 쿠키 검증용으로 뺌 → split_cookie, 장애물도 5장에 1장 → split_obs"""
    full = [it for it in items if it[3] is None]
    val = [it for k, it in enumerate(full) if k % 5 == 2]
    tr = ([it for k, it in enumerate(full) if k % 5 != 2] + [it for it in items if it[3] == 1]
          + split_cookie(items)[0] + split_obs(items)[0])
    return tr, val


def split_obs(items):
    ob = [it for it in items if is_obs(it)]
    return [it for k, it in enumerate(ob) if k % 5 != 2], [it for k, it in enumerate(ob) if k % 5 == 2]


def obs_eval(model, val, th=0.3, r=OBS_R):
    """장애물 종류별 (정밀, 재현, 정답 수). 종류가 같아야 맞춤."""
    model.eval()
    acc = {c: [0, 0, 0] for c in OBS}
    for _, img, pts, _o in val:
        pr = detect(model, [img], th)[0]
        for c in OBS:
            t, p, g = score([q for q in pr if q[2] == c], [q for q in pts.tolist() if q[2] == c], r)
            acc[c] = [acc[c][0] + t, acc[c][1] + p, acc[c][2] + g]
    return {c: (T / max(P, 1), T / max(G, 1), G) for c, (T, P, G) in acc.items()}


def split_cookie(items):
    ck = [it for it in items if it[3] == 2]
    return [it for k, it in enumerate(ck) if k % 5 != 2], [it for k, it in enumerate(ck) if k % 5 == 2]


def cookie_hit(model, val, r=20):
    """쿠키가 있는 프레임 중 쿠키 최고점이 정답 r px 안인 비율"""
    model.eval()
    hits = []
    for _, img, pts, _o in val:
        gt = [q for q in pts.tolist() if q[2] == 2]
        if gt:
            x, y, _s = find_cookie(model, img)
            hits.append(np.hypot(x - gt[0][0], y - gt[0][1]) < r)
    return float(np.mean(hits)) if hits else 0.0


def train(iters=2500, bs=4, out="jelly.pt"):
    torch.set_num_threads(os.cpu_count() or 4)
    items = load_labels()
    tr, val = split(items)
    print(f"라벨 프레임 {len(items)}장 (학습 {len(tr)}, 검증 {len(val)}), 점 {sum(len(i[2]) for i in items)}개")
    tr_full = [it for it in tr if it[3] is None]
    tr_item = [it for it in tr if it[3] is not None and not is_obs(it)]
    tr_obs = [it for it in tr if is_obs(it)]
    ck_val = split_cookie(items)[1]
    ob_val = split_obs(items)[1]
    print(f"장애물 프레임 학습 {len(tr_obs)} / 검증 {len(ob_val)}")
    model = JellyNet()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=iters, pct_start=0.1)
    rng = np.random.default_rng(0)
    t0 = time.time()
    best = -1
    for it in range(1, iters + 1):
        model.train()
        ims, tg, ms = [], [], []
        for _ in range(bs):
            # 아이템 전용 프레임은 ITEM_FRAC 비율로만 (반반 섞었더니 젤리/쿠키 성능이 떨어졌음: F1 0.81→0.77)
            u = rng.random()
            pool = (tr_obs if tr_obs and u < OBS_FRAC else
                    tr_item if tr_item and u < OBS_FRAC + ITEM_FRAC else tr_full)
            _, img, pts, io = pool[rng.integers(len(pool))]
            im, p = augment(img, pts, rng, flip=not isinstance(io, tuple))
            ims.append(im)
            tg.append(heatmap_target(p, im.shape[1], im.shape[0]))
            ms.append(class_mask(io))
        loss = focal_loss(model(to_tensor(ims)), torch.from_numpy(np.stack(tg)), torch.from_numpy(np.stack(ms)))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it % 250 == 0 or it == iters:
            ev = evaluate(model, val)
            f1 = max(2 * p * r / max(p + r, 1e-9) for p, r in ev.values())
            msg = "  ".join(f"th{th}: 정밀 {p:.2f} 재현 {r:.2f}" for th, (p, r) in ev.items())
            print(f"[{it}] loss {loss.item():.3f}  {msg}  ({time.time() - t0:.0f}s)")
            ck = cookie_hit(model, ck_val)
            print(f"       {cookie_eval(model, val)} | 여러 캐릭터 쿠키 20px안 {ck:.2f} ({len(ck_val)}장)", flush=True)
            sc = f1 + 0.5 * ck   # 젤리와 쿠키(여러 캐릭터)를 같이 봄
            if ob_val:
                oe = obs_eval(model, ob_val)
                print("       장애물 " + "  ".join(f"{['바닥', '위', '구멍'][c - 3]}: 정밀 {p:.2f} 재현 {r:.2f} ({g}개)"
                                                for c, (p, r, g) in oe.items()), flush=True)
                fs = [2 * p * r / max(p + r, 1e-9) for p, r, g in oe.values() if g]
                sc += float(np.mean(fs)) if fs else 0.0
            if sc > best:
                best = sc
                torch.save(model.state_dict(), out)
    print(f"최고 점수 (F1 + 0.5×여러캐릭터 쿠키) {best:.2f} → {out}")


def vis(path="jelly.pt", out="debug/jelly_vis.png", th=0.35):
    model = load_jelly(path)
    _, val = split(load_labels())
    tiles = []
    for name, img, pts, _io in val[:6]:
        v = img.copy()
        for x, y, c in pts:
            cv2.circle(v, (int(x), int(y)), 9, (0, 255, 0), 2)
        for x, y, c, s in detect(model, [img], th)[0]:
            if c != 2:
                cv2.circle(v, (int(x), int(y)), 4, (0, 0, 255) if c == 0 else (255, 0, 255), -1)
        ck = find_cookie(model, img)
        if ck:
            cv2.drawMarker(v, (int(ck[0]), int(ck[1])), (0, 140, 255), cv2.MARKER_CROSS, 30, 3)
        tiles.append(v)
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cv2.imwrite(out, np.vstack([np.hstack(tiles[k:k + 2]) for k in range(0, len(tiles), 2)]))
    print(out)


if __name__ == "__main__":
    if "--vis" in sys.argv:
        vis()
    else:
        train()
