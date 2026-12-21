"""직접 플레이 녹화 (자동 시작 / 판마다 자동 저장).

F9  : 한 판 시작 (다시 누르면 중단)
      - 로비: (팝업은 X로 닫고) 티켓 확인 후 PLAY(↓) 자동으로 누름
      - 달리는 중: 원본 화면을 영상으로 녹화 + 매 프레임 키 상태 기록 (↑ 점프 / ↓ 슬라이드는 직접 플레이)
      - 한 판 끝나면 recordings/human_<시각>.mp4 + .npz 저장, 결과 화면 넘기고 로비에서 멈춤 (다음 판은 다시 F9)
F10 : 종료
옵션: --auto     F9 없이 바로 시작하고, 판이 끝날 때마다 자동으로 다음 판도 계속 (티켓이 떨어지거나 F10 까지)
      --runs N   (--auto 와 함께) N판 녹화하고 끝내기
"""
import sys
import time

import numpy as np

from common import (FPS, VK_DOWN, VK_F9, VK_F10, VK_UP, Grabber, Toggle, bring_to_front, is_down,
                    is_foreground)
from game_state import REQUIRED_TEMPLATES, RUNNING_HOLD, AutoStarter, Detector
from recorder import RunRecorder

det = Detector()
if not det.has(*REQUIRED_TEMPLATES):
    sys.exit("템플릿이 없습니다. templates/ 폴더를 확인하세요.")

g = Grabber()
starter = AutoStarter(g.hwnd, g.render_hwnd, det, ticketless_ok=True)   # 사람이 직접 달리므로 티켓 없는 모드(탈출/이어달리기)도 자동 시작
rec = RunRecorder("human", FPS, tail_cut=int(RUNNING_HOLD * FPS))
f9, f10 = Toggle(VK_F9), Toggle(VK_F10)
AUTO_ARG = "--auto" in sys.argv
MAX_RUNS = int(sys.argv[sys.argv.index("--runs") + 1]) if "--runs" in sys.argv else None
auto = AUTO_ARG
runs_saved = 0
if auto:
    bring_to_front(g.hwnd)
    g.refresh()


def stop_recording():
    global runs_saved
    if rec.active:
        runs_saved += 1
        print(f"■ 한 판 끝 ({runs_saved}판째)")
        labels = np.array(rec.data.get("labels", []), dtype=np.int64)
        r = rec.stop()
        if r is None:
            print("  (너무 짧아서 저장 안 함)")
        else:
            base, n = r
            cnt = np.bincount(labels[:n], minlength=3)
            print(f"  저장: {base}.mp4/.npz  {n}프레임 ({n / FPS:.0f}초) none {cnt[0]}, jump {cnt[1]}, slide {cnt[2]}")


if auto:
    print("● 자동 모드 ON (--auto). 판마다 계속 이어서 녹화합니다. F9로 일시정지, F10으로 종료."
          + (f" {MAX_RUNS}판 녹화하면 끝납니다." if MAX_RUNS else ""))
else:
    print("준비 완료. BlueStacks 로비 화면에서 F9를 누르면 한 판 시작 (판이 끝나면 로비에서 멈춤), F10으로 종료.")
runs_at_start = 0   # F9로 시작했을 때의 녹화 판 수 (--auto 가 아니면 한 판 끝나고 로비에 오면 멈춤)
period = 1.0 / FPS
next_t = time.perf_counter()
up_seen = down_seen = False

try:
    while True:
        if f10.pressed():
            break
        if f9.pressed():
            auto = not auto
            if AUTO_ARG:
                print("● 자동 모드 ON" if auto else "○ 자동 모드 OFF (일시정지)")
            else:
                print("● 한 판 시작" if auto else "○ 중단")
            if auto:
                runs_at_start = runs_saved
                g.refresh()
                starter.ocr_fail = 0   # 다시 켤 때 티켓 읽기 실패 횟수 초기화
                if not is_foreground(g.hwnd):
                    print("  경고: BlueStacks가 맨 앞 창이 아닙니다.")
            else:
                stop_recording()

        # 다음 프레임 시각까지 키를 촘촘히 감시 -> 짧은 점프 탭도 놓치지 않음
        up_seen |= is_down(VK_UP)
        down_seen |= is_down(VK_DOWN)
        now = time.perf_counter()
        if now < next_t:
            time.sleep(0.002)
            continue
        next_t = max(next_t + period, now)

        if auto:
            full = g.grab_full()
            state = det.detect(full)
            if state == "running":
                starter.on_running()
                if not rec.active:
                    base = rec.start(full)
                    print(f"● 달리기 감지 -> 녹화 시작 ({base}.mp4)")
                rec.add(full, labels=1 if up_seen else 2 if down_seen else 0)
            else:
                stop_recording()
                if state == "story":
                    starter.on_story(full)
                elif state == "popup":
                    starter.on_popup(full)
                elif state == "result":
                    starter.on_result(full)
                elif state == "lobby" and MAX_RUNS and runs_saved >= MAX_RUNS:
                    print(f"  {MAX_RUNS}판 녹화 완료 -> 종료")
                    break
                elif state == "lobby" and not AUTO_ARG and runs_saved > runs_at_start:
                    auto = False
                    print("  로비 도착 -> 멈춤. 다음 판은 F9, 종료는 F10")
                elif state == "lobby":
                    r = starter.on_lobby(full)
                    if r in ("no_tickets", "ocr_failed"):
                        print("  티켓이 부족해서 멈춥니다." if r == "no_tickets"
                              else "  티켓 수를 읽지 못해 멈춥니다.")
                        auto = False
                        if AUTO_ARG:
                            break
        up_seen = down_seen = False
finally:
    stop_recording()
    print("종료")
