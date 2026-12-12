"""공통 설정: BlueStacks 창 찾기, 화면 캡처, 전처리, 키 입력/읽기."""
import ctypes
import time
from ctypes import wintypes

import cv2
import mss
import numpy as np
import win32gui

# 고DPI 화면에서 좌표가 어긋나지 않도록 설정
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    ctypes.windll.user32.SetProcessDPIAware()

# ---------------- 설정 ----------------
from settings import ACTIONS, FPS, HISTORY, IMG_H, IMG_W, STACK  # noqa: E402,F401
from vision import preprocess  # noqa: E402,F401  (모델 입력 영역은 settings.ROI)

VK_UP, VK_DOWN = 0x26, 0x28
VK_F9, VK_F10 = 0x78, 0x79


# ---------------- 화면 캡처 ----------------
def find_window():
    """BlueStacks 메인 창 (포커스/키 입력용).
    제목에 'BlueStacks'가 들어간 다른 창(Keymap Overlay, 브라우저 탭 등)은 제외합니다."""
    found = []

    def cb(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return
        title = win32gui.GetWindowText(hwnd)
        if title.startswith("BlueStacks App Player") and win32gui.GetClassName(hwnd).startswith("Qt"):
            found.append(hwnd)

    win32gui.EnumWindows(cb, None)
    if not found:
        raise RuntimeError("'BlueStacks App Player' 창을 찾지 못했습니다. BlueStacks를 켜 주세요.")
    return found[0]


def find_render_window(main_hwnd):
    """메인 창 안의 'HD-Player' 자식 창 = 게임 화면만 (상단바/사이드바 제외). 없으면 메인 창."""
    children = []
    win32gui.EnumChildWindows(main_hwnd, lambda c, _: children.append(c), None)
    for c in children:
        if win32gui.GetWindowText(c) == "HD-Player":
            return c
    return main_hwnd


def bring_to_front(hwnd):
    """BlueStacks 창을 맨 앞으로. 화면을 그대로 찍는 방식이라 가려져 있으면 다른 창이 찍힙니다."""
    if win32gui.IsIconic(hwnd):
        win32gui.ShowWindow(hwnd, 9)  # SW_RESTORE
    # Windows는 다른 프로그램이 포커스를 뺏는 걸 막으므로 Alt 키를 한 번 눌러 우회
    ctypes.windll.user32.keybd_event(0x12, 0, 0, 0)
    ctypes.windll.user32.keybd_event(0x12, 0, 2, 0)
    try:
        win32gui.SetForegroundWindow(hwnd)
    except Exception:
        pass
    time.sleep(0.5)


def is_foreground(hwnd):
    return win32gui.GetForegroundWindow() == hwnd


def client_rect(hwnd):
    """창 안쪽 영역의 화면 좌표 (x, y, w, h)."""
    l, t, r, b = win32gui.GetClientRect(hwnd)
    x, y = win32gui.ClientToScreen(hwnd, (0, 0))
    return x, y, r - l, b - t


class Grabber:
    """게임 화면 캡처. 기본은 dxcam(DirectX, 캡처 1ms 미만), 안 되면 mss(약 35ms)로 대체."""

    def __init__(self):
        self.hwnd = find_window()                       # 포커스용
        self.render_hwnd = find_render_window(self.hwnd)  # 캡처용
        self.sct = mss.mss()
        self.cam = None
        try:
            import dxcam
            self.cam = dxcam.create(output_idx=0, output_color="BGR")   # 주 모니터
        except Exception as e:
            print(f"  (dxcam 사용 불가, mss로 캡처합니다: {e})")
        self.last = None
        self.refresh()

    def refresh(self):
        """창 위치가 바뀌었을 수 있으니 캡처 영역을 다시 계산."""
        x, y, w, h = client_rect(self.render_hwnd)
        self.region = {"left": x, "top": y, "width": w, "height": h}
        self.last = None
        self.use_dx = False
        if self.cam is not None:
            W, H = self.cam.width, self.cam.height
            self.use_dx = x >= 0 and y >= 0 and x + w <= W and y + h <= H
            if not self.use_dx:
                print("  (BlueStacks 창이 주 모니터 밖에 있어 mss로 캡처합니다. 주 모니터로 옮기면 더 빨라요)")
            self.dx_region = (x, y, x + w, y + h)

    def _grab_mss(self):
        return cv2.cvtColor(np.asarray(self.sct.grab(self.region)), cv2.COLOR_BGRA2BGR)

    def grab_full(self):
        """게임 화면 전체 (BGR). 상태 판별/OCR/녹화에 쓰고, 모델 입력은 preprocess(full) 로."""
        if self.use_dx:
            try:
                f = self.cam.grab(region=self.dx_region)
            except Exception:
                self.use_dx = False
                return self._grab_mss()
            if f is not None:
                self.last = f
                return f
            if self.last is not None:   # 화면이 안 바뀌면 dxcam은 None을 줌 -> 직전 화면 재사용
                return self.last
            return self._grab_mss()
        return self._grab_mss()


# ---------------- 키 읽기 ----------------
def is_down(vk):
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)


class Toggle:
    """키를 눌렀다 뗄 때 한 번만 True를 돌려주는 헬퍼 (F9/F10용)."""
    def __init__(self, vk):
        self.vk, self.prev = vk, False

    def pressed(self):
        now = is_down(self.vk)
        hit = now and not self.prev
        self.prev = now
        return hit


# ---------------- 키 입력 (SendInput, 스캔코드) ----------------
# pydirectinput 대신 직접 구현: 기본 0.1초 지연이 없고, NumLock 상태와 상관없이 방향키가 들어갑니다.
KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP, KEYEVENTF_SCANCODE = 0x1, 0x2, 0x8
SCAN = {VK_UP: 0x48, VK_DOWN: 0x50}


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class _U(ctypes.Union):
    _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _U)]


def _send(vk, up):
    flags = KEYEVENTF_SCANCODE | KEYEVENTF_EXTENDEDKEY | (KEYEVENTF_KEYUP if up else 0)
    inp = INPUT(type=1, u=_U(ki=KEYBDINPUT(0, SCAN[vk], flags, 0, 0)))
    ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))


def click(x, y):
    """화면 좌표 (x, y)를 마우스로 클릭하고 커서를 원래 위치로 되돌립니다."""
    u = ctypes.windll.user32
    old = wintypes.POINT()
    u.GetCursorPos(ctypes.byref(old))
    u.SetCursorPos(int(x), int(y))
    time.sleep(0.05)
    u.mouse_event(0x0002, 0, 0, 0, 0)  # LEFTDOWN
    time.sleep(0.05)
    u.mouse_event(0x0004, 0, 0, 0, 0)  # LEFTUP
    time.sleep(0.05)
    u.SetCursorPos(old.x, old.y)


def key_down(vk):
    _send(vk, False)


def key_up(vk):
    _send(vk, True)


def tap(vk, hold=0.03):
    key_down(vk)
    time.sleep(hold)
    key_up(vk)


# ---------------- 사람 키 입력 감지 (키보드 후킹) ----------------
class HumanKeys:
    """실제 키보드에서 누른 ↑/↓ 만 감지 (AI가 SendInput 으로 보낸 키는 제외).

    GetAsyncKeyState 는 AI가 보낸 키도 '눌림'으로 보여서 구분이 안 됨.
    저수준 키보드 후킹(WH_KEYBOARD_LL)은 프로그램이 보낸 키에 LLKHF_INJECTED 표시가 붙어서 구분 가능.
    키는 그대로 게임에 전달됩니다 (가로채지 않음).
    """
    WH_KEYBOARD_LL, LLKHF_INJECTED = 13, 0x10
    WM_KEYDOWN, WM_KEYUP, WM_SYSKEYDOWN, WM_SYSKEYUP, WM_QUIT = 0x100, 0x101, 0x104, 0x105, 0x12

    class KBDLLHOOKSTRUCT(ctypes.Structure):
        _fields_ = [("vkCode", wintypes.DWORD), ("scanCode", wintypes.DWORD), ("flags", wintypes.DWORD),
                    ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]

    def __init__(self):
        import threading
        self.lock = threading.Lock()
        self.down = {VK_UP: False, VK_DOWN: False}   # 지금 실제로 누르고 있는지
        self.seen = {VK_UP: False, VK_DOWN: False}   # 마지막 poll 이후 한 번이라도 눌렸는지
        self.thread_id = None
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self._ready.wait(2.0)

    def _run(self):
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        LRESULT = ctypes.c_ssize_t
        HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)
        user32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
        user32.SetWindowsHookExW.restype = ctypes.c_void_p
        user32.CallNextHookEx.argtypes = [ctypes.c_void_p, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
        user32.CallNextHookEx.restype = LRESULT
        kernel32.GetModuleHandleW.restype = wintypes.HMODULE

        def proc(n, wparam, lparam):
            if n == 0:
                kb = ctypes.cast(lparam, ctypes.POINTER(self.KBDLLHOOKSTRUCT)).contents
                if kb.vkCode in self.down and not (kb.flags & self.LLKHF_INJECTED):
                    with self.lock:
                        if wparam in (self.WM_KEYDOWN, self.WM_SYSKEYDOWN):
                            self.down[kb.vkCode] = True
                            self.seen[kb.vkCode] = True
                        elif wparam in (self.WM_KEYUP, self.WM_SYSKEYUP):
                            self.down[kb.vkCode] = False
            return user32.CallNextHookEx(None, n, wparam, lparam)

        self._proc = HOOKPROC(proc)   # 가비지 컬렉션 방지
        self.hook = user32.SetWindowsHookExW(self.WH_KEYBOARD_LL, self._proc, kernel32.GetModuleHandleW(None), 0)
        self.thread_id = kernel32.GetCurrentThreadId()
        self._ready.set()
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            pass
        user32.UnhookWindowsHookEx(ctypes.c_void_p(self.hook))

    def poll(self):
        """마지막 poll 이후 (↑ 눌림 여부, ↓ 눌림 여부) + 지금 누르는 중인 키 포함"""
        with self.lock:
            up = self.seen[VK_UP] or self.down[VK_UP]
            dn = self.seen[VK_DOWN] or self.down[VK_DOWN]
            self.seen = {VK_UP: False, VK_DOWN: False}
        return up, dn

    def is_down(self, vk):
        with self.lock:
            return self.down[vk]

    def stop(self):
        if self.thread_id:
            ctypes.windll.user32.PostThreadMessageW(self.thread_id, self.WM_QUIT, 0, 0)
