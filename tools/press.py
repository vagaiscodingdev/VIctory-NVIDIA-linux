#!/usr/bin/env python3
"""Presses keys in the game's window, as a person at the keyboard would (X11, XTest).

    tools/press.py [--window VIctory] [--wait SECONDS] [--log FILE [--settle S]] KEY [KEY...]

KEY may also be down:KEY or up:KEY, to hold a key across sleep:SECONDS.

KEY is an X keysym name (Return, Escape, space, a, Down...), or `sleep:SECONDS`.
The window is found by its exact title and activated through the window manager
(wmctrl), then the window that had the keyboard gets it back;
--wait waits that long for it to appear. Exits 1 if it does not.
"""
import argparse
import ctypes
import re
import subprocess
import ctypes.util
import sys
import time

x11 = ctypes.CDLL(ctypes.util.find_library("X11") or "libX11.so.6")
xtst = ctypes.CDLL(ctypes.util.find_library("Xtst") or "libXtst.so.6")

Window = ctypes.c_ulong
x11.XOpenDisplay.restype = ctypes.c_void_p
x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
x11.XDefaultRootWindow.restype = Window
x11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
x11.XQueryTree.argtypes = [ctypes.c_void_p, Window, ctypes.POINTER(Window), ctypes.POINTER(Window),
                           ctypes.POINTER(ctypes.POINTER(Window)), ctypes.POINTER(ctypes.c_uint)]
x11.XFetchName.argtypes = [ctypes.c_void_p, Window, ctypes.POINTER(ctypes.c_char_p)]
x11.XFree.argtypes = [ctypes.c_void_p]
x11.XRaiseWindow.argtypes = [ctypes.c_void_p, Window]
x11.XSetInputFocus.argtypes = [ctypes.c_void_p, Window, ctypes.c_int, ctypes.c_ulong]
x11.XStringToKeysym.restype = ctypes.c_ulong
x11.XStringToKeysym.argtypes = [ctypes.c_char_p]
x11.XKeysymToKeycode.restype = ctypes.c_ubyte
x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
x11.XFlush.argtypes = [ctypes.c_void_p]
x11.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]
xtst.XTestFakeKeyEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]


def find(display, root, title):
    """The first window under `root` whose name is `title`, depth first."""
    stack = [root]
    while stack:
        w = stack.pop()
        name = ctypes.c_char_p()
        if x11.XFetchName(display, w, ctypes.byref(name)) and name.value:
            found = name.value.decode(errors="replace") == title
            x11.XFree(name)
            if found:
                return w
        root_ret, parent = Window(), Window()
        children = ctypes.POINTER(Window)()
        count = ctypes.c_uint()
        if x11.XQueryTree(display, w, ctypes.byref(root_ret), ctypes.byref(parent),
                          ctypes.byref(children), ctypes.byref(count)):
            stack.extend(children[i] for i in range(count.value))
            if children:
                x11.XFree(children)
    return None


def menu_state(log):
    """The last `input context changed menu=...` the game logged: True, False or None."""
    try:
        with open(log, "rb") as f:
            text = re.sub(r"\x1b\[[0-9;]*m", "", f.read().decode(errors="replace"))  # the log's colours
            lines = [l for l in text.splitlines() if "input context changed" in l]
    except OSError:
        return None, 0
    if not lines:
        return None, 0
    return "menu=true" in lines[-1], len(lines)


def at_menu(a):
    """--log: waits for the game's menu to stay open `--settle` seconds, presses,
    and presses again (at most 3 times) while it does not close."""
    end = time.monotonic() + a.wait
    since, seen = None, 0
    while time.monotonic() < end:
        state, n = menu_state(a.log)
        if n != seen:
            seen, since = n, time.monotonic()
        if state and since is not None and time.monotonic() - since >= a.settle:
            for _ in range(3):
                press(a)
                closed = time.monotonic() + 5
                while time.monotonic() < closed:
                    time.sleep(0.5)
                    state, n = menu_state(a.log)
                    if state is False:
                        return
            return
        time.sleep(0.5)
    sys.exit("the game's menu never stayed open")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--window", default="VIctory")
    p.add_argument("--wait", type=float, default=0)
    p.add_argument("--log", help="the game's log: press when its menu has stayed open --settle seconds")
    p.add_argument("--settle", type=float, default=3)
    p.add_argument("keys", nargs="+")
    a = p.parse_args()
    if a.log:
        at_menu(a)
    else:
        press(a)


def press(a):
    display = x11.XOpenDisplay(None)
    if not display:
        sys.exit("no X display")
    root = x11.XDefaultRootWindow(display)
    end = time.monotonic() + a.wait
    while (w := find(display, root, a.window)) is None:
        if time.monotonic() >= end:
            sys.exit(f"no window named {a.window!r}")
        time.sleep(0.5)
    # Asked of the window manager (_NET_ACTIVE_WINDOW): Cinnamon and others
    # refuse a focus set behind their back. The window that had it gets it back.
    before = subprocess.run(["xprop", "-root", "_NET_ACTIVE_WINDOW"], capture_output=True, text=True).stdout
    before = before.rsplit(" ", 1)[-1].strip() if "0x" in before else None
    subprocess.run(["wmctrl", "-i", "-a", hex(w)], check=False)
    x11.XRaiseWindow(display, w)
    x11.XSync(display, 0)
    time.sleep(0.4)
    for key in a.keys:
        if key.startswith("sleep:"):
            time.sleep(float(key[6:]))
            continue
        # down:KEY / up:KEY hold a key and let it go (with sleep: between)
        state = None
        for prefix, pressed in (("down:", 1), ("up:", 0)):
            if key.startswith(prefix):
                key, state = key[len(prefix):], pressed
        code = x11.XKeysymToKeycode(display, x11.XStringToKeysym(key.encode()))
        if not code:
            sys.exit(f"no key {key!r}")
        if state is not None:
            xtst.XTestFakeKeyEvent(display, code, state, 0)
            x11.XFlush(display)
            continue
        xtst.XTestFakeKeyEvent(display, code, 1, 0)
        x11.XFlush(display)
        time.sleep(0.08)
        xtst.XTestFakeKeyEvent(display, code, 0, 0)
        x11.XFlush(display)
        time.sleep(0.15)
    x11.XSync(display, 0)
    if before and int(before, 16) not in (0, w):
        time.sleep(0.2)
        subprocess.run(["wmctrl", "-i", "-a", before], check=False)


if __name__ == "__main__":
    main()
