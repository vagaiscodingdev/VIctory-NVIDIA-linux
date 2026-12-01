#!/usr/bin/env python3
"""Sums up a run of tools/route.sh, from its first key press to its end:
frames a second (by the play log's 5 s lines), the longest the card took over
the layer's binds, and how many submissions waited for them.

    tools/route_stats.py local/route/<run> [local/route/<run> ...]
"""
import re
import sys
from statistics import mean


def times(folder):
    steps = open(f"{folder}/steps.txt").read().splitlines()
    first = next(l.split()[0] for l in steps if " keys " in l)
    last = next(l.split()[0] for l in steps if l.split()[1] == "end")
    return first, last


def summary(folder):
    start, end = times(folder)
    text = re.sub(r"\x1b\[[0-9;]*m", "", open(f"{folder}/play.log", errors="replace").read())
    fps = []
    for m in re.finditer(r"T(\d\d:\d\d:\d\d)\.\d+Z\s+INFO stats: frame fps=([\d.]+)", text):
        if start <= m.group(1) <= end:
            fps.append(float(m.group(2)))
    late, waited, submits, now = [], 0, 0, None
    prev = None
    for line in text.splitlines():
        m = re.search(r"memory at (\S+) UTC", line)
        if m:
            now = m.group(1)
            continue
        m = re.search(r"(\d+) of (\d+) submissions waited for binds not done.*binds done at most ([\d.]+) ms", line)
        if m and now:
            w, s = int(m.group(1)), int(m.group(2))
            if prev and start <= now <= end:
                waited += w - prev[0]
                submits += s - prev[1]
                late.append(float(m.group(3)))
            prev = (w, s)
    steps = open(f"{folder}/steps.txt").read()
    vram = [int(v) for v in re.findall(r"vram_mb=(\d+)", steps)]
    rss = [int(v) for v in re.findall(r"rss_mb=(\d+)", steps)]
    mem = f"; card memory in use {min(vram)}-{max(vram)} MB, resident {min(rss)}-{max(rss)} MB" if vram and rss else ""
    room = re.search(r"'no room' lines in the log: (\d+)", steps)
    mem += f"; 'no room' lines {room.group(1)}" if room else ""
    if not fps:
        return f"{folder}: no frame lines between {start} and {end}"
    return (f"{folder}: {start}-{end}, fps mean {mean(fps):.1f}, worst {min(fps):.1f}, "
            f"below 8: {sum(f < 8 for f in fps)} of {len(fps)}; binds done at most {max(late, default=0):.0f} ms after sending "
            f"(median of the 10 s maxima {sorted(late)[len(late) // 2] if late else 0:.0f}); "
            f"submissions that waited for binds {waited} of {submits}{mem}")


for folder in sys.argv[1:]:
    print(summary(folder.rstrip("/")))
