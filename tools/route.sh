#!/bin/bash
# A fixed short playthrough of the prologue, for measuring runs against each
# other: the same input at the same moments every time. Starts the game
# (run.sh play, the account picker passed), waits for the world to run, then
# presses keys in its window (tools/press.py, X11: the window gets the
# keyboard for a moment each time) and takes screenshots. Every step is logged
# with the time; the frame and memory lines are in the play log.
#
#   tools/route.sh [VAR=value...]      (settings as for run.sh play)
#
# OUT=<folder> keeps the screenshots and the step log (default
# local/route/<time>). The game is closed through its window at the end
# (so the driver keeps its caches), and killed if it does not go.
set -u
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
out=${OUT:-$root/local/route/$(date +%Y%m%d-%H%M%S)}
mkdir -p "$out"
# One run at a time (two games at once hung the machine in NVIDIA's driver).
exec 9>"$root/local/route.lock"
if ! flock -n 9; then echo "another tools/route.sh is running" >&2; exit 1; fi
steps=$out/steps.txt
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a "$steps"; }

game() { ps -eo args | grep -q '[r]elease/victory.exe run\|[d]iag/victory.exe run'; }
window() { wmctrl -l | awk '$4=="VIctory" && NF==4 {print $1; exit}'; }
stats() { sed 's/\x1b\[[0-9;]*m//g' "$log" | grep "stats: frame" | tail -1; }
shot() {
  local id x y w h sw sh prev
  id=$(window); [ -z "$id" ] && return
  eval "$(xwininfo -id "$id" | awk '/Absolute upper-left X/{print "x="$4} /Absolute upper-left Y/{print "y="$4} /Width/{print "w="$2} /Height/{print "h="$2}')"
  read -r sw sh <<<"$(xdpyinfo | awk '/dimensions/{split($2,a,"x"); print a[1], a[2]}')"
  (( x + w > sw )) && w=$((sw - x)); (( y + h > sh )) && h=$((sh - y))
  prev=$(xprop -root _NET_ACTIVE_WINDOW | awk '{print $NF}')
  wmctrl -i -a "$id"; sleep 0.4
  ffmpeg -loglevel error -y -f x11grab -video_size "${w}x${h}" -i ":0.0+$x,$y" -frames:v 1 -vf scale=1280:-1 "$out/$1.png"
  [ -n "$prev" ] && [ "$prev" != 0x0 ] && wmctrl -i -a "$prev"
  say "shot $1: $(stats | grep -oE 'fps=[0-9.]+|gpu_wait_ms=[0-9.]+' | tr '\n' ' ')$(memory)"
}
# the card's memory in use (nvidia-smi) and the game's resident memory
memory() {
  local vram rss pid
  vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
  pid=$(ps -eo pid,rss,comm --sort=-rss | awk '$3=="main"{print $1; exit}')
  rss=$(awk '/^VmRSS/{print int($2/1024)}' "/proc/$pid/status" 2>/dev/null)
  echo " vram_mb=$vram rss_mb=$rss"
}
press() { say "keys $*"; python3 "$root/tools/press.py" "$@" || say "keys not pressed"; }
wait_for() { # seconds, then the condition
  local until=$(( $(date +%s) + $1 )); shift
  while ! "$@"; do (( $(date +%s) > until )) && return 1; game || return 1; sleep 3; done
}
in_world() { stats | grep -qE 'draws=[3-9][0-9]{3}'; }
smooth() { stats | grep -qE 'fps=(1[0-9]|[2-9][0-9])\.'; }
pause() { local until=$(( $(date +%s) + $1 )); while (( $(date +%s) < until )) && game; do sleep 3; done; }

# Memory the last run held comes back within a minute or two; run.sh gives
# the game what is available less 8 GB, so a start with less is a smaller game.
waited=0
until [ "$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)" -gt 25000 ] || (( waited >= 180 )); do sleep 5; waited=$((waited + 5)); done
# A run killed before it (out of memory) has left NVIDIA's driver with the
# card's memory and its processor window in use, and the next start then hung
# the whole machine in the driver (BAR1 "out of memory", "Failed to map VA
# range"): no start with more than 2 GB of the card in use.
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
if [ -n "$used" ] && [ "$used" -gt 2048 ]; then
  say "not started: $used MB of the card in use before the start (a run before this one did not let go of it; restart the machine)"
  exit 1
fi
(AUTO_ENTER=1 nohup "$root/run.sh" play "$@" >/dev/null 2>&1 &)
sleep 8
log=$(ls -t "$HOME/.local/share/victory-xmem/run"/play-*.log | head -1)
say "log $log; settings: $*; available at start $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MB"

wait_for 5400 in_world || { say "no world"; exit 1; }
say "world"
wait_for 600 smooth; pause 20
shot 01-window
# The window scene waits for the player: stepping back starts the dormitory
# cutscene, which walks the player character to the cell corridor (~3.5 minutes).
press down:s sleep:3 up:s
for n in 02 03 04 05 06 07 08; do pause 30; shot "$n-cutscene"; done

say "end"
say "texture 'no room' lines in the log: $(sed 's/\x1b\[[0-9;]*m//g' "$log" | grep -c 'no room')"
id=$(window); [ -n "$id" ] && wmctrl -i -c "$id"
wait_for 60 bash -c '! ps -eo args | grep -q "[r]elease/victory.exe run\|[d]iag/victory.exe run"' ||
  { say "still running: killed"; ps -eo pid,args | grep -E '[v]ictory.exe run' | awk '{print $1}' | xargs -r kill; }
cp "$log" "$out/play.log"
say "done: $out"
