#!/usr/bin/env bash
# Start the virtual screen Chrome draws on, then run the command.
set -euo pipefail

n="${DISPLAY#:}"
# A restart keeps /tmp, and a lock left there makes Xvfb think the screen is already in use.
rm -f "/tmp/.X${n}-lock" "/tmp/.X11-unix/X${n}"
Xvfb "$DISPLAY" -screen 0 1280x900x24 -nolisten tcp >/dev/null 2>&1 &
xvfb=$!
for _ in $(seq 50); do
  kill -0 "$xvfb" 2>/dev/null || { echo "The virtual screen did not start." >&2; exit 1; }
  [ -e "/tmp/.X11-unix/X${n}" ] && break
  sleep 0.1
done

exec "$@"
