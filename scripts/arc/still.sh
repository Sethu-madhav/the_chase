#!/bin/zsh
# The whole style picture from the models:  scripts/arc/still.sh <work folder> <python with numpy, scipy, opencv> <out.png> [mean brightness] [red/blue ratio]
# About 3 minutes on the Mac mini, 1.7 of them for the swamp (only needed again when the camera or the set changes; delete e2.npz to redo it).
set -e; cd "$(dirname "$0")/../.."; W=$1; PY=$2; OUT=$3; B=/Applications/Blender.app/Contents/MacOS/Blender; PL=(101 -221 0 0); mkdir -p "$W"
$B -b assets/girl/girl_v2.blend --python scripts/arc/pose.py -- "$W/arc.blend" </dev/null
[ -f "$W/e2.npz" ] || $B -b assets/environment/environment.blend --python scripts/arc/setpass.py -- "$W/arc.blend" "$W/e2.npz" 1920 48 $PL </dev/null
$B -b "$W/arc.blend" --python scripts/arc/passes.py -- "$W/g2.npz" 3840 24 "$W/cut.blend" </dev/null &
$B -b assets/tiger/tiger.blend --python scripts/arc/tigerpass.py -- "$W/arc.blend" "$W/t2.npz" 1920 48 $PL .835 .50 575 -12 </dev/null & wait
"$PY" -W ignore scripts/arc/strokes.py "$W/g2.npz" "$W/e2.npz" "$W/t2.npz" "$W/s.npz"
for p in drawn lines; do $B -b "$W/cut.blend" --python scripts/arc/ink.py -- "$W/s.npz" $PL "$W" 1920 $p </dev/null & done; wait
"$PY" -W ignore scripts/arc/still.py "$W/g2.npz" "$W/e2.npz" "$W/t2.npz" "$OUT" "$W" ${4:-.3380} ${5:-1.0968}
