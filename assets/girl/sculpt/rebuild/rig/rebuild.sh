#!/bin/bash
# painted model -> four fingers + thumb, shorter neck -> skeleton, skin weights, physics, 13 moves, videos.   bash rebuild.sh <empty work folder>
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"; SC="$(cd "$HERE/../.." && pwd)"; REPO="$(cd "$SC/../../.." && pwd)"; W="$1"; [ -n "$W" ] || { echo "give a work folder"; exit 1; }
mkdir -p "$W"; cp -R "$HERE/rig" "$HERE/cmu" "$HERE"/*.sh "$W/"; cd "$W"; mkdir -p rig/moves_out rig/final; cp rig/lab.npz rig/lab0.npz
b() { blender -b "$@" 2>&1 | { grep -E 'ROW|^V |DONE|Error|line' || true; }; }
# the two changes to the sculpt: extra finger off, neck 22 mm shorter (second number)
for v in light full; do b "$SC/girl_painted_$v.blend" -P rig/shape_dump.py -- $v; done
bash py.sh rig/reshape.py . 22; bash py.sh rig/hairbend.py .
for v in full light; do b "$SC/girl_painted_$v.blend" -P rig/shape_apply.py -- $v girl_new_$v.blend; b -P rig/dump.py -- girl_new_$v.blend; [ $v = light ] || mv rig/light.npz rig/full.npz; done
PYTHONPATH=rig bash py.sh rig/skel.py                       # where every joint sits
b -P rig/heat.py -- .004                                    # skin weights on a simple copy
bash py.sh rig/rigdef.py light full                         # carried over to the real model, cloth/hair/bag bones added
for v in light full; do b girl_new_$v.blend -P rig/build.py -- $v "$PWD/rig/rig_$v.blend"; b rig/rig_$v.blend -P rig/fit.py -- $v "$PWD/rig/rigfit_$v.blend"; done
b -P rig/fbxdump.py -- "$REPO"                              # Mixamo recordings already in assets/girl
bash pn.sh rig/make.py                                      # all moves (or names behind it)
for v in light full; do b rig/rigfit_$v.blend -P rig/bake.py -- "$PWD/rig/final/girl_rig_$v.blend"; b rig/final/girl_rig_$v.blend -P rig/verify.py -- $v; done
[ "$2" = novideo ] && exit 0
b rig/final/girl_rig_light.blend -P rig/video.py -- "$PWD/rig/frames" Idle Walk Run Run_TurnLeft Run_TurnRight Run_LookBack Skid_TurnAround Run_Leap Run_Duck Run_Stop Sneak Sneak_Sideways Look_Around
bash pn.sh rig/movie.py rig/frames rig/videos
