#!/bin/zsh
# Rebuild the furred tiger: build_tiger.sh <workdir> <python with numpy/opencv/scipy>
set -e; cd "${0:h}/.."; G=models/tiger-v1/source/scene.glb; B=(blender -b --factory-startup --python-exit-code 1)
[[ -f $1/tiger.npz && -z $REDUMP ]] || $B --python scripts/tiger_1_dump.py -- $PWD/$G $1
$2 -W ignore scripts/tiger_2_paint.py $1 "models/tiger-v1/textures/Tiger_Default (Base Color) image_0.png" $PWD/assets/tiger/tiger_painted.png
$B --python scripts/tiger_3_build.py -- $PWD/$G $1 $PWD/assets/tiger/tiger_painted.png $PWD/assets/tiger/tiger.blend
