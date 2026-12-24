#!/bin/zsh
# The painting's tiger, stalking: build_stalk.sh <workdir> <python with numpy/opencv/scipy> <blender command> [frames|still]
#   <blender command>: "blender -b --factory-startup --python-exit-code 1 --python", or a python with bpy
# Makes the stage, the tiger and frames in <workdir>; needs <workdir>/tiger.npz (build_tiger.sh writes it).
set -e; cd "${0:h}/.."; R=$PWD; W=${1:a}; PY=$2; B=(${=3}); K=${4:-still}; mkdir -p $W/frames $W/painted
$PY -W ignore scripts/stage_0_water.py $W/water.npz
$PY -W ignore scripts/tiger_coat.py $W "models/tiger-v1/textures/Tiger_Default (Base Color) image_0.png" $W/coat.png 2048 500000
$B scripts/tiger_6_stalk.py -- $R/assets/tiger/tiger.blend $W $W/coat.png $W/tiger_stalk.blend
$B scripts/stage_1_build.py -- $W/water.npz $W/stage.blend
SHOT=($B scripts/stage_2_shot.py -- $W/stage.blend $W/tiger_stalk.blend $R/assets/girl/girl.blend)
if [[ $K == still ]]; then NOISE=.006 $SHOT $W/still.png 384 2 - 55 55; $PY scripts/stalk_paint.py $W/painted $W/still.png
else J=${JOBS:-1}; n=$(( (120+J-1)/J )); rm -f $W/frames/*.png(N)      # JOBS=3 renders three stretches of the clip side by side (about 4 GB of GPU memory each)
  for ((i=0;i<J;i++)); do a=$((i*n)); b=$((a+n-1)); NOISE=${NOISE:-.006} $SHOT $W/frames/ ${SAMPLES:-224} 1.26 - $a $((b>119?119:b)) & done; wait
  F=($W/frames/*.png(N)); [[ $#F == 120 ]] || { echo "only $#F of 120 frames"; exit 1 }
  $PY scripts/stalk_paint.py $W/painted $W/frames/*.png
  ffmpeg -y -framerate 24 -i $W/painted/%04d.png -vf crop=1080:1490 -c:v libx264 -crf 15 -preset slow -pix_fmt yuv420p -movflags +faststart $W/stalk.mp4; fi
