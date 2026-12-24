# The Last Lily

A short painterly chase film, made in Blender with Python scripts: a girl with a spear, a lily pond and a tiger.

- `scripts/` builds everything
- `assets/` finished characters and source files
- `renders/` test pictures and videos

## Rebuilding the scenes

Some files are over GitHub's 100 MB limit, so they are attached to the [scene-files release](../../releases/tag/scene-files). Download them into the folders named there, or build them again. Each scene script takes the previous file and writes the next one:

`swamp_1` → `pond_1` → `bush_1` → `vines_1` → `trees_1` → `log_1` → `fixes_1` → `farbank_1`

The first lines of each script show how to run it. `build_tiger.sh` rebuilds the tiger and `girl_2_build.py` the girl. Needs Blender 5.3, ffmpeg, and Python with numpy, scipy, opencv and pillow for the paint look.

## The painting shot

A second tiger scene that follows the reference painting closely: its own misty swamp, the painting's camera, and a tiger that stalks. It does not touch the other scenes.

- `renders/stalk_set/` the finished still, the clip, and the still next to the painting
- `scripts/build_stalk.sh` builds all of it and renders the still or the 5-second clip. It shows how to run every step
- `tiger_form.py`, `tiger_coat.py`: body shape, coat and fur. The stripes are read off the painting through the painting's own camera
- `tiger_pose.py`, `tiger_stalk.py`: the pose and the `Stalk` action (24 fps, frames 0-119; frame 55 is the painting)
- `stage_1_build.py`, `stage_2_shot.py`, `stalk_paint.py`: the swamp, the shot (wind, water, girl) and the brush finish

## The girl

- `assets/girl/sculpt/` the newest girl: `girl_rig_light.blend` has the skeleton and 13 moves (idle, walk, run, turns, leap, duck, sneak and more). The `full` version, for close-ups, is in the scene-files release, together with `girl_painted_full`
- `renders/girl_moves/` a video of every move
- `assets/girl/sculpt/rebuild/rig/README.md` how the skeleton and moves are made
- `assets/girl/girl_v2.blend` and `girl.blend` the earlier girls, used by the film scenes so far

## Clips so far

- `renders/previz/` a blocky version of the whole film, clips 1 to 7
- `renders/film/` clip 1 in a first version, `renders/style/` later tests of the look

## Credits

These parts are not my own work, and their owners' terms apply:

- The girl's base model and her moves come from [Mixamo](https://www.mixamo.com) (Adobe)
- The newest girl was sculpted from a design board with [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) (Microsoft). Most of her moves use data from the CMU Graphics Lab Motion Capture Database, mocap.cs.cmu.edu, created with funding from NSF EIA-0196217
- `girl_v2` uses the MakeHuman base body (CC0), and the film head uses the Blender Studio Human Base Meshes (CC0)
- The tiger is based on a downloaded 3D model whose author and licence are not known
- `assets/reference/reference.png` is a painting signed "W.M". It inspired the film, and the tiger's face markings come from it
