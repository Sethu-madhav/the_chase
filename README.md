# The Last Lily

A short painterly chase film, made in Blender with Python scripts: a girl with a spear, a lily pond and a tiger.

- `scripts/` builds everything
- `assets/` finished characters and source files
- `renders/` test pictures and videos

## Rebuilding the scenes

Three scene files are over GitHub's 100 MB limit, so they are attached to the [scene-files release](../../releases/tag/scene-files). Download them into the folders named there, or build them again. Each script takes the previous file and writes the next one:

`swamp_1` → `pond_1` → `bush_1` → `vines_1` → `trees_1` → `log_1` → `fixes_1` → `farbank_1`

The first lines of each script show how to run it. `build_tiger.sh` rebuilds the tiger and `girl_2_build.py` the girl. Needs Blender 5.3, ffmpeg, and Python with numpy, scipy, opencv and pillow for the paint look.

## Credits

These parts are not my own work, and their owners' terms apply:

- The girl's base model and her moves come from [Mixamo](https://www.mixamo.com) (Adobe)
- The tiger is based on a downloaded 3D model whose author and licence are not known
- `assets/reference/reference.png` is a painting signed "W.M". It inspired the film, and the tiger's face markings come from it
