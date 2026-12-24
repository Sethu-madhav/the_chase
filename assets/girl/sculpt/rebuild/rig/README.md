# Skeleton and moves of the girl

`bash rebuild.sh <empty work folder>` makes `girl_rig_light.blend`, `girl_rig_full.blend` and the videos from `girl_painted_*.blend` (add `novideo` to skip the videos).

- Two changes to the sculpt come first (`reshape.py`): the extra finger on each hand is gone (thumb + four), and the neck is 22 mm shorter (second number of `reshape.py`). `girl_painted_*` still holds the shape before that. Head, hair and braids slide down with the neck; `hairbend.py` keeps the loose ends outside her body.
- 154 bones: body, fingers, eyes, skirt (16 strips x 4), hair, braids, fangs, bag, spear.
- Every move is an Action on the object `GirlRig`. Loops carry the custom properties `loop` (pictures in one round) and `step` (how far she gets in one round).
- Skirt, hair, braids, fangs and bag are worked out by `sim.py` and saved into each move.
- `Fit over legs` on the skirt keeps the cloth outside the legs, also in new poses. It uses the hidden object `LegShape`, and keeps the layers of the cloth in order so the dark inside never shows through.
- The CMU recordings have no collar bone motion and theirs slope up; `retarget.py` lets her shoulders hang relaxed there.
- Neck: the collar bones never pull on the neck skin (`rigdef.py`); `neck()` in `moves.py` shares the turn of the head evenly between neck and head joint, lets the head go along with the chest while she runs (`RUN` in `make.py`: `swing` = how much the head still works against the chest, `body` = how much the chest swings) and smooths jumps between pictures.
- Checks: `neckskin.py` (stretch of the neck skin, jumps), `verify.py` (rest pose, bones, pictures), `clip.py` (skirt and legs), `sheets.py` (order of the skirt's layers), `headgap.py` (head and hair against shoulder plate and body), `contacts.py` (spear and hands).

Recorded motion: Mixamo (Idle, Run, Run_LookBack, Skid_TurnAround) and the CMU Graphics Lab Motion Capture Database, mocap.cs.cmu.edu, created with funding from NSF EIA-0196217 (all others).
