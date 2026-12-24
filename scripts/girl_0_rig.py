"""Save the old girl's bones (names, parents, places) so girl_a_body.py can pose the new body to fit them.

blender -b assets/girl/girl.blend -P scripts/girl_0_rig.py -- <rig.npz>
"""
import sys

import bpy
import numpy as np

rig = bpy.data.objects["Girl_Rig"]
bones = [b for b in rig.data.bones if not b.name.startswith(("Skirt", "Hair"))]
np.savez(
    sys.argv[sys.argv.index("--") + 1],
    names=np.array([b.name for b in bones]),
    parents=np.array([b.parent.name if b.parent else "-" for b in bones]),
    heads=np.array([b.head_local[:] for b in bones]),
    mats=np.array([np.array(b.matrix_local) for b in bones]),
)
