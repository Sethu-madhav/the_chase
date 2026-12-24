"""The cameras of clip 1 in the wide 2.39:1 frame: same places as clip1_moves.py, a little wider and re-aimed so that nothing important is cut.  (lens x, look higher by cm, camera higher by cm)"""
import numpy as np
W,H=1920,804
FRAME=dict(s11=(.84,-3,0),s12=(.86,2,0),s13=(.74,0,2),s14=(.98,2,0),s15=(.80,3,0),s16=(.84,17,6))
def aim(cam,shot,t):
    import clip1_moves as M; from mathutils import Vector
    c,g,l=M.CAM[shot](t); z,dg,dc=FRAME[shot]; c=np.array(c,float)+[0,0,dc]; g=np.array(g,float)+[0,0,dg]; cam.location=c; cam.rotation_mode='XYZ'; cam.rotation_euler=Vector(g-c).to_track_quat('-Z','Y').to_euler(); cam.data.lens=l*z; cam.data.shift_x=cam.data.shift_y=0
