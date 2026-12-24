"""The girl for one style picture: new face, pose, settled hair.  blender -b assets/girl/girl_v2.blend --python scripts/arc/pose.py -- <out.blend> [preview.png]"""
import bpy,sys,os,math,numpy as np
from mathutils import Matrix,Vector
H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H,os.path.dirname(H)]; import face; from actor import *; import clip1_moves as M; from girl_sim import simulate
a_=sys.argv[sys.argv.index('--')+1:]; D=bpy.data; sc=bpy.context.scene; arm=D.objects['Girl_Rig']; face.apply(.72)
CAM=dict(place=(24,-205,116),look=(14,-14,121.),lens=80)             # the picture's camera; she stands at 0,0
a=Actor(arm); arm.animation_data_clear(); arm.location=(0,0,0)
for pb in arm.pose.bones: pb.matrix_basis=Matrix.Identity(4)
bpy.context.view_layer.update(); W=np.linalg.inv(np.array(arm.matrix_world)); a.slot=W@np.array(D.objects['Lily_Hair'].matrix_world); a.slot[:3,:3]/=np.linalg.norm(a.slot[:3,0])
ly=D.objects['Girl_Lily']; ly.parent=None; ly.matrix_parent_inverse=Matrix.Identity(4); [setattr(c,'influence',0.) for c in ly.constraints]; ly.rotation_mode='QUATERNION'; ly.hide_render=ly.hide_viewport=False
a.shot('ARC'); [setattr(c,'influence',1. if c.name=='OnBack' else 0.) for c in D.objects['Girl_Spear'].constraints]
N=26
for f in range(1,N+1):
    t=(f-1)/24.; k=K(t,(0,0),(.45,1)); a.root((0,0,0),-14); a.torso((2,-6,0),(5,-6,2),(8,4*k,3),(2,2*k,0),lsh=(9,10),rsh=(7,-4))
    a.leg('L',A(-0,0,0)-M.right(-14)*12+M.front(-14)*16,-4,0,.3); a.leg('R',M.right(-14)*13-M.front(-14)*10,-40,12,.3)
    a.arm_('R',(-27,104,4),(-.75,-.2,-.8),'chest',(-.12,-1,.30),(.35,.1,1),curl=26,spread=4)
    M.to_tip(a,'L',a.place((10.5,148.,33.),'chest'),(1,-.75,-.10),'body',(-.62,.55,.52),(-.42,.86,-.05),curl=16,pinch=1.)
    M_=M.b2m(a,lily_in(a.tip('L'),(-.18,.95,.16),20),1.22); a.head(A(-62,-140,121),(3,0,-6*k),w=1.,eyes=A(60,-150,118)); a.face(Frown=.38,Brows=-.05,Open=.12,Blink=.06); a.key(f)
print('HEAD',a.b2w(a.b.p[P+'Head']).round(1),'TIP',a.b2w(a.tip('L')).round(1),'LILY',M_[:3,3].round(1))
a.finish(); arm.animation_data.action=a.act
for o in D.objects:
    ac=D.actions.get(f'ARC|{o.name}')
    if ac: ad=o.data.shape_keys.animation_data_create(); ad.action=ac; ad.action_slot=ac.slots[0]
simulate(1,N,arm,pre=34,sub=6,wind=(70,-30,6)); ly.matrix_world=Matrix(M_.tolist()); ks=ly.data.shape_keys.key_blocks; ks['InPond'].value=0.; ks['Tucked'].value=0.; ks['Cup'].value=.25
cam=D.objects.new('ArcCam',D.cameras.new('ArcCam')); sc.collection.objects.link(cam); sc.camera=cam; c,g=Vector(CAM['place']),Vector(CAM['look']); cam.location=c; cam.rotation_euler=(g-c).to_track_quat('-Z','Y').to_euler(); cam.data.lens=CAM['lens']; cam.data.clip_end=9000; cam.data.clip_start=1.
r=sc.render; r.resolution_x,r.resolution_y=1920,1080; r.resolution_percentage=100; sc.frame_set(N); bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a_[0]),compress=True); print('saved')
if len(a_)>1:
    r.engine='BLENDER_EEVEE'; sc.eevee.taa_render_samples=16; sc.view_settings.view_transform='Standard'; r.resolution_percentage=50; w=D.worlds.new('W'); sc.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(.03,.06,.075,1)
    def sun(e,c,rot,an=.05): l=D.lights.new('K','SUN'); l.energy=e; l.color=c; l.angle=an; L=D.objects.new('K',l); sc.collection.objects.link(L); L.rotation_euler=[math.radians(q) for q in rot]
    sun(3.2,(1,.86,.66),(58,0,-68)); sun(3.,(.6,.9,1),(-62,0,20)); r.filepath=os.path.abspath(a_[1]); bpy.ops.render.render(write_still=True)
