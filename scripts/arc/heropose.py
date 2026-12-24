"""The girl for the big portrait: she has the lily in her headband and looks out over the swamp.  blender -b assets/girl/girl_v2.blend --python scripts/arc/heropose.py -- <out.blend> <plain|portrait>"""
import bpy,sys,os,math,numpy as np
from mathutils import Matrix,Vector
H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H,os.path.dirname(H)]; import face; from actor import *; import clip1_moves as M; from girl_sim import simulate
a_=sys.argv[sys.argv.index('--')+1:]; D=bpy.data; sc=bpy.context.scene; arm=D.objects['Girl_Rig']; face.apply(.72,portrait=1. if a_[1]=='portrait' else 0.); face.eyes(1.17,1.0)
AZ=57.; CAM=dict(lens=85.)
a=Actor(arm); arm.animation_data_clear(); arm.location=(0,0,0)
for pb in arm.pose.bones: pb.matrix_basis=Matrix.Identity(4)
bpy.context.view_layer.update(); W=np.linalg.inv(np.array(arm.matrix_world)); a.slot=W@np.array(D.objects['Lily_Hair'].matrix_world); a.slot[:3,:3]/=np.linalg.norm(a.slot[:3,0])
ly=D.objects['Girl_Lily']; ly.parent=None; ly.matrix_parent_inverse=Matrix.Identity(4); [setattr(c,'influence',0.) for c in ly.constraints]; ly.rotation_mode='QUATERNION'; ly.hide_render=ly.hide_viewport=False
a.shot('ARC'); [setattr(c,'influence',1. if c.name=='OnBack' else 0.) for c in D.objects['Girl_Spear'].constraints]
N=26
for f in range(1,N+1):
    t=(f-1)/24.; k=K(t,(0,0),(.45,1)); a.root((0,0,0),16); a.torso((0,-3,0),(2,8,0),(3,8*k,2),(1,6*k,0),lsh=(1,2),rsh=(1,2))
    a.leg('L',M.right(16)*-12+M.front(16)*8,20,0,.3); a.leg('R',M.right(16)*13-M.front(16)*6,0,6,.3)
    a.arm_('L',(33,92,4),(.75,-.2,-.8),'chest',(.12,-1,.20),(-.35,.1,1),curl=22,spread=4); a.arm_('R',(-33,92,4),(-.75,-.2,-.8),'chest',(-.12,-1,.20),(.35,.1,1),curl=22,spread=4)
    a.head(A(-26,-300,146),(1,0,-3*k),w=1.,eyes=A(60,-300,140)); a.face(Brows=.0,Frown=.26,Open=.035,Smile=.16,Blink=.07); a.key(f)
hs=M.b2m(a,M.hair_slot(a),1.0); M_=hs; print('HEAD',a.b2w(a.b.p[P+'Head']).round(1),'eyes',a.b2w((a.b.p[P+'Leye']+a.b.p[P+'Reye'])/2).round(1)); EY=a.b2w((a.b.p[P+'Leye']+a.b.p[P+'Reye'])/2)
a.finish(); arm.animation_data.action=a.act
for o in D.objects:
    ac=D.actions.get(f'ARC|{o.name}')
    if ac: ad=o.data.shape_keys.animation_data_create(); ad.action=ac; ad.action_slot=ac.slots[0]
simulate(1,N,arm,pre=34,sub=6,wind=(70,-30,6)); ly.matrix_world=Matrix(M_.tolist()); ks=ly.data.shape_keys.key_blocks; ks['InPond'].value=0.; ks['Tucked'].value=1.; ks['Cup'].value=.15
az=math.radians(AZ); d=Vector((math.sin(az),-math.cos(az),-.045)).normalized(); up=Vector((0,0,1))
def camera(n,d,dist,lens,look):
    c=D.objects.new(n,D.cameras.new(n)); sc.collection.objects.link(c); c.location=look+d*dist; c.rotation_euler=(-d).to_track_quat('-Z','Y').to_euler(); c.data.lens=lens; c.data.clip_end=9000; c.data.clip_start=1.; return c
E_=Vector(EY.tolist()); rt=Vector((math.cos(az),math.sin(az),0)); cam=camera('ArcCam',d,176,85.,E_+rt*-1.2+Vector((0,0,-2.6))); sc.camera=cam
f_=Vector((math.sin(math.radians(5)),-1,0)).normalized(); camera('Front',f_,150,85.,E_+Vector((0,0,-1))); camera('Side',Vector((1,.05,0)).normalized(),150,85.,E_+Vector((0,6,-1))); camera('Quarter',d,95,85.,E_+rt*2+Vector((0,0,-1.5)))
hr=D.objects['Girl_Hair']; dg=bpy.context.evaluated_depsgraph_get(); e=hr.evaluated_get(dg); me=e.to_mesh(); v=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get('co',v); v=v.reshape(-1,3)@np.array(e.matrix_world)[:3,:3].T+np.array(e.matrix_world)[:3,3]; print('HAIR',v.min(0).round(1),v.max(0).round(1))
r=sc.render; r.resolution_x,r.resolution_y=1920,804; r.resolution_percentage=100; sc.frame_set(N); bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a_[0]),compress=True); print('saved')
