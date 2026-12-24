"""blender -b environment.blend --python life_2_show.py -- <outdir> <samples> <size %> still|film name[:frames] ...   test pictures and the show film"""
import bpy,sys,os,math,numpy as np
from mathutils import Vector as V
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from life import *; from splash import splash,drip
a=sys.argv[sys.argv.index('--')+1:]; out,sp,pc,mode=a[0],int(a[1]),int(a[2]),a[3]; sc=bpy.context.scene; cam=bpy.data.objects['Cam']; sc.camera=cam; sc.render.engine='BLENDER_EEVEE'; sc.eevee.taa_render_samples=sp; sc.view_settings.view_transform='Standard'; sc.render.resolution_x,sc.render.resolution_y,sc.render.resolution_percentage=1280,720,pc; sc.eevee.use_raytracing=True; sc.eevee.ray_tracing_options.resolution_scale='2'; sc.eevee.shadow_pool_size='1024'; sc.render.use_persistent_data=True
def look(c,t,l,f=0): c,t=V(c),V(t); cam.location=c; cam.rotation_euler=(t-c).to_track_quat('-Z','Y').to_euler(); cam.data.lens=l; cam.data.clip_start=1.; cam.data.dof.use_dof=f>0; cam.data.dof.focus_distance=(t-c).length; cam.data.dof.aperture_fstop=f or 2.8
PAD=V((-88,-385,1.6))                                     # StepPad_2
def frog():                                               # she sits, croaks, turns, dives in; the dragonfly passes
    f=Frog(PAD,-2.0,1.25); f.sit(1,70,croak=(14,30)); L=f.jump(71,(-122,-440,0),water=True); splash(L,(-122,-440),'frog',(-.35,-.55)); d=Dragonfly(1.); d.fly([(1,(-150,-330,40)),(34,(-104,-398,24)),(62,(-100,-392,22)),(78,(-20,-330,46)),(130,(40,-250,60))]); return L
def cam_frog(i): t,k=float(ss(1,64,i)),float(ss(58,84,i)); look(V((-104,-432,15)).lerp(V((-98,-434,14)),t).lerp(V((-34,-462,26)),k),V((-88,-386,5)).lerp(V((-108,-414,8)),k),58-20*k,.05+.10*k)
def dragon():
    B=V((-242,-393,14.3)); d=Dragonfly(1.,1); d.fly([(1,(-150,-300,60)),(30,(-215,-380,30)),(52,B+V((0,0,.3))),(100,B+V((0,0,.3))),(120,(-262,-430,40))],perch=[(53,92)]); d=Dragonfly(.95,0); d.fly([(1,(-300,-340,50)),(22,(-250,-374,22)),(58,(-222,-376,24)),(86,(-256,-378,19)),(120,(-180,-300,60))])
def cam_dragon(i): t=float(ss(0,120,i)); look(V((-283,-424,49)).lerp(V((-275,-432,45)),t),(-240,-390,16),60,.09)
def sizes():                                              # the four splashes, one after the other, on open water
    drip(5,(-306,-690),26)
    for f,x,k,d in ((24,-270,'frog',(.4,0)),(44,-210,'step',(.8,0)),(72,-60,'tiger',(.8,.1))): splash(f,(x,-690),k,d)
def cam_sizes(i): t=float(ss(40,82,i)); look(V((-290,-810,36)).lerp(V((-180,-1180,92)),t),V((-275,-690,5)).lerp(V((-70,-690,52)),t),40,0)
def step(): splash(5,(-210,-690),'step',(.45,.1),slow=3.)                              # her foot, three times slower, close up
def cam_step(i): look((-228,-800,19),(-206,-690,11),52,.12)
def drop(): drip(20,(-206,-690),16,slow=8.)                                              # one drop off a leaf, eight times slower
def cam_drop(i): look((-208,-709,5.4),(-206,-690,1.1),62,.16)
def seeds(): pollen((-120,-330,28),(10,-215,78),260,seed=9,size=(.05,.13),fluff=46,name='Seeds')     # drifting seeds, against the light
def cam_seeds(i): look((-10,-352,50),(-78,-268,60),62,.10)
def hover(): d=Dragonfly(1.,0); d.fly([(1,(-238,-396,30)),(40,(-238,-396,30))],face=-2.1)
def cam_hover(i): look((-258,-414,56),(-240,-398,30),62,.10)
def cam_side(i): look((-150,-402,24),(-90,-386,5.5),58,.10)
SHOW=dict(side=(frog,cam_side,60),seeds=(seeds,cam_seeds,60),hover=(hover,cam_hover,40),step=(step,cam_step,60),drop=(drop,cam_drop,90),frog=(frog,cam_frog,130),dragon=(dragon,cam_dragon,120),sizes=(sizes,cam_sizes,150))
def air(): pollen((-420,-760,4),(420,220,230),3600,seed=2,size=(.14,.42),fluff=110)
air()
for q in a[4:]:
    n,_,fr=q.partition(':'); mk,cm,N=SHOW[n]; mk(); fs=[int(x) for x in fr.split(',')] if mode=='still' else range(*(lambda p:(int(p[0]),int(p[1])+1))((fr or f'1-{N}').split('-')))
    for f in fs: sc.frame_set(f); cm(f); sc.render.filepath=f'{out}/{n}_{f:04d}.png'; bpy.ops.render.render(write_still=True)
