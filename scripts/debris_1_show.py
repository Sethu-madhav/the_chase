"""blender -b environment.blend --python debris_1_show.py -- <outdir> <samples> <size %> burst|forest|dig|mud [frames: 1-72 or 12,18,30]
burst: the tiger leaps out of its bush into the pond (clip 3).  forest: she runs, the tiger behind her, mud and grass flying (clip 4)."""
import bpy,sys,os,math,numpy as np
from mathutils import Vector as V
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); from env_lib import height,ss; from debris import *; from splash import splash; from life import pollen; from girl_sim import simulate,play
a=sys.argv[sys.argv.index('--')+1:]; out,sp,pc,shot=a[0],int(a[1]),int(a[2]),a[3]; rg=a[4] if len(a)>4 else None
sc=bpy.context.scene; cam=bpy.data.objects['Cam']; sc.camera=cam; sc.render.engine='BLENDER_EEVEE'; sc.eevee.taa_render_samples=sp; sc.view_settings.view_transform='Standard'; sc.render.resolution_x,sc.render.resolution_y,sc.render.resolution_percentage=1280,720,pc; sc.eevee.use_raytracing=True; sc.eevee.ray_tracing_options.resolution_scale='2'; sc.eevee.shadow_pool_size='1024'; sc.render.use_persistent_data=True; cam.data.dof.use_dof=False
def bring(p,pre,acts):
    with bpy.data.libraries.load(os.path.join(H,'..',p)) as (f,t): t.objects=[o for o in f.objects if o.startswith(pre)]; t.actions=acts
    for o in t.objects: sc.collection.objects.link(o)
    return t.actions
def wear(o,ac,loop=False):
    o.animation_data.action=ac; o.animation_data.action_slot=ac.slots[0]
    for l in ac.layers:
        for s in l.strips:
            for cb in s.channelbags:
                for c in cb.fcurves:
                    if loop: c.modifiers.new('CYCLES')
def look(c,t,l): cam.location=c; cam.rotation_euler=(V(t)-V(c)).to_track_quat('-Z','Y').to_euler(); cam.data.lens=l
SIDE,CZ=float(os.environ.get('SIDE','-185')),float(os.environ.get('CZ','44')); z_=lambda x,y:float(height(x,y))
def burst():
    N=72; F=13; L=15; ac=bring('assets/tiger/tiger.blend','Tiger',['Attack'])[0]; t=bpy.data.objects['Tiger_Rig']; wear(t,ac); A,B=np.array([386.,204.]),np.array([204.,-26.]); d=(B-A)/np.linalg.norm(B-A); t.rotation_mode='XYZ'; T=L/24
    e=part_bush(bpy.data.objects['HidingBush']); z0,z1=z_(*A),-26.
    def pose(f):
        u=min(max((f-F)/L,0),1); p=A+(B-A)*u; s=u*T; vz=(z1-z0+.5*981*T*T)/T; z=z0+vz*s-.5*981*s*s; k=max(0,f-F-L); p=p+d*22*(1-math.exp(-k/5)); act=6.5*u+(11.5*(1-float(ss(F-5,F,f))) if f<F else 0)+min(k*.8,5.5)+6.2*(1-math.exp(-max(0,k-9)*.35/5.));  pit=-.10*math.sin(u*math.pi*2)*(k==0); c_=1-float(ss(F-5,F,f)); z-=22*c_; p=p-d*46*c_; t.location=(p[0],p[1],z-6*math.sin(min(k/8,1)*math.pi)-8*float(ss(0,8,k))); t.rotation_euler=(0,pit,math.atan2(-d[1],-d[0])); q=V((p[0],p[1],z+88))+V((d[0],d[1],0))*45; e.location=q; op=float(ss(F-3,F+3,f)); out_=float(ss(F+L*.75,F+L+16,f)); e.scale=(1+96*op*(1-out_),7*(f<F-2)*abs(math.sin(f*.9))+75*op*math.exp(-max(0,f-F)/9)+5*math.exp(-max(0,f-F)/30),1)
        if out_>0: e.location=V((322,112,105))
        return act
    c=np.array([322.,112.,104.]); burst_leaves(F-1,c,(92,48,72),(d[0],d[1],.30),1500); burst_leaves(4,c,(110,50,70),(0,-.2,-.4),46,power=.25,seed=8,twigs=2,secs=.5); kick(F,(292,66),'skid',(d[0],d[1]),power=1.3,frames=4,along=(d[0]*30,d[1]*30)); kick(F+1,(330,84),'paw',(d[0]*.6+.6,d[1])); land=(B+d*84); splash(F+L-1,land,'tiger',(d[0]*.35,d[1]*.35)); splash(F+L+4,B-d*70,'tiger',(d[0]*.5,d[1]*.5),power=.32)
    for c_ in ('Pads','SmallLilies','SinkingPads','HeroLily'):               # the wave rocks the lily pads
        for o in bpy.data.collections[c_].objects:
            if o.type!='MESH': continue
            r=math.hypot(o.location.x-land[0],o.location.y-land[1])
            if r>330 or (c_=='SinkingPads'): continue
            l0,r0=V(o.location),V(o.rotation_euler); u=V((o.location.x-land[0],o.location.y-land[1],0)).normalized(); w=math.exp(-r/150); f0=F+L-1+r/22
            for f in range(int(f0),N+1,2): x=(f-f0)/24; k=math.exp(-x*1.5)*w*min(1,max(x,0)*8); h=math.sin(x*9.); o.location=l0+u*38*w*(1-math.exp(-max(x,0)*4))+V((0,0,13*k*h)); o.rotation_euler=(r0.x+.75*k*math.cos(x*9.)*u.y,r0.y-.75*k*math.cos(x*9.)*u.x,r0.z); o.keyframe_insert('location',frame=f); o.keyframe_insert('rotation_euler',frame=f)
            if int(f0)>1: o.location=l0; o.rotation_euler=r0; o.keyframe_insert('location',frame=int(f0)-1); o.keyframe_insert('rotation_euler',frame=int(f0)-1)
    def cm(f): k=max(0,f-F-L+1); sh=5*math.exp(-k/6)*(k>0); u=float(ss(F-4,F+L+6,f)); look(V((-62,-330,52))+V((sh*math.sin(f*2.7),0,sh*math.sin(f*3.3))),V((300,110,98)).lerp(V((150,-60,72)),u),31-4*u)
    return N,pose,cm,t
def forest():
    an,ax,ay,side=184,-1180,470,-110; d=V((math.cos(math.radians(an)),math.sin(math.radians(an)))); A=V((ax,ay)); N=58; bring('assets/girl/girl.blend','Girl',['FastRun']); g=bpy.data.objects['Girl_Rig']; g.rotation_mode='XYZ'; g.rotation_euler=(math.pi/2,0,math.atan2(d.x,-d.y)); play(g,'FastRun',1); hip=lambda:g.matrix_world@g.pose.bones['mixamorig:Hips'].matrix.translation
    g.location=(0,0,0); sc.frame_set(1); h=hip(); g.location=(A.x-h.x,A.y-h.y,0); hp=[]
    for i in range(1,N+1): sc.frame_set(i); h=hip(); hp.append((h.x,h.y))
    hp=np.array(hp); z=np.array([z_(*p) for p in hp]); z=np.convolve(np.pad(z,4,'edge'),np.ones(9)/9,'valid')
    for i in range(N): g.location.z=z[i]; g.keyframe_insert('location',index=2,frame=i+1)
    e_=np.array([d.x,d.y]); print('trampled',trample([hp[0]-e_*520,hp[0],hp[N//2],hp[-1],hp[-1]+e_*260]))
    simulate(1,N,g); ac=bring('assets/tiger/tiger.blend','Tiger',['Run'])[0]; t=bpy.data.objects['Tiger_Rig']; wear(t,ac,True); t.rotation_mode='XYZ'; t.rotation_euler=(0,0,math.atan2(-d.y,-d.x))
    for o in bpy.data.objects:
        if o.type=='MESH' and o.name.startswith('Girl') and o.data.shape_keys: o.data.shape_keys.key_blocks['Smile'].value=.25
    def pose(f): i=f-1; j=min(int(i),N-2); p=V(hp[j]).lerp(V(hp[j+1]),i-j)-d*(385-2.2*i)+V((0,-5)); t.location=(p.x,p.y,z_(p.x,p.y)+.5); return None
    def setf(f): sc.frame_set(f); pose(f); bpy.context.view_layer.update()
    paws=[b.name for b in t.pose.bones if ('Finger0_' in b.name or 'Toe0_' in b.name)]; C=contacts(t,paws,1,N,setf=setf); D=contacts(g,['mixamorig:LeftToeBase','mixamorig:RightToeBase'],1,N,setf=setf); print('paw contacts',[(f,b[6:14]) for f,b,_ in C],'feet',[(f,b[10:]) for f,b,_ in D]); back=(-d.x,-d.y)
    for f,b,p in C: kick(f+1,p[:2],'paw',(back[0]+.25*math.sin(f),back[1]+.25*math.cos(f)),power=1.35 if 'Toe' in b else 1.1,bare=-1860<p[0]<-1435 and 300<p[1]<540)
    for f,b,p in D: kick(f+1,p[:2],'step',back,power=1.45,bare=-1860<p[0]<-1435 and 300<p[1]<540)
    wet_ground([(f,p[:2],math.atan2(d.y,d.x)+.12*math.sin(f*3),1.25 if 'Finger' in b else 1.12) for f,b,p in C])
    C0=V(hp[27])+V((d.y,-d.x))*SIDE; cz=z_(*C0)+CZ; [trample([C0,V(hp[k])],58,.30) for k in (14,27,38,50)]                          # a low camera beside the trail; it turns as the tiger thunders past
    def cm(f): i=f-1; G=V(hp[i]); T=G-d*(385-2.2*i); u=float(ss(18,34,f)); q=G.lerp(T+d*(60+60*float(ss(34,46,f))),u); hz=78-14*u; p=(T-C0).length; sh=4.5*math.exp(-(p/150)**2); look(V((C0.x,C0.y,cz+sh*math.sin(f*2.9))),V((q.x,q.y,z[i]+hz+sh*math.sin(f*3.7))),24)
    if shot in('dig','mud'):                                         # close to the ground, right beside one paw as it digs in
        k,z0=int(os.environ.get('PAW','12')),0; f_,b_,p_=C[k]; P=V((p_[0],p_[1],z_(p_[0],p_[1]))); s_=V((d.y,-d.x,0)); print('paw',k,f_,b_,p_)
        print('ONMUD',[(i,f,b[6:14],round(p[0]),round(p[1])) for i,(f,b,p) in enumerate(C) if -1860<p[0]<-1435 and 300<p[1]<540]); trample([(P+s_*float(os.environ.get('OUT','150'))-V((d.x,d.y,0))*float(os.environ.get('BACK','95'))).to_2d(),P.to_2d()],80,.12)
        def cm(f): look(P+s_*float(os.environ.get('OUT','150'))-V((d.x,d.y,0))*float(os.environ.get('BACK','95'))+V((0,0,26)),P+V((0,0,30))-V((d.x,d.y,0))*26,30)
    return N,pose,cm,t
N,pose,cm,tig=(burst if shot=='burst' else forest)(); pollen((-420,-420,4),(520,420,230),1800,seed=2,size=(.14,.42),fluff=60) if shot=='burst' else 0
fs=range(1,N+1) if not rg else ([int(x) for x in rg.split(',')] if ',' in rg else range(int(rg.split('-')[0]),int(rg.split('-')[-1])+1))
if shot=='burst':                                          # the leap plays at its own speed: write it onto the rig frame by frame
    ac=tig.animation_data.action; cv=[c for l in ac.layers for s in l.strips for cb in s.channelbags for c in cb.fcurves]
    tig.animation_data.action=None
    def setpose(x):
        for c in cv:
            p,_,k=c.data_path.rpartition('.'); o=tig.path_resolve(p) if p else tig
            if p: q=getattr(o,k); q[c.array_index]=c.evaluate(x)
for f in fs:
    k=f; f=22+(k-1)/2 if shot=='mud' else f                # mud: the dig at half speed, pictures 1-72
    for m in ('Grass','Foliage'): bpy.data.materials[m].node_tree.nodes['Wind'].inputs['W'].default_value=f*.022
    sc.frame_set(int(f),subframe=f%1); x=pose(f)
    if shot=='burst': setpose(x)
    cm(f); bpy.context.view_layer.update(); sc.render.filepath=f'{out}/{shot}_{k:04d}.png'; bpy.ops.render.render(write_still=True)
