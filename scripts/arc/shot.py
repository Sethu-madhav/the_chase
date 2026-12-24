"""One shot of clip 1 for the painter: swamp and girl with cut planes, one light-and-shadow mask per lamp, reflections of the water.
blender -b assets/environment/environment.blend --python scripts/arc/shot.py -- <work folder> <out folder> <samples> <shot>:<frames>     frames: 5 | 1-20 | 1-72/3 | 5,9,30
With a 5th word 'plate': only the swamp in the wide frame (she is not seen, but her shadow and her reflection are), NAME.npz.
Writes NAME.npz (whole picture, 1920 wide) and NAME_g.npz (only the part with the girl, 3840 wide); <shot>_mesh.npz (resting surfaces) once."""
import bpy,sys,os,math,time,numpy as np
from mathutils import Vector,Matrix
H=os.path.dirname(os.path.abspath(__file__)); a_=sys.argv[sys.argv.index('--')+1:]; WK,OUT,SP=a_[0],a_[1],int(a_[2]); os.makedirs(OUT,exist_ok=True); sys.path[:0]=[H,os.path.dirname(H)]; t0=time.time(); say=lambda *k:print('ARC',*k,round(time.time()-t0,1),flush=True)
sys.argv=['x','--','assets/film/clip1_girl.blend','/tmp/arc_unused','1','100']; import clip1_set as CS, clip1_moves as M, angular as AN, planes as PL; from looks import LOOK
D=bpy.data; sc=bpy.context.scene; r=sc.render; vl=bpy.context.view_layer; cam=sc.camera; A=lambda *v:np.array(v,float)
PLATE=len(a_)>4 and a_[4]=='plate'; import shotcam
if not PLATE: import face; face.apply(.72)                                  # her sharper face
# ---- the cut models take the place of the smooth ones
cuts={}
for f in sorted(os.listdir(WK)):
    if not PLATE and f.startswith('cutset_') and f.endswith('.blend'):
        with D.libraries.load(os.path.join(WK,f)) as (q,t): t.meshes=[m for m in q.meshes if m.startswith('cut|')]
        cuts.update({m.name[4:]:m for m in t.meshes})
n=0
for o in D.objects:
    if o.type=='MESH' and o.data.name in cuts:
        q,old=cuts[o.data.name],o.data; [q.materials.__setitem__(i,m) for i,m in enumerate(old.materials)]; o.data=q; [o.modifiers.remove(m) for m in list(o.modifiers) if m.type=='SUBSURF']; n+=1
say('cut models in place',n)
shot,fr=a_[3].split(':'); fr,_,st=fr.partition('/'); F=[]
for q in fr.split(','): x=[int(v) for v in q.split('-')]; F+=list(range(x[0],x[-1]+1,int(st or 1)))
CS.stage(shot); LK=LOOK[shot]; HERS=[o for o in CS.HERS if o.name.startswith('Girl_') and o.type=='MESH' and o.name not in('Girl_Shadow',)]; PLd=D.objects
# ---- what is what
GC=dict(Body=1,Brows=2,Lash=3,Eye=4,Hair=5,Top=6,Headband=7,Wrap=8,Skirt=9,Shorts=9,Lily=10,SpearTip=12,SpearLoops=13,Spear=11,Beads=14); gcls=lambda n:next((v for k,v in GC.items() if k in n),13)
def setcls(o):
    n=o.name; m=o.data.materials[0].name if o.data.materials and o.data.materials[0] else ''
    return 21 if m.startswith('Water2') else 28 if 'plash' in m or 'Splash' in m or 'Drop' in m else 22 if m.startswith('Pad') else 23 if m.startswith('Grass') else 27 if 'Petal' in m else 24 if m=='Foliage' or 'Moss' in m else 26 if 'Rock' in m or n=='Pebbles' else 25 if m.startswith('Bark') else 30 if m in('Mud','Soil') else 29
REF={21:(36,58,92),22:(48,104,112),23:(50,92,108),24:(38,78,98),25:(46,58,84),26:(92,102,128),27:(214,104,166),28:(196,216,230),29:(60,110,140),30:(58,64,88),1:(158,104,84),5:(30,28,40),6:(128,32,52),9:(72,64,72),10:(240,120,170)}
C2=lambda c:[(v/255)**2.2 for v in c]; seen={}
for o in list(D.objects):
    if o.type=='LIGHT': o.hide_render=True; continue
    if o.type!='MESH' or o in HERS: continue
    if any(k in o.name for k in('Pollen','pollen','Sunbeam','RainSparkle','Mist','Dew')): o.hide_render=True; o.visible_camera=o.visible_glossy=o.visible_shadow=False; o['skip']=1; continue
    if any(m and m.name.startswith('SplashRings') for m in o.data.materials): o.visible_camera=o.visible_glossy=o.visible_shadow=False; o['skip']=1; continue      # the rings on the water come from the waves themselves
    c=setcls(o); o.pass_index=c; o.color=(*C2(REF[c]),1); o.lightgroup='refl'; [seen.setdefault((c,m.name),o.name) for m in o.data.materials if m]
print('ARC classes',sorted(seen.items())[:40])
# ---- materials that write data instead of a look
for k in ('Pw','Nw','Co','Rs','Tg'): x=vl.aovs.add(); x.name=k; x.type='COLOR'
for k in ('Id','Pl','Rn','Ri'): x=vl.aovs.add(); x.name=k; x.type='VALUE'
[vl.lightgroups.add(name=k) for k in('key','rim','bounce','lily','sky','refl')]; Kd,Rd,Bd=[Vector(v).normalized() for v in(LK['key'],LK['rim'],LK['bounce'])]; mist=C2(LK['mist'])
def data(m,kind):
    m.use_nodes=True; t=m.node_tree; n=lambda k,**p:(lambda x:([setattr(x,a,b) for a,b in p.items()],x)[1])(t.nodes.new(k)); L=t.links.new; ou=next(x for x in t.nodes if x.type=='OUTPUT_MATERIAL'); ps=next((x for x in t.nodes if x.type=='BSDF_PRINCIPLED'),None); nor=ps.inputs['Normal'].links[0].from_socket if ps and ps.inputs['Normal'].is_linked and kind=='water' else None; col=next((x.outputs['Color'] for x in t.nodes if x.type=='ATTRIBUTE' and x.attribute_name=='col'),None) or n('ShaderNodeAttribute',attribute_name='col').outputs['Color']
    geo=n('ShaderNodeNewGeometry'); oi=n('ShaderNodeObjectInfo'); at=lambda k:n('ShaderNodeAttribute',attribute_name=k)
    def aov(k,s): y=n('ShaderNodeOutputAOV'); y.aov_name=k; L(s,y.inputs['Value' if k in('Id','Pl','Rn','Ri') else 'Color'])
    N=nor or geo.outputs['Normal']; aov('Pw',geo.outputs['Position']); aov('Nw',N); aov('Co',col); aov('Id',oi.outputs['Object Index']); aov('Rn',oi.outputs['Random']); aov('Ri',geo.outputs['Random Per Island']); aov('Pl',at('plane').outputs['Fac'])
    if kind=='girl': aov('Rs',at('rest').outputs['Vector']); aov('Tg',at('tan').outputs['Vector'])
    else: tc=n('ShaderNodeTexCoord'); aov('Rs',tc.outputs['Object'])
    white=(1,1,1,1)
    if kind=='water': g=n('ShaderNodeBsdfGlossy'); g.inputs['Color'].default_value=white; g.inputs['Roughness'].default_value=.0; L(N,g.inputs['Normal']); L(g.outputs[0],ou.inputs[0]); return
    b=n('ShaderNodeBsdfDiffuse'); b.inputs[0].default_value=white; s=b.outputs[0]
    if kind=='thin': tr=n('ShaderNodeBsdfTranslucent'); tr.inputs[0].default_value=white; mx=n('ShaderNodeMixShader'); mx.inputs[0].default_value=.35; L(s,mx.inputs[1]); L(tr.outputs[0],mx.inputs[2]); s=mx.outputs[0]
    # what the water sees of it: one colour, light and dark side, mist with distance
    d=n('ShaderNodeVectorMath',operation='DOT_PRODUCT'); d.inputs[1].default_value=Rd[:]; L(geo.outputs['Normal'],d.inputs[0]); mr=n('ShaderNodeMapRange'); [setattr(mr.inputs[i],'default_value',v) for i,v in((1,-.3),(2,.9),(3,.35),(4,1.5))]; L(d.outputs['Value'],mr.inputs[0]); e=n('ShaderNodeEmission'); L(mr.outputs[0],e.inputs[1]); lp=n('ShaderNodeLightPath'); ex=n('ShaderNodeMath',operation='DIVIDE'); ex.inputs[1].default_value=LK['fog']*1.3; L(lp.outputs['Ray Length'],ex.inputs[0]); mm=n('ShaderNodeMix',data_type='RGBA'); L(ex.outputs[0],mm.inputs['Factor']); mm.inputs['B'].default_value=(*mist,1); L(oi.outputs['Color'],mm.inputs['A']); L(mm.outputs['Result'],e.inputs[0]); ad=n('ShaderNodeAddShader'); L(s,ad.inputs[0]); L(e.outputs[0],ad.inputs[1]); L(ad.outputs[0],ou.inputs[0]); m.cycles.emission_sampling='NONE'
done=set()
for o in D.objects:
    if o.type=='MESH' and 'skip' not in o and o not in HERS:                    # also things that only show up later, such as splashes
        for m in o.data.materials:
            if m and m.name not in done: done.add(m.name); data(m,'water' if m.name.startswith('Water2') else 'thin' if o.pass_index in(22,23,24,27) else 'solid')
gm=D.materials.new('GirlData'); gm.use_nodes=True; data(gm,'girl')
# ---- lamps
HER,REST=D.collections.new('OnlyHer'),D.collections.new('NotHer')      # she has her own lamps: trees around her do not darken her, her own arms and hair still do
def sun(g,d,an,on=None,by=None):
    l=D.lights.new(g,'SUN'); l.energy=math.pi; l.angle=math.radians(an); o=D.objects.new(g,l); sc.collection.objects.link(o); o.rotation_euler=d.to_track_quat('Z','Y').to_euler(); o.lightgroup=g; o.visible_glossy=False
    if on: o.light_linking.receiver_collection=on
    if by: o.light_linking.blocker_collection=by
sun('key',Kd,2.5,REST); sun('key',Kd,2.5,HER,HER); sun('rim',Rd,3.,REST); sun('rim',Rd,3.,HER,HER); sun('bounce',Bd,30.,None,HER); LL=CS.LIGHT; LL.hide_render=False; LL.lightgroup='lily'
w=D.worlds.new('W'); sc.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(1,1,1,1); w.lightgroup='sky'
# ---- her cut planes, planned once on the resting body
arm=D.objects['Girl_Rig']; new={}
def grab(o,dg): e=o.evaluated_get(dg); me=D.meshes.new_from_object(e,preserve_all_data_layers=True,depsgraph=dg); me.transform(e.matrix_world); return me
def vec(me,k): N=len(me.vertices); v=np.empty(N*3,np.float32); (me.vertices.foreach_get('co',v) if k=='co' else me.attributes[k].data.foreach_get('vector',v)); return v.reshape(-1,3)
def strands(v,me,hair):
    ed=np.empty(len(me.edges)*2,np.int32); me.edges.foreach_get('vertices',ed); ed=ed.reshape(-1,2); gap=ed[:,1]-ed[:,0]; g=np.abs(gap); far=(g>=8)&(g!=9) if hair else g>=2; ed,s=ed[far],np.sign(gap[far])[:,None]; d=(v[ed[:,1]]-v[ed[:,0]])*s; m=len(v); t=np.stack([np.bincount(ed.ravel(),np.repeat(d[:,j],2),minlength=m) for j in range(3)],1); return (t/np.maximum(np.linalg.norm(t,axis=1),1e-6)[:,None]).astype(np.float32)
plan={}; pf=os.path.join(WK,'girl_plan.npz')
if PLATE: pass
elif os.path.exists(pf): Zp=np.load(pf); [plan.setdefault(k.split('|')[0],{}).__setitem__(k.split('|')[1],Zp[k]) for k in Zp.files]
else:
    sc.frame_set(F[0]); arm.data.pose_position='REST'; vl.update(); dg=bpy.context.evaluated_depsgraph_get()
    for o in HERS:
        me=grab(o,dg); T=AN.tri(me); v=vec(me,'co'); R=vec(me,'rest') if 'rest' in me.attributes else v
        if o.name=='Girl_Hair': N,L=AN.hair(v,T,R); d=None; B=PL._frame(v.astype(float),T); m=np.einsum('nij,nj->ni',B[T[:,0]],N.astype(float)).astype(np.float32)
        else:
            q=AN.parts(o.name,R,T)
            if q is None: continue
            L=q[0]; d,m=PL.plan(R,T,L,q[1])
        plan[o.name]=dict(L=L.astype(np.int32),m=m,**({} if d is None else dict(d=d)))
    np.savez(pf,**{f'{n}|{k}':v for n,p in plan.items() for k,v in p.items()}); arm.data.pose_position='POSE'; vl.update()
say('her planes ready',len(plan))
def dress_girl(first=False):
    dg=bpy.context.evaluated_depsgraph_get(); X={}
    for i,o in enumerate(HERS):
        me=grab(o,dg); T=AN.tri(me); v=vec(me,'co'); N=len(v); c=gcls(o.name)
        t=me.attributes.new('tan','FLOAT_VECTOR','POINT'); hair=c==5
        if c in(2,5): t.data.foreach_set('vector',strands(v,me,hair).ravel())
        if 'rest' not in me.attributes: q=me.attributes.new('rest','FLOAT_VECTOR','POINT'); q.data.foreach_set('vector',(vec(me,'co') if first is None else REST0.setdefault(o.name,v)).ravel())
        p=plan.get(o.name)
        if p: V2,Nt=PL.pose(v,T,p.get('d'),p['m']); AN.apply(me,V2 if 'd' in p else None,T,Nt,p['L'])
        if p and (c in(1,6,8,9,12,13,14) or hair): lines(o.name,c,V2 if 'd' in p else v,T,Nt,p,X,me)
        me.materials.clear(); me.materials.append(gm); me.polygons.foreach_set('material_index',np.zeros(len(me.polygons),np.int32)); q=new.get(o.name)
        if q is None: q=new[o.name]=D.objects.new('P_'+o.name,me); sc.collection.objects.link(q); HER.objects.link(q); REST.objects.link(q); REST.collection_objects[-1].light_linking.link_state='EXCLUDE'; q.pass_index=c+100*(i+1); q.lightgroup='refl'; q.visible_camera=not PLATE; q.color=(*C2(REF.get(c,(96,70,50))),1); o.hide_render=True; q.visible_shadow=c!=10
        else: old=q.data; q.data=me; D.meshes.remove(old)
        if first: ii=str(q.pass_index); R=vec(me,'rest'); X['V'+ii]=R; X['F'+ii]=T; c in(2,5) and X.__setitem__('T'+ii,strands(R,me,hair)); X.setdefault('names',[]).append(f'{ii}:P_{o.name}')
    return X
REST0={}; EDG={}; HAT={}
def lines(nm,c,V,T,Nt,p,X,me):
    """where a pencil could go: borders between her planes, and long lines down the hair; same lines in every frame"""
    if c==5:
        if nm not in EDG:
            ed=np.empty(len(me.edges)*2,np.int32); me.edges.foreach_get('vertices',ed); ed=np.sort(ed.reshape(-1,2),1); g=ed[:,1]-ed[:,0]; ed=ed[(g>=8)&(g!=9)]; nx=np.full(len(V),-1); nx[ed[:,0]]=ed[:,1]; st=np.setdiff1d(ed[:,0],ed[:,1]); rg=np.random.default_rng(3); st=rg.permutation(st)[:1500]; Ls=[]
            for s in st:
                q=[s]
                while nx[q[-1]]>=0 and len(q)<400: q.append(nx[q[-1]])
                if len(q)>8: Ls.append(np.array(q))
            EDG[nm]=(np.concatenate(Ls),np.array([len(q) for q in Ls],np.int32)); print('ARC hair lines',len(Ls),np.median(EDG[nm][1]))
        i,n=EDG[nm]; N=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get('normal',N); X['ink|Hp']=V[i].astype(np.float32); X['ink|Hn']=n; X['ink|Ho']=N.reshape(-1,3)[i]; X['ink|Hr']=vec(me,'rest')[i]; return
    if c in(1,6,8,9,13):                                       # places for hatching: a point and its own directions, carried along by the body
        if nm not in HAT:
            R=REST0.get(nm); R=vec(me,'rest') if R is None else R; w=np.linalg.norm(np.cross(R[T[:,1]]-R[T[:,0]],R[T[:,2]]-R[T[:,0]]),axis=1); rg=np.random.default_rng(8); i=T[rg.choice(len(T),int(np.clip(w.sum()/2/9.,12,900)),p=w/w.sum()),0]; Q=PL.pose(R,T,p.get('d'),p['m'])[1]; o=np.full(len(R),0); o[T.ravel()]=np.repeat(np.arange(len(T)),3); n=Q[o[i]]; a=np.radians(rg.normal(56,8,len(i)))[:,None]; up=np.where((np.abs(R[i,:1])>24)&(c==1),[[1.,0,0]],[[0,1.,0]]); u=up-(up*n).sum(1,keepdims=True)*n; u/=np.maximum(np.linalg.norm(u,axis=1,keepdims=True),1e-6); v=np.cross(n,u); d=u*np.cos(a)+v*np.sin(a); B=PL._frame(R.astype(float),T)[i]; HAT[nm]=(i,np.einsum('nij,nj->ni',B,d),np.einsum('nij,nj->ni',B,n.astype(float)),R[i])
        i,d,n,R=HAT[nm]; B=PL._frame(V.astype(float),T)[i]; [X.__setitem__(f'ink|G{q}|{nm[5:]}',z.astype(np.float32)) for q,z in dict(c=V[i],d=np.einsum('nji,nj->ni',B,d),n=np.einsum('nji,nj->ni',B,n),r=R).items()]
    if nm not in EDG:
        R=REST0.get(nm); R=vec(me,'rest') if R is None else R; e=AN.edges(*((lambda q:(q[0],T,q[1],p['L']))(PL.pose(R,T,p.get('d'),p['m'])))); nb=PL.neighbours(T); k={}; EDG[nm]=(e['a'],e['b'],e['cvx'],*_sides(T,nb,e))
    a,b,cv,f,g=EDG[nm]; [X.__setitem__(f'ink|E{q}|{nm[5:]}',z) for q,z in dict(a=a,b=b,pa=V[a].astype(np.float32),pb=V[b].astype(np.float32),n1=Nt[f].astype(np.float32),n2=Nt[g].astype(np.float32),cvx=cv).items()]
def _sides(T,nb,e):
    """the two triangles on either side of every border piece"""
    f,j=np.nonzero(nb>=0); m=len(T)*3; key=T[f,j].astype(np.int64)*(T.max()+1)+T[f,(j+1)%3]; o=np.argsort(key); q=e['a'].astype(np.int64)*(T.max()+1)+e['b']; i=o[np.searchsorted(key[o],q)]; return f[i],nb[f[i],j[i]]
# ---- rendering
r.engine='CYCLES'; c=sc.cycles; c.device='GPU'; c.use_adaptive_sampling=False; c.use_denoising=False; c.max_bounces=1; c.diffuse_bounces=0; c.glossy_bounces=1; c.transmission_bounces=0; c.transparent_max_bounces=8; c.pixel_filter_type='BOX'; c.filter_width=.01; c.use_light_tree=False; c.caustics_reflective=c.caustics_refractive=False; r.use_motion_blur=False; r.film_transparent=True; r.use_compositing=False; r.use_persistent_data=True; vl.use_pass_vector=vl.use_pass_z=vl.use_pass_object_index=False; r.resolution_x,r.resolution_y=1920,(shotcam.H if PLATE else 1080); r.image_settings.media_type='MULTI_LAYER_IMAGE'; r.image_settings.file_format='OPEN_EXR_MULTILAYER'; r.image_settings.color_depth='32'; r.image_settings.exr_codec='NONE'; r.use_crop_to_border=True
import OpenImageIO as oiio
def load(f):
    i=oiio.ImageInput.open(f); R={}; s=0
    while i.seek_subimage(s,0):
        sp=i.spec(); d=np.asarray(i.read_image(s,0,0,sp.nchannels,'float'),np.float32).reshape(sp.height,sp.width,-1)
        for j,ch in enumerate(sp.channelnames): k=ch.split('.'); R.setdefault(k[-2] if len(k)>1 else 'x',{})[k[-1]]=d[...,j]
        s+=1
    i.close(); os.remove(f); return R
def shoot(tmp,pc,box):
    r.resolution_percentage=pc; r.use_border=box is not None
    if box is not None: r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=box
    c.samples=1; r.filepath=tmp+'a.exr'; bpy.ops.render.render(write_still=True); a=load(tmp+'a.exr'); c.samples=SP; r.filepath=tmp+'b.exr'; bpy.ops.render.render(write_still=True); b=load(tmp+'b.exr'); v3=lambda k:np.stack([a[k][q] for q in (('X','Y','Z') if 'X' in a[k] else 'RGB')],-1); one=lambda k:list(a[k].values())[0]
    O=dict(P=v3('Pw'),N=v3('Nw').astype(np.float16),C=v3('Co').astype(np.float16),I=np.rint(one('Id')).astype(np.int16),L=np.rint(one('Pl')).astype(np.int32),RN=one('Rn').astype(np.float16),RI=one('Ri').astype(np.float16)); [O.__setitem__('L_'+g,b['Combined_'+g]['R'].astype(np.float16)) for g in('key','rim','bounce','lily','sky')]; O['REF']=np.stack([b['Combined_refl'][q] for q in 'RGB'],-1).astype(np.float16)
    O['R']=v3('Rs')
    if box is not None: O['T']=v3('Tg').astype(np.float16)
    else: O['R']=O['R'].astype(np.float16)
    return O
def girlbox():
    M_=cam.matrix_world.inverted(); f=cam.data.lens/18; P=[]
    for q in new.values(): P+=[M_@Vector(v) for v in q.bound_box]
    P=[p for p in P if -p.z>4]; x=[p.x/-p.z*f for p in P]; y=[p.y/-p.z*f*16/9 for p in P]; cl=lambda v:min(max(v,0.),1.); return cl(min(x)/2+.5-.012),cl(max(x)/2+.5+.012),cl(min(y)/2+.5-.02),cl(max(y)/2+.5+.02)
for i,f in enumerate(F):
    t1=time.time(); CS.frame(shot,f); X=dress_girl(i==0); PLATE and (cam.animation_data_clear(),cam.data.animation_data_clear(),shotcam.aim(cam,shot,(f-1)/24.)); LL.data.energy=4*math.pi*math.pi*LK.get('lily',400.); LL.data.color=(1,1,1); LL.data.shadow_soft_size=3.2; vl.update()
    if i==0 and not PLATE:
        names=X.pop('names'); np.savez(os.path.join(OUT,shot+'_mesh.npz'),names=np.array(names),**{k:v for k,v in X.items() if not k.startswith('ink|')})
    ink={k[4:]:X.pop(k) for k in list(X) if k.startswith('ink|')}
    t2=time.time(); base=dict(cam=np.array(cam.matrix_world),lens=cam.data.lens,lily=np.array(PLd['Girl_Lily'].matrix_world.translation),suns=np.array([Kd[:],Rd[:],Bd[:]]),f=f,shot=shot); nm=os.path.join(OUT,f'{shot}_{f:03d}'); tmp=f'/tmp/arc_{shot}_{os.getpid()}_'
    if PLATE: np.savez(nm+'.npz',**shoot(tmp,100,None),**base); say('plate',shot,f); continue
    np.savez(nm+'_e.npz',**ink)
    if SP==0: say('lines only',shot,f); continue
    np.savez(nm+'.npz',**shoot(tmp,100,None),**base); t3=time.time(); bx=girlbox(); g=shoot(tmp,200,bx); m=(g['I']>100); np.savez(nm+'_g.npz',m=m,**{k:v[m] for k,v in g.items() if k not in('REF','RN','RI')},**base,box=np.array(bx)); say('frame',shot,f,'pose',round(t2-t1,1),'swamp',round(t3-t2,1),'girl',round(time.time()-t3,1),g['I'].shape)
