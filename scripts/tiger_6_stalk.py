"""python/blender: tiger_6_stalk.py -- <tiger.blend> <workdir> <coat.png> <out.blend> [first last]  : puts the new body, coat, fur, teeth, whiskers and the 'Stalk' action on the tiger."""
import bpy,sys,os,numpy as np
from mathutils import Matrix,Vector
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from tiger_pose import *; from tiger_stalk import pose,LENGTH
a=sys.argv[sys.argv.index('--')+1:]; SRC,WK,TEX,OUT=a[:4]; FR=(int(a[4]),int(a[5])) if len(a)>5 else (0,LENGTH)
bpy.ops.wm.open_mainfile(filepath=SRC); D=bpy.data; sc=bpy.context.scene; arm=D.objects['Tiger_Rig']; body=D.objects['Tiger_Body']; z=np.load(WK+'/form.npz'); fz=np.load(WK+'/fur_stalk.npz'); r=Rig(WK)
for n in ('Tiger_Fur','Tiger_Whiskers'): o=D.objects[n]; m=o.data; D.objects.remove(o); D.meshes.remove(m)
ac=D.actions['Howl']; arm.animation_data.action=ac; arm.animation_data.action_slot=ac.slots[0]; sc.frame_set(0); bpy.context.view_layer.update()
PB={b.name:b for b in arm.pose.bones}; MS={n:np.array(PB[n].matrix) for n in r.bn}; print('joint check: %.3f cm'%max(np.linalg.norm(MS[n][:3,3]-r.h[i]) for i,n in enumerate(r.bn) if 'Nub' not in n and 'Howl' and i>1 and PB[n].name in r.gn))
RL={n:np.array(arm.data.bones[n].matrix_local) for n in r.bn}; MB={n:MS[n]@np.linalg.inv(RL[n]) for n in r.gn}      # bind -> standing
def unbind(V,W4,ix):
    """standing-pose points back to the bind pose, so the rig puts them where we want them"""
    A=np.stack([MB[n] for n in r.gn]); M=np.einsum('nk,nkij->nij',W4,A[ix]); Mi=np.linalg.inv(M); return np.einsum('nij,nvj->nvi',Mi[:,:3,:3],V)+Mi[:,None,:3,3],Mi
# ---------- body ----------
W=r.W; ix=np.argsort(-W,1)[:,:4]; ww=np.take_along_axis(W,ix,1); ww/=ww.sum(1,keepdims=True); co,Mi=unbind(z['sn'][:,None],ww,ix); me=body.data; me.vertices.foreach_set('co',co[:,0].astype(np.float32).ravel()); nb=nrm(np.einsum('nij,nj->ni',Mi[:,:3,:3],z['n']))
if len(me.uv_layers)>1: me.uv_layers.remove(me.uv_layers[1])
tri=r.tri; assert len(me.polygons)==len(tri); uv=r.d['uv'][r.d['triloop']].copy(); uv[...,0]=uv[...,0]/2+.5*z['side'][:,None]; u=np.zeros(len(me.loops)*2,np.float32).reshape(-1,2); u[r.d['triloop'].ravel()]=uv.reshape(-1,2); me.uv_layers[0].data.foreach_set('uv',u.ravel()); me.update(); me.normals_split_custom_set_from_vertices(nb.astype(np.float32))
def mat(n,**k):
    m=D.materials.get(n) or D.materials.new(n); m.use_nodes=True; t=m.node_tree; t.nodes.clear(); o=t.nodes.new('ShaderNodeOutputMaterial'); b=t.nodes.new('ShaderNodeBsdfPrincipled'); t.links.new(b.outputs[0],o.inputs[0])
    for a_,v in k.items(): b.inputs[a_.replace('_',' ')].default_value=v
    return m,t,b
im=D.images.load(TEX); im.pack(); mats=[]
for n,k in (('Tiger_Skin',dict(Roughness=.7,Specular_IOR_Level=.25)),('Tiger_Eye',dict(Roughness=.18,Specular_IOR_Level=.5,Coat_Weight=1.,Coat_Roughness=.02)),('Tiger_Mouth',dict(Roughness=.42,Specular_IOR_Level=.35))):
    m,t,b=mat(n,**k); i=t.nodes.new('ShaderNodeTexImage'); i.image=im; t.links.new(i.outputs[0],b.inputs['Base Color']); mats.append(m)
[body.vertex_groups[n].remove(list(range(len(W)))) for n in r.gn]
for j,n in enumerate(r.gn):
    g=body.vertex_groups[n]; q=np.round(W[:,j]*256).astype(int); [g.add(np.where(q==v)[0].tolist(),v/256,'REPLACE') for v in np.unique(q) if v>0]
me.materials.clear(); [me.materials.append(m) for m in mats]; me.polygons.foreach_set('material_index',(z['eye']*1+z['wet']*2).astype(np.int32)); me.polygons.foreach_set('use_smooth',np.ones(len(tri),bool))
def skinned(name,V,F,m,ix,w,col=None,tip=None,normals=None,glow=None):
    """V (n,k,3) in the standing pose, one weight set per group of k points"""
    n,k=V.shape[:2]; B_,Mi=unbind(V.astype(np.float64),w,ix); me=D.meshes.new(name); me.vertices.add(n*k); me.vertices.foreach_set('co',B_.astype(np.float32).ravel()); sz=[len(f) for f in F]; q=np.concatenate([np.arange(n)[:,None]*k+np.array(f) for f in F],1); me.loops.add(n*sum(sz)); me.loops.foreach_set('vertex_index',q.ravel().astype(np.int32)); me.polygons.add(n*len(F)); st=(np.arange(n)[:,None]*sum(sz)+np.r_[0,np.cumsum(sz)[:-1]]).ravel(); me.polygons.foreach_set('loop_start',st.astype(np.int32)); me.polygons.foreach_set('use_smooth',np.ones(n*len(F),bool)); me.update(calc_edges=True)
    if col is not None: a_=me.color_attributes.new('furcol','FLOAT_COLOR','POINT'); c=np.ones((n*k,4),np.float32); c[:,:3]=np.where(col<=.04045,col/12.92,((col+.055)/1.055)**2.4).reshape(-1,3); a_.data.foreach_set('color',c.ravel())
    if tip is not None: a_=me.attributes.new('tip','FLOAT','POINT'); a_.data.foreach_set('value',np.tile(np.asarray(tip,np.float32),n))
    if glow is not None: a_=me.attributes.new('glow','FLOAT','POINT'); a_.data.foreach_set('value',np.repeat(np.asarray(glow,np.float32),k))
    if normals is not None: me.normals_split_custom_set_from_vertices(np.repeat(nrm(np.einsum('nij,nj->ni',Mi[:,:3,:3],normals)),k,0).astype(np.float32))
    o=D.objects.new(name,me); sc.collection.objects.link(o); o.parent=arm; me.materials.append(m); wi=np.round(w*128).astype(int)
    for j,nm in enumerate(r.gn):
        g=o.vertex_groups.new(name=nm); rr,cc=np.where((ix==j)&(wi>0)); x=wi[rr,cc]
        for lv in np.unique(x): g.add((rr[x==lv][:,None]*k+np.arange(k)).ravel().tolist(),lv/128,'REPLACE')
    md=o.modifiers.new('Rig','ARMATURE'); md.object=arm; return o
# ---------- fur ----------
m,t,b=mat('Tiger_Fur',Roughness=.9,Specular_IOR_Level=.04); N=t.nodes.new; L=t.links.new; at=N('ShaderNodeAttribute'); at.attribute_name='furcol'; tp=N('ShaderNodeAttribute'); tp.attribute_name='tip'; mr=N('ShaderNodeMapRange'); mr.inputs['To Min'].default_value=.80; mr.inputs['To Max'].default_value=1.06; L(tp.outputs['Fac'],mr.inputs['Value']); vm=N('ShaderNodeVectorMath'); vm.operation='SCALE'; L(at.outputs['Color'],vm.inputs[0]); L(mr.outputs[0],vm.inputs['Scale']); L(vm.outputs[0],b.inputs['Base Color'])
ge=N('ShaderNodeNewGeometry'); mm=N('ShaderNodeMath'); mm.operation='MULTIPLY_ADD'; mm.inputs[1].default_value=-2; mm.inputs[2].default_value=1; L(ge.outputs['Backfacing'],mm.inputs[0]); vn=N('ShaderNodeVectorMath'); vn.operation='SCALE'; L(ge.outputs['Normal'],vn.inputs[0]); L(mm.outputs[0],vn.inputs['Scale']); L(vn.outputs[0],b.inputs['Normal'])
gl=N('ShaderNodeAttribute'); gl.attribute_name='glow'; gm=N('ShaderNodeVectorMath'); gm.operation='MULTIPLY'; gm.inputs[1].default_value=(1.08,.97,.90); L(vm.outputs[0],gm.inputs[0]); L(gm.outputs[0],b.inputs['Emission Color']); L(gl.outputs['Fac'],b.inputs['Emission Strength']); m.cycles.emission_sampling='NONE'
fur=skinned('Tiger_Fur',fz['v'],[(0,1,3,2),(2,3,5,4),(4,5,6)],m,fz['ix'],fz['w'].astype(np.float64),fz['col'],[0,0,.4,.4,.75,.75,1],fz['n'].astype(np.float64),fz['glow']); print('fur',len(fz['v']))
# patches over the open knuckles
pu,pi=np.unique(z['ptri'],return_inverse=True); pi=pi.reshape(-1,3); pc,_=unbind(z['sn'][pu][:,None],ww[pu],ix[pu]); me=D.meshes.new('Tiger_Patch'); me.from_pydata(pc[:,0].tolist(),[],pi.tolist()); me.update(); o=D.objects.new('Tiger_Patch',me); sc.collection.objects.link(o); o.parent=arm; me.materials.append(m); a_=me.color_attributes.new('furcol','FLOAT_COLOR','POINT'); c_=np.ones((len(pu),4),np.float32); q_=z['pcol'][pu]; c_[:,:3]=np.where(q_<=.04045,q_/12.92,((q_+.055)/1.055)**2.4); a_.data.foreach_set('color',c_.ravel()); [o.vertex_groups.new(name=nm) for nm in r.gn]
for v_ in range(len(pu)): [o.vertex_groups[r.gn[int(j)]].add([v_],float(x),'REPLACE') for j,x in zip(ix[pu[v_]],ww[pu[v_]]) if x>.004]
md=o.modifiers.new('Rig','ARMATURE'); md.object=arm
# ---------- whiskers and canines: tubes in the standing pose ----------
def tubes(name,paths,radii,m,bones,sides=6):
    V=[];a_=np.arange(sides)/sides*2*np.pi
    for P_,R_ in zip(paths,radii): T=nrm(np.gradient(P_,axis=0)); u_=nrm(np.cross(T,[.3,.2,.93])); v_=np.cross(T,u_); V.append((P_[:,None]+(u_[:,None]*np.cos(a_)[:,None]+v_[:,None]*np.sin(a_)[:,None])*R_[:,None,None]).reshape(-1,3))
    V=np.stack(V); n=len(paths[0]); F=[(i*sides+j,(i+1)*sides+j,(i+1)*sides+(j+1)%sides,i*sides+(j+1)%sides) for i in range(n-1) for j in range(sides)]; ix=np.array([[r.gn.index(r.bn[r.i[b]])] for b in bones]); return skinned(name,V,F,m,ix,np.ones((len(V),1)))
rng=np.random.default_rng(3); sn=z['sn']; from scipy_free import nearest
P_,R_=[],[]
for sg in (-1,1):
    for row in range(4):
        for k in range((3,4,4,2)[row]):
            p=np.array([-105.2+k*2.4+row*.4,MID+sg*(6.0+k*1.55+.25*row),94.6-row*1.6-k*.35]); i=nearest(sn,p[None])[0]; p=sn[i]+z['n'][i]*.1; Lw=rng.uniform(13,25)*(1 if k>0 else .75); d=nrm(np.array([.30+.18*k+rng.normal(0,.08),sg*1.,.10-.20*row+rng.normal(0,.09)])); s_=np.linspace(0,1,9)[:,None]; P_.append(p+d*Lw*s_+np.array([.22,0,-.34])*Lw*s_**2); R_.append(rng.uniform(.06,.095)*(1-.88*s_[:,0]))
m,t,b=mat('Whisker',Base_Color=(.9,.88,.83,1),Roughness=.5); tubes('Tiger_Whiskers',P_,R_,m,['Head']*len(P_),5)
P_,R_,B_=[],[],[]
for sg in (-1,1):
    for up,(x,y,z_,L_,R0,bn) in ((0,(-101.8,5.0,87.0,5.4,1.02,'Head')),(1,(-101.2,4.0,82.8,3.7,.86,'Jaw'))):
        s_=np.linspace(0,1,12); p=np.array([x,MID+sg*y,z_]); dz=1 if up else -1; q=np.stack([p[0]+(.10*L_*s_**2 if not up else .16*L_*s_**2),p[1]+sg*(.05*L_*np.sin(s_*2.2)),p[2]+dz*L_*s_],1); P_.append(q); R_.append(R0*np.clip(1-s_**1.55,.004,1)**.78); B_.append(bn)
for bn,zz,xx,dz,Ln in (('Head',86.9,-104.0,-1,.85),('Jaw',83.8,-103.2,1,.85)):
    for i in range(6):
        u_=(i-2.5)/2.5; s_=np.linspace(0,1,12); L_=Ln*(1+.25*abs(u_)); P_.append(np.stack([xx+1.5*u_*u_-.0*s_,MID+u_*2.2+0*s_,zz+dz*L_*s_],1)); R_.append(.36*np.clip(1-s_**3.2,.05,1)**.6); B_.append(bn)
m,t,b=mat('Tiger_Fang',Base_Color=(.86,.78,.62,1),Roughness=.25,Specular_IOR_Level=.5,Subsurface_Weight=.15,Subsurface_Scale=.6); tubes('Tiger_Fangs',P_,R_,m,B_,12)
# ---------- the Stalk action ----------
old=D.actions.get('Stalk')
if old: D.actions.remove(old)
act=D.actions.new('Stalk'); act.use_fake_user=True; arm.animation_data.action=act; prev={}; par={n:(arm.data.bones[n].parent.name if arm.data.bones[n].parent else None) for n in r.bn}; F_=range(FR[0],FR[1]+1); K={n:[] for n in r.bn}
MSi={n:MS[n] for n in r.bn}
for f in F_:
    pose(r,f/24.); PM={}
    for j,n in enumerate(r.bn): A=np.eye(4); q_=r.Q[j]*r.S[j]; A[:3,:3]=q_; A[:3,3]=r.p[j]-q_@r.h[j]; PM[n]=A@MSi[n]
    for n in r.bn:
        p=par[n]; M=np.linalg.inv(RL[n])@(RL[p]@np.linalg.inv(PM[p]) if p else np.eye(4))@PM[n]; l,q,s_=Matrix(M.tolist()).decompose()
        if n in prev and prev[n].dot(q)<0: q.negate()
        prev[n]=q; K[n].append((*l,*q,*s_))
for n in r.bn: PB[n].rotation_mode='QUATERNION'; PB[n].keyframe_insert('location',frame=FR[0]); PB[n].keyframe_insert('rotation_quaternion',frame=FR[0]); PB[n].keyframe_insert('scale',frame=FR[0])
cb=[cb for ly in act.layers for sp in ly.strips for cb in sp.channelbags][0]
for fc in cb.fcurves:
    n=fc.data_path.split('"')[1]; k={'location':0,'rotation_quaternion':3,'scale':7}[fc.data_path.split('.')[-1]]+fc.array_index; y=np.array([v[k] for v in K[n]]); fc.keyframe_points.clear(); fc.keyframe_points.add(len(y)); fc.keyframe_points.foreach_set('co',np.c_[np.array(F_,float),y].ravel()); fc.keyframe_points.foreach_set('interpolation',np.ones(len(y),np.int32)); fc.update()
arm.animation_data.action_slot=act.slots[0]; sc.frame_start,sc.frame_end=FR; sc.frame_set(FR[0]); bpy.context.view_layer.update()
pose(r,FR[0]/24.); want=r.skin(z['sn']); e=body.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); g=np.empty(len(e.vertices)*3); e.vertices.foreach_get('co',g); print('rig vs solver: max error %.3f cm'%np.abs(g.reshape(-1,3)-want).max())
bpy.data.orphans_purge(do_recursive=True); bpy.ops.wm.save_as_mainfile(filepath=OUT,compress=False); print('saved',OUT)
