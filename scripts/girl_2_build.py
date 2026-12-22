"""blender -b --python girl_2_build.py -- <folder with the Mixamo files> <out.blend> : turns the Mixamo character into our girl.
Body space: x = her left, y = up, z = front, cm (she is ~200 tall here; the armature is scaled to 150 cm)."""
import os,bpy,sys,os,math,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
SRC,OUT=sys.argv[-2:]; rng=np.random.default_rng(5); HEIGHT=150.
nrm=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9); ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1)); lin=lambda c:np.where(np.asarray(c)<=.04045,np.asarray(c)/12.92,((np.asarray(c)+.055)/1.055)**2.4); rgb=lambda *c:lin(np.array(c)/255.); mix=lambda a,b,t:a*(1-t)+b*t
def noise3(P,f,seed): r=np.random.default_rng(seed); return sum(np.sin(P@(r.normal(size=3)*f*k)+r.random()*6.28)/k for k in (1,1.7,2.9,4.3))/2.1
def grid(nu,nv,wrap=False): k=np.arange(nv if wrap else nv-1); a=np.arange(nu-1)[:,None]*nv; j=(k+1)%nv; return np.stack([a+k,a+j,a+nv+j,a+nv+k],-1).reshape(-1,4)
# ---------- load ----------
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.fbx(filepath=SRC+'/girl_Idle.fbx'); so=next(o for o in bpy.data.objects if o.type=='MESH'); arm=so.parent; sm=so.data; arm.animation_data.action.name='Idle'; bpy.data.actions['Idle'].use_fake_user=True
for f,n in (('Fast Run','FastRun'),('Run Look Back','RunLookBack'),('Change Direction','ChangeDirection'),('Running Slide','Slide'),('Running Jump','Jump')):
    p=f'{SRC}/{f}.fbx'
    if not os.path.exists(p): continue
    old=set(bpy.data.objects); bpy.ops.import_scene.fbx(filepath=p); new=[o for o in bpy.data.objects if o not in old]; a=next(o for o in new if o.type=='ARMATURE').animation_data.action; a.name=n; a.use_fake_user=True
    for o in new: bpy.data.objects.remove(o,do_unlink=True)
bpy.context.scene.render.fps=24
BN=[b.name for b in arm.data.bones]; short=lambda n:n.split(':')[-1]; BI={short(n):i for i,n in enumerate(BN)}; NB=len(BN); BH={short(b.name):np.array(b.head_local) for b in arm.data.bones}
V0=np.array([v.co for v in sm.vertices]); gi=[BN.index(g.name) if g.name in BN else -1 for g in so.vertex_groups]; W0=np.zeros((len(V0),NB))
for v in sm.vertices:
    for g in v.groups:
        if gi[g.group]>=0: W0[v.index,gi[g.group]]+=g.weight
POL=[list(p.vertices) for p in sm.polygons]; uvl=np.array([u.uv for u in sm.uv_layers[0].data]); PUV=[uvl[list(p.loop_indices)] for p in sm.polygons]
par=np.arange(len(V0)); E=np.array([e.vertices for e in sm.edges])
while True:
    q=par.copy(); np.minimum.at(q,E[:,0],par[E[:,1]]); np.minimum.at(q,E[:,1],par[E[:,0]]); q=q[q]
    if (q==par).all(): break
    par=q
part=np.unique(par,return_inverse=True)[1]; cnt=np.bincount(part); PS=cnt[part]
im=next(i for i in bpy.data.images if i.name.startswith('file11')); TX=np.empty(im.size[0]*im.size[1]*4,np.float32); im.pixels.foreach_get(TX); TX=TX.reshape(im.size[1],im.size[0],4)[...,:3]
def tex(uv): x=np.clip(uv[:,0]*TX.shape[1]-.5,0,TX.shape[1]-1.01); y=np.clip(uv[:,1]*TX.shape[0]-.5,0,TX.shape[0]-1.01); i,j=x.astype(int),y.astype(int); fx,fy=(x-i)[:,None],(y-j)[:,None]; return (TX[j,i]*(1-fx)+TX[j,i+1]*fx)*(1-fy)+(TX[j+1,i]*(1-fx)+TX[j+1,i+1]*fx)*fy
LR=np.array([BI.get(short(n).replace('Left','#').replace('Right','Left').replace('#','Right') if ('Left' in n or 'Right' in n) else {'Leye':'Reye','Reye':'Leye'}.get(short(n),short(n)),i) for i,n in enumerate(BN)]); XM=.15
def take(fsel): f=[POL[i] for i in fsel]; u=np.unique(np.concatenate(f)); m=-np.ones(len(V0),int); m[u]=np.arange(len(u)); return V0[u].copy(),[m[p].tolist() for p in f],[PUV[i] for i in fsel],W0[u].copy()
def mirror(P,weld=.05,both=True):
    V,F,U,W=P; V2=V.copy(); V2[:,0]=2*XM-V2[:,0]; W2=W[:,LR]; F2=[p[::-1] for p in F]; U2=[u[::-1] for u in U]
    if not both: return V2,F2,U2,W2
    n=len(V); Vn=np.r_[V,V2]; Fn=F+[[i+n for i in p] for p in F2]; idx=np.arange(2*n)
    if weld:
        c=np.where(np.abs(V[:,0]-XM)<weld)[0]; idx[c+n]=c
    return Vn,[[int(idx[i]) for i in p] for p in Fn],U+U2,np.r_[W,W2]
def subdiv(P,lv):
    V,F,U,W=P; me=bpy.data.meshes.new('t'); me.from_pydata(V.tolist(),[],F); uv=me.uv_layers.new(name='u'); uv.data.foreach_set('uv',np.concatenate(U).ravel()); ub=np.where(W.sum(0)>0)[0]
    for b in ub: a=me.attributes.new(f'w{b}','FLOAT','POINT'); a.data.foreach_set('value',W[:,b].astype(np.float32))
    o=bpy.data.objects.new('t',me); bpy.context.scene.collection.objects.link(o); m=o.modifiers.new('s','SUBSURF'); m.levels=m.render_levels=lv; m.boundary_smooth='PRESERVE_CORNERS'; e=o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); n=len(e.vertices); v=np.empty(n*3,np.float32); e.vertices.foreach_get('co',v); v=v.reshape(-1,3).astype(float); lt=np.empty(len(e.polygons),int); e.polygons.foreach_get('loop_total',lt); li=np.empty(len(e.loops),int); e.loops.foreach_get('vertex_index',li); assert (lt==4).all(); f=li.reshape(-1,4); u=np.empty(len(li)*2,np.float32); e.uv_layers['u'].data.foreach_get('uv',u); u=u.reshape(-1,2); uvv=np.zeros((n,2)); uvv[li]=u; w=np.zeros((n,NB))
    for b in ub: x=np.empty(n,np.float32); e.attributes[f'w{b}'].data.foreach_get('value',x); w[:,b]=x
    bpy.data.objects.remove(o,do_unlink=True); bpy.data.meshes.remove(me); return v,f,uvv,w
def normals(V,F): fn=np.cross(V[F[:,2]]-V[F[:,0]],V[F[:,3]]-V[F[:,1]]); N=np.stack([sum(np.bincount(F[:,k],fn[:,j],len(V)) for k in range(4)) for j in range(3)],1); return nrm(N)
fmin=lambda i:min(POL[i],key=lambda j:0)
FP=np.array([PS[p[0]] for p in POL]); FC=np.array([V0[p].mean(0) for p in POL]); FX0=np.array([V0[p][:,0].min() for p in POL]); FX1=np.array([V0[p][:,0].max() for p in POL]); FY0=np.array([V0[p][:,1].min() for p in POL]); FY1=np.array([V0[p][:,1].max() for p in POL])
# ---------- new bones: skirt, hair, spear ----------
def ell(phi,a,bf,bb): z=np.cos(phi); return a*np.sin(phi),np.where(z>0,bf,bb)*z
SK_A=np.arange(12)/12*2*math.pi; SK_Y=[108.,95.,82.,68.]; skr=lambda y:(np.interp(y,[62,82,104,118],[27.5,24.5,20.6,16.0]),np.interp(y,[62,82,104,118],[24,20.5,15.5,13.]),np.interp(y,[62,82,104,118],[24.5,21,15.,11.2]))
HP=[(-7.5,-9.5),(-3.7,-12.2),(.2,-12.8),(4.1,-12.2),(7.9,-9.5)]; HY=[178.,168.,157.5,147.,137.]; HF=[(-9.2,5.),(9.5,5.)]; HFY=[182.,173.5,165.,156.]
bpy.context.view_layer.objects.active=arm; bpy.ops.object.mode_set(mode='EDIT'); eb=arm.data.edit_bones
for b in [b for b in eb if 'Bow' in b.name]: eb.remove(b)
NEW=[]; pre='mixamorig:'
def chain(nm,pts,parent):
    p=eb[pre+parent]
    for i in range(len(pts)-1): b=eb.new(f'{nm}_{i}'); b.head=pts[i]; b.tail=pts[i+1]; b.parent=p; b.use_connect=False; p=b; NEW.append(b.name)
for k,a in enumerate(SK_A): chain(f'Skirt{k:02d}',[(XM+float(ell(a,*skr(y))[0]),y,float(ell(a,*skr(y))[1])) for y in SK_Y],'Hips')
back=lambda x,z,y:(x*(1+.10*(178-y)/40),y,z-1.5-max(0,(170-y))*.06-(1.5 if y<170 else 0))
for k,(x,z) in enumerate(HP): chain(f'HairB{k}',[back(x,z,y) for y in HY],'Head')
for k,(x,z) in enumerate(HF): chain(f'HairF{k}',[(x*(1+(182-y)*.004),y,z+(182-y)*.13) for y in HFY],'Head')
bpy.ops.object.mode_set(mode='OBJECT'); BN2=[b.name for b in arm.data.bones]; keep=[i for i,n in enumerate(BN) if n in BN2]; ALL=[BN[i] for i in keep]+NEW; AI={short(n):i for i,n in enumerate(ALL)}
def widen(W): w=np.zeros((len(W),len(ALL))); w[:,:len(keep)]=W[:,keep]; s=w.sum(1,keepdims=True); bad=s[:,0]<1e-6; w[bad,AI['Hips']]=1; return w/np.where(s<1e-6,1,s)
MATS={}
def mat(name,rough,spec=.3,sheen=0.):
    m=bpy.data.materials.new(name); m.use_nodes=True; t=m.node_tree; b=next(n for n in t.nodes if n.type=='BSDF_PRINCIPLED'); a=t.nodes.new('ShaderNodeAttribute'); a.attribute_name='col'; t.links.new(a.outputs['Color'],b.inputs['Base Color']); b.inputs['Roughness'].default_value=rough; b.inputs['Specular IOR Level'].default_value=spec; MATS[name]=m; return m
skin,cloth,leather,hairm,eyem=mat('Girl_Skin',.55,.25),mat('Girl_Cloth',.85,.15),mat('Girl_Leather',.6,.3),mat('Girl_Hair',.62,.16),mat('Girl_Eye',.12,.5)
if 1: b=next(n for n in skin.node_tree.nodes if n.type=='BSDF_PRINCIPLED'); b.inputs['Subsurface Weight'].default_value=.12; b.inputs['Subsurface Radius'].default_value=(1.,.35,.2); b.inputs['Subsurface Scale'].default_value=.6
def obj(name,V,F,C,W,m,N=None):
    me=bpy.data.meshes.new(name); Fs=F if isinstance(F,list) else [F]; V=np.asarray(V,np.float32); me.vertices.add(len(V)); me.vertices.foreach_set('co',V.ravel()); li=np.concatenate([np.asarray(f).ravel() for f in Fs]).astype(np.int32); sz=np.concatenate([np.full(len(f),np.asarray(f).shape[1]) for f in Fs]); me.loops.add(len(li)); me.loops.foreach_set('vertex_index',li); me.polygons.add(len(sz)); me.polygons.foreach_set('loop_start',np.r_[0,np.cumsum(sz)[:-1]].astype(np.int32)); me.polygons.foreach_set('use_smooth',np.ones(len(sz),bool)); me.update(calc_edges=True); c=np.ones((len(V),4),np.float32); c[:,:3]=C; a=me.color_attributes.new('col','FLOAT_COLOR','POINT'); a.data.foreach_set('color',c.ravel())
    if N is not None: me.normals_split_custom_set_from_vertices(np.asarray(N,np.float32))
    me.materials.append(m); o=bpy.data.objects.new(name,me); bpy.context.scene.collection.objects.link(o); o.parent=arm; W=np.where(W<.01,0,W); W=W/W.sum(1,keepdims=True)
    for b in np.where(W.sum(0)>0)[0]:
        g=o.vertex_groups.new(name=ALL[b]); w=np.round(W[:,b],2); 
        for val in np.unique(w[w>0]): g.add(np.where(w==val)[0].tolist(),float(val),'REPLACE')
    md=o.modifiers.new('Armature','ARMATURE'); md.object=arm; return o
one=lambda n,b:np.eye(len(ALL))[AI[b]][None].repeat(n,0)
# ---------- head: softer, younger face ----------
EL,ER=np.array([4.0,186.7,7.2]),np.array([-3.3,186.7,7.2]); FM=.35; HS=1.06; HPV=np.array([.2,176.,-3.])
def soften(V):
    V=V.copy(); fr=ss(3.,7.,V[:,2])
    for c in (EL,ER):                                          # bigger, rounder eyes
        d=(V-c)[:,:2]/[3.1,2.5]; k=np.exp(-(d**2).sum(1)**2)*fr; V[:,0]+=(V[:,0]-c[0])*.17*k; V[:,1]+=(V[:,1]-c[1])*.52*k+.10*k
    x=V[:,0]-FM; s=np.sign(x); ax=np.abs(x); g=lambda px,py,rx,ry:np.exp(-((ax-px)/rx)**2-((V[:,1]-py)/ry)**2)*fr
    n=np.exp(-(ax/2.3)**2-((V[:,1]-183.)/2.1)**2)*ss(9.5,11.,V[:,2]); V[:,0]-=x*.20*n; V[:,2]-=.75*n; V[:,1]+=.25*n                   # smaller nose
    c=g(5.2,182.2,2.6,2.6); V[:,0]+=s*.38*c; V[:,2]+=.35*c                                                             # rounder cheeks
    j=ss(181.,176.5,V[:,1])*ss(-2.,4.,V[:,2]); V[:,0]-=x*.10*j; V[:,1]+=.75*ss(179.,175.5,V[:,1])*ss(4.,8.,V[:,2])           # softer, shorter chin
    m=g(2.5,179.6,1.1,1.3); V[:,1]+=.20*m; b=np.exp(-((V[:,1]-190.5)/2.)**2)*fr; V[:,2]-=.25*b; return V
PY=np.array([174.2,175.,175.8,176.5,177.3,178.2,179.2,180.3,181.2,181.9,182.5,183.1,183.7,186.,188.2,189.4,191.]); PZ=np.array([5.3,8.4,10.3,10.95,10.95,10.85,11.45,11.5,11.05,11.45,12.35,13.05,13.2,12.0,10.95,10.85,10.3])   # her profile line: chin, lips, nose, brow
JZ=np.array([-4.,-2.,0.,3.,6.,9.,11.]); JY=np.array([182.5,180.6,178.9,177.2,175.9,175.,174.8])                              # jaw line, ear to chin
def smi(v,xs,ys,s=.45):                                       # soft-cornered interpolation
    g=np.arange(xs[0]-3,xs[-1]+3,.05); k=np.exp(-(np.arange(-60,61)*.05/s)**2/2); y=np.interp(g,xs,ys); y=np.convolve(np.pad(y,60,'edge'),k/k.sum(),'valid'); return np.interp(v,g,y)
SHARP=float(os.environ.get('SHARP',.42))                             # 0 = round soft face, 1 = very sharp
def sharpen(V):
    """sharp straight nose, pointed chin, clear jaw line, high cheekbones, lifted almond eyes"""
    V0=V.copy(); V=V.copy(); ax=np.abs(V[:,0]-FM); s=np.sign(V[:,0]-FM); y,z=V[:,1].copy(),V[:,2].copy(); fr=ss(3.,7.,z)
    mid=(ax<.35)&(z>2); b=np.arange(174,191.6,.3); zm=np.array([z[mid&(np.abs(y-q)<.3)].max() for q in b]); dz=smi(y,PY,PZ,.16)-smi(y,b,zm,.12); dz=dz*ss(173.8,174.8,y)*ss(191.4,190.,y)
    w=smi(y,[176.,178.,179.2,181.2,182.,183.2,184.5,187.,189.5],[1.9,2.5,2.4,1.5,1.15,1.05,.90,.85,1.2]); V[:,2]+=dz*np.exp(-(ax/w)**2)*fr
    n=np.exp(-((y-183.)/1.5)**2)*np.exp(-(ax/2.6)**4)*fr; V[:,0]-=s*ax*.27*n; n=ss(183.5,185,y)*ss(189.5,187.5,y)*np.exp(-(ax/2.)**4)*fr; V[:,0]-=s*ax*.16*n     # slim nose
    a=ax.copy(); f2=ss(-3.,2.,z); V[:,0]-=s*a*f2*smi(y,[174.,176.,178.,180.,182.,184.5],[.27,.26,.20,.12,.05,0.],.7)*ss(1.,4.,a+2*ss(179.5,175.5,y))                 # narrow lower face
    d=y-smi(z,JZ,JY,.6); g=ss(-4.5,-1.5,z)*ss(2.2,4.2,a); V[:,0]+=s*g*(.50*np.exp(-((d-.5)/.85)**2)-1.10*np.exp(-((d+2.4)/1.7)**2)); V[:,1]+=g*.55*np.exp(-((d+1.5)/1.2)**2)
    nk=ss(178.5,175.5,y-.35*z)*ss(170.5,173.5,y)*ss(5.,2.,z); V[:,0]-=s*a*.17*nk; V[:,2]-=(z+3.)*.10*nk*(z>-3)                                                  # slim neck
    c=np.exp(-((a-6.9)/1.9)**2-((y-184.3)/1.2)**2)*fr; V[:,0]+=s*.30*c; V[:,2]+=.32*c; c=np.exp(-((a-6.)/1.9)**2-((y-180.9)/1.5)**2)*ss(2,6,z); V[:,0]-=s*.22*c; V[:,2]-=.22*c   # cheekbone and hollow
    V=V0+(V-V0)*SHARP
    for q in (EL,ER):                                          # almond eyes, outer corners up
        e=(V[:,0]-q[0])*np.sign(q[0]-FM); k=np.exp(-((e/3.2)**2+((y-q[1])/2.4)**2)**2)*fr; V[:,1]+=k*(.15*e+.03*np.maximum(e,0)**2+(y-q[1])*.20+.10); V[:,0]+=np.sign(q[0]-FM)*k*e*.13
    V[:,1]-=.95*SHARP*ss(179.2,176.,y)*ss(0.,6.,z)*ss(171.5,174.,y)
    u=np.exp(-(a/5.)**4)*ss(-1.,2.,z)*ss(170.2,172.2,y); V[:,2]-=1.0*u*ss(171.2,173.4,y)*ss(175.4,173.8,y)*ss(8.5,5.,z); V[:,1]+=1.25*u*ss(175.6,174.2,y)*np.exp(-((z-4.6)/2.8)**2); return V                  # tight under the chin
def headscale(V,w): return V+(V-HPV)*(HS-1)*w[:,None]
hw=lambda W:np.clip(W[:,[BI['Head'],BI['HeadTop_End'],BI['Leye'],BI['Reye']]].sum(1),0,1)
P=take(np.where(FP==1063)[0]); P=(headscale(soften(P[0]),hw(P[3])),)+P[1:]; hv,hf,hu,hwt=subdiv(P,3); hv=HPV+(sharpen(HPV+(hv-HPV)/HS)-HPV)*HS; hn=normals(hv,hf)
if (hn[hv[:,2]>9][:,2]).mean()<0: hf=hf[:,::-1]; hn=-hn
sc3=lambda p:HPV+(np.asarray(p)-HPV)*HS; EL2,ER2=sc3(EL+[0,.1,0]),sc3(ER+[0,.1,0]); fm=float(sc3([FM,0,0])[0]); hy=lambda y:176+(y-176)*HS; hz=lambda z:-3+(z+3)*HS
T0=tex(hu); xr=np.abs(hv[:,0]-fm); fr=ss(hz(4.),hz(8.),hv[:,2]); SK=rgb(204,142,108); C=np.repeat(SK[None],len(hv),0); nz=noise3(hv,.35,3)[:,None]; C=C*(1+.045*nz)
red=np.clip((T0[:,0]-T0[:,1])-.5*(T0[:,1]-T0[:,2]),0,1); mr=fr*np.exp(-((xr)/hz(0)*0)**2)*(np.abs(hv[:,1]-hy(179.7))<2.3)*(xr<3.6); sat=(T0[:,0]-T0[:,1])/(T0[:,0]+.05); lip=ss(.30,.42,sat)*fr*(1-ss(.80,1.,((xr/2.80)**2+((hv[:,1]-hy(179.75))/1.75)**2))); print('lips: found',int((lip>.5).sum()),'verts, y',hv[lip>.5][:,1].min() if (lip>.5).any() else None,hv[lip>.5][:,1].max() if (lip>.5).any() else None)
G=lambda px,py,rx,ry:np.exp(-((xr-px)/rx)**2-((hv[:,1]-hy(py))/ry)**2)*fr
def blend(C,c,k): k=np.clip(k,0,1)[:,None]; return C*(1-k)+c*k
C=blend(C,rgb(214,112,92),.42*G(5.4,182.6,2.4,1.9)+.30*G(0,183.0,1.5,1.0)); C=blend(C,rgb(226,176,142),.35*G(0,192.,4.5,2.5)+.4*G(0,185.5,.6,2.2)+.25*G(3.8,184.0,1.6,.7)); C=blend(C,rgb(168,104,82),.55*ss(177.5,174.,hv[:,1])*ss(-4,4,hv[:,2])+.35*ss(9.8,11.,xr)*(hv[:,1]>180)*(hv[:,1]<194))
for c in (EL2,ER2): d=(hv-c)[:,:2]; k=np.exp(-((d[:,0]/3.0)**2+((d[:,1]-1.1)/1.35)**2)**2)*fr; C=blend(C,rgb(172,108,88),.42*k)
C=blend(C,rgb(172,62,58),.88*lip); JD=(hv[:,1]-hy(np.interp((hv[:,2]+3)/HS-3,JZ,JY-.95*SHARP*ss(0,6,JZ))))/HS; C=blend(C,rgb(150,88,66),.42*SHARP*np.exp(-((JD+1.7)/1.3)**2)*ss(hz(-4),hz(0),hv[:,2])+.08*G(6.3,181.4,2.0,1.2)+.14*G(1.5,185.2,.6,2.0)+.25*G(.9,182.2,.8,.35)); C=blend(C,rgb(236,188,152),.22*G(0,185.4,.45,2.3)+.35*G(0,183.3,.4,.4)+.22*np.exp(-((JD-.7)/.6)**2)*ss(hz(-3),hz(1),hv[:,2])*ss(0,2,xr)); st=0
for px,py in ((1.9,183.6),(2.7,184.0),(3.4,183.4),(4.3,184.1),(5.1,183.3),(.9,184.3),(2.3,182.9),(5.8,184.)):              # a few freckles
    for s in (-1,1): d=np.hypot(hv[:,0]-fm-s*(px+.15*s),hv[:,1]-hy(py)-.12*s); C=blend(C,rgb(150,92,66),.20*np.exp(-(d/.12)**2)*fr)
bx=np.clip((xr-1.35)/(6.6-1.35),-.2,1.2); by=hy(188.85)+1.15*np.sin(np.clip(bx,0,1)*math.pi*.78)-.25*bx; bt=.34*(1-ss(.35,1.05,bx)*.75)*ss(-.10,.10,bx); bd=np.abs(hv[:,1]-by)/np.maximum(bt,.02); brow=(1-ss(.55,1.1,bd+.18*np.sin(hv[:,0]*11+hv[:,1]*6)))*(bx>-.1)*(bx<1.1)*fr; C=blend(C,rgb(84,48,36),.60*brow)
# hairline: scalp gets a dark hair colour below the strands
HC=np.array([fm,hy(187.5),hz(-.5)]); phi=np.arctan2(hv[:,0]-HC[0],hv[:,2]-HC[2]); HL=lambda p:np.interp(np.abs(p),np.radians([0,25,50,72,90,112,140,180]),[194.8,194.4,192.3,189.,190.5,186.,179.5,177.]); hl=hy(HL(phi)); ear=(xr>hz(-3)+0*xr+9.6)*(np.abs(hv[:,2]-hz(-1.5))<3.6)*(hv[:,1]<hy(190.)); scalp=ss(-.5,.7,hv[:,1]-hl+.25*np.sin(phi*40))*(1-ear); C=blend(C,rgb(40,27,22),scalp)
head=obj('Girl_Head',hv,hf,C,widen(hwt),skin); BVH=BVHTree.FromPolygons([Vector(p) for p in hv[:]],hf.tolist())
# eyes
ed=np.sort(np.concatenate([hf[:,[0,1]],hf[:,[1,2]],hf[:,[2,3]],hf[:,[3,0]]]),1); ue,ec=np.unique(ed,axis=0,return_counts=True); bd_=ue[ec==1]; LID={}
for nm,c in (('L',EL2),('R',ER2)):
    m=np.hypot(*(hv[bd_].mean(1)-c)[:,:2].T)<4.2; e=bd_[m]; idx=np.unique(e); p=hv[idx]; print('eye opening',nm,len(idx),'x',p[:,0].min().round(2),p[:,0].max().round(2),'y',p[:,1].min().round(2),p[:,1].max().round(2),'z',p[:,2].min().round(2),p[:,2].max().round(2)); LID[nm]=p
B=[]; LASH={}
for nm,c,b in (('L',EL2,'Leye'),('R',ER2,'Reye')):
    p=LID[nm]; w=(p[:,0].max()-p[:,0].min())/2; cx,cy=(p[:,0].max()+p[:,0].min())/2,(p[:,1].max()+p[:,1].min())/2; r=w*1.22; zc=np.median(p[:,2])-r*.80; ce=np.array([cx,cy,zc]); a,t=np.meshgrid(np.linspace(0,1.75,70),np.linspace(0,2*math.pi,72,endpoint=False),indexing='ij'); d=np.stack([np.sin(a)*np.cos(t),np.sin(a)*np.sin(t),np.cos(a)],-1).reshape(-1,3); v=ce+d*r*(1+.03*np.exp(-(a.ravel()/.5)**2))[:,None]; A=a.ravel()*r; t=t.ravel(); IR=w*.60; f=.5+.5*np.sin(t*23+2*np.sin(t*7)); ir=mix(rgb(22,62,44),rgb(92,158,104),(np.clip(.25+.5*f*ss(.35,1.,A/IR)+.45*ss(0,-1,np.sin(t)),0,1))[:,None]); c_=mix(ir,rgb(26,14,12),ss(.80,1.,A/IR)[:,None]); c_=mix(c_,rgb(10,7,8),1-ss(.38,.46,A/IR)[:,None]); k=ss(.98,1.10,A/IR)[:,None]; wh=mix(rgb(240,232,224),rgb(196,160,150),ss(.55,1.3,A/r)[:,None]); c_=c_*(1-k)+wh*k; c_*=(1-.35*ss(.1,.9,(v[:,1]-cy)/w))[:,None]
    for hx,hy_,hr in ((.30,.36,.21),(-.30,-.34,.10)): q=np.hypot(v[:,0]-cx-hx*IR,v[:,1]-cy-hy_*IR)/IR; c_=mix(c_,np.array([1.6,1.6,1.6]),(1-ss(hr*.8,hr*1.1,q))[:,None])
    obj('Girl_Eye_'+nm,v,grid(70,72,True),c_,one(len(v),b),eyem); B.append((b,ce))
    ln_=p[p[:,0].argmin()]*1,p[p[:,0].argmax()]*1; up_=p[p[:,1]>=np.interp(p[:,0],[ln_[0][0],ln_[1][0]],[ln_[0][1],ln_[1][1]])-1e-4]; o_=np.argsort(up_[:,0]); up_=up_[o_]; xs=np.linspace(up_[0,0],up_[-1,0],60); q=np.stack([xs]+[np.interp(xs,up_[:,0],np.convolve(np.pad(up_[:,j],2,'edge'),np.ones(5)/5,'valid')) for j in (1,2)],1); s=1 if nm=='L' else -1; u=(xs-xs[0])/(xs[-1]-xs[0]); u=u if s>0 else 1-u; sp=.10+.55*np.sin(np.clip(u*1.02,0,1)*math.pi*.80)**.8+.05*np.sin(u*46)*np.sin(u*math.pi); o2=np.stack([s*(u-.35)*.95,.35+.55*np.sin(u*math.pi),.85+0*u],1); o2=nrm(o2)*sp[:,None]; dr=nrm(q-ce); v=np.concatenate([q+dr*.12+[0,-.06,0],q+dr*.26+[0,.14,.04],q+dr*.20+o2]); f=grid(3,60); v=v.reshape(3,60,3); fz_=[[(lambda h:h[0][2] if h[0] else -99)(BVH.ray_cast(Vector((a_[0],a_[1],60)),Vector((0,0,-1)))) for a_ in v[r_]] for r_ in (0,1)]; v[0,:,2]=np.maximum(v[0,:,2],np.array(fz_[0])+.05); v[1,:,2]=np.maximum(v[1,:,2],np.array(fz_[1])+.10); dz_=np.maximum(v[1,:,2]-(q+dr*.26)[:,2],0); v[2,:,2]+=dz_; v[:,:,2]=np.stack([np.convolve(np.pad(z_,3,'edge'),np.ones(7)/7,'valid') for z_ in v[:,:,2]])+.03; v=v.reshape(-1,3); LASH[nm]=obj('Girl_Lash_'+nm,v,f,rgb(30,18,16),one(len(v),'Head'),hairm)
bpy.context.view_layer.objects.active=arm; bpy.ops.object.mode_set(mode='EDIT')
for b,ce in B: e=arm.data.edit_bones[pre+b]; l=e.tail-e.head; e.head=ce; e.tail=Vector(ce)+l*.2
bpy.ops.object.mode_set(mode='OBJECT')
# ---------- expressions ----------
def keyed(o,name,V): 
    if not o.data.shape_keys: o.shape_key_add(name='Basis')
    k=o.shape_key_add(name=name); k.data.foreach_set('co',np.asarray(V,np.float32).ravel()); k.slider_min=-.5; k.slider_max=1.3; k.value=0.
def smile(v):
    f=ss(hz(4.),hz(8.),v[:,2]); x=v[:,0]-fm; a=np.abs(x); s=np.sign(x); g=lambda px,py,rx,ry:np.exp(-((a-px)/rx)**2-((v[:,1]-hy(py))/ry)**2)*f; d=np.zeros_like(v); c=g(2.75,179.8,1.35,1.25); d[:,0]+=s*.62*c; d[:,1]+=.72*c; d[:,2]-=.38*c; k=g(4.7,182.9,1.9,1.7); d[:,1]+=.38*k; d[:,2]+=.42*k; d[:,0]+=s*.15*k; m=g(0,179.6,1.6,.9); d[:,1]-=.10*m; e=g(3.7,185.0,2.2,.9); d[:,1]+=.22*e; b=g(3.9,189.3,2.6,1.2); d[:,1]+=.22*b; return v+d
def lidlines(nm):
    p=LID[nm]; cy=(p[:,1].max()+p[:,1].min())/2; xs=np.linspace(p[:,0].min(),p[:,0].max(),30); c0,c1=p[p[:,0].argmin()],p[p[:,0].argmax()]; ln_=np.interp(p[:,0],[c0[0],c1[0]],[c0[1],c1[1]]); a=p[p[:,1]>=ln_-1e-4]; b=p[p[:,1]<=ln_+1e-4]; a=a[np.argsort(a[:,0])]; b=b[np.argsort(b[:,0])]; return xs,np.interp(xs,a[:,0],a[:,1]),np.interp(xs,b[:,0],b[:,1])
def blink(v,only=None):
    w=v.copy()
    for nm in ('L','R'):
        if only and nm!=only: continue
        xs,yu,yl=lidlines(nm); U,Lw=np.interp(v[:,0],xs,yu),np.interp(v[:,0],xs,yl); inx=ss(xs[0]-.9,xs[0]+.1,v[:,0])*ss(xs[-1]+.9,xs[-1]-.1,v[:,0]); mid=(U+Lw)/2; k=np.where(v[:,1]>mid-.02,ss(2.1,.05,v[:,1]-U),0)*inx*(v[:,2]>hz(5)); w[:,1]-=(U-Lw+.04)*k; w[:,2]+=.34*k*np.sin(np.clip((v[:,0]-xs[0])/(xs[-1]-xs[0]),0,1)*math.pi)
    return w
r=np.random.default_rng(8); bv3,bf3,bc3=[],[],[]
for s in (-1,1):
    for i in range(210):
        t=r.random()**.9; x=1.35+5.25*t; th_=.29*(1-ss(.35,1.05,t)*.72)*ss(-.12,.12,t); y=hy(188.85)+1.15*math.sin(t*math.pi*.78)-.25*t+th_*r.uniform(-1,1); an_=math.radians(np.interp(t,[0,.3,1],[30,17,-24])+r.uniform(-4,4)); L_=r.uniform(.75,1.15)*(1-.30*t); n0=len(bv3)
        for q_ in np.linspace(0,1,4):
            for e_ in (-1,1):
                wd=.055*(1-q_)**.7+.004; X=fm+s*(x+math.cos(an_)*L_*q_-math.sin(an_)*wd*e_); Y=y+math.sin(an_)*L_*q_+math.cos(an_)*wd*e_; h=BVH.ray_cast(Vector((X,Y,60)),Vector((0,0,-1))); bv3.append([X,Y,h[0][2]+.05+.07*q_])
        bf3+=[[n0+2*k_,n0+2*k_+1,n0+2*k_+3,n0+2*k_+2] for k_ in range(3)]; bc3+=[r.uniform(.8,1.25)]*8
bv3=np.array(bv3); brows=obj('Girl_Brows',bv3,np.array(bf3),rgb(66,38,28)*np.array(bc3)[:,None],one(len(bv3),'Head'),hairm); keyed(brows,'Smile',smile(bv3)); keyed(brows,'Blink',bv3)
keyed(head,'Smile',smile(hv)); keyed(head,'Blink',blink(hv))
for nm in ('L','R'):
    o=LASH[nm]; v=np.empty(len(o.data.vertices)*3,np.float32); o.data.vertices.foreach_get('co',v); v=v.reshape(-1,3).astype(float); n_=60; b=v.copy(); xs,yu,yl=lidlines(nm); dy=np.interp(v[:n_,0],xs,yu-yl); b[:,1]-=np.tile(dy,3); b[2*n_:,1]-=.55*np.sin(np.linspace(0,1,n_)*math.pi); b[:,2]+=.30; keyed(o,'Smile',v+[0,.04,0]); keyed(o,'Blink',b)
# ---------- arms, hands, legs ----------
def recol(uv,V,kind):
    t=tex(uv); s=(t.max(1)-t.min(1))/(t.max(1)+.02); l=t.mean(1); sk=ss(.28,.40,s)*(t[:,0]>t[:,2]+.05); base=SK*(1+.05*noise3(V,.3,4)[:,None])*(.80+.34*(l/.62).clip(.5,1.3))[:,None]; oth=np.clip(l/(.75 if kind=='hand' else .13),.35,1.25)[:,None]*(rgb(150,118,88) if kind=='hand' else rgb(64,46,38)); sk=np.where(V[:,1]<97,1.,sk) if kind=='leg' else sk; base=SK*(1+.05*noise3(V,.3,4)[:,None])*(1-.10*ss(99,90,V[:,1]))[:,None] if kind=='leg' else base; out=base*sk[:,None]+oth*(1-sk[:,None]); hm=ss(70.2,71.,V[:,1]+.6*np.sin(np.arctan2(np.abs(V[:,0])-12.2,V[:,2])*9))[:,None] if kind=='leg' else None; return out if hm is None else out*(1-hm)+rgb(58,44,38)*(1+.14*noise3(V,.7,6)[:,None])*(.72+.28*ss(70.5,72.5,V[:,1]))[:,None]*hm
h=take(np.where((FP==430))[0]); h=mirror(h,0); v,f,u,w=subdiv(h,2); n=normals(v,f); s=np.sign((n*(v-[0,162.8,-5.]))[np.abs(v[:,0])<80][:,1:].sum(1).mean()); f=f if s>0 else f[:,::-1]; obj('Girl_Hands',v,f,recol(u,v,'hand'),widen(w),skin)
FS=np.array([(lambda c:(c.max()-c.min())/(c.max()+.02))(tex(PUV[i]).mean(0)) if FP[i]==1376 else 0 for i in range(len(POL))]); ua=take(np.where((FP==1376)&(FX1<-19)&(FX0>-49)&(FS>.33))[0]); c=np.concatenate([tex(x).mean(0)[None] for x in ua[2]]); ua=mirror(ua,0); v,f,u,w=subdiv(ua,2); n=normals(v,f); s=np.sign((n*(v-[0,162.8,-5.4]))[:,1:].sum(1).mean()); f=f if s>0 else f[:,::-1]; obj('Girl_UpperArms',v,f,recol(u,v,'arm'),widen(w),skin)
lg=take(np.where((FP==334)&(FX0>.0)&(FY1<113))[0]); q=ss(94,104,lg[0][:,1])[:,None]; lg=(lg[0]*(1-.09*q*[1,0,1]),)+lg[1:]; lg=mirror(lg,.35); v,f,u,w=subdiv(lg,2); n=normals(v,f); k=v[:,1]<90; s=np.sign((n[k]*np.c_[np.abs(v[k,0])*0+v[k,0]-np.sign(v[k,0])*12.2,0*v[k,0],v[k,2]+1.]).sum(1).mean()); f=f if s>0 else f[:,::-1]; v=v+normals(v,f)*(.45*ss(70.,71.2,v[:,1]))[:,None]; obj('Girl_Legs',v,f,recol(u,v,'leg'),widen(w),skin)
def ringloft(cx,cz,y,ax_,bf,bb,n=72): t=np.arange(n)/n*2*math.pi; return np.stack([cx[:,None]+ax_[:,None]*np.sin(t),np.repeat(y[:,None],n,1),cz[:,None]+np.where(np.cos(t)>0,bf[:,None],bb[:,None])*np.cos(t)],-1),t
def legw(y,s): k=ss(66,56,y)[:,None]; a=ss(15,8,y)[:,None]; S='Left' if s>0 else 'Right'; e=np.eye(len(ALL)); return e[AI[S+'UpLeg']]*(1-k)+(e[AI[S+'Leg']]*(1-a)+e[AI[S+'Foot']]*a)*k
bt=take(np.where((FP==625)&(FC[:,0]>0)&(FY1<13.5))[0]); bt=mirror(bt,0); v,f,u,w=subdiv(bt,1); l=tex(u).mean(1); C=(rgb(70,48,36)*(1-0)+0)*np.clip(.65+1.6*l,.5,1.5)[:,None]; C=np.where((v[:,1]<1.6)[:,None],rgb(40,30,26),C); obj('Girl_Feet',v,[f],C*(1+.10*noise3(v,.5,8)[:,None]),widen(w),leather)
for s,S in ((1,'Left'),(-1,'Right')):
    cx=XM+s*(12.2-XM); y=np.linspace(57,14,60); X,t=ringloft(np.full(60,cx),np.interp(y,[14,30,45,57],[-3.8,-3.4,-3.0,-1.6]),y,np.interp(y,[14,20,27,38,46,57],[3.1,3.2,3.8,4.7,4.9,5.1]),np.interp(y,[14,27,40,57],[3.4,4.0,4.8,5.6]),np.interp(y,[14,20,27,38,46,57],[3.5,3.8,4.9,6.1,6.0,5.5])); v=X.reshape(-1,3); obj('Girl_Calf_'+S,v,grid(60,72,True)[:,::-1],SK*(1+.05*noise3(v,.3,4)[:,None])*(1-.12*ss(30,20,v[:,1]))[:,None],legw(v[:,1],s),skin)
    y=np.linspace(33,7,130); X,t=ringloft(np.full(130,cx),np.interp(y,[7,14,33],[-3.6,-3.9,-3.5]),y,np.interp(y,[7,12,18,26,31,33],[4.9,4.3,4.2,4.9,5.6,5.4]),np.interp(y,[7,12,18,26,31,33],[6.3,4.6,4.3,4.9,5.5,5.3]),np.interp(y,[7,12,18,26,31,33],[5.5,4.6,4.8,6.0,6.8,6.6])); th=np.repeat(t[None],130,0); Y=np.repeat(y[:,None],72,1); bw=((Y+3.0*np.sin(th+s)*1.0)/3.3)%1; wr=(np.abs(bw-.5)*2)**5*(Y<30); cu=ss(28.5,30.,Y); N=np.stack([np.sin(th),0*th,np.cos(th)],-1); X=X+N*(.55*(1-wr)*(1-cu)+cu*(.7+.35*noise3(X.reshape(-1,3),1.4,12).reshape(X.shape[:2])))[...,None]; C=rgb(98,72,52)*(1-.55*wr[...,None])*(1+.12*noise3(X.reshape(-1,3),.6,13).reshape(X.shape[:2]+(1,))); C=mix(C,rgb(168,140,108)*(1+.18*np.sin(th*31+Y*5))[...,None],cu[...,None]); v=X.reshape(-1,3); obj('Girl_BootWrap_'+S,v,grid(130,72,True)[:,::-1],C.reshape(-1,3),legw(v[:,1],s),cloth)
    x=np.linspace(33,60,60); t=np.arange(40)/40*2*math.pi; Xg,th=np.meshgrid(x,t,indexing='ij'); r=np.interp(x,[33,40,47,60],[3.35,3.35,3.45,3.4])[:,None]; v=np.stack([XM+s*(Xg-XM),162.9+r*np.cos(th),-5.4+r*np.sin(th)*1.08],-1).reshape(-1,3); k=ss(42.,51.5,Xg.ravel())[:,None]; f=grid(60,40,True); obj('Girl_Elbow_'+S,v,f if s<0 else f[:,::-1],SK*(1+.05*noise3(v,.3,4)[:,None]),one(len(v),S+'Arm')*(1-k)+one(len(v),S+'ForeArm')*k,skin)
    # arm wraps
    x=np.linspace(43,71,150); t=np.arange(64)/64*2*math.pi; Xg,th=np.meshgrid(x,t,indexing='ij'); r=np.interp(x,[43,50,60,71],[3.75,4.15,4.0,3.45])[:,None]; bw=((Xg+2.2*np.sin(th+.6))/3.0)%1; wr=(np.abs(bw-.5)*2)**5; ends=1-ss(0,.8,np.minimum(Xg-43,71-Xg)); rr=r+.38*(1-wr)-.7*ends; X=np.stack([XM+s*(Xg-XM),163.2+rr*np.cos(th)*.92,np.interp(Xg,[43,71],[-5.5,-5.1])+rr*np.sin(th)*1.02],-1); v=X.reshape(-1,3); C=rgb(84,60,48)*(1-.5*wr[...,None])*(1+.15*noise3(v,.7,15).reshape(X.shape[:2]+(1,))); k=ss(44.,49.4,Xg.ravel())[:,None]; W=one(len(v),S+'Arm')*(1-k)+one(len(v),S+'ForeArm')*k; f=grid(150,64,True); obj('Girl_ArmWrap_'+S,v,f if s<0 else f[:,::-1],C.reshape(-1,3),W,cloth)
# ---------- red top: one clean shell over both shoulders ----------
bd=take(np.where((FP==1376)&(FX1<XM+.6)&(FX0>-40)&(FC[:,1]>112))[0]); bm=mirror(bd,0); sv=bm[0]; bv=BVHTree.FromPolygons([Vector(p) for p in sv],bm[1]); srcV=np.r_[sv,lg[0]]; srcW=np.r_[bm[3],lg[3]]
def cast(o,d,far=60):
    h=bv.ray_cast(Vector(o)+Vector(d)*far,-Vector(d),far); return (Vector(o)-h[0]).length if h[0] else np.nan
def fill(R):
    for r in R:
        b=np.isnan(r)
        if b.any() and not b.all(): i=np.arange(len(r)); r[b]=np.interp(i[b],i[~b],r[~b],period=len(r))
    return R
def blur(R,a,b):
    for _ in range(a): R=.5*R+.25*(np.roll(R,1,1)+np.roll(R,-1,1))
    for _ in range(b): R[1:-1]=.5*R[1:-1]+.25*(R[2:]+R[:-2])
    return R
ys=np.arange(114,163.1,1.5); t=np.arange(72)/72*2*math.pi; R=np.array([[cast((XM,y,0.),(math.sin(a),0,math.cos(a))) for a in t] for y in ys]); R=np.where(R>21,np.nan,R); R=fill(R)
for i in range(len(R)):
    if np.isnan(R[i]).all(): R[i]=R[i-1]
R=np.minimum(R,np.interp(ys,[114,125,140,150,158,163],[16,15,16.,17.5,18.5,17.])[:,None]); fz=np.cos(t)>0; R=(R+R[:,(-np.arange(72))%72])/2; R=blur(R,5,5); R=R*(1-.13*np.maximum(np.cos(t),0)**2*np.exp(-((ys-149)/9)**2)[:,None]); TV=np.stack([XM+R*np.sin(t),np.repeat(ys[:,None],72,1),R*np.cos(t)],-1).reshape(-1,3); TF=[q for q in grid(len(ys),72,True)[:,::-1].tolist()]+[list(range(72)),list(range(len(TV)-1,len(TV)-73,-1))]
parts=[(TV,TF)]
for s in (-1,1):
    xs=np.arange(4,37.1,1.5); a_=np.arange(48)/48*2*math.pi; A=np.array([[cast((s*max(x,19.),163.,-5.4),(0,math.cos(a),math.sin(a)),25) for a in a_] for x in xs]); A=np.where(A>9.,np.nan,A); A=np.nan_to_num(fill(A),nan=4.6); A=np.clip(A,3.2,6.6); A=blur(A,4,4); cy=np.interp(xs,[4,12,20,37],[163.4,162.6,162.9,162.9]); k=np.interp(xs,[4,10,18],[.95,1.,1.])[:,None]; v=np.stack([np.repeat((XM+s*(xs-XM))[:,None],48,1),cy[:,None]+A*k*np.cos(a_),-5.2+A*k*np.sin(a_)],-1).reshape(-1,3); f=grid(len(xs),48,True); f=f if s<0 else f[:,::-1]; parts.append((v,f.tolist()+[list(range(48)) if s>0 else list(range(47,-1,-1)),list(range(len(v)-48,len(v)))[::-1 if s>0 else 1]]))
n=0; av,af=[],[]
for v,f in parts: av.append(v); af+= [[i+n for i in q] for q in f]; n+=len(v)
me=bpy.data.meshes.new('t'); me.from_pydata(np.concatenate(av).tolist(),[],af); o=bpy.data.objects.new('t',me); bpy.context.scene.collection.objects.link(o); m=o.modifiers.new('r','REMESH'); m.mode='VOXEL'; m.voxel_size=.62; m=o.modifiers.new('s','SMOOTH'); m.iterations=14; m.factor=.5; e=o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); tv=np.array([x.co for x in e.vertices]); tf=np.array([list(p.vertices) for p in e.polygons]); bpy.data.objects.remove(o,do_unlink=True); tn=normals(tv,tf); s=np.sign((tn*(tv-[XM,145,0]))[np.abs(tv[:,1]-140)<8].sum(1).mean()); tf=tf if s>0 else tf[:,::-1]; tn=tn*s; print('top shell verts',len(tv))
fold=.55*noise3(tv*[1,.35,1],.42,21)*ss(118,128,tv[:,1])+.35*np.sin(tv[:,1]*1.5+2.2*np.sin(np.arctan2(tv[:,0],tv[:,2])*3))*ss(130,120,tv[:,1]); slv=ss(20,33,np.abs(tv[:,0]-XM)); tv=tv+tn*(.75+.42*fold+slv*(.75+.30*np.sin(np.arctan2(tv[:,1]-163,tv[:,2]+5)*7))+.25*ss(168,160,tv[:,1]))[:,None]
nk=np.hypot((tv[:,0]-XM)/8.2,(tv[:,2]+3.6)/9.2); vee=np.abs(tv[:,0]-XM)/np.maximum((tv[:,1]-154.)*.42,.01); cut=((nk<1)&(tv[:,1]>163.5))|((vee<1)&(tv[:,2]>0)&(tv[:,1]>154))|(np.abs(tv[:,0]-XM)>34+.9*np.sin(np.arctan2(tv[:,1]-163,tv[:,2]+5)*5))|(tv[:,1]<115.6); TVB=BVHTree.FromPolygons([Vector(p) for p in tv],tf.tolist()); keepf=~cut[tf].any(1); tf2=tf[keepf]
def knn(V,sV,sW,k=7,it=0,F=None):
    W=np.empty((len(V),sW.shape[1]))
    for i in range(0,len(V),2000): d=((V[i:i+2000,None]-sV[None])**2).sum(-1); j=np.argpartition(d,k,1)[:,:k]; w=1/(np.take_along_axis(d,j,1)+.3); w/=w.sum(1,keepdims=True); W[i:i+2000]=(sW[j]*w[...,None]).sum(1)
    if F is not None:
        for _ in range(it):
            S=np.zeros_like(W); c=np.zeros(len(V))
            for a,b in ((0,1),(1,2),(2,3),(3,0)):
                for p,q in ((a,b),(b,a)): np.add.at(S,F[:,p],W[F[:,q]]); c+=np.bincount(F[:,p],minlength=len(V))
            W=.4*W+.6*S/np.maximum(c,1)[:,None]
    return W
tw=widen(knn(tv,srcV,srcW,it=12,F=tf)); u=np.unique(tf2); mp=-np.ones(len(tv),int); mp[u]=np.arange(len(u)); RED=(rgb(112,32,40),rgb(172,66,66)); q=np.clip(.45+.35*fold+.22*noise3(tv,.9,22)+.15*np.sin(tv[:,1]*6+tv[:,0]*1.2),0,1)[:,None]; C=mix(*RED,q)*(1-.35*ss(121,115,tv[:,1]))[:,None]; TOP=(u,mp,tf2,C)
def tube(P,r,n=8,closed=False,flat=1.):
    P=np.asarray(P,float); T=nrm(np.roll(P,-1,0)-np.roll(P,1,0)) if closed else nrm(np.gradient(P,axis=0)); U=nrm(np.cross(T,[.13,.21,.97])); w=np.cross(T,U); a=np.arange(n)/n*2*math.pi; r=np.broadcast_to(r,(len(P),))[:,None,None]; V=(P[:,None]+(U[:,None]*np.cos(a)[:,None]+w[:,None]*np.sin(a)[:,None]*flat)*r).reshape(-1,3); f=grid(len(P)+closed,n,True)%len(V); return V,f
def hem(name,P,r,c,closed=True): 
    P=np.array(P)
    for _ in range(3): P=.5*P+.25*(np.roll(P,1,0)+np.roll(P,-1,0)) if closed else np.r_[P[:1],.5*P[1:-1]+.25*(P[2:]+P[:-2]),P[-1:]]
    v,f=tube(P,r,8,closed); i=((v[:,None]-tv[None,::3])**2).sum(-1).argmin(1); obj(name,v,f,c*(1+.12*noise3(v,1.2,30)[:,None]),tw[::3][i],leather)
def drop(x,z,y0=185,d=(0,-1,0)): h=TVB.ray_cast(Vector((x,y0,z)),Vector(d)); return np.array(h[0]) if h[0] else None
rim=[]
for a in np.linspace(0,2*math.pi,72,endpoint=False):                # neckline with a small V at the front
    x,z=XM+8.4*math.sin(a),-3.6+9.4*math.cos(a); v_=max(0,1-abs(((a+math.pi)%(2*math.pi))-math.pi)/.62)
    if v_>0: y=mix(165.,154.3,v_); w=(y-154.)*.42; h=TVB.ray_cast(Vector((XM+math.copysign(max(w,.05),math.sin(a)),y,40)),Vector((0,0,-1))); p=np.array(h[0])
    else: p=drop(x,z); p=p if p is not None else rim[-1]
    rim.append(p)
rims=[np.array(rim)]; hem('Girl_NeckHem',rim,.60,rgb(74,48,38))
for i,(y,s) in enumerate(((156.5,1),(158.8,-1),(161.,1))):                                  # laces across the V
    w=(y-154)*.42+.7; a=np.array(TVB.ray_cast(Vector((XM-w*s,y-.9,40)),Vector((0,0,-1)))[0]); b=np.array(TVB.ray_cast(Vector((XM+w*s,y+.9,40)),Vector((0,0,-1)))[0]); u=np.linspace(0,1,12)[:,None]; hem(f'Girl_Lace_{i}',a*(1-u)+b*u+[0,0,.45]+np.sin(u*math.pi)*[0,0,.35],.22,rgb(170,138,98),False)
for s,S in ((1,'L'),(-1,'R')):
    P=[]
    for a in np.linspace(0,2*math.pi,48,endpoint=False): d=Vector((0,math.cos(a),math.sin(a))); o_=Vector((XM+s*(33.3+.7*math.sin(a*5)),163.,-5.2)); h=TVB.ray_cast(o_+d*20,-d); P.append(np.array(h[0]) if h[0] else np.array(o_+d*6))
    hem('Girl_SleeveHem_'+S,P,.5,rgb(120,34,38))
    rims.append(np.array(P))
# snap the cut edges of the cloth to the hems
ed=np.sort(np.concatenate([tf2[:,[0,1]],tf2[:,[1,2]],tf2[:,[2,3]],tf2[:,[3,0]]]),1); ue,ec=np.unique(ed,axis=0,return_counts=True); bi=np.unique(ue[ec==1]); fine=np.concatenate([np.concatenate([r_*(1-t)+np.roll(r_,-1,0)*t for t in (0,.25,.5,.75)]) for r_ in rims]); d=((tv[bi][:,None]-fine[None])**2).sum(-1); j=d.argmin(1); near=d.min(1)<9; tv[bi[near]]=fine[j[near]]; u,mp,tf2,C=TOP; obj('Girl_Top',tv[u],mp[tf2],C[u],tw[u],cloth)
# neck/chest skin that shows in the V: one closed sheet from the neck down, always just inside the cloth
lo=np.unique(bd_); lo=lo[hv[lo,1]<176]; nc=hv[lo].mean(0); an=np.arctan2(hv[lo,0]-nc[0],hv[lo,2]-nc[2]); o_=np.argsort(an); lo,an=lo[o_],an[o_]; th=np.linspace(-math.pi,math.pi,96,endpoint=False); pr=lambda y:np.interp(th,an,y,period=2*math.pi); nr=pr(np.hypot(hv[lo,0]-nc[0],hv[lo,2]-nc[2])); ny=pr(hv[lo,1]); print('neck ring',len(lo),nc.round(2),'r',nr.min().round(2),nr.max().round(2),'y',ny.min().round(2),ny.max().round(2))
bib=[]; bw=[]; hw_=widen(hwt); lw=hw_[lo][np.abs((th[:,None]-an[None]+math.pi)%(2*math.pi)-math.pi).argmin(1)]
for k,t in enumerate(np.linspace(0,1,34)):
    y=ny+.12-(ny+.12-149.)*t; dn=np.maximum(ny-y,0); r=nr*.998-.10*(k==0)+.62*dn**.92; row=[]
    for i_ in range(96):
        dx,dz=math.sin(th[i_]),math.cos(th[i_]); r_=r[i_]; y_=y[i_]
        if dn[i_]>0:
            h=TVB.ray_cast(Vector((nc[0]+dx*40,y_,nc[2]+dz*40)),Vector((-dx,0,-dz)))
            if h[0] and y_<162.5: r_=min(r_,40-h[3]-.75)
            r_=max(r_,1.)
        row.append([nc[0]+dx*r_,y_,nc[2]+dz*r_])
    bib.append(row)
bib=np.array(bib)
def under(b):                                                   # keep it below the shoulders of the cloth, outside the neck hole
    for q_ in b[2:].reshape(-1,3):
        if math.hypot((q_[0]-XM)/8.2,(q_[2]+3.6)/9.2)>.93:
            H=drop(q_[0],q_[2])
            if H is not None: q_[1]=min(q_[1],H[1]-.75)
for z_ in range(3):
    under(bib)
    for _ in range(5): bib[2:-1]=.5*bib[2:-1]+.25*(bib[3:]+bib[1:-2]); bib[2:]=.5*bib[2:]+.25*(np.roll(bib[2:],1,1)+np.roll(bib[2:],-1,1))
under(bib)
bv_=bib.reshape(-1,3); near=((bv_[:,None]-tv[None,::3])**2).sum(-1).argmin(1); bw=tw[::3][near]; k=np.repeat(np.clip(1-(np.arange(34)-1)/5,0,1),96)[:,None]; bw=bw*(1-k)+np.tile(lw,(34,1))*k
obj('Girl_Chest',bv_,grid(34,96,True)[:,::-1],SK*(.97+.05*noise3(bv_,.3,4)[:,None]),bw,skin)
# ---------- skirt ----------
SA=np.eye(len(ALL))
def skw(phi,y):
    k=(phi%(2*math.pi))/(2*math.pi)*12; i=np.floor(k).astype(int)%12; f=(k-np.floor(k)); f=f*f*(3-2*f); W=np.zeros((len(y),len(ALL))); g=np.interp(y,[SK_Y[3],(SK_Y[2]+SK_Y[3])/2,(SK_Y[1]+SK_Y[2])/2,(SK_Y[0]+SK_Y[1])/2,SK_Y[0]+3],[3,3,2,1,0]); r=np.arange(len(y))
    for ch,wc in ((i,1-f),((i+1)%12,f)):
        lo=np.floor(g).astype(int).clip(0,3); fr=g-lo
        for l,wl in ((lo,1-fr),((lo+1).clip(0,3),fr)):
            col=np.where(l==0,AI['Hips'],np.array([[AI[f'Skirt{c:02d}_{s}'] for s in (0,0,1,2)] for c in range(12)])[ch,l]); W[r,col]+=wc*wl
    return W
def skirt(name,off,hemf,cols,seed,p0=0,p1=2*math.pi,nu=70,nv=360,pl=1.):
    closed=p1-p0>6.2; ph=np.linspace(p0,p1,nv,endpoint=not closed); q=np.linspace(0,1,nu)[:,None]; y=117.5-(117.5-hemf(ph))[None]*q; a,bf,bb=skr(y); P=np.repeat(ph[None],nu,0); pt=pl*(.25+1.7*q**1.3)*(.6*np.sin(P*14+2*np.sin(P*3+seed))+.4*np.sin(P*23+seed)); x,z=ell(P,a+off+pt,bf+off+pt,bb+off+pt); v=np.stack([XM+x,y,z],-1).reshape(-1,3); n=noise3(v*[1,.4,1],.5,seed); m=np.clip(.45+.30*pt.ravel()/pl+.35*n,0,1)[:,None]; C=mix(cols[0],cols[1],m); e=ss(.93,1.,np.repeat(q,nv,1).ravel()); C=mix(C,cols[0]*.55,e[:,None]*.7); f=grid(nu,nv,closed); return obj(name,v,f[:,::-1],C,skw(P.ravel(),y.ravel()),cloth)
def ragged(base,amp,seed,teeth=34):
    r=np.random.default_rng(seed); k=np.sort(r.random(teeth))*2*math.pi; d=base+amp*r.uniform(-1,1,teeth); k=np.r_[k-1e-3,k+1e-3]; o=np.argsort(k); return lambda p:np.interp(p%(2*math.pi),k[o],np.r_[d,d+r.uniform(2,6,teeth)*r.choice([-1,1],teeth)][o],period=2*math.pi)+.5*np.sin(p*57)+.35*np.sin(p*131)
skirt('Girl_SkirtUnder',.0,ragged(76,5,1),(rgb(44,32,27),rgb(78,58,46)),1)
for i,(a,w,h) in enumerate(((-.35,1.05,82),(.95,1.0,76),(2.1,1.15,70),(3.25,1.05,66),(4.25,1.1,71),(5.2,1.0,78))): g=ragged(h,4.5,10+i,46); p0,p1=a-w*.62,a+w*.62; skirt(f'Girl_SkirtFlap_{i}',.75+.35*(i%2),(lambda p,g=g,p0=p0,p1=p1:g(p)+9*(np.abs((p-(p0+p1)/2)/((p1-p0)/2))**5)),((rgb(62,45,36),rgb(106,80,62)) if i%2 else (rgb(70,51,40),rgb(118,90,68))),20+i,p0,p1,64,90,.8)
# ---------- belt, buckle, pouch, chest strap ----------
def belt(name,y0,y1,off,col,tilt=0.,wr=1.):
    q=np.linspace(-1,1,14)[:,None]; ph=np.linspace(0,2*math.pi,160,endpoint=False)[None]; y=(y0+y1)/2+(y1-y0)/2*q+tilt*np.sin(ph+.6); P=np.repeat(ph,14,0); a,bf,bb=skr(y); th=.9*(1-np.abs(q)**6); x,z=ell(P,a+off+th,bf+off+th,bb+off+th); v=np.stack([XM+x,y+0*x,z],-1).reshape(-1,3); C=col*(1+.16*noise3(v,.6,40)[:,None])*(1-.35*(np.abs(np.repeat(q,160,1)).ravel()**8))[:,None]; k=ss(114,121,v[:,1])[:,None]*.6; return obj(name,v,grid(14,160,True)[:,::-1],C,one(len(v),'Hips')*(1-k)+one(len(v),'Spine')*k,leather)
belt('Girl_Belt',113.6,120.4,1.1,rgb(66,44,34)); belt('Girl_BeltThin',111.8,113.9,1.7,rgb(104,74,50),1.2)
def ball(c,r,n=24,m=36,p=1.): a,t=np.meshgrid(np.linspace(0,math.pi,n),np.linspace(0,2*math.pi,m,endpoint=False),indexing='ij'); sg=lambda x:np.sign(x)*np.abs(x)**p; d=np.stack([sg(np.sin(a))*sg(np.cos(t)),sg(np.cos(a)),sg(np.sin(a))*sg(np.sin(t))],-1); return (np.array(c)+d*np.array(r)).reshape(-1,3),grid(n,m,True)
def rotY(v,c,a): c=np.array(c); q=v-c; return np.stack([q[:,0]*math.cos(a)+q[:,2]*math.sin(a),q[:,1],-q[:,0]*math.sin(a)+q[:,2]*math.cos(a)],1)+c
ang=-1.95; px,pz=XM+20.6*math.sin(ang),15.*math.cos(ang); v,f=ball((px,106.5,pz),(5.2,5.8,2.9),30,44,.55); v[:,1]-=.5*(v[:,1]<104); v=rotY(v,(px,0,pz),ang); C=rgb(112,78,52)*(1+.16*noise3(v,.5,41)[:,None]); obj('Girl_Pouch',v,f,C,one(len(v),'Hips'),leather); v,f=ball((px+1.0*math.sin(ang),109.2,pz+1.0*math.cos(ang)),(5.6,4.0,3.0),24,44,.6); v=rotY(v,(px,0,pz),ang); obj('Girl_PouchFlap',v,f,rgb(80,54,40)*(1+.14*noise3(v,.6,42)[:,None]),one(len(v),'Hips'),leather); v,f=ball((px+4.1*math.sin(ang),106.6,pz+4.1*math.cos(ang)),(.9,.9,.7),14,18); obj('Girl_PouchBead',v,f,rgb(220,204,172),one(len(v),'Hips'),leather)
t=np.linspace(0,2*math.pi,40,endpoint=False); v,f=tube(np.stack([XM+3.0*np.cos(t),117+2.7*np.sin(t),np.full(40,15.9)],1),.55,8,True); obj('Girl_Buckle',v,f,rgb(196,176,138),one(len(v),'Hips')*.6+one(len(v),'Spine')*.4,leather)
sp=[]                                                             # strap for the spear: over her left shoulder, under her right arm
for a in np.linspace(0,2*math.pi,120,endpoint=False):
    n_=nrm(np.array([[.72,.62,.0]]))[0]; e1=np.array([0,0,1.]); e2=np.cross(n_,e1); c=np.array([XM-1.,147.,-1.5]); d=e1*math.cos(a)+e2*math.sin(a); h=TVB.ray_cast(Vector(c+d*60),Vector(-d)); sp.append(np.array(h[0]) if h[0] else c+d*15)
sp=np.array(sp)
for _ in range(6): sp=.5*sp+.25*(np.roll(sp,1,0)+np.roll(sp,-1,0))
T=nrm(np.roll(sp,-1,0)-np.roll(sp,1,0)); O=nrm(sp-sp.mean(0)); O=nrm(O-T*(O*T).sum(1,keepdims=True)); Bn=np.cross(T,O); q=np.linspace(-1,1,9); v=(sp[:,None]+O[:,None]*(.45+.45*(1-np.abs(q)**4))[None,:,None]+Bn[:,None]*(q*1.55)[None,:,None]).reshape(-1,3); f=grid(121,9)%len(v); i=((v[:,None]-tv[None,::3])**2).sum(-1).argmin(1); C=rgb(78,52,38)*(1+.15*noise3(v,.7,44)[:,None])*(1-.3*np.tile(np.abs(q)**6,120))[:,None]; nn=normals(v,f); f=f if (nn*np.repeat(O,9,0)).sum()>0 else f[:,::-1]; obj('Girl_Strap',v,f,C,tw[::3][i],leather)
# ---------- hair ----------
allv=np.r_[hv,tv]; allf=hf.tolist()+(tf+len(hv)).tolist(); COL=BVHTree.FromPolygons([Vector(p) for p in allv],allf)
HR=np.array([9.9,12.75,11.7])*HS
sel=np.where((scalp>.6)&(hn[:,1]>-.75))[0]; 
fa=hf[np.isin(hf,sel).all(1)]; ar=np.linalg.norm(np.cross(hv[fa[:,2]]-hv[fa[:,0]],hv[fa[:,3]]-hv[fa[:,1]]),axis=1); NS=9500; j=rng.choice(len(fa),NS,p=ar/ar.sum()); a,b=rng.random((2,NS,1)); q=hv[fa[j]]; root=(q[:,0]*(1-a)+q[:,1]*a)*(1-b)+(q[:,3]*(1-a)+q[:,2]*a)*b; rn=hn[fa[j,0]]
NC=300; ci=rng.choice(NS,NC,replace=False); cl=((root[:,None]-root[ci][None])**2).sum(-1).argmin(1); cr=rng.random((NC,6))
rq=(root-HC)/HR; rq=rq/np.linalg.norm(rq,axis=1,keepdims=True); sd=np.where(np.abs(root[:,0]-fm-2.6)<.25,rng.choice([-1,1],NS),np.sign(root[:,0]-fm-2.6)); rp=np.arctan2(rq[:,0],rq[:,2]); ap=np.abs(rp); th0=np.arccos(np.clip(rq[:,1],-1,1)); front=ap<1.2; fore=front&(cr[cl,0]<.36)&(th0>.35); K=28; KH=13; lay=.40+1.55*rng.random(NS)**.8; dg=math.pi/180
# every strand: sweep round the head from its root to an exit angle, then hang
pe=np.where(fore,np.interp(ap,[0,1.2],[72,84])*dg,np.interp(ap,np.array([0,40,70,110,180])*dg,np.array([90,97,106,132,177])*dg))+rng.normal(0,.05,NS); te=np.maximum(th0+.25,np.where(fore,1.72,1.80)+rng.normal(0,.05,NS)); t=np.linspace(0,1,KH)[None]; e1=1-(1-t)**1.7; e2_=t**np.where(front,1.55,1.1)[:,None]; ap0=np.where(np.sign(rp)==sd,ap,np.where(ap<1.57,0.,math.pi)); ph_=sd[:,None]*(ap0[:,None]*(1-e1)+pe[:,None]*e1); th_=th0[:,None]*(1-e2_)+te[:,None]*e2_; rad=1+(.15+.85*ss(0,.35,t))*lay[:,None]/11.5
A_=np.stack([np.sin(th_)*np.sin(ph_)*HR[0],np.cos(th_)*HR[1],np.sin(th_)*np.cos(ph_)*HR[2]],-1)*rad[...,None]+HC; A_[:,0]=root-rn*.1
EX=A_[:,-1]; onh=np.linalg.norm(np.diff(A_,axis=1),axis=2).sum(1); LEN=np.where(fore,rng.uniform(50,60,NS),rng.uniform(56,70,NS)); hang=np.maximum(LEN-onh,6.); h=np.linspace(0,1,K-KH+1)[None,1:]*hang[:,None]; Y=EX[:,1:2]-h; f_=ss(EX[:,1:2]-1,166.,Y); x_=EX[:,0]-fm; xt=np.where(fore,sd*(8.4+1.6*cr[cl,4]),x_*np.interp(np.abs(x_),[0,10],[1.40,1.12])); zt=np.where(fore,6.2+2.*cr[cl,5],np.interp(pe/dg,[90,112],[-9.5,-12.4])-lay*1.2-1.2*(1-np.abs(x_)/12)); X_=fm+x_[:,None]*(1-f_)+xt[:,None]*f_; Z=EX[:,2:3]*(1-f_)+zt[:,None]*f_-np.where(fore,-.02,.05)[:,None]*np.maximum(164-Y,0); P=np.concatenate([A_,np.stack([X_,Y,Z],-1)],1)
sl_=np.concatenate([np.zeros((NS,1)),np.cumsum(np.linalg.norm(np.diff(P,axis=1),axis=2),1)],1); u=np.linspace(0,1,K)
for i in range(NS): P[i]=np.stack([np.interp(u*sl_[i,-1],sl_[i],P[i,:,j]) for j in range(3)],1)
for _ in range(3): P[:,1:-1]=.5*P[:,1:-1]+.25*(P[:,2:]+P[:,:-2])
def pushout(P,mg):
    Q=P.reshape(-1,3)
    for i in range(len(Q)):
        h=COL.find_nearest(Vector(Q[i]),7.)
        if h[0] is None: continue
        d=Q[i]-np.array(h[0]); s=d@np.array(h[1]); m_=mg[i]
        if s<m_: Q[i]+=np.array(h[1])*(m_-s)
    return Q.reshape(P.shape)
P=pushout(P,np.repeat(lay*.8+.3,K))
for _ in range(5): P[:,1:-1]=.5*P[:,1:-1]+.25*(P[:,2:]+P[:,:-2])
P=pushout(P,np.repeat(lay*.8+.3,K))
cm=np.zeros((NC,K,3)); cc=np.bincount(cl,minlength=NC).clip(1); 
for a in range(3):
    for k in range(K): cm[:,k,a]=np.bincount(cl,P[:,k,a],NC)/cc
pull=(.60*ss(.25,.85,u))[None,:,None]; P=P*(1-pull)+cm[cl]*pull; wv=(cr[cl,1]*6.28)[:,None]+u[None]*(7+5*cr[cl,2])[:,None]; P+=np.stack([np.sin(wv)*.75,0*wv,np.cos(wv*1.1)*.45],-1)*(ss(.25,1.,u)[None,:,None])+rng.normal(0,.22,(NS,1,3))*u[None,:,None]
for _ in range(2): P[:,1:-1]=.5*P[:,1:-1]+.25*(P[:,2:]+P[:,:-2])
P=pushout(P,np.repeat(lay*.7+.25,K))
for _ in range(2): P[:,1:-1]=.5*P[:,1:-1]+.25*(P[:,2:]+P[:,:-2])
# headband plane; press the hair under it
BNr=nrm(np.array([[0,1.,.20]]))[0]; BP=np.array([fm,hy(194.5),HC[2]]); bdist=(P-BP)@BNr; q=(P-HC)/HR; l=np.linalg.norm(q,axis=-1); lim=1.055+.030*np.abs(bdist)**1.5; m=(np.abs(bdist)<3.)&(l>lim); P=np.where(m[...,None],HC+q/l[...,None]*HR*lim[...,None],P)
# loose locks that escape from under the band and fall over the forehead
WP=[]
for n_,wd_,pts in ((40,.42,((1.6,196.),(-.8,193.6),(-4.4,190.8),(-7.2,186.8),(-8.1,181.),(-7.7,175.),(-6.8,170.))),(16,.20,((1.2,196.),(.6,193.6),(-.5,191.4),(-1.5,189.6),(-2.2,188.3))),(40,.5,((3.0,196.),(4.6,193.4),(7.0,190.4),(8.5,186.),(9.0,180.),(8.6,173.),(8.9,168.))),(10,.18,((2.2,196.),(2.2,193.6),(3.2,191.4),(5.0,189.9),(6.8,189.0)))):
    p_=np.array(pts); q_=np.linspace(0,1,len(p_)); uu=np.linspace(0,1,K); base=np.stack([smi(uu*10,q_*10,p_[:,k_],.8) for k_ in (0,1)],1)
    for i in range(n_):
        o2=rng.normal(0,wd_,2)*[1.,.5]; e_=rng.uniform(.86,1.); xy=np.stack([np.interp(uu*e_,uu,base[:,k_]) for k_ in (0,1)],1); xy[:,0]=fm+(xy[:,0]+o2[0]*(.75+.5*np.sin(uu*math.pi)-.35*uu))*HS+.25*np.sin(uu*5+i); xy[:,1]=hy(xy[:,1]+o2[1]); z_=[]
        for x_1,y_1 in xy: h=BVH.ray_cast(Vector((x_1,y_1,60)),Vector((0,0,-1))); z_.append(h[0][2] if h[0] else np.nan)
        z_=np.array(z_); ok=~np.isnan(z_); z_=np.interp(np.arange(K),np.arange(K)[ok],z_[ok]); z_=np.maximum(z_,np.interp(xy[:,1],[hy(172),hy(181),hy(188)],[5.5,6.5,2.])); z_=np.convolve(np.pad(z_,3,'edge'),np.ones(7)/7,'valid')+.35+1.1*ss(.18,.5,uu)+.25*rng.random(); WP.append(np.c_[xy,z_])
WP=np.array(WP); P=np.concatenate([P,WP]); fore=np.r_[fore,np.ones(len(WP),bool)]; lay=np.r_[lay,np.full(len(WP),1.3)]; cl=np.r_[cl,rng.integers(0,NC,len(WP))]; NS=len(P)
T=nrm(np.gradient(P,axis=1)); O=P-np.where(P[...,1:2]>hy(180),HC,np.stack([np.full(P.shape[:2],XM),P[...,1],np.full(P.shape[:2],-3.)],-1)); O=nrm(O-T*(O*T).sum(-1,keepdims=True)); S_=np.cross(T,O); wd=(.33*np.sqrt(np.clip(1-u**5,0,1))*(.45+.55*ss(0,.12,u))+.03)[None,:,None]*rng.uniform(.6,1.25,(NS,1,1)); tw_=rng.normal(0,.45,(NS,1,1)); S_=S_*np.cos(tw_)+O*np.sin(tw_); Vh=np.stack([P-S_*wd,P+S_*wd],2).reshape(-1,3); Nh=np.repeat(nrm(O*.85+rng.normal(0,.10,(NS,1,3))),2,1).reshape(-1,3); i=np.arange(K-1); f=np.stack([2*i,2*i+1,2*i+3,2*i+2],1); Fh=(np.arange(NS)[:,None,None]*2*K+f).reshape(-1,4)
tone=np.clip(.35+.55*(cr[cl,3]-.5)+rng.normal(0,.20,NS),0,1)[:,None,None]; Ch=mix(rgb(44,22,16),rgb(122,68,42),tone)*(.72+.42*u[None,:,None])*(.75+.35*np.minimum(lay/1.3,1))[:,None,None]; Ch=np.repeat(Ch,2,1).reshape(-1,3)
def hairw(Q,fo):
    W=np.zeros((len(Q),len(ALL))); r=np.arange(len(Q)); H=AI['Head']
    for grp,xs,ysr,nm,ns in ((~fo,np.array([p[0] for p in HP]),HY,'HairB',4),(fo,np.array([p[0] for p in HF]),HFY,'HairF',3)):
        g=np.where(grp)[0]; y=Q[g,1]; s=np.interp(-y,-np.array(ysr),np.arange(len(ysr)))-.5; s=np.where(y>ysr[0],-.5-.5*ss(0,4,y-ysr[0]),s); s=np.clip(s,-1,ns-1); x=Q[g,0]/(1+.10*np.clip(178-y,0,60)/40); kx=np.interp(x,xs,np.arange(len(xs))); c0=np.floor(kx).astype(int).clip(0,len(xs)-2); fx=kx-c0; s0=np.floor(s).astype(int); fs=s-s0; tab=np.array([[H]+[AI[f'{nm}{c}_{k}'] for k in range(ns)] for c in range(len(xs))])
        for c,wc in ((c0,1-fx),(c0+1,fx)):
            for k,wk in ((s0,1-fs),(np.minimum(s0+1,ns-1),fs)): W[g,tab[c,k+1]]+=wc*wk
    return W
obj('Girl_Hair',Vh,Fh,Ch,hairw(np.repeat(P.reshape(-1,3),2,0),np.repeat(fore,2*K)),hairm,Nh); print('hair verts',len(Vh))
# ---------- headband ----------
ph=np.linspace(0,2*math.pi,300,endpoint=False); e1=nrm(np.cross(BNr,[1,0,0])[None])[0]; e2=np.array([1.,0,0]); ring=[]
for a in ph: d=e2*math.sin(a)-e1*math.cos(a)*(1 if e1[2]<0 else -1); o_=(BP-HC)/HR; dd=d/HR; A_=dd@dd; B_=2*o_@dd; c_=o_@o_-1.10**2; r_=(-B_+math.sqrt(B_*B_-4*A_*c_))/(2*A_); ring.append(BP+d*r_)
ring=np.array(ring); O=nrm(ring-BP); B=[]; 
for k in range(3):
    w=ph*21+k*2.094; c=ring+BNr*(np.sin(w)*.72)[:,None]+O*(.25+.32*np.sin(2*w))[:,None]; v,f=tube(c,.50,8,True); obj(f'Girl_Headband_{k}',v,f,[rgb(232,214,182),rgb(206,180,140),rgb(242,230,206)][k]*(1+.10*np.repeat(np.sin(w*3),8))[:,None],one(len(v),'Head'),cloth)
for k,x in enumerate((-1.0,.9)): i=150; c0=ring[i]+O[i]*.8; u=np.linspace(0,1,22); L_=np.stack([c0[0]+x*u*1.6+.5*np.sin(u*6+k),c0[1]-u*(13+3*k),c0[2]-1.2*np.sin(u*3)-.9],1); v,f=tube(L_,.42*(1-.3*u),6,False,.5); obj(f'Girl_HeadbandTail_{k}',v,f,rgb(226,206,172),hairw(v,np.zeros(len(v),bool)),cloth)
sl=arm.data; bpy.context.scene['lily_slot']=[float(x) for x in ring[int(300*.17)]+O[int(300*.17)]*1.2]; bpy.context.scene['lily_dir']=[float(x) for x in O[int(300*.17)]]
# ---------- spear ----------
SL=205.; y=np.linspace(0,SL-24,90); B=[]; bend=.6*np.sin(y/40); v,f=tube(np.stack([bend,y,0*y],1),1.02+.10*np.sin(y/7)*np.sin(y/19)-.12*(y/SL),12); C=rgb(48,36,32)*(1+.25*noise3(v*[1,.15,1],1.,50)[:,None]); PV,PF,PC=[v],[f],[C]; n=len(v)
def addp(v,f,c):
    global n; PV.append(v); PF.append(np.asarray(f)+n); PC.append(np.broadcast_to(c,(len(v),3))); n+=len(v)
for a,b,c in ((SL*.40,SL*.52,rgb(118,82,54)),(SL-37,SL-22,rgb(196,168,124))):                   # grip and binding
    w=np.linspace(0,1,260); yy=a+(b-a)*w; bx=.6*np.sin(yy/40); tt=w*(b-a)/1.0*6.283; v,f=tube(np.stack([bx+1.15*np.cos(tt),yy,1.15*np.sin(tt)],1),.52,6); addp(v,f,c*(1+.15*np.sin(np.repeat(tt,6)*.5))[:,None])
h=26.; o_=np.array([[0,0],[2.0,1.6],[3.6,6.],[3.1,12.],[1.7,19.],[0,h]]); u=np.linspace(0,1,34); oy=np.interp(u,np.linspace(0,1,6),o_[:,1]); ox=np.interp(oy,o_[:,1],o_[:,0])*(1+.06*np.sin(oy*3.1)); a=np.arange(16)/16*2*math.pi; tip=np.stack([ox[:,None]*np.cos(a),np.repeat(oy[:,None],16,1)+SL-25,(ox*.30)[:,None]*np.sign(np.sin(a))*np.abs(np.sin(a))**1.5+.0*a],-1).reshape(-1,3); tip[:,2]+=.18*np.sin(tip[:,1]*2.3+tip[:,0]*3)*(np.abs(tip[:,2])>.2); addp(tip,grid(34,16,True)[:,::-1],(rgb(206,210,204)*(.80+.25*noise3(tip,1.1,51)[:,None])))
for k in range(3):                                                                    # pale feathers at the binding
    a=k*2.1; u=np.linspace(0,1,14); w=1.1*np.sin(u*math.pi)**.6*(1-.3*u); c=np.stack([math.cos(a)*(1.3+3*u),SL-37-13*u,math.sin(a)*(1.3+3*u)],1); s_=np.array([-math.sin(a),0,math.cos(a)]); v=np.concatenate([c-s_*w[:,None],c+[0,.12,0],c+s_*w[:,None]]); f=grid(3,14); addp(np.r_[v,v],np.r_[f,f[:,::-1]+42],mix(rgb(176,140,104),rgb(74,50,38),np.tile(ss(.7,1,u),6)[:,None]))
SV=np.concatenate(PV); spear=obj('Girl_Spear',SV,PF,np.concatenate(PC),one(len(SV),'Spine2'),leather); spear.modifiers.clear(); spear.vertex_groups.clear()
# on her back: from low on her right to high above her left shoulder
bz=min(drop(x,z)[2] if False else -16.5 for x,z in ((0,0),)); top=np.array([XM+50.,212.,-18.5]); bot=np.array([XM-56.,212-math.sqrt(SL**2-106**2),-20.5]); d=nrm((top-bot)[None])[0]; X_=nrm(np.cross(d,[0,0,1.])[None])[0]; Z_=np.cross(X_,d); M=np.eye(4); M[:3,0],M[:3,1],M[:3,2],M[:3,3]=X_,d,Z_,bot
from mathutils import Matrix
spear.parent=arm; spear.parent_type='BONE'; spear.parent_bone=pre+'Spine2'; b=arm.data.bones[pre+'Spine2']; bm_=b.matrix_local@Matrix.Translation((0,b.length,0)); spear.matrix_parent_inverse=Matrix.Identity(4); spear.matrix_basis=bm_.inverted()@Matrix(M.tolist())
bpy.context.scene['spear_len']=SL
# ---------- finish ----------
for o in bpy.data.objects:                                       # last safety: cloth is never inside the legs
    if o.name.startswith('Girl_Skirt'): m=o.modifiers.new('OverLegs','SHRINKWRAP'); m.target=bpy.data.objects['Girl_Legs']; m.wrap_method='NEAREST_SURFACEPOINT'; m.wrap_mode='OUTSIDE'; m.offset=1.0 if 'Under' in o.name else 1.7
bpy.data.objects.remove(so,do_unlink=True); arm.name='Girl_Rig'; k=HEIGHT/200.; arm.scale=(k,)*3; arm.rotation_mode='XYZ'; arm.rotation_euler=(math.pi/2,0,0)
for i in list(bpy.data.images): bpy.data.images.remove(i)
bpy.data.orphans_purge(do_recursive=True); bpy.ops.wm.save_as_mainfile(filepath=OUT,compress=True); print('saved girl:',sum(len(o.data.vertices) for o in bpy.data.objects if o.type=='MESH'),'verts; moves',[a.name for a in bpy.data.actions])
