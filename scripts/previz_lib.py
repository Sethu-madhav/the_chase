"""Block figures and block world for the rough version of the film. Units cm; girl and tiger move on the joints of the real rigs (assets/previz/*_moves.npz, made by previz_moves.py), clips 1-4 stand where the real sets are, except the fallen log (see previz.py)."""
import bpy,math,os,sys,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H)
from env_lib import height,shore
I3=np.eye(3); A=lambda *v:np.array(v,float)
nrm=lambda v:v/max(np.linalg.norm(v),1e-9)
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
lerp=lambda a,b,t:np.asarray(a,float)*(1-t)+np.asarray(b,float)*t
def rgb(r,g,b): c=np.array([r,g,b])/255.; return np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
def rot(ax,d): a=np.radians(d); x,y,z=nrm(np.asarray(ax,float)); c,s=np.cos(a),np.sin(a); K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]]); return I3+s*K+(1-c)*K@K
X=lambda d:rot((1,0,0),d); Y=lambda d:rot((0,1,0),d); Z=lambda d:rot((0,0,1),d)
def ortho(M): U,_,Vt=np.linalg.svd(M); return U@Vt
def frame(d,n): x=nrm(d); y=nrm(np.cross(n,x)); return np.stack([x,y,np.cross(x,y)],1)
def minrot(a,b):
    a,b=nrm(a),nrm(b); v=np.cross(a,b); c=a@b
    if c<-.9999: return rot(nrm(np.cross(a,[.3,.9,.2])),180)
    K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]); return I3+K+K@K/(1+c)
def face_to(d): return math.degrees(math.atan2(d[0],-d[1]))          # heading that looks along d (0 = towards -y)
fwd=lambda yaw:A(math.sin(math.radians(yaw)),-math.cos(math.radians(yaw)),0)
def keys(t,K):
    """K = [(time,value)...] eased"""
    if t<=K[0][0]: return np.asarray(K[0][1],float)
    for (a,u),(b,v) in zip(K,K[1:]):
        if t<=b: return lerp(u,v,ss(a,b,t))
    return np.asarray(K[-1][1],float)
def lin(t,K): return np.array([np.interp(t,[k[0] for k in K],[np.atleast_1d(k[1])[i] for k in K]) for i in range(len(np.atleast_1d(K[0][1])))])
# ---------- boxes with cut corners
SG=np.array([(a,b,c) for a in(-1,1) for b in(-1,1) for c in(-1,1)],float)
def cbox(c,s,tp=(1,1),bv=.16,R=None):
    h=np.array(s,float)/2; b=bv*h.min(); V=np.repeat(SG*h,3,0); k=np.tile(np.arange(3),8); 
    for i in range(3): m=k!=i; V[m,i]-=np.repeat(SG,3,0)[m,i]*b
    f=(V[:,2]/h[2]+1)/2; V[:,0]*=1+(tp[0]-1)*f; V[:,1]*=1+(tp[1]-1)*f
    return (V if R is None else V@np.asarray(R).T)+np.array(c,float)
def _faces():
    V=cbox((0,0,0),(2,2,2)); F=[]
    from itertools import combinations
    idx=lambda c,i:int(c)*3+i
    for i in range(3):
        for s in (-1,1): F.append([idx(c,i) for c in range(8) if SG[c][i]==s])
    for a,b in combinations(range(8),2):
        d=np.where(SG[a]!=SG[b])[0]
        if len(d)==1: j,k=[q for q in range(3) if q!=d[0]]; F.append([idx(a,j),idx(a,k),idx(b,k),idx(b,j)])
    F+=[[c*3,c*3+1,c*3+2] for c in range(8)]; out=[]
    for f in F:
        p=V[f]; m=p.mean(0); n=nrm(m); u=nrm(p[0]-m); w=np.cross(n,u); a=[math.atan2((q-m)@w,(q-m)@u) for q in p]; out.append([f[i] for i in np.argsort(a)])
    return out
BF=_faces(); NB=24; QF=np.array([f for f in BF if len(f)==4]); TF=np.array([f for f in BF if len(f)==3])
def newmesh(name,V,quads,tris,C,G,mat):
    me=bpy.data.meshes.new(name); V=np.asarray(V,np.float32); me.vertices.add(len(V)); me.vertices.foreach_set('co',V.ravel()); Fs=[np.asarray(f).reshape(-1,k) for f,k in ((quads,4),(tris,3)) if len(f)]; li=np.concatenate([f.ravel() for f in Fs]).astype(np.int32); sz=np.concatenate([np.full(len(f),f.shape[1]) for f in Fs]); me.loops.add(len(li)); me.loops.foreach_set('vertex_index',li); me.polygons.add(len(sz)); me.polygons.foreach_set('loop_start',np.r_[0,np.cumsum(sz)[:-1]].astype(np.int32)); me.polygons.foreach_set('use_smooth',np.zeros(len(sz),bool)); me.update(calc_edges=True)
    c=np.ones((len(V),4),np.float32); c[:,:3]=C; a=me.color_attributes.new('col','FLOAT_COLOR','POINT'); a.data.foreach_set('color',c.ravel()); g=me.attributes.new('glow','FLOAT','POINT'); g.data.foreach_set('value',np.broadcast_to(np.asarray(G,np.float32),(len(V),)).copy()); me.materials.append(mat); o=bpy.data.objects.new(name,me); bpy.context.scene.collection.objects.link(o); return o
def boxfaces(n): o=np.arange(n)[:,None,None]*NB; return (QF[None]+o).reshape(-1,4),(TF[None]+o).reshape(-1,3)
class Boxes:
    def __init__(s): s.V,s.C,s.G=[],[],[]
    def add(s,c,sz,col,glow=0,**k): s.V.append(cbox(c,sz,**k)); s.C.append(np.broadcast_to(col,(NB,3))); s.G.append(np.full(NB,glow)); return s
    def make(s,name,mat): q,t=boxfaces(len(s.V)); return newmesh(name,np.concatenate(s.V),q,t,np.concatenate(s.C),np.concatenate(s.G),mat)
class Dyn:
    """a mesh whose points are set anew for every frame"""
    def __init__(s,name,V,q,t,C,G,mat): s.o=newmesh(name,V,q,t,C,G,mat); s.n=len(V); s.used=False
    def set(s,V,C=None):
        s.used=True; me=s.o.data; me.vertices.foreach_set('co',np.asarray(V,np.float32).ravel())
        if C is not None: c=np.ones((s.n,4),np.float32); c[:,:3]=C; me.attributes['col'].data.foreach_set('color',c.ravel())
        me.update()
    def flush(s): s.o.hide_render=not s.used; s.used=False
# ---------- look
sc=bpy.context.scene
def nodes(m): m.use_nodes=True; return m.node_tree
FOG=[]
def material(name,rough=.85,water=False):
    m=bpy.data.materials.new(name); t=nodes(m); N=t.nodes.new; L=t.links.new; b=t.nodes['Principled BSDF']; out=t.nodes['Material Output']; b.inputs['Roughness'].default_value=rough; b.inputs['Specular IOR Level'].default_value=.5 if water else .15
    if water:
        b.inputs['Base Color'].default_value=(*rgb(52,74,72),1); g=N('ShaderNodeNewGeometry'); w=N('ShaderNodeTexNoise'); w.inputs['Scale'].default_value=.012; w.inputs['Detail'].default_value=1; mp=N('ShaderNodeMapping'); mp.name='flow'; mp.inputs['Scale'].default_value=(.5,1.8,1); L(g.outputs['Position'],mp.inputs[0]); L(mp.outputs[0],w.inputs['Vector']); u=N('ShaderNodeBump'); u.inputs['Strength'].default_value=.10; u.inputs['Distance'].default_value=6; L(w.outputs[0],u.inputs['Height']); L(u.outputs[0],b.inputs['Normal'])
    else:
        a=N('ShaderNodeAttribute'); a.attribute_name='col'; L(a.outputs['Color'],b.inputs['Base Color']); g=N('ShaderNodeAttribute'); g.attribute_name='glow'; L(a.outputs['Color'],b.inputs['Emission Color']); L(g.outputs['Fac'],b.inputs['Emission Strength'])
    cd=N('ShaderNodeCameraData'); k=N('ShaderNodeMath'); k.operation='MULTIPLY'; k.inputs[1].default_value=-1/2500; L(cd.outputs['View Distance'],k.inputs[0]); e=N('ShaderNodeMath'); e.operation='EXPONENT'; L(k.outputs[0],e.inputs[0]); em=N('ShaderNodeEmission'); mx=N('ShaderNodeMixShader'); L(e.outputs[0],mx.inputs[0]); L(em.outputs[0],mx.inputs[1]); L(b.outputs[0],mx.inputs[2]); L(mx.outputs[0],out.inputs['Surface']); FOG.append((k,em)); return m
def stage(w=1280,h=720,samples=8):
    global PAINT,WATER,SUN,WORLD,CAM
    PAINT=material('Paint'); WATER=material('Water',.04,True); W=bpy.data.worlds.new('W'); sc.world=W; WORLD=nodes(W).nodes['Background']; l=bpy.data.lights.new('Sun','SUN'); l.angle=.06; SUN=bpy.data.objects.new('Sun',l); sc.collection.objects.link(SUN); c=bpy.data.cameras.new('Cam'); CAM=bpy.data.objects.new('Cam',c); sc.collection.objects.link(CAM); sc.camera=CAM; c.clip_start=3; c.clip_end=30000; c.sensor_width=36
    sc.render.engine='BLENDER_EEVEE'; sc.eevee.taa_render_samples=samples; sc.eevee.use_raytracing=True; sc.view_settings.view_transform='Standard'; sc.render.resolution_x,sc.render.resolution_y=w,h; sc.render.use_persistent_data=True; sc.render.image_settings.file_format='JPEG'; sc.render.image_settings.quality=93
    p=bpy.data.lightprobes.new('Mirror','PLANE'); p.influence_distance=8; o=bpy.data.objects.new('Mirror',p); o.scale=(6000,6000,1); o.location=(-600,-1500,.2); sc.collection.objects.link(o)
    newmesh('Pond',A((-9000,-9000,0),(9000,-9000,0),(9000,7000,0),(-9000,7000,0)),[[0,1,2,3]],[],(0,0,0),0,WATER)
    return PAINT
def mood(fogdist=2600,col=(208,224,212),sun=3.0,az=-35,el=48,amb=.85):
    c=rgb(*col)
    for k,em in FOG: k.inputs[1].default_value=-1/fogdist; em.inputs[0].default_value=(*c,1)
    WORLD.inputs[0].default_value=(*c,1); WORLD.inputs[1].default_value=amb; SUN.data.energy=sun; SUN.data.color=(1,.95,.84); SUN.rotation_euler=(math.radians(90-el),0,math.radians(az))
    for k,em in FOG: em.inputs[1].default_value=amb
AIM=[None,None]
def cam(loc,tgt,lens=35,shake=0,t=0,roll=0):
    from mathutils import Vector,Matrix
    loc=A(*loc); tgt=A(*tgt)
    if shake: j=lambda s:A(math.sin(t*31+s),math.sin(t*37+2*s),math.sin(t*43+3*s))*shake; loc=loc+j(1); tgt=tgt+j(4)*1.5
    AIM[:]=[loc,tgt]; CAM.location=loc; q=(Vector(tgt)-Vector(loc)).to_track_quat('-Z','Y').to_matrix(); CAM.rotation_euler=(q@Matrix.Rotation(math.radians(roll),3,'Z')).to_euler(); CAM.data.lens=lens
def cam_up(loc,el,lens=20,shake=0,t=0,yaw=0.):
    """looks along +y, turned up by el degrees (90 = straight up, more = leaning back)"""
    e=math.radians(el); loc=A(*loc); j=[math.sin(t*31),math.sin(t*37+2),math.sin(t*43+3)]; AIM[:]=[loc,loc+A(math.sin(math.radians(-yaw))*math.cos(e),math.cos(e),math.sin(e))*300]; CAM.location=loc+A(*j)*shake; CAM.rotation_euler=(math.radians(90+el+j[1]*shake*.5),math.radians(j[2]*shake*.4),math.radians(yaw)); CAM.data.lens=lens
# ---------- the girl
SK,SKD=rgb(196,134,96),rgb(170,112,78); RED,RED2=rgb(196,82,74),rgb(168,66,60); BR,BR2=rgb(104,82,54),rgb(84,64,44); HAIR=rgb(48,36,31); BAND=rgb(206,112,48); LEA=rgb(84,56,40); CR=rgb(236,220,186); BLK=rgb(26,20,18); WHT=rgb(246,240,230); PINK,PINK2=rgb(250,150,190),rgb(255,214,226); GOLD=rgb(255,196,70); STONE=rgb(168,174,174); WOOD=rgb(96,62,42)
class Girl:
    N=['Hips','Spine','Spine1','Spine2','Neck','Head']+[s+b for s in('Left','Right') for b in('Shoulder','Arm','ForeArm','Hand','UpLeg','Leg','Foot','ToeBase')]
    def __init__(s,mat):
        d=np.load(H+'/../assets/previz/girl_moves.npz'); full=[str(x).split(':')[-1] for x in d['names']]; ix=[full.index(n) for n in s.N]; s.i={n:k for k,n in enumerate(s.N)}; s.par=[s.N.index(full[d['par'][j]]) if d['par'][j]>=0 and full[d['par'][j]] in s.N else -1 for j in ix]; inv=np.linalg.inv(d['rest'][ix]); s.h=d['rest'][ix][:,:3,3]; s.act={}
        for a in ('FastRun','RunLookBack','ChangeDirection','Idle'): M=d['A_'+a][:,ix].astype(float); D=M@inv[None]; Q=np.array([[ortho(q[:3,:3]) for q in f] for f in D]); s.act[a]=(np.array([[Q[f,k] if s.par[k]<0 else Q[f,s.par[k]].T@Q[f,k] for k in range(len(ix))] for f in range(len(Q))]),M[:,0,:3,3]-s.h[0])
        p=[]; ad=lambda b,c,sz,col,**k:p.append((s.i[b],cbox(c,sz,**k),col,0.)); h=s.h; j=lambda n:h[s.i[n]]
        ad('Hips',(0,-1,82),(21,14,14),BR2); ad('Spine',(0,-1.2,93),(18.5,12.5,12),RED2); ad('Spine2',(0,-1,107),(24,15,20),RED,tp=(1.08,1)); ad('Hips',(0,-1,87.5),(23,16,3.5),LEA); ad('Neck',(0,.5,119),(8,8,9),SKD); ad('Head',(0,-1,133.5),(20,20,22),SK)
        ad('Head',(0,2.6,143.5),(22.5,20.5,11),HAIR); ad('Head',(0,9.6,133),(22,6,22),HAIR); ad('Head',(0,-.6,141.6),(23.4,23.4,4),BAND); ad('Spine2',(0,-9,106),(3,1.6,26),LEA,R=Y(-42))
        for q,g in (('Left',1),('Right',-1)):
            a,b,c=j(q+'Arm'),j(q+'ForeArm'),j(q+'Hand'); ad(q+'Arm',(a+b)/2+A(g*0,0,0),(23,7,7),SK); ad(q+'Arm',a+A(g*3,0,0),(9,9.5,9.5),RED2); ad(q+'ForeArm',(b+c)/2,(20,6.5,6.5),LEA); ad(q+'Hand',c+A(g*4,0,0),(9,7,5),SK)
            a,b,c=j(q+'UpLeg'),j(q+'Leg'),j(q+'Foot'); ad(q+'UpLeg',(a+b)/2,(11,11,36),SK,tp=(1.15,1.15)); ad(q+'Leg',(b+c)/2,(9,9,34),SK,tp=(1.1,1.1)); ad(q+'Leg',c+A(0,0,7),(10,10,9),LEA); ad(q+'Foot',c+A(0,-5,-4),(9,20,6),BR2)
        s.nb=len(p); s.B=np.repeat([q[0] for q in p],NB); s.V0=np.concatenate([q[1] for q in p]); col=[q[2] for q in p]
        s.extra=['skL','skR','hairb','brL','brR','eyeL','eyeR','pupL','pupR','browL','browR','mouth','mL','mR','teeth','shaft','tip','wrap']; col+=[BR,BR,HAIR,HAIR,HAIR,WHT,WHT,BLK,BLK,HAIR,HAIR,rgb(120,44,40),rgb(120,44,40),rgb(120,44,40),WHT,WOOD,STONE,CR]; n=len(col); q_,t_=boxfaces(n); s.m=Dyn('Girl',np.zeros((n*NB,3)),q_,t_,np.repeat(np.array(col),NB,0),0,mat)
        lb=Boxes(); 
        for k,(n_,el,ln) in enumerate(((8,18,9.),(8,42,7.),(5,66,5.))):
            for i in range(n_): r=Z(360*i/n_+20*k)@Y(-el); lb.add(r@A(ln*.55,0,0)+A(0,0,1),(ln,4.2-.6*k,1.2),PINK if k<1 else lerp(PINK,PINK2,.5*k),.55,R=r)
        lb.add((0,0,3),(4,4,4),GOLD,1.2); lb.add((0,0,-5),(1.3,1.3,10),rgb(112,140,70),0); s.lv=np.concatenate(lb.V); q_,t_=boxfaces(len(lb.V)); s.l=Dyn('Lily',s.lv,q_,t_,np.concatenate(lb.C),np.concatenate(lb.G),mat)
    # poses: dict(L=turns against the parent bone, hip=offset)
    def move(s,a,f,loop=True):
        L,hp=s.act[a]; n=len(L)-1; f=f%n if loop else np.clip(f,0,n); i=int(f); k=f-i; i2=min(i+1,n); q=hp[i]*(1-k)+hp[i2]*k; return dict(L=np.array([ortho(x) for x in L[i]*(1-k)+L[i2]*k]),hip=q*[1,0,1])
    def mix(s,p,q,t):
        if t<=0: return p
        if t>=1: return q
        return dict(L=np.array([ortho(x) for x in p['L']*(1-t)+q['L']*t]),hip=p['hip']*(1-t)+q['hip']*t)
    def seq(s,t,K):
        if t<=K[0][0]: return K[0][1]
        for (a,u),(b,v) in zip(K,K[1:]):
            if t<=b: return s.mix(u,v,ss(a,b,t))
        return K[-1][1]
    def fk(s,P):
        Q=np.zeros((len(s.N),3,3)); p=np.zeros((len(s.N),3))
        for k,q in enumerate(s.par):
            if q<0: Q[k]=P['L'][k]; p[k]=s.h[k]+P['hip']
            else: Q[k]=Q[q]@P['L'][k]; p[k]=p[q]+Q[q]@(s.h[k]-s.h[q])
        return Q,p
    def add(s,P,**k):
        """turn bones on top of a pose: Head=X(20)..."""
        P=dict(L=P['L'].copy(),hip=P['hip'].copy())
        for b,R in k.items(): P['L'][s.i[b]]=R@P['L'][s.i[b]]
        return P
    def reach(s,P,limb,tgt,pole=None,flat=None):
        """hand or foot to a place (her own space: x her left, -y front, z up, origin on the ground)"""
        S='Left' if limb[0]=='L' else 'Right'; arm=limb[1]=='h'; a,b,c=[s.i[S+q] for q in (('Arm','ForeArm','Hand') if arm else ('UpLeg','Leg','Foot'))]; g=1 if S=='Left' else -1; pole=A(*(pole if pole is not None else ((g*.5,.7,-.5) if arm else (g*.15,-1,0)))); P=dict(L=P['L'].copy(),hip=P['hip'].copy()); Q,p=s.fk(P); l1=np.linalg.norm(s.h[b]-s.h[a]); l2=np.linalg.norm(s.h[c]-s.h[b]); v=A(*tgt)-p[a]; D=np.linalg.norm(v); m=np.clip(D,abs(l1-l2)*1.1,(l1+l2)*.997); x=v/D; w=nrm(pole-(pole@x)*x); c1=(l1*l1+m*m-l2*l2)/(2*l1*m); e=p[a]+x*l1*c1+w*l1*math.sqrt(max(1-c1*c1,0)); f=p[a]+x*m; n=np.cross(x,w); d0=nrm(s.h[c]-s.h[a]); n0=nrm(np.cross(d0,A(0,1,0) if arm else A(0,-1,0)))
        Qa=frame(e-p[a],n)@frame(s.h[b]-s.h[a],n0).T; Qb=frame(f-e,n)@frame(s.h[c]-s.h[b],n0).T; P['L'][a]=Q[s.par[a]].T@Qa; P['L'][b]=Qa.T@Qb; P['L'][c]=Qb.T@(I3 if flat is None else flat) if not arm else I3; return P
    def pose(s,hip=(0,0,0),hr=I3,lean=0,side=0,tw=0,neck=0,head=(0,0,0),lh=(23,1,74),rh=(-23,1,74),lf=(9,0,0),rf=(-9,0,0),lfr=0,rfr=0,lp=None,rp=None,lk=None,rk=None):
        n=len(s.N); P=dict(L=np.tile(I3,(n,1,1)),hip=A(*hip)); L=P['L']; L[0]=hr
        for b,k in (('Spine',.35),('Spine1',.35),('Spine2',.3)): L[s.i[b]]=Z(tw*k)@X(lean*k)@Y(side*k)
        L[s.i['Neck']]=Z(head[0]*.35)@X(neck+head[1]*.3); L[s.i['Head']]=Z(head[0]*.65)@X(head[1]*.7)@Y(head[2])
        for q,f,r,k in (('Lf',lf,lfr,lk),('Rf',rf,rfr,rk)): P=s.reach(P,q,A(*f)+A(0,.9,7.1),k,X(r))
        for q,f,k in (('Lh',lh,lp),('Rh',rh,rp)): P=s.reach(P,q,f,k) if f is not None else P
        return P
    def draw(s,P,pos,yaw=0,tilt=I3,face={},spear='back',lily=True,hair=8,lily_glow=None):
        """spear = 'back' | (butt,point) in world | None ; lily True = in the headband, (pos,R) = free"""
        Q,p=s.fk(P); W=Z(yaw)@tilt; pos=A(*pos); w=lambda v:v@W.T+pos; V=w(p[s.B]+np.einsum('nij,nj->ni',Q[s.B],s.V0-s.h[s.B])); E=[]; hq,hp=Q[s.i['Head']],p[s.i['Head']]; hd=lambda v:w((v-s.h[s.i['Head']])@hq.T+hp); q0,p0=Q[0],p[0]
        for S,g in (('Left',1),('Right',-1)): r=ortho(.5*q0+.5*Q[s.i[S+'UpLeg']]); c=s.h[s.i[S+'UpLeg']]+A(0,0,6); E.append(w((cbox((g*6.2,-1,65),(12.6*1.3,20,38),tp=(.74,.72),R=Y(-3*g))-c)@r.T+p0+q0@(c-s.h[0])))
        hr=X(hair); pv=A(0,9,140); E.append(hd((cbox((0,10.5,119),(20,5,34),tp=(1.1,1))-pv)@hr.T+pv))
        for g in (1,-1): pv=A(g*10.6,-6,137); E.append(hd((cbox((g*10.8,-6.5,121),(3.2,3.2,30))-pv)@X(hair*.8).T+pv))
        ey=face.get('eye',1.); lx,lz=face.get('look',(0,0)); bz,bt=face.get('brow',(0,0)); mo=face.get('mouth','flat')
        for g in (1,-1): E.append(hd(cbox((g*4.6,-11,132.6),(5.4,1.2,float(np.clip(5.2*ey,.5,6.8))))))
        for g in (1,-1): E.append(hd(cbox((g*4.6+lx,-11.5,132.6+lz),(2.7,1.2,max(min(3.6,5.*ey),.6)))))
        for g in (1,-1): E.append(hd(cbox((g*4.8,-11.6,137.+min(bz,1.1)),(6.4,1.4,1.4),R=Y(-g*bt))))
        mw,mh,cu,te={'flat':(6,1,0,0),'smile':(6,1.1,1.6,0),'open':(5,3.6,0,0),'grin':(8.5,3.4,1.4,1),'laugh':(7.5,4.6,1.2,.5),'worry':(5,1.1,-1.2,0)}[mo]
        E.append(hd(cbox((0,-11.2,126-mh*.15),(mw,1.,mh))))
        for g in (1,-1): E.append(hd(cbox((g*(mw/2+.8) if mo!='open' else g,-11.1,126+cu*.6),(2.4,1.,1.2),R=Y(-g*cu*18))))
        E.append(hd(cbox((0,-11.5 if te else -6,126.4+mh*.15),(mw*.86,1.,mh*.5*te+.01))))
        if spear=='back': sq,sp=Q[s.i['Spine2']],p[s.i['Spine2']]; b=w((A(27,11.,38)-s.h[s.i['Spine2']])@sq.T+sp); e=w((A(-34,12.5,176)-s.h[s.i['Spine2']])@sq.T+sp)
        else: b,e=(A(*spear[0]),A(*spear[1])) if spear else (A(0,0,-900),A(0,0,-800))
        d=nrm(e-b); R=frame(d,A(.3,.2,.9) if abs(d[2])<.9 else A(1,0,0)); M=np.stack([R[:,1],R[:,2],R[:,0]],1); ln=np.linalg.norm(e-b); s.sp=(b,e); E+=[cbox(b+d*(ln-16)/2,(2.6,2.6,ln-16),R=M),cbox(e-d*9,(8,3,20),tp=(.12,.4),R=M),cbox(e-d*23,(4,4,9),R=M)]
        s.m.set(np.concatenate([V]+E)); s.p={n:w(p[k]) for n,k in s.i.items()}; s.headR=W@hq
        if lily is True: s.put_lily(hd(A(12.8,-7,141.5)),W@hq@frame(A(1,-.6,.25),A(0,0,1))@A(*[[0,0,1],[0,1,0],[-1,0,0]]))
        elif lily is not None and lily is not False: s.put_lily(*lily)
    def put_lily(s,p,R=I3,k=1.): s.l.set(s.lv*k@np.asarray(R).T+A(*p))
    def run(s,dist,lean=0): return s.add(s.move('FastRun',dist/240*16),Spine=X(lean))
# ---------- the tiger
ORG,ORG2=rgb(224,126,44),rgb(204,106,34); CRM=rgb(244,232,206); STR=rgb(38,28,26); AMB=rgb(255,190,40)
class Tiger:
    def __init__(s,mat):
        d=np.load(H+'/../assets/previz/tiger_moves.npz'); s.N=[str(x).replace('Bip01 ','') for x in d['names']]; s.par=d['par']; C=np.eye(4); C[:3,:3]=Z(90); T=np.eye(4); T[:3,3]=(-20,-7,0); C=C@T; ref=C@d['A_Walk'][0].astype(float); inv=np.linalg.inv(ref); s.J0=ref[:,:3,3]; s.act={}
        f=lambda k:next(i for i,n in enumerate(s.N) if n.startswith(k)); s.f=f
        for a in ('Walk','Run','Attack','Howl'): M=C@d['A_'+a].astype(float); D=M@inv; D[...,:3,:3]=[[ortho(q) for q in x] for x in D[...,:3,:3]]; J=M[...,:3,3]; s.act[a]=(D[...,:3,:3],J)
        s.legs=[[f('L UpperArm'),f('L Forearm'),f('L Hand'),f('L Finger0_')],[f('R UpperArm'),f('R Forearm'),f('R Hand'),f('R Finger0_')],[f('L Thigh'),f('L Calf'),f('L HorseLink'),f('L Foot'),f('L Toe0_')],[f('R Thigh'),f('R Calf'),f('R HorseLink'),f('R Foot'),f('R Toe0_')]]; s.leg=set(sum(s.legs,[])); s.kids={k:[j for j in range(len(s.N)) if s._under(j,k)] for k in range(len(s.N))}
        p=[]; J=s.J0; ad=lambda b,c,sz,col,gl=0.,**k:p.append((b,cbox(c,sz,**k),col,gl)); S2,S1,S0,Nk,Hd,Jw=f('Spine2'),f('Spine1'),f('Spine_02'),f('Neck'),f('Head_06'),f('Bone01')
        ad(S2,(0,-46,103),(56,66,76),ORG,tp=(.86,1)); ad(S1,(0,8,104),(48,66,60),ORG,tp=(.88,1)); ad(S0,(0,62,104),(52,60,66),ORG,tp=(.84,1)); ad(S2,(0,-46,68),(46,58,14),CRM); ad(S1,(0,8,76),(40,62,10),CRM); ad(Nk,(0,-84,117),(44,38,50),ORG); ad(Nk,(0,-90,98),(38,28,22),CRM); ad(Hd,(0,-116,121),(44,36,38),ORG); ad(Hd,(0,-119,110),(50,22,22),CRM); ad(Hd,(0,-139,112),(24,18,15),CRM); ad(Hd,(0,-148.5,117.5),(10,4,5),rgb(190,96,90)); ad(Hd,(0,-130,104),(17,26,3),rgb(120,34,32)); ad(Jw,(0,-131,99.5),(19,28,6),CRM)
        for g in (1,-1): ad(Hd,(g*17,-106,143),(12,6,13),ORG2); ad(Hd,(g*17,-108.6,143),(6,2,7),STR); ad(Hd,(g*6.4,-145,102),(3,3,8),WHT); ad(Jw,(g*5.4,-142,105),(2.6,2.6,5),WHT); ad(Hd,(g*11,-132,132.5),(13,5,3),STR,R=Y(-g*20)); ad(Hd,(g*22,-116,120),(3,14,4),STR,R=X(20)); ad(Hd,(g*24,-114,110),(3,14,3.5),STR,R=X(12)); ad(Hd,(g*7,-117,140.5),(3,26,3),STR)
        ad(Hd,(0,-117,141),(3,30,3),STR); s.eyes=len(p)
        for g in (1,-1): ad(Hd,(g*11,-134.6,126.5),(9,2.4,5.6),AMB,.9)
        for g in (1,-1): ad(Hd,(g*11,-135.6,126.5),(2.4,2.4,5.6),BLK)
        for b,ys,w,z,hh in ((S2,(-70,-52,-34),57,106,62),(S1,(-14,2,18,34),49,107,50),(S0,(46,62,78),53,107,54)):
            for y in ys: ad(b,(0,y,z),(w,5.5,hh+18),STR,tp=(.86,1))
        for li,(L,wd) in enumerate(zip(s.legs,((25,20,17),(25,20,17),(31,21,15,15),(31,21,15,15)))):
            for a,b,w in zip(L,L[1:],wd): 
                m=(J[a]+J[b])/2; dv=J[b]-J[a]; ln=np.linalg.norm(dv); R=frame(dv,A(1,0,0)); M=np.stack([R[:,2],-R[:,1],-R[:,0]],1); ad(a,m,(w*.92,w*1.15,ln+w*.55),ORG,R=M,tp=(1.12,1.15)); 
                if a!=L[0]: ad(a,m,(w*.98,w*1.2,5),STR,R=M)
                else: ad(a,m-nrm(dv)*4,(w*.98,w*1.21,5),STR,R=M); ad(a,m+nrm(dv)*9,(w*.98,w*1.19,5),STR,R=M)
            e=L[-1]; ad(e,J[e]*[1,1,0]+A(0,-7,8),(22,30,15),CRM if li<2 else ORG2)
        tl=[f('Tail_'),f('Tail1'),f('Tail2'),f('Tail3'),f('TailNub')]
        for i,(a,b) in enumerate(zip(tl,tl[1:])): dv=J[b]-J[a]; R=frame(dv,A(1,0,0)); M=np.stack([R[:,2],-R[:,1],-R[:,0]],1); ad(a,(J[a]+J[b])/2,(10,10,np.linalg.norm(dv)+6),STR if i==3 else ORG,R=M); ad(a,(J[a]+J[b])/2,(11,11,7),CRM if i==3 else STR,R=M)
        s.tail=tl; n=len(p); s.B=np.repeat([q[0] for q in p],NB); s.V0=np.concatenate([q[1] for q in p]); q_,t_=boxfaces(n); s.m=Dyn('Tiger',s.V0,q_,t_,np.repeat(np.array([q[2] for q in p]),NB,0),np.repeat([q[3] for q in p],NB),mat)
    def _under(s,j,k):
        while j>=0:
            if j==k: return True
            j=s.par[j]
        return False
    def move(s,a,f,loop=True):
        Q,J=s.act[a]; n=len(Q)-1; f=f%n if loop else np.clip(f,0,n); i=int(f); k=f-i; i2=min(i+1,n); return (np.array([ortho(x) for x in Q[i]*(1-k)+Q[i2]*k]),J[i]*(1-k)+J[i2]*k)
    def mix(s,p,q,t): t=np.clip(t,0,1); return (np.array([ortho(x) for x in p[0]*(1-t)+q[0]*t]),p[1]*(1-t)+q[1]*t)
    def turn(s,P,b,R,at=None):
        """turn a bone and all that hangs on it"""
        Q,J=P[0].copy(),P[1].copy(); k=s.kids[b]; c=J[b].copy() if at is None else at; Q[k]=R@Q[k]; J[k]=(J[k]-c)@R.T+c; return Q,J
    def body(s,P,dz=0,pitch=0,dy=0,feet={},at=(0,0,100),yaw=0,roll=0):
        """move the trunk while the paws stay (or go to feet[i] offsets: 0 L front, 1 R front, 2 L back, 3 R back)"""
        Q,J=P[0].copy(),P[1].copy(); R=Z(yaw)@X(-pitch)@Y(roll); c=A(*at); tr=[k for k in range(len(s.N)) if k not in s.leg and not any(s._under(k,l[0]) for l in s.legs)]; J0=J.copy(); mv=lambda v:(v-c)@R.T+c+A(0,dy,dz); J[tr]=mv(J[tr]); Q[tr]=R@Q[tr]
        for i,L in enumerate(s.legs):
            ch=J0[L[:-1]]; ln=np.linalg.norm(np.diff(ch,axis=0),axis=1); r=mv(J0[L[0]][None])[0]; e=J0[L[-2]]+A(*feet.get(i,(0,0,0))); q=ch+(np.linspace(1,0,len(ch))[:,None]*(r-ch[0])+np.linspace(0,1,len(ch))[:,None]*(e-ch[-1])); D=np.linalg.norm(e-r)
            if D>ln.sum()*.999: e=r+(e-r)/D*ln.sum()*.999
            for _ in range(24):
                q[-1]=e
                for k in range(len(q)-2,-1,-1): q[k]=q[k+1]+nrm(q[k]-q[k+1])*ln[k]
                q[0]=r
                for k in range(1,len(q)): q[k]=q[k-1]+nrm(q[k]-q[k-1])*ln[k-1]
            for k in range(len(q)-1): Q[L[k]]=minrot(ch[k+1]-ch[k],q[k+1]-q[k])@Q[L[k]]; J[L[k]]=q[k]
            dl=q[-1]-J0[L[-2]]
            for k in s.kids[L[-2]]: J[k]=J0[k]+dl
        return Q,J
    def look(s,P,yaw=0,pitch=0,jaw=0):
        P=s.turn(P,s.f('Neck'),Z(yaw*.4)@X(-pitch*.4)); P=s.turn(P,s.f('Head_06'),Z(yaw*.6)@X(-pitch*.6)); q=P[0][s.f('Head_06')]@s.act['Walk'][0][0][s.f('Head_06')].T; return s.turn(P,s.f('Bone01'),q@X(jaw)@q.T) if jaw else P
    def wag(s,P,side=0,up=0):
        for k in s.tail[:4]: P=s.turn(P,k,Z(side/4)@X(up/4))
        return P
    def draw(s,P,pos,yaw=0,pitch=0,roll=0,at=(0,0,90),eye=1.,k=1.):
        Q,J=P; W=Z(yaw)@X(-pitch)@Y(roll); c=A(*at); V0=s.V0
        if eye!=1.: V0=V0.copy(); e=slice(s.eyes*NB,(s.eyes+4)*NB); V0[e,2]=126.5+(V0[e,2]-126.5)*max(eye,.04)
        V=J[s.B]+np.einsum('nij,nj->ni',Q[s.B],V0-s.J0[s.B]); s.m.set(((V-c)@W.T+c)*k+A(*pos)); s.head=((J[s.f('Head_06')]-c)@W.T+c)*k+A(*pos)
# ---------- things that fly, and rings on the water
class Cubes:
    F6=np.array([[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]])
    def __init__(s,mat,n=700): s.N=n; s.d=Dyn('Bits',np.zeros((n*8,3)),(s.F6[None]+np.arange(n)[:,None,None]*8).reshape(-1,4),[],(1,1,1),0.05,mat); s.a=[]
    def add(s,p,sz,col,ang=None):
        p=np.atleast_2d(p); n=len(p); sz=np.broadcast_to(np.asarray(sz,float).reshape(-1,1) if np.ndim(sz)==1 and len(sz)==n and n!=3 else sz,(n,3)); V=SG[None]*sz[:,None]/2
        if ang is not None: a=np.broadcast_to(ang,(n,3)); R=np.array([Z(x[2])@Y(x[1])@X(x[0]) for x in a]); V=np.einsum('nij,nkj->nki',R,V)
        s.a.append((V+p[:,None],np.broadcast_to(col,(n,3))))
    def flush(s):
        if s.a: V=np.concatenate([a[0] for a in s.a])[:s.N]; C=np.concatenate([a[1] for a in s.a])[:s.N]; F=np.full((s.N,8,3),-500.); F[:len(V)]=V; K=np.ones((s.N,3)); K[:len(C)]=C; s.d.set(F.reshape(-1,3),np.repeat(K,8,0)); s.a=[]
        s.d.flush()
    def burst(s,t,c,n,speed,size,col,seed=1,up=1.,g=980,spread=1.,dirn=(0,0,0),floor=0.,life=9,flat=False):
        """bits thrown from c at t=0"""
        if t<0 or t>life: return
        r=np.random.default_rng(seed); a=r.random(n)*6.28; q=r.random(n)**.6; v=np.stack([np.cos(a)*q*spread,np.sin(a)*q*spread,(.35+r.random(n))*up],1)*speed*r.uniform(.5,1.,(n,1))+A(*dirn)*r.uniform(.5,1.1,(n,1)); p=A(*c)+v*t-A(0,0,.5*g)*t*t; ok=p[:,2]>floor-4 if not flat else np.ones(n,bool); p[:,2]=np.maximum(p[:,2],floor); z=r.uniform(.5,1.3,(n,1))*np.asarray(size)*ok[:,None]*(1-ss(life*.6,life,t)); cc=np.asarray(col)*r.uniform(.8,1.15,(n,1)); s.add(p,z*np.ones(3),cc,(r.random((n,3))*360+r.normal(0,300,(n,3))*t))
class Rings:
    def __init__(s,mat,n=40,k=28): s.n,s.k=n,k; i=np.arange(k); q=np.stack([i*2,i*2+1,((i+1)%k)*2+1,((i+1)%k)*2],1); s.d=Dyn('Rings',np.zeros((n*k*2,3)),(q[None]+np.arange(n)[:,None,None]*2*k).reshape(-1,4),[],rgb(214,228,224),.12,mat); s.a=[]
    def ring(s,t,c,r0=4,v=70,life=1.6,w=5):
        if 0<=t<life: s.a.append((c[0],c[1],r0+v*t**.8,w*(1-t/life)))
    def drop(s,t,c,n=3,gap=.22,**k): [s.ring(t-i*gap,c,**k) for i in range(n)]
    def flush(s):
        if s.a: a=np.arange(s.k)/s.k*6.2832; cs=np.stack([np.cos(a),np.sin(a)],1); V=np.full((s.n,s.k,2,3),-500.)
        for i,(x,y,r,w) in enumerate(s.a[:s.n]): V[i,:,0,:2]=A(x,y)+cs*r; V[i,:,1,:2]=A(x,y)+cs*(r+w); V[i,...,2]=1.1+.02*i
        if s.a: s.d.set(V.reshape(-1,3))
        s.a=[]; s.d.flush()
class Pads:
    def __init__(s,L,mat,seed=5):
        r=np.random.default_rng(seed); s.P=np.array([q[:3] for q in L],float); n=len(L); k=16; V,q_,t_,C=[],[],[],[]
        for i,(x,y,R) in enumerate(s.P):
            a=np.linspace(.22,6.06,k)+r.random()*6.28; rr=R*(1+.04*np.sin(a*3+i)); o=np.stack([np.cos(a)*rr,np.sin(a)*rr,np.full(k,2.2)],1); u=o*[.93,.93,0]-A(0,0,.6); b=len(np.concatenate(V)) if V else 0; V.append(np.r_[[[0,0,1.6]],o,u]); t_+=[[b,b+1+j,b+2+j] for j in range(k-1)]; q_+=[[b+1+j,b+1+k+j,b+2+k+j,b+2+j] for j in range(k-1)]; g=lerp(rgb(112,150,66),rgb(82,126,70),r.random())*r.uniform(.85,1.15) if r.random()>.08 else rgb(176,150,72); C.append(np.r_[np.repeat([g*1.08],1+k,0),np.repeat([rgb(120,70,60)],k,0)])
        s.V0=np.concatenate(V); s.idx=np.repeat(np.arange(n),2*k+1); s.m=Dyn('Pads',s.V0,q_,t_,np.concatenate(C),0,mat); s.dz={}
    def near(s,p): return int(np.argmin(np.hypot(s.P[:,0]-p[0],s.P[:,1]-p[1])))
    def press(s,p,dz,tilt=(0,0)): s.dz[s.near(p)]=(dz,*tilt)
    def flush(s,t=0):
        z=1.2+.5*np.sin(s.P[:,0]*.05+t*1.7)+.4*np.sin(s.P[:,1]*.04+t*1.2); V=s.V0.copy(); 
        for i,(d,a,b) in s.dz.items(): z[i]+=d; k=s.idx==i; V[k]=V[k]@(X(a)@Y(b)).T
        V[:,:2]+=s.P[s.idx,:2]; V[:,2]+=z[s.idx]; s.m.set(V); s.m.flush(); s.dz={}
