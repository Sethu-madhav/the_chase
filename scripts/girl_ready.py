"""The girl facing the tiger: spear across her body, wading one step back. ready(arm,spear,f0,f1) keys her on those frames (24 fps), then hair and skirt are simulated.
Body space: x = her left, y = up, z = her front (cm in the rig, which is scaled by .75)."""
import bpy,numpy as np,math
from mathutils import Matrix,Vector
from tiger_pose import rot,frame,nrm
P='mixamorig:'; ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
class Body:
    def __init__(s,arm): s.B=arm.data.bones; s.n=[b.name for b in s.B if not b.name.startswith(('Hair','Skirt'))]; s.h={k:np.array(s.B[k].head_local) for k in s.n}; s.par={k:(s.B[k].parent.name if s.B[k].parent else None) for k in s.n}; s.R={}; s.off={}; s.fix={}
    def solve(s):
        s.Q,s.p={},{}
        for k in s.n:
            q=s.par[k]; R=s.R.get(k,np.eye(3)); o=s.off.get(k,np.zeros(3))
            if q is None or q not in s.Q: s.Q[k],s.p[k]=R,s.h[k]+o
            else: s.Q[k]=s.Q[q]@R; s.p[k]=s.p[q]+s.Q[q]@(s.h[k]-s.h[q]+o)
            if k in s.fix: s.Q[k]=s.fix[k]
        return s
    def limb(s,a,b,c,t,pole):
        a,b,c=P+a,P+b,P+c; s.solve(); A,B_,C=s.h[a],s.h[b],s.h[c]; l1,l2=np.linalg.norm(B_-A),np.linalg.norm(C-B_); o=s.p[a]; v=np.asarray(t,float)-o; D=np.linalg.norm(v); m=np.clip(D,abs(l1-l2)*1.05,(l1+l2)*.998); x=v/D; w=np.asarray(pole,float); w=nrm(w-(w@x)*x); c1=(l1*l1+m*m-l2*l2)/(2*l1*m); e=o+x*l1*c1+w*l1*math.sqrt(max(1-c1*c1,0)); f=o+x*m; n=np.cross(x,w); d0=nrm(C-A)
        w0=np.array([0,0,-1.]) if 'Arm' in a else np.array([0,0,1.]); n0=nrm(np.cross(d0,w0)); s.fix[a]=frame(e-o,n)@frame(B_-A,n0).T; s.fix[b]=frame(f-e,n)@frame(C-B_,n0).T; s.solve(); return e,f
def stance(b,t):
    """t seconds; at t=2.3 she is where the painting has her"""
    b.R,b.off,b.fix={},{},{}; T=lambda d:rot((1,0,0),d); Y=lambda d:rot((0,1,0),d); Zr=lambda d:rot((0,0,1),d); br=math.sin(t*2.4)*.6; back=ss(2.6,3.7,t); lift=ss(.9,2.2,t)*(1-ss(2.45,3.25,t)); sway=math.sin(t*1.1)*.8
    b.off[P+'Hips']=np.array([-5+3*back+sway,-11-2.*back+br*.4,-2-9*back]); b.R[P+'Hips']=Y(-20)@T(6)@Zr(-5); b.R[P+'Spine']=T(4+br*.6)@Y(7)@Zr(6); b.R[P+'Spine1']=T(4+br*.6)@Y(8)@Zr(6); b.R[P+'Spine2']=T(2)@Y(4)@Zr(2); b.R[P+'Neck']=T(1)@Y(-3)@Zr(-3); b.R[P+'Head']=T(3+br*.5)@Y(-6+sway)@Zr(-7); b.R[P+'LeftShoulder']=Zr(16); b.R[P+'RightShoulder']=Zr(6)
    j=np.array([math.sin(t*5.3)*.35,math.sin(t*4.1+1)*.4,0]); hl=np.array([19,159+br+1.5*back,40])+j+[sway,0,-9*back]; hr=np.array([-37,113+br*.6,17])+j*.4+[sway,0,-9*back]
    b.limb('LeftArm','LeftForeArm','LeftHand',hl,(1.,-.75,-.15)); b.limb('RightArm','RightForeArm','RightHand',hr,(-.55,-.5,-1.))
    d=nrm(hl-hr); b.fix[P+'LeftHand']=frame(d*.2+np.array([-.75,.35,.55]),d)@frame(np.array([1.,0,0]),np.array([0,0,-1.])).T; b.fix[P+'RightHand']=frame(np.array([.45,.35,.9]),d)@frame(np.array([-1.,0,0]),np.array([0,0,1.])).T
    for S,ax in (('Left',1),('Right',-1)):
        for k in b.n:
            if S+'Hand' in k and k[-1] in '123':
                c=74 if 'Thumb' not in k else 40; b.R[k]=rot((0,0,1),-ax*c) if 'Thumb' not in k else rot((0,1,0),-ax*c)
    foot0=np.array([15,11,8.]); air=np.array([21,37,-39.]); foot1=np.array([19,11,-44.]); lf=foot0*(1-ss(.9,2.2,t))+air*ss(.9,2.2,t); lf=lf*(1-ss(2.45,3.3,t))+foot1*ss(2.45,3.3,t); lf[1]+=6*math.sin(math.pi*np.clip((t-.9)/1.3,0,1))
    b.limb('LeftUpLeg','LeftLeg','LeftFoot',lf,(.18,0,1.)); b.limb('RightUpLeg','RightLeg','RightFoot',(-19,11,-2),(-.22,0,1.)); b.fix[P+'LeftFoot']=Y(10)@T(52*lift); b.fix[P+'RightFoot']=Y(-12)@T(16); b.solve(); return hl,hr
def dress(D):
    """the painting's outfit: narrower, ragged hair, a longer ragged skirt, a stout dark spear with a bright blade, deeper colours"""
    from tree_lib import noise3
    def V(o): a=np.empty(len(o.data.vertices)*3,np.float32); o.data.vertices.foreach_get('co',a); return a.reshape(-1,3).astype(float)
    def put(o,v): o.data.vertices.foreach_set('co',v.astype(np.float32).ravel()); o.data.update()
    o=D['Girl_Hair']; v=V(o); y=v[:,1]; low=ss(176,128,y); n=noise3(np.c_[v[:,0]*2.2,0*y,v[:,2]*2.2],.22,3); v[:,0]=v[:,0]*(1+.13*np.exp(-((y-187)/10)**2)-.30*ss(178,160,y)-.14*ss(150,120,y)); lk=noise3(np.c_[v[:,0]*1.4,0*y,v[:,2]*1.4],.35,7); v[:,0]+=(1.5*np.sin(y*.13+5*lk)+2.4*lk*ss(165,130,y))*low+.9*np.sin(y*.21+9*lk)*ss(192,170,y); v[:,2]-=(1.6+1.8*lk)*ss(185,165,y)*(v[:,2]<2); a=o.data.color_attributes['col']; q=np.empty(len(y)*4,np.float32); a.data.foreach_get('color',q); q=q.reshape(-1,4); q[:,:3]*=np.clip(1.0+.9*noise3(np.c_[v[:,0]*3.1,0*y,v[:,2]*3.1],.5,9),.5,1.8)[:,None]; a.data.foreach_set('color',q.ravel()); v[:,2]-=3.4*ss(178,160,y)*(v[:,2]<2)*(1-.6*low); m=np.clip(168-y,0,None); v[:,1]+=m*np.clip(.16+.55*n,-.12,.5); put(o,v)
    for q in [q for q in D if q.name.startswith('Girl_Skirt')]: v=V(q); y=v[:,1]; m=np.clip(112-y,0,None); v[:,1]-=.24*m; v[:,[0,2]]*=(1+.0022*m)[:,None]; put(q,v)
    for q in [q for q in D if q.name.startswith('Girl_Headband')]: v=V(q); v[:,1]-=6.5*ss(5,-10,v[:,2]); v[:,0]*=1.13; v[:,2]=np.where(v[:,2]<0,v[:,2]*1.36-1.6,v[:,2]*1.02); put(q,v)
    sk=bpy.data.materials['Girl_Cloth'].copy(); sk.name='Skirt'
    for q in [q for q in D if q.name.startswith('Girl_Skirt')]: q.data.materials[0]=sk
    o=D['Girl_Spear']; v=V(o); y=v[:,1]; c=v.mean(0); blade=ss(178,184,y); k=1.55-.15*blade; v[:,0]=c[0]+(v[:,0]-c[0])*k; v[:,2]=c[2]+(v[:,2]-c[2])*k; put(o,v); a=o.data.color_attributes['col']; q=np.empty(len(y)*4,np.float32); a.data.foreach_get('color',q); q=q.reshape(-1,4); q[:,:3]=q[:,:3]*(1-blade[:,None])*.30+(np.array([.46,.50,.53])*(.8+.35*np.sin(v[:,0]*2.1+.6))[:,None])*blade[:,None]; a.data.foreach_set('color',q.ravel()); sp=o.data.materials[0].copy(); sp.name='Spear'; o.data.materials[0]=sp
    for n_,k in dict(Girl_Cloth=(.44,.95,.5),Skirt=(.19,1.25,.487),Girl_Leather=(.26,.8,.5),Girl_Hair=(.20,.95,.5),Girl_Skin=(.50,1.1,.492)).items():
        t=bpy.data.materials[n_].node_tree; b=next(n for n in t.nodes if n.type=='BSDF_PRINCIPLED'); h=t.nodes.new('ShaderNodeHueSaturation'); h.inputs['Value'].default_value,h.inputs['Saturation'].default_value,h.inputs['Hue'].default_value=k; l=b.inputs['Base Color'].links[0]; t.links.new(l.from_socket,h.inputs['Color']); t.links.new(h.outputs[0],b.inputs['Base Color'])
def ready(arm,spear,f0,f1,sim=True,step=1):
    from girl_sim import simulate
    sc=bpy.context.scene; b=Body(arm); RL={k:np.array(b.B[k].matrix_local) for k in b.n}; act=bpy.data.actions.new('Ready'); arm.animation_data_create(); arm.animation_data.action=act; pb=arm.pose.bones; prev={}; ML=None
    # spear: along its own long axis
    V=np.array([v.co[:] for v in spear.data.vertices]); c=V.mean(0); ax=np.linalg.svd(V-c,full_matrices=False)[2][0]; s=(V-c)@ax; wide=lambda m:np.linalg.norm((V[m]-c)-np.outer(s[m],ax),axis=1).max(); ax=ax if wide(s>np.quantile(s,.9))>wide(s<np.quantile(s,.1)) else -ax; s=(V-c)@ax; tip,butt=c+ax*s.max(),c+ax*s.min(); Ls=np.ptp(s); spear.parent=None; spear.rotation_mode='QUATERNION'; W=np.array(arm.matrix_world); k_=arm.matrix_world.to_scale()[0]
    print('spear length in rig units',round(Ls,1))
    for f in range(f0,f1+1,step):
        hl,hr=stance(b,f/24.); PM={}
        for k in b.n: A=np.eye(4); A[:3,:3]=b.Q[k]; A[:3,3]=b.p[k]-b.Q[k]@b.h[k]; PM[k]=A@RL[k]
        for k in b.n:
            q=b.par[k]; M=np.linalg.inv(RL[k])@(RL[q]@np.linalg.inv(PM[q]) if q else np.eye(4))@PM[k]; l,qu,_=Matrix(M.tolist()).decompose()
            if k in prev and prev[k].dot(qu)<0: qu.negate()
            prev[k]=qu; pb[k].rotation_mode='QUATERNION'; pb[k].location=l; pb[k].rotation_quaternion=qu; pb[k].scale=(1,1,1); pb[k].keyframe_insert('location',frame=f); pb[k].keyframe_insert('rotation_quaternion',frame=f)
        grip=lambda S:(np.mean([b.p[k] for k in b.n if S+'Hand' in k and k.endswith(('Index1','Middle1','Ring1','Pinky1','Index2','Middle2'))],0) if any(k.endswith('Index1') for k in b.n) else b.p[P+S+'Hand'])
        gl,gr=grip('Left'),np.mean([b.p[k] for k in b.n if 'RightHand' in k and k.endswith(('Index2','Middle2','Ring2','Index3','Middle3'))],0); d=nrm(gl-gr); o=gr-d*62.; Q=frame(d,np.array([0,0,1.]))@frame(ax,np.array([.3,.8,.5])).T; M=np.eye(4); M[:3,:3]=Q; M[:3,3]=o-Q@butt; M=W@M; l,qu,sl=Matrix(M.tolist()).decompose()
        if 'sp' in prev and prev['sp'].dot(qu)<0: qu.negate()
        prev['sp']=qu; spear.location=l; spear.rotation_quaternion=qu; spear.scale=sl; [spear.keyframe_insert(x,frame=f) for x in ('location','rotation_quaternion','scale')]
    if sim: simulate(f0,f1,arm,wind=(60,0,25),pre=40)
