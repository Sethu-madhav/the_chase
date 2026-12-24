"""pose(name): stand / look / ready / run, and with the spear on her back: carry / pick (lily in her fingers) / draw (hand on the shaft); for the look pictures; hair and skirt are settled with girl_sim. Body space: x = her left, y = up, z = her front."""
import bpy,math,numpy as np
from mathutils import Matrix
from girl_ready import Body,P
from tiger_pose import rot,frame,nrm
from girl_sim import simulate
T=lambda d:rot((1,0,0),d); Y=lambda d:rot((0,1,0),d); Z=lambda d:rot((0,0,1),d); _done={}
_tq=[]
def rot2(a,b): a,b=nrm(a),nrm(b); v=np.cross(a,b); K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]); return np.eye(3)+K+K@K/(1+a@b)
def fingers(b,S,c,spread=0,thumb=None):
    ax=1 if S=='Left' else -1
    for k in b.n:
        if S+'Hand' in k and k[-1] in '123':
            n=int(k[-1])
            if 'Thumb' in k:
                if thumb:                                       # closed round a shaft that runs across the palm
                    t_=nrm(np.array([ax*.77,-.45,.46])); g_=[np.array(q)*[ax,1,1] for q in ((.45,-.76,-.20),(.70,-.50,-.52),(.86,-.05,-.50))]; q_=rot2(t_,g_[n-1]); b.R[k]=_tq[-1].T@q_ if n>1 else q_; _tq.append(q_)
                else: b.R[k]=rot((0,1,0),-ax*c*.3)
            else: f=[q for q in ('Index','Middle','Ring','Pinky') if q in k][0]; i=('Index','Middle','Ring','Pinky').index(f); b.R[k]=rot((0,0,1),-ax*c*(1+.10*i)*(1 if n<3 else .8))@(rot((0,1,0),ax*spread*(i-1.2)) if n==1 else np.eye(3))
def hand(b,S,d,across): ax=1. if S=='Left' else -1.; b.fix[P+S+'Hand']=frame(np.array(d,float),np.array(across,float))@frame(np.array([ax,0,0]),np.array([0,0,1.])).T
def stand(b,head=0,reach=False):
    b.off[P+'Hips']=np.array([0,-3.0,0]); b.R[P+'Spine']=T(1.5); b.R[P+'Spine2']=T(-1.5); b.R[P+'Neck']=T(2)@Y(head*.35); b.R[P+'Head']=T(-1)@Y(head*.65); b.R[P+'LeftShoulder']=Z(-7); b.R[P+'RightShoulder']=Z(5)
    f=b.h[P+'LeftFoot'][1]; b.limb('LeftUpLeg','LeftLeg','LeftFoot',(16.5,f,0),(.22,0,1.)); b.limb('RightUpLeg','RightLeg','RightFoot',(-16.5,f,1),(-.22,0,1.)); b.fix[P+'LeftFoot']=Y(17); b.fix[P+'RightFoot']=Y(-17)
    b.limb('LeftArm','LeftForeArm','LeftHand',(31.5,91,7),(.75,.1,-.8)); hand(b,'Left',(.10,-1.,.12),(-.35,.05,1.)); fingers(b,'Left',16,3)
    b.limb('RightArm','RightForeArm','RightHand',(-30,120,37) if reach else (-44.5,123,16),(-.55,-1.,-.55) if reach else (-.35,-1.,-.55)); d=nrm(np.array([-.055,1.,-.02])); hand(b,'Right',(-.25,.16,.95) if reach else (-.62,.18,.72),d); fingers(b,'Right',72,0,42); return d,None
def ready(b):
    b.off[P+'Hips']=np.array([0,-24,0]); b.R[P+'Hips']=Y(20)@T(20); b.R[P+'Spine']=T(9)@Y(-4); b.R[P+'Spine1']=T(8)@Y(-5); b.R[P+'Spine2']=T(5)@Y(-5); b.R[P+'Neck']=T(-13)@Y(-8); b.R[P+'Head']=T(-16)@Y(-6); f=b.h[P+'LeftFoot'][1]
    b.limb('RightUpLeg','RightLeg','RightFoot',(-15,f,34),(-.30,.1,1.)); b.limb('LeftUpLeg','LeftLeg','LeftFoot',(24,f+4.5,-38),(.45,-.1,1.)); b.fix[P+'RightFoot']=Y(-6); b.fix[P+'LeftFoot']=Y(38)@T(16)
    b.R[P+'LeftShoulder']=Z(3); b.R[P+'RightShoulder']=Z(-6); d=nrm(np.array([-.16,-.40,.90])); b.limb('RightArm','RightForeArm','RightHand',(-32,78,31),(-.75,.15,-1.)); hand(b,'Right',(-.05,-.85,.45),d); fingers(b,'Right',72,0,42)
    b.limb('LeftArm','LeftForeArm','LeftHand',(56,88,22),(.2,-.5,-1.)); hand(b,'Left',(.80,-.42,.45),(-.55,.0,1.)); fingers(b,'Left',12,8); return d,122.
PINCH=dict(Index=(26.5,38.5,25.4),Middle=(44,56,34),Ring=(58,64,36),Pinky=(66,64,36)); PTH=[[28.2,-3.3,-23.],[0,0,28.4],[0,0,13.2]]
LOOK=lambda b,down,left=0:[b.R.__setitem__(P+k,Y(left)@T(down)) for k in ('Leye','Reye')]
def pinch(b,S='Right'):
    ax=1 if S=='Left' else -1
    for f,c in PINCH.items():
        for n in (1,2,3): b.R[P+f'{S}Hand{f}{n}']=rot((0,0,1),-ax*c[n-1])
    for n in (1,2,3): x,y,z=PTH[n-1]; b.R[P+f'{S}HandThumb{n}']=rot((0,1,0),-ax*y)@rot((0,0,1),-ax*z)@rot((1,0,0),x)
def pick(b):
    stand(b,8); b.R[P+'Spine2']=T(3)@Y(-4); b.R[P+'Neck']=T(8)@Y(-6); b.R[P+'Head']=T(9)@Y(-6)
    b.limb('RightArm','RightForeArm','RightHand',(-15,125,29),(-.75,-1.,-.35)); hand(b,'Right',(.62,.50,.60),(-.45,.80,-.15)); pinch(b); LOOK(b,13); return None
def lily_matrix(b):
    t=(b.p[P+'RightHandIndex4']+b.p[P+'RightHandThumb4'])/2; z=nrm(np.array([.04,1.,-.16])); x=nrm(np.cross([0,0,1.],z)); M=np.eye(4); M[:3,:3]=np.stack([x,np.cross(z,x),z],1); M[:3,3]=t-M[:3,:3]@np.array([1.8,.57,-12.6]); return M      # that point of the bent stem lies between her finger and thumb
def carry(b):
    stand(b,-4); b.limb('RightArm','RightForeArm','RightHand',(-31.5,91,5),(-.75,.1,-.8)); hand(b,'Right',(-.10,-1.,.12),(.35,.05,1.)); fingers(b,'Right',16,3); return None
def draw(b):                                                        # right hand up and back over her shoulder, on the shaft
    stand(b,-10); b.R[P+'RightShoulder']=Z(-24)@Y(8); b.R[P+'Spine2']=T(-4)@Y(8); b.solve(); sh,d=GRIP(b,33.); hd=np.array([.73,.38,-.43]); w=sh-hd*8
    for _ in range(6): b.limb('RightArm','RightForeArm','RightHand',w,(-.9,.1,.45)); hand(b,'Right',hd-d*(hd@d),d); fingers(b,'Right',72,0,42); b.solve(); e=sh-FIST(b); w=w+e
    print('draw: fist off the shaft by',np.linalg.norm(e).round(2)); return None
def GRIP(b,s=40.):
    """the point s above the strap on the shaft, and the shaft's direction, as she stands now"""
    D_=bpy.data.objects; A=b.B; out=[]
    for n,k in (('Spear_BackLow','Hips'),('Spear_BackHigh','Spine2')): e=D_[n]; k=P+k; bo=A[k]; r=np.array(bo.matrix_local@Matrix.Translation((0,bo.length,0))@e.matrix_basis)[:3,3]; out.append(b.p[k]+b.Q[k]@(r-b.h[k]))
    d=nrm(out[1]-out[0]); return out[1]+d*s,d
def FIST(b): return np.mean([b.p[k] for k in b.n if 'RightHand' in k and k.endswith(('Index2','Middle2','Ring2','Index3','Middle3','Index1','Middle1'))],0)+b.Q[P+'RightHand']@np.array([0,-.5,0])
def spear_matrix(b,d,gr,flat):
    g=FIST(b); Q=frame(d,np.array([0,0,1.])); Q=np.stack([np.cross(d,Q[:,1]),d,Q[:,1]],1); gr=(g[1]-.4)/d[1] if gr is None else gr; M=np.eye(4); M[:3,:3]=Q; M[:3,3]=g-d*gr; return M@np.array([[0,0,1,0],[0,1,0,0],[-1,0,0,0],[0,0,0,1.]]) if flat else M
def pose(name):
    import girl_props as GPR
    sc=bpy.context.scene; arm=bpy.data.objects['Girl_Rig']; sp=bpy.data.objects['Girl_Spear']
    if name in _done and _done.get('now')==name: return _done[name]
    if arm.animation_data: arm.animation_data.action=None
    for q in (sp,*sp.children): q.hide_render=False
    if name=='run':
        from girl_sim import play
        play(arm,'FastRun',1); GPR.spear('back'); GPR.lily('hair'); simulate(-20,10,arm); sc.frame_set(10); bpy.context.view_layer.update(); q=arm.matrix_world@arm.pose.bones[P+'Hips'].head; _done[name]=(q.x,q.y,0); _done['now']=name; return _done[name]
    b=Body(arm); b.R,b.off,b.fix={},{},{}; own=dict(carry=carry,pick=pick,draw=draw).get(name); d,gr=(own(b),None) if own else ready(b) if name=='ready' else stand(b,6 if name=='look' else 0,name=='reach'); b.solve(); RL={k:np.array(b.B[k].matrix_local) for k in b.n}; PM={}; act=bpy.data.actions.new('P_'+name); arm.animation_data_create(); arm.animation_data.action=act
    for k in b.n: A=np.eye(4); A[:3,:3]=b.Q[k]; A[:3,3]=b.p[k]-b.Q[k]@b.h[k]; PM[k]=A@RL[k]
    for k in b.n: q=b.par[k]; M=np.linalg.inv(RL[k])@(RL[q]@np.linalg.inv(PM[q]) if q else np.eye(4))@PM[k]; l,qu,_=Matrix(M.tolist()).decompose(); pb=arm.pose.bones[k]; pb.rotation_mode='QUATERNION'; pb.location=l; pb.rotation_quaternion=qu; pb.scale=(1,1,1); pb.keyframe_insert('location',frame=1); pb.keyframe_insert('rotation_quaternion',frame=1)
    GPR.lily({'pick':'hand','carry':'hair','draw':'hair'}.get(name,'off'))
    if own: GPR.spear('back')
    else: GPR.spear('free'); M=spear_matrix(b,d,gr,name!='ready'); sp.parent=arm; sp.matrix_parent_inverse=Matrix.Identity(4); sp.rotation_mode='QUATERNION'; sp.matrix_basis=Matrix(M.tolist())
    simulate(1,2,arm,pre=70); sc.frame_set(1); bpy.context.view_layer.update(); _done[name]=(0,0,0); _done['now']=name; return _done[name]
