"""Acting tools for the girl: feet that stay where they are put (world cm), hands that reach a place, a head and eyes that follow something. Used by the clip*_moves.py files.
Body space (rig units, cm/.75): x = her left, y = up, z = her front. Angles: (pitch forward, turn to her left, tilt to her right). yaw 0 = she looks along -y."""
import bpy,math,numpy as np
from mathutils import Matrix
from girl_ready import Body,P
from tiger_pose import rot,frame,nrm
import girl_pose as GP
T=lambda d:rot((1,0,0),d); Y=lambda d:rot((0,1,0),d); Z=lambda d:rot((0,0,1),d); A=lambda *v:np.array(v,float); E=lambda r:Y(r[1])@T(r[0])@Z(r[2]); lerp=lambda a,b,k:np.asarray(a,float)*(1-k)+np.asarray(b,float)*k
ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1)); face_to=lambda d:math.degrees(math.atan2(d[0],-d[1])); SC=.75; SIDE={'L':('Left',1.),'R':('Right',-1.)}
def K(t,*k):
    """smooth curve through keys (time, value): eases into every extreme, never overshoots"""
    x=np.array([a for a,_ in k],float); v=np.array([np.atleast_1d(np.asarray(b,float)) for _,b in k]); one=np.ndim(k[0][1])==0
    if t<=x[0] or len(x)==1: r=v[0]
    elif t>=x[-1]: r=v[-1]
    else:
        h=np.diff(x)[:,None]; s=np.diff(v,axis=0)/h; m=np.zeros_like(v); a,b=s[:-1],s[1:]; w1,w2=2*h[1:]+h[:-1],h[1:]+2*h[:-1]; ok=a*b>0; m[1:-1]=np.where(ok,(w1+w2)/(w1/np.where(ok,a,1)+w2/np.where(ok,b,1)),0); i=min(np.searchsorted(x,t,side='right')-1,len(x)-2); u=(t-x[i])/h[i,0]; r=(2*u**3-3*u*u+1)*v[i]+(u**3-2*u*u+u)*h[i]*m[i]+(3*u*u-2*u**3)*v[i+1]+(u**3-u*u)*h[i]*m[i+1]
    return float(r[0]) if one else r
def wob(t,seed,f=1.):
    """slow living movement, about -1..1"""
    return .6*math.sin(t*f*2.1+seed*1.7)+.4*math.sin(t*f*3.7+seed*4.1)
class Actor:
    BALL=A(0,1.2,15.3)                                             # sole under the ball of the foot, next to the ankle's own x
    def __init__(s,arm):
        s.arm=arm; s.b=Body(arm); s.RL={k:np.array(s.b.B[k].matrix_local) for k in s.b.n}; s.prev={}; s.keys=[o for o in bpy.data.objects if o.type=='MESH' and o.data.shape_keys and o.name.startswith('Girl_') and 'Lily' not in o.name]; s.sole=float(min(v.co.y for v in bpy.data.objects['Girl_Sandals'].data.vertices)); s.face_keys=[]
        for o in s.keys:
            for k in o.data.shape_keys.key_blocks[1:]: k.slider_min=-1
    def shot(s,name): s.act=bpy.data.actions.new(name); s.arm.animation_data_create(); s.arm.animation_data.action=s.act; s.prev={}; s.name=name; s.face_keys=[]
    def root(s,p,yaw): a=math.radians(yaw); c,q=math.cos(a),math.sin(a); s.yaw=yaw; s.pos=A(*p); s.Rw=np.array([[c,-q,0],[q,c,0],[0,0,1.]])@np.array([[1.,0,0],[0,0,-1],[0,1,0]]); s.b.R,s.b.off,s.b.fix={},{},{}; GP._tq.clear()
    def w2b(s,p): return s.Rw.T@(A(*p)-s.pos)/SC+A(0,s.sole,0)     # the ground she stands on is at her soles
    def b2w(s,p): return s.Rw@(np.asarray(p,float)-A(0,s.sole,0))*SC+s.pos
    def torso(s,hip=(0,-3,0),hr=(0,0,0),sp=(0,0,0),chest=(0,0,0),lsh=(0,0),rsh=(0,0)):
        """hip offset, hip angles, spine angles (spread over three joints), extra chest angles, shoulders (up, forward)"""
        b=s.b; b.off[P+'Hips']=A(*hip); b.R[P+'Hips']=E(hr); q=A(*sp)/3; b.R[P+'Spine']=E(q); b.R[P+'Spine1']=E(q); b.R[P+'Spine2']=E(q+A(*chest)); b.R[P+'LeftShoulder']=Z(lsh[0])@Y(-lsh[1]); b.R[P+'RightShoulder']=Z(-rsh[0])@Y(rsh[1]); b.solve()
    def head(s,at=None,add=(0,0,0),w=1.,eyes=None,low=52):
        """at = world point she turns to; eyes = world point the eyes go to (default: the same)"""
        b=s.b; b.solve(); Q=b.Q[P+'Spine2']; o=b.p[P+'Head']+Q@A(0,13,12); yw=pt=0.
        if at is not None: v=Q.T@(s.w2b(at)-o); yw=np.clip(math.degrees(math.atan2(v[0],v[2])),-72,72)*w; pt=np.clip(-math.degrees(math.atan2(v[1],math.hypot(v[0],v[2]))),-42,low)*w
        b.R[P+'Neck']=Y(yw*.4+add[1]*.4)@T(pt*.4+add[0]*.4)@Z(add[2]*.4); b.R[P+'Head']=Y(yw*.6+add[1]*.6)@T(pt*.6+add[0]*.6)@Z(add[2]*.6); b.solve(); e=eyes if eyes is not None else at
        if e is not None: q=b.Q[P+'Head']; v=q.T@(s.w2b(e)-(b.p[P+'Leye']+b.p[P+'Reye'])/2); l=np.clip(math.degrees(math.atan2(v[0],v[2])),-24,24); d=np.clip(-math.degrees(math.atan2(v[1],math.hypot(v[0],v[2]))),-15,17); GP.LOOK(b,d,l)
    def leg(s,S,ball,yaw=None,pitch=0.,out=.16,toe=None):
        """ball = world place of the sole under the ball of her foot; pitch + = heel up, - = toes up; toe = extra bend of the toes"""
        n,ax=SIDE[S]; b=s.b; y=(s.yaw if yaw is None else yaw)-s.yaw; F=Y(y)@T(pitch); a0=b.h[P+n+'Foot']; bl=A(a0[0],s.sole,s.BALL[2]); p=s.w2b(ball)+A(0,max(0,math.sin(math.radians(-pitch)))*17,0); k=p+F@(a0-bl); pole=Y(y*.75)@A(ax*out,0,1.); b.limb(n+'UpLeg',n+'Leg',n+'Foot',k,pole); b.fix[P+n+'Foot']=F; b.R[P+n+'ToeBase']=T(-max(pitch,0)*.8 if toe is None else toe); b.solve()
    def place(s,p,to):
        """a point given on her standing body (rest pose) that rides on her chest, head, hips; 'body' = stays put; 'world' = world cm"""
        b=s.b
        if to=='world': return s.w2b(p)
        if to=='body': return A(*p)
        k=P+{'chest':'Spine2','head':'Head','hips':'Hips'}[to]; return b.p[k]+b.Q[k]@(A(*p)-b.h[k])
    def arm_(s,S,p,pole,to='chest',d=None,across=None,curl=18,spread=3,dto=None,pinch=0.):
        """wrist to p; d = where the fingers point, across = where the thumb side points (both in the same space as p unless dto says otherwise)"""
        n,ax=SIDE[S]; b=s.b; q=s.place(p,to); rk={'chest':'Spine2','head':'Head','hips':'Hips'}; R=lambda sp:np.eye(3) if sp in('body',None) else s.Rw.T if sp=='world' else b.Q[P+rk[sp]]; b.limb(n+'Arm',n+'ForeArm',n+'Hand',q,R(to if to!='world' else 'body')@A(*pole)); Q=R(dto or (to if to!='world' else 'body'))
        if d is not None: GP.hand(b,n,Q@A(*d),Q@A(*across))
        GP.fingers(b,n,curl,spread)
        if pinch>0:
            R0={k:v for k,v in b.R.items() if n+'Hand' in k}; GP.pinch(b,n)
            for k in list(b.R):
                if n+'Hand' in k and k in R0 and pinch<1: b.R[k]=GP.rot2(A(1,0,0),A(1,0,0))@orth(R0[k]*(1-pinch)+b.R[k]*pinch)
        b.solve()
    def tip(s,S): n=SIDE[S][0]; b=s.b; return (b.p[P+n+'HandIndex4']+b.p[P+n+'HandThumb4'])/2     # between finger and thumb
    def face(s,**k): s._face=k
    def key(s,f):
        b=s.b; b.solve(); M0=np.eye(4); M0[:3,:3]=s.Rw*SC; M0[:3,3]=s.pos-s.Rw@A(0,s.sole,0)*SC; l,q,sc=Matrix(M0.tolist()).decompose(); a=s.arm; a.rotation_mode='QUATERNION'
        if 'root' in s.prev and s.prev['root'].dot(q)<0: q.negate()
        s.prev['root']=q; a.location=l; a.rotation_quaternion=q; a.scale=(SC,)*3; [a.keyframe_insert(x,frame=f) for x in('location','rotation_quaternion','scale')]; PM={}
        for k in b.n: X=np.eye(4); X[:3,:3]=b.Q[k]; X[:3,3]=b.p[k]-b.Q[k]@b.h[k]; PM[k]=X@s.RL[k]
        for k in b.n:
            p=b.par[k]; M=np.linalg.inv(s.RL[k])@(s.RL[p]@np.linalg.inv(PM[p]) if p else np.eye(4))@PM[k]; l,q,_=Matrix(M.tolist()).decompose(); pb=a.pose.bones[k]
            if k in s.prev and s.prev[k].dot(q)<0: q.negate()
            s.prev[k]=q; pb.rotation_mode='QUATERNION'; pb.location=l; pb.rotation_quaternion=q; pb.scale=(1,1,1); pb.keyframe_insert('rotation_quaternion',frame=f); (p is None or k in b.off) and pb.keyframe_insert('location',frame=f)
        fk=getattr(s,'_face',{})
        for o in s.keys:
            for n in o.data.shape_keys.key_blocks[1:]: n.value=fk.get(n.name,0.); n.keyframe_insert('value',frame=f)
    def finish(s):
        """names the face curves of this shot, so every shot keeps its own"""
        for o in s.keys:
            ad=o.data.shape_keys.animation_data
            if ad and ad.action: ad.action.name=f'{s.name}|{o.name}'; ad.action.use_fake_user=True; ad.action=None
        s.act.use_fake_user=True
def orth(M): u,_,v=np.linalg.svd(M); return u@v
def lily_in(b_tip,up,turn=0.):
    """the lily's place when its stem sits between finger and thumb (body space); up = where the flower points, turn = spin round the stem"""
    z=nrm(A(*up)); x=nrm(np.cross([0,0,1.],z)); y=np.cross(z,x); a=math.radians(turn); x,y=x*math.cos(a)+y*math.sin(a),-x*math.sin(a)+y*math.cos(a); M=np.eye(4); M[:3,:3]=np.stack([x,y,z],1); M[:3,3]=np.asarray(b_tip)-M[:3,:3]@A(1.8,.57,-12.6); return M
