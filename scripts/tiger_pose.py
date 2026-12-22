"""Poses the tiger with plain numpy: spine, shoulder blades, leg IK, jaw, ears, tail. Used to build and preview the 'Stalk' action.
Space: the standing pose of the model (cm), nose to -x, its left = -y, up = z, middle y = 6.1. Every bone has a turn Q and a joint position p, both relative to standing."""
import numpy as np
MID=6.1
nrm=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
SHORT={'Root':'GLTF_created_0','Root2':'_rootJoint','Pelvis':'Pelvis','Spine':'Spine_02','Spine1':'Spine1_','Spine2':'Spine2_','Neck':'Neck_','Head':'Head_','EarL':'Ponytail1_','EarR':'Ponytail2_','EarLn':'Ponytail1Nub','EarRn':'Ponytail2Nub','Jaw':'Bone01','LipL':'Bone02(','LipR':'Bone02_','Tong':'Bone03','Tong1':'Bone04','Tong2':'Bone05','HeadN':'HeadNub',
 'Tail':'Bip01 Tail_','Tail1':'Bip01 Tail1','Tail2':'Bip01 Tail2','Tail3':'Bip01 Tail3','TailN':'TailNub'}
for s in 'LR':
    for a,b in (('Scap','Clavicle'),('UArm','UpperArm'),('FArm','Forearm'),('Hand','Hand'),('Fing','Finger0_'),('FingN','Finger0Nub'),('Thigh','Thigh'),('Calf','Calf'),('Hock','HorseLink'),('Foot','Foot'),('Toe','Toe0_'),('ToeN','Toe0Nub')): SHORT[a+s]=f'{s} {b}'
def rot(axis,deg):
    a=np.radians(deg); x,y,z=nrm(np.asarray(axis,float)); c,s=np.cos(a),np.sin(a); K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]]); return np.eye(3)+s*K+(1-c)*K@K
pitch=lambda d:rot((0,1,0),d)       # + = nose up
yaw=lambda d:rot((0,0,1),d)         # + = nose to its left (screen right when it faces us)
roll=lambda d:rot((1,0,0),d)
def frame(d,n):
    """right-handed frame with x along d, z as close to n as possible"""
    x=nrm(d); y=nrm(np.cross(n,x)); return np.stack([x,y,np.cross(x,y)],1)
def soften(W,st,tri,gn,n=14):
    """spread the skin weights a little over the trunk and upper legs, so deep folds at hip and shoulder do not pinch"""
    _,w=np.unique(np.round(st,3),axis=0,return_inverse=True); w=w.ravel(); m=w.max()+1; c=np.bincount(w,minlength=m)[:,None]; D=np.zeros((m,W.shape[1])); np.add.at(D,w,W); D/=c; D0=D.copy()
    k=W[:,[any(q in g for q in('Head','Bone0','Pony','Hand','Finger','Foot','Toe','zz')) for g in gn]].sum(1); K=np.zeros(m); np.add.at(K,w,k); K=np.clip(K/c[:,0]*2,0,1); pw=np.zeros(m); np.add.at(pw,w,W[:,[any(q in g for q in('Hand','Finger','Foot','Toe')) for g in gn]].sum(1)); K=(K*(1-.85*np.clip(pw/c[:,0],0,1)))[:,None]
    e=np.unique(np.sort(w[np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]])],1),axis=0); e=e[e[:,0]!=e[:,1]]; deg=np.maximum(np.bincount(e.ravel(),minlength=m),1)[:,None]
    for _ in range(n): G=np.zeros_like(D); np.add.at(G,e[:,0],D[e[:,1]]); np.add.at(G,e[:,1],D[e[:,0]]); D=.4*D+.6*G/deg
    D=D*(1-K)+D0*K; i=np.argsort(-D,1)[:,:4]; T=np.zeros_like(D); np.put_along_axis(T,i,np.take_along_axis(D,i,1),1); return (T/T.sum(1,keepdims=True))[w]
def supple_tail(W,st,bh,bn,gn):
    """four stiff tail bones bend like a rope: every vertex follows a smooth (quadratic B-spline) mix of its neighbours along the tail"""
    T=[next(i for i,b in enumerate(bn) if b.startswith('Bip01 '+k)) for k in ('Tail_','Tail1','Tail2','Tail3')]; J=[bh[i] for i in T]; J.append(J[-1]+(J[-1]-J[-2])*1.7); best=np.full(len(st),1e9); u=np.zeros(len(st))
    for i in range(4): a,b=J[i],J[i+1]; t=np.clip((st-a)@(b-a)/((b-a)@(b-a)),0,1); e=np.linalg.norm(st-a-t[:,None]*(b-a),axis=1); m=e<best; best=np.where(m,e,best); u=np.where(m,i+t,u)
    c=[gn.index(bn[i]) for i in T]; nub=[j for j,g in enumerate(gn) if 'TailNub' in g]; tw=W[:,c+nub].sum(1); x=np.abs(u[:,None]-(np.arange(4)+.5)); w=np.where(x<.5,.75-x*x,np.where(x<1.5,.5*(1.5-x)**2,0)); w[:,0]+=np.clip(.5*(.5-u),0,None); w/=w.sum(1,keepdims=True); W=W.copy(); W[:,nub]=0; W[:,c]=w*tw[:,None]; return W/W.sum(1,keepdims=True)
class Rig:
    def __init__(s,wk):
        from tiger_shape import shifts
        d=np.load(wk+'/tiger.npz'); s.bn=[str(b) for b in d['bn']]; s.par=d['par']; sp=shifts(d['bh'],d['par'],s.bn); s.h=d['bh']+sp; s.i={k:next(j for j,b in enumerate(s.bn) if v in b and not (k in('Spine1','Spine2') and 'Pony' in b)) for k,v in SHORT.items()}
        for k in ('Tail','Tail1','Tail2','Tail3'): s.i[k]=next(j for j,b in enumerate(s.bn) if b.startswith(SHORT[k]))
        s.gn=[str(x) for x in d['names']]; s.g2b=[s.bn.index(x) for x in s.gn]; W=d['W'].astype(np.float64); W=W/W.sum(1,keepdims=True); from tiger_form import patches; s.PT=patches(d['stand'],d['tri'],W,s.gn); s.W=soften(W,d['stand'],np.r_[d['tri'],s.PT],s.gn); s.W=supple_tail(s.W,d['stand'],d['bh'],s.bn,s.gn); s.tri=d['tri']; s.d=d; s.reset()
        s.H=lambda k:s.h[s.i[k]]
    def reset(s): n=len(s.bn); s.R=np.tile(np.eye(3),(n,1,1)); s.off=np.zeros((n,3)); s.S=np.ones(n); s.fix={}
    def turn(s,k,R): s.R[s.i[k]]=R
    def move(s,k,v): s.off[s.i[k]]=v
    def hold(s,k,Q,p=None): s.fix[s.i[k]]=(Q,p)          # Q (and p) given directly in world terms
    def solve(s):
        n=len(s.bn); s.Q=np.zeros((n,3,3)); s.p=np.zeros((n,3))
        for j in range(n):
            q=s.par[j]
            if q<0: s.Q[j]=s.R[j]; s.p[j]=s.h[j]+s.off[j]
            else: s.Q[j]=s.Q[q]@s.R[j]; s.p[j]=s.p[q]+s.Q[q]@(s.h[j]-s.h[q]+s.off[j])
            if j in s.fix:
                Q,p=s.fix[j]
                if Q is not None: s.Q[j]=Q
                if p is not None: s.p[j]=p
        return s
    def P(s,k): return s.p[s.i[k]]
    def aim(s,k,head,climb):
        """point a tail bone: heading in degrees from straight back towards its right, climb in degrees"""
        nx={'Tail':'Tail1','Tail1':'Tail2','Tail2':'Tail3'}.get(k); d0=s.H(nx)-s.H(k) if nx else np.array([30.,0,-6.]); a,b=np.radians(head),np.radians(climb); d=np.array([np.cos(a)*np.cos(b),np.sin(a)*np.cos(b),np.sin(b)])
        d0=nrm(d0); v=np.cross(d0,d); c=d0@d; K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]); s.hold(k,np.eye(3)+K+K@K/(1+c)); s.solve()
    def limb2(s,a,b,c,target,pole):
        """two-bone IK: joints a,b bend so that c's joint lands on target; the elbow/knee points towards pole. returns the reach that was missing"""
        A,B,C=s.H(a),s.H(b),s.H(c); l1,l2=np.linalg.norm(B-A),np.linalg.norm(C-B); s.solve(); o=s.P(a); t=np.asarray(target,float); v=t-o; D=np.linalg.norm(v); m=min(D,(l1+l2)*.995); m=max(m,abs(l1-l2)*1.05); x=v/D
        c1=(l1*l1+m*m-l2*l2)/(2*l1*m); w=np.asarray(pole,float); w=nrm(w-(w@x)*x); e=o+x*l1*c1+w*l1*np.sqrt(max(1-c1*c1,0)); f=o+x*m
        x0=nrm(C-A); w0=(B-A)-((B-A)@x0)*x0; n0=nrm(np.cross(x0,nrm(w0))); n1=np.cross(x,w)
        s.hold(a,frame(e-o,n1)@frame(B-A,n0).T); s.hold(b,frame(f-e,n1)@frame(C-B,n0).T); s.solve(); return D-m
    def skin(s,V,W=None):
        W=s.W if W is None else W; b=np.array(s.g2b); Q=s.Q[b]*s.S[b][:,None,None]; T=s.p[b]-np.einsum('bij,bj->bi',Q,s.h[b]); M=np.einsum('vb,bij->vij',W,Q); return np.einsum('vij,vj->vi',M,V)+W@T
