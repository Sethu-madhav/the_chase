"""recorded motion -> her skeleton. All in Blender axes, metres, 30 pictures a second."""
import numpy as np,json
from scipy.spatial.transform import Rotation as Ro, Slerp
from scipy.ndimage import gaussian_filter1d
r_=np.load('rig/rest.npz'); BN=[str(x) for x in r_['names']]; BI={n:i for i,n in enumerate(BN)}; RM=r_['M']; PAR=r_['par']; RR,RP=RM[:,:3,:3],RM[:,:3,3]; ar=np.array; FPS=30
unit=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
def between(a,b):                                  # smallest turn from direction a to b (many at once)
    a,b=np.broadcast_arrays(unit(a),unit(b)); c=np.cross(a,b); s=np.linalg.norm(c,axis=-1); d=(a*b).sum(-1); return Ro.from_rotvec((unit(c)*np.arctan2(s,d)[...,None]).reshape(-1,3)).as_matrix().reshape(a.shape[:-1]+(3,3))
def bvh(path):                                     # -> names, parents, offsets, positions, global rotations (y up)
    L=open(path).read().split('\n'); names=[];par=[];off=[];ch=[];st=[]; i=0
    while not L[i].startswith('MOTION'):
        t=L[i].split()
        if t and t[0] in('ROOT','JOINT'): names.append(t[1]); par.append(st[-1] if st else -1); off.append(0); ch.append([]); cur=len(names)-1
        elif t and t[0]=='End': cur=-1
        elif t and t[0]=='{': st.append(cur)
        elif t and t[0]=='}': st.pop()
        elif t and t[0]=='OFFSET' and st[-1]>=0: off[st[-1]]=[float(x) for x in t[1:]]
        elif t and t[0]=='CHANNELS': ch[st[-1]]=t[2:]
        i+=1
    D=ar([[float(x) for x in l.split()] for l in L[i+3:] if l.strip()]); n=len(D); G=np.zeros((n,len(names),3,3)); P=np.zeros((n,len(names),3)); c=0
    for j in range(len(names)):
        a=D[:,c:c+len(ch[j])]; c+=len(ch[j]); ro=[q for q,x in enumerate(ch[j]) if 'rot' in x]; R=Ro.from_euler(''.join(ch[j][q][0] for q in ro),a[:,ro],degrees=True).as_matrix(); o=ar(off[j])
        if par[j]<0: G[:,j]=R; P[:,j]=a[:,:3]+0*o
        else: G[:,j]=G[:,par[j]]@R; P[:,j]=P[:,par[j]]+G[:,par[j]]@o
    return names,par,ar(off,float),P,G
C=ar([[1,0,0],[0,0,-1],[0,1,0.]])                  # y-up, facing z  ->  z-up, facing -y
MAP=dict(Hips='Hips',Spine='Spine',Chest='Spine1',UpperChest='Spine2',Neck='Neck',Head='Head')
for s,S in(('L','Left'),('R','Right')):
    MAP.update({'Shoulder.'+s:S+'Shoulder','UpperArm.'+s:S+'Arm','ForeArm.'+s:S+'ForeArm','Hand.'+s:S+'Hand','Thigh.'+s:S+'UpLeg','Shin.'+s:S+'Leg','Foot.'+s:S+'Foot','Toe.'+s:S+'ToeBase'})
    for f in('Thumb','Index','Middle','Ring','Pinky'):
        for k in'123': MAP[f'{f}{k}.{s}']=f'{S}Hand{f}{k}'
def load(name,a=None,b=None):                      # source: rest rotation, rotation change and joint places for each picture
    if name[0].isdigit():
        nm,par,off,P,G=bvh(f'cmu/{name}.bvh'); k=.0254/.45*1.0; P=P@C.T*k; D=C@G@C.T; rp=np.zeros((len(nm),3))
        for j in range(len(nm)): rp[j]=(rp[par[j]] if par[j]>=0 else 0)+C@off[j]*k
        if a is not None: P,D=P[a:b],D[a:b]
        P,D=P[::4],D[::4]; m={n:i for i,n in enumerate(nm)}; al={'Spine':'LowerBack','Spine1':'Spine','Spine2':'Spine1','Neck':'Neck','Head':'Head'}; g=lambda s:m[al.get(s,s)] if al.get(s,s) in m else None
    else:
        q=np.load(f'rig/src_{name}.npz'); nm=[str(x) for x in q['names']]; m={n:i for i,n in enumerate(nm)}; M,Re=q['M'],q['rest']; no=lambda R:R/np.linalg.norm(R,axis=-2,keepdims=True); D=no(M[:,:,:3,:3])@np.swapaxes(no(Re[:,:3,:3]),-1,-2); P=M[:,:,:3,3]; rp=Re[:,:3,3]
        if a is not None: P,D=P[a:b],D[a:b]
        g=lambda s:m.get(s)
    return dict(P=P,D=D,rp=rp,g=g,cmu=name[0].isdigit())
KID=dict(Hips=None,Spine=None,Chest=None,UpperChest=None,Neck=None,Head=None); 
for s in'LR': KID.update({'Shoulder.'+s:'UpperArm.'+s,'UpperArm.'+s:'ForeArm.'+s,'ForeArm.'+s:'Hand.'+s,'Thigh.'+s:'Shin.'+s,'Shin.'+s:'Foot.'+s,'Foot.'+s:'Toe.'+s})
def fk(G,hip):                                     # joint places from global rotations of all bones (n,b,3,3)
    n=len(G); P=np.zeros((n,len(BN),3))
    for j in range(len(BN)):
        p=PAR[j]
        P[:,j]=RP[j] if p<0 else hip if BN[j]=='Hips' else P[:,p]+np.einsum('nij,j->ni',G[:,p]@RR[p].T,RP[j]-RP[p])
    return P
def fill(G,done):                                  # bones without their own motion keep still relative to the parent
    for j,n in enumerate(BN):
        if n not in done and PAR[j]>=0: G[:,j]=G[:,PAR[j]]@RR[PAR[j]].T@RR[j]
    return G
def retarget(src,spread=0.,foot_tilt=0.):
    P,D,rp,g=src['P'],src['D'],src['rp'],src['g']; n=len(P); G=np.tile(RR,(n,1,1,1)).astype(float); done={'Root'}
    for b,sn in MAP.items():
        j=g(sn)
        if j is None: continue
        A=np.eye(3); kb=KID.get(b)
        if kb and not b.startswith('Foot'):
            q=g(MAP[kb]); ds=rp[q]-rp[j]; dt=RP[BI[kb]]-RP[BI[b]]
            if np.linalg.norm(ds)>1e-4: A=between(dt,ds)
        if b[:-2].rstrip('123') in('Hand','Index','Middle','Ring','Pinky') : pass
        G[:,BI[b]]=D[:,j]@A@RR[BI[b]]; done.add(b)
        if src['cmu'] and b.startswith('Shoulder'):  # these recordings have no collar bone motion, and theirs slope up: hers hang relaxed
            u=BI['UpperChest']; G[:,BI[b]]=G[:,u]@RR[u].T@Ro.from_rotvec([0,np.radians(7 if b[-1]=='L' else -7),0]).as_matrix()@RR[BI[b]]
    G=fill(G,done)
    leg=lambda P_,a,b,c:np.linalg.norm(P_[a]-P_[b])+np.linalg.norm(P_[b]-P_[c]); mine=leg(RP,BI['Thigh.L'],BI['Shin.L'],BI['Foot.L']); their=leg(rp,g('LeftUpLeg'),g('LeftLeg'),g('LeftFoot')); k=mine/their; k=k
    sh=(P[:,g('LeftUpLeg')]+P[:,g('RightUpLeg')])/2; mh=(RP[BI['Thigh.L']]+RP[BI['Thigh.R']])/2; hip=sh*k-np.einsum('nij,j->ni',G[:,BI['Hips']]@RR[BI['Hips']].T,mh-RP[BI['Hips']])
    ank={s:P[:,g(S+'Foot')]*k for s,S in(('L','Left'),('R','Right'))}
    return G,hip,dict(k=k,ank=ank,done=done)
def toe(P,G,s):                                    # lowest places of the sole: heel, ball, toe tip
    R=G[:,BI['Foot.'+s]]@RR[BI['Foot.'+s]].T; T=G[:,BI['Toe.'+s]]@RR[BI['Toe.'+s]].T; a=RP[BI['Foot.'+s]]; t=RP[BI['Toe.'+s]]; sg=1 if s=='L' else -1; pt=P[:,BI['Foot.'+s]]; tt=P[:,BI['Toe.'+s]]
    return np.stack([pt+R@(ar([sg*.150,.070,.0])-a),pt+R@(ar([sg*.205,-.075,.0])-a),pt+R@(ar([sg*.140,-.080,.0])-a),tt+T@(ar([sg*.190,-.138,.0])-t)],1)
def leg_ik(P,G,s,target):                          # bend hip and knee so that the ankle lands on target; knee keeps its side
    a,b,c=BI['Thigh.'+s],BI['Shin.'+s],BI['Foot.'+s]; l1=np.linalg.norm(RP[b]-RP[a]); l2=np.linalg.norm(RP[c]-RP[b]); h=P[:,a]; d=target-h; L=np.linalg.norm(d,axis=1); Lc=np.clip(L,abs(l1-l2)+.01,(l1+l2)*.9995); u=d/L[:,None]; k0=P[:,b]-h; pole=k0-(k0*u).sum(1,keepdims=True)*u
    fwd=np.einsum('nij,j->ni',G[:,a]@RR[a].T,ar([0,-1.,0])); fwd=fwd-(fwd*u).sum(1,keepdims=True)*u; pole=unit(unit(pole)*np.clip(np.linalg.norm(pole,axis=1,keepdims=True)/.05,0,1)+.35*unit(fwd)); pole=unit(pole-(pole*u).sum(1,keepdims=True)*u)
    ca=np.clip((l1*l1+Lc*Lc-l2*l2)/(2*l1*Lc),-1,1); kn=h+u*(l1*ca)[:,None]+pole*(l1*np.sqrt(1-ca*ca))[:,None]; an=h+u*Lc[:,None]
    G[:,a]=between(P[:,b]-P[:,a],kn-h)@G[:,a]; G[:,b]=between(P[:,c]-P[:,b],an-kn)@G[:,b]; return G
