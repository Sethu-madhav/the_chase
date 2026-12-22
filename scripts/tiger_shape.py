"""Bulk up the tiger in the standing pose. Amounts are radial scale factors / cm of muscle."""
import numpy as np
MID=6.1
ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
nrm=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
FAT={'Pelvis':1.10,'Spine_02':1.10,'Spine1':1.13,'Spine2':1.18,'Neck':1.26,'Clavicle':1.16,'UpperArm':1.28,'Forearm':1.32,'Thigh':1.20,'Calf':1.20,'HorseLink':1.24,'Tail_':1.23,'Tail1':1.23,'Tail2':1.23,'Tail3':1.23}
NEXT={'UpperArm':'Forearm','Forearm':'Hand','Thigh':'Calf','Calf':'HorseLink','HorseLink':'Foot','Clavicle':'UpperArm','Tail_':'Tail1','Tail1':'Tail2','Tail2':'Tail3','Neck':'Head_'}
HEAD=np.array([1.13,1.24,1.15]); HP=np.array([-46.,MID,99.])
#        x,z start  x,z end   radius cm side(+lateral)
MUSC={'deltoid':((-9,106),(-27,70),10.5,8.5),'triceps':((8,92),(-4,60),8,5.5),'haunch':((84,98),(70,70),15,3.2),'forearm':((-10,50),(-13,34),7,1.6)}
def seg(p,a,b):
    a,b=np.array(a,float),np.array(b,float); t=np.clip(((p-a)@(b-a))/((b-a)@(b-a)),0,1)[:,None]; return np.linalg.norm(p-a-t*(b-a),axis=1)
def weld_normals(st,tri):
    _,w=np.unique(np.round(st,3),axis=0,return_inverse=True); w=w.ravel(); f=np.cross(st[tri[:,1]]-st[tri[:,0]],st[tri[:,2]]-st[tri[:,0]]); n=np.zeros((w.max()+1,3))
    for k in range(3): np.add.at(n,w[tri[:,k]],f)
    return nrm(n)[w],w
def bulk(st,tri,W,names,bh):
    B=lambda s:bh[next(k for k in bh if s in k)]; ws=lambda *k:W[:,[any(q in n for q in k) for n in names]].sum(1)
    n0,w=weld_normals(st,tri); N=np.zeros((w.max()+1,3)); N[w]=n0; e=w[np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]])]
    for _ in range(6):
        G=N.copy(); np.add.at(G,e[:,0],N[e[:,1]]); np.add.at(G,e[:,1],N[e[:,0]]); N=nrm(G)
    n=N[w]; d=np.zeros_like(st)
    for i,nm in enumerate(names):
        k=next((k for k in FAT if k in nm and 'Pony' not in nm),None)
        if not k: continue
        side=' L ' if ' L ' in nm else ' R ' if ' R ' in nm else ' '
        h=bh[nm]; ax=np.array([1.,0,0])
        if k in NEXT: ax=nrm((B((side if side!=' ' and k!='Neck' else ('Bip01 ' if 'Tail' in k or k=='Neck' else ''))+NEXT[k])-h)[None])[0]
        r=st-h; r=r-(r@ax)[:,None]*ax; d+=W[:,i:i+1]*(FAT[k]-1)*r
    for s in ('L','R'):                                    # paws: wider and longer, soles stay on the ground
        for a,t,f in (('Hand','Finger0',1.30),('Foot','Toe0',1.24)):
            c=B(f'{s} {a}').copy(); c[2]=st[:,2].min(); d+=ws(f'{s} {a}',f'{s} {t}')[:,None]*(st-c)*(np.array([f,f,1.18])-1)
    wh=ws('Head','Bone0','Ponytail'); d+=wh[:,None]*(st-HP)*(HEAD-1)
    lat=ss(.15,.65,np.abs(n[:,1]))*(np.sign(n[:,1])==np.sign(st[:,1]-MID)); body=1-wh; tone=np.zeros(len(st)); m_=np.zeros(len(st))
    for a,b,r,amp in MUSC.values():
        q=(1-np.clip(seg(st[:,[0,2]],a,b)/r,0,1)**2)**1.4*lat*body; m_=np.maximum(m_,q); d+=n*(q*amp)[:,None]
    near=np.maximum.reduce([(1-np.clip(seg(st[:,[0,2]],a,b)/(r*1.55),0,1)**2)*lat*body for a,b,r,_ in MUSC.values()])
    gr=np.clip(near-m_,0,1)*near; d-=n*(3.2*gr)[:,None]; tone=.17*m_-.80*gr               # light on the muscle, shade in the groove
    d+=n*(5.5*np.exp(-((st[:,0]+1)/19)**2)*ss(.3,.9,n[:,2])*body*(st[:,2]>90))[:,None]          # shoulder hump
    d+=n*(3.5*np.exp(-((st[:,2]-76)/13)**2)*ss(.3,.8,-n[:,0])*np.exp(-((np.abs(st[:,1]-MID)-8)/7)**2)*body*(1-ws('Forearm','Hand','Finger0'))*(st[:,0]<-15))[:,None]  # chest
    return st+d,tone

# ---- length: bone offsets from their parent are multiplied by these (skeleton and mesh together) ----
TORSO,NECKL,TAIL=1.20,1.08,1.20
def factor(n):
    if 'Pony' in n: return 1.
    if any(k in n for k in ('Spine1_','Spine2_','Neck_')): return TORSO
    if 'Head_' in n: return NECKL
    if any(k in n for k in ('Tail1_','Tail2_','Tail3_')): return TAIL
    return 1.
def shifts(heads,par,bn):
    s=np.zeros_like(heads)
    for i,p in enumerate(par):                         # parents come first
        if p>=0: s[i]=s[p]+(factor(bn[i])-1)*(heads[i]-heads[p])
    return s
def lengthen(st,W,names,bn,heads,par):
    """per-vertex displacement in the standing pose"""
    bn=list(bn); s=shifts(heads,par,bn); d=np.zeros_like(st); nx={'Spine_02':'Spine1_','Spine1_':'Spine2_','Spine2_':'Neck_','Neck_':'Head_','Tail_':'Tail1_','Tail1_':'Tail2_','Tail2_':'Tail3_'}
    for j,n in enumerate(names):
        i=bn.index(n); x=np.tile(s[i],(len(st),1)); k=next((k for k in nx if k in n and 'Pony' not in n),None)
        if k:
            c=next(q for q,m in enumerate(bn) if nx[k] in m and 'Pony' not in m); a=heads[c]-heads[i]; t=np.clip((st-heads[i])@a/(a@a),0,1); x+=t[:,None]*(s[c]-s[i])
        if 'Tail3_' in n:
            v=W[:,j]>.6; tip=st[v][np.argmax(np.linalg.norm(st[v]-heads[i],axis=1))]; a=nrm((tip-heads[i])[None])[0]; x+=np.maximum((st-heads[i])@a,0)[:,None]*a*(TAIL-1)
        d+=W[:,j:j+1]*x
    return d
