"""paint.py <part> <size> : hand-painted looking texture for one part (Head Body Skirt Hair Braids) -> pt/tx_<part>.npz"""
import sys,numpy as np,cv2,time
from numba import njit,prange
from scipy.spatial import cKDTree
from ras import *
t0=time.time(); PART,SZ=sys.argv[1],int(sys.argv[2]); T=lambda s:print(f'{PART} {time.time()-t0:5.1f}s',s,flush=True)
RAMP=dict(skin=[(84,38,27),(130,69,49),(166,97,71),(192,122,95),(220,156,126)],red=[(46,13,11),(92,30,24),(146,53,38),(184,78,54),(216,112,86)],blue=[(15,19,28),(28,37,52),(43,55,75),(61,76,99),(94,110,134)],
leather=[(32,19,13),(62,40,27),(96,66,45),(128,93,64),(178,138,99)],belt=[(26,15,10),(52,33,23),(82,55,38),(112,79,54),(164,122,86)],khaki=[(50,34,22),(82,60,39),(112,85,58),(137,107,76),(172,142,107)],tan=[(48,31,20),(86,61,40),(118,88,60),(142,109,78),(180,144,108)],
bag=[(38,19,12),(66,37,25),(95,59,39),(122,81,55),(162,117,84)],brass=[(56,32,15),(100,64,32),(143,99,53),(184,139,84),(244,212,160)],bone=[(76,50,31),(130,98,66),(184,156,117),(217,196,160),(240,228,202)],trouser=[(27,20,15),(50,39,29),(76,60,44),(100,79,57),(136,108,79)],
wrap=[(54,35,25),(90,64,46),(128,96,71),(150,116,87),(184,150,117)],armwrap=[(32,23,17),(54,41,31),(80,64,48),(101,83,62),(132,112,87)],sandal=[(34,21,14),(62,42,31),(94,68,50),(117,87,64),(148,116,88)],sole=[(18,11,8),(34,22,16),(52,36,26),(68,48,36),(94,70,54)],
hair=[(15,10,9),(34,22,18),(58,40,31),(90,64,49),(146,108,82)],band=[(46,20,13),(82,43,29),(122,70,49),(152,95,69),(190,134,102)],skred=[(62,21,18),(98,36,29),(130,54,40),(156,80,58),(188,120,92)],skmid=[(50,28,20),(82,50,35),(114,73,52),(138,97,69),(174,136,102)],
metal=[(54,33,20),(102,70,42),(152,112,70),(198,156,106),(242,214,170)],bead=[(78,40,16),(126,74,34),(168,110,54),(204,150,84),(250,220,164)],stud=[(74,48,26),(118,84,50),(158,120,76),(190,154,106),(228,200,152)],binding=[(46,29,20),(76,51,36),(106,76,55),(130,98,72),(162,130,100)],stone=[(50,46,44),(88,83,79),(128,123,118),(162,158,152),(212,208,200)],wood=[(38,20,13),(66,39,26),(96,60,42),(120,79,57),(156,110,82)],brow=[(14,9,7),(22,14,11),(34,22,17),(46,31,24),(66,46,36)],lining=[(26,16,11),(46,30,21),(70,48,34),(88,63,45),(112,84,62)])
ROUGH=dict(skin=.55,brass=.36,metal=.4,bead=.35,stud=.4,leather=.62,belt=.6,bag=.58,hair=.80,bone=.45,band=.7,sole=.8,brow=.7); METAL=dict(brass=.55,metal=.45,bead=.5,stud=.45)
MATS=list(RAMP); MI={n:i for i,n in enumerate(MATS)}; LUT=np.zeros((len(MATS),256,3),np.float32)
for i,n in enumerate(MATS):
    for c in range(3): LUT[i,:,c]=np.interp(np.linspace(0,1,256),[0,.25,.5,.75,1],[k[c] for k in RAMP[n]])
# ---------- geometry of this part
def obj(n):
    a,b,u=np.load(f'pt/vd_{n}.npz'),np.load(f'pt/fd_{n}.npz'),np.load(f'pt/uv_{n}.npz'); return dict(V=a['V'],F=a['F'],N=a['N'],D=b['D'],st=b['st'],s=b['s'],cur=a['cur'],uv=u['uv'],part=u['part'],uF=u['F'])
OBS={'Head':['Girl'],'Body':['Girl'],'Skirt':['Skirt'],'Hair':['Hair_Back'],'Spear':['Spear'],'Braids':['Braid_L_Front','Braid_L_Side','Braid_R_Front','Braid_R_Side']}[PART]
V=[];F=[];F0=[];N=[];D=[];st=[];s=[];cur=[];UV=[];lab=[];ob=[];b=0
for q,n in enumerate(OBS):
    o=obj(n); keep=np.ones(len(o['uF']),bool); uv=o['uv'].astype(np.float64)
    if n=='Girl': keep=o['part']==(PART=='Head')
    if PART=='Braids': uv=uv*.5+[.5*(q%2),.5*(q//2)]
    # Blender's own point order: match by position
    o_=np.load(f'pt/bv_{n}.npy'); idx=cKDTree(o['V']).query(o_[:,[0,2,1]]*[1,1,-1],workers=8)[1]; F.append(idx[o['uF'][keep]]+b); UV.append(uv[keep]); F0.append(idx[o['uF']]+b); V.append(o['V']);N.append(o['N']);D.append(o['D']);st.append(o['st']);s.append(o['s']);cur.append(o['cur']); ob.append(np.full(len(o['V']),q)); b+=len(o['V'])
V,F,F0,N,D,st,s,cur,UV,ob=np.vstack(V),np.vstack(F),np.vstack(F0),np.vstack(N),np.vstack(D),np.concatenate(st),np.vstack(s),np.vstack(cur),np.vstack(UV),np.concatenate(ob)
xp,row,zp=750+V[:,0]/K,1837-V[:,1]/K,V[:,2]/K
# ---------- material per point
if OBS==['Girl']:
    l=np.load('pt/label3.npz'); names=[str(x) for x in l['names']]; H=np.zeros((len(V),len(MATS)),np.float32); 
    for i,n in enumerate(names): H[:,MI[n]]=l['H'][:,i]
    pin=(row>900)&(row<1013)&(np.abs(xp-803)<22)&(H.argmax(1)==MI['bone'])&(V[:,2]>0); H[pin]=0; H[pin,MI['tan']]=1; bl=(row>890)&(row<1090)&(np.abs(xp-750)<150); H[bl,MI['belt']]=H[bl,MI['leather']]; H[bl,MI['leather']]=0
elif PART=='Skirt':
    H=np.zeros((len(V),len(MATS)),np.float32); az=np.degrees(np.arctan2(V[:,0],V[:,2]-.02)); X=xp; m=np.full(len(V),MI['tan']); fr=(V[:,2]>.02)
    import json
    # front: her right panel dark red, narrow tan strip, brown strap, brown-red middle, tan wrap over it
    lineA=np.interp(row,[1040,1100,1140,1165,1205,1235,1260],[690,706,724,750,764,798,812])      # torn edge of the tan wrap
    low=np.interp(X,[800,820,850,900,942,960],[1190,1208,1226,1252,1298,1330])                    # lower torn edge of the wrap
    mid=fr&(X<lineA)&(X>686); m[mid]=MI['skmid']; m[fr&(X>=lineA)&(X>796)&(row>low)]=MI['skmid']; m[fr&(X<=686)&(X>660)]=MI['skmid']; m[fr&(X<=660)&(X>634)]=MI['tan']
    m[(fr&(X<=634))|((az<-60)&(az>-122))]=MI['skred']; m[fr&(X>686)&(row>1240)&(X<826)]=MI['skmid']
    O=V-np.c_[0*row,0*row,0*row+.02]; ins=(N[:,0]*V[:,0]+N[:,2]*(V[:,2]-.02))<-.02*0-0; rad=np.hypot(V[:,0],V[:,2]-.02); ins=((N[:,0]*V[:,0]+N[:,2]*(V[:,2]-.02))/rad)<-.25; H[np.arange(len(V)),m]=1; H[ins]=0; H[ins,MI['lining']]=1
elif PART=='Spear':
    H=np.zeros((len(V),len(MATS)),np.float32); ax=np.abs(xp-767); m=np.full(len(V),MI['wood']); m[row<628]=MI['stone']; m[(row>440)&(row<628)&(ax<np.interp(row,[440,620],[4,25]))&(np.abs(zp)>8)]=MI['wood']; m[(row>=950)]=MI['wood']; m[(row>698)&(row<950)]=MI['khaki']; bi=((row>617+5*np.sin((xp-767)/14.))&(row<698))|(xp<737)&(row>640)&(row<765)|(xp<720+.0*row)&(row>560)&(row<650)&(xp<np.interp(row,[560,600,650],[704,722,738])); 
    lf=((xp<736)&(row>625)&(row<765))|((xp<728)&(row>555)&(row<=640)&(zp>19))|((row>555)&(row<=640)&(xp<np.interp(row,[560,580,600,625],[699,710,721,730]))); m[(row>617+5*np.sin((xp-767)/14.))&(row<698)]=MI['armwrap']; m[lf]=MI['armwrap']; H[np.arange(len(V)),m]=1
else:
    H=np.zeros((len(V),len(MATS)),np.float32); H[:,MI['hair']]=1
    if PART=='Braids':
        for q,beads in enumerate([[(557.5,571.5),(602,613)],[(551,561)],[(543,556),(557.5,571),(602,613)],[(562,573)]]):
            for a,b_ in beads: k=(ob==q)&(row>a)&(row<b_); H[k]=0; H[k,MI['bead']]=1
from scipy.sparse import coo_matrix,diags
_e=np.vstack([F0[:,[0,1]],F0[:,[1,2]],F0[:,[2,0]]]); _e=np.vstack([_e,_e[:,::-1]]); AD=coo_matrix((np.ones(len(_e),np.float32),(_e[:,0],_e[:,1])),shape=(len(V),)*2).tocsr(); AD.data[:]=1; AD=diags((1/np.maximum(np.asarray(AD.sum(1)).ravel(),1)).astype(np.float32))@AD
def relax(x,n,k=.6):
    for _ in range(n): x=(1-k)*x+k*(AD@x)
    return x.astype(np.float32)
H=relax(H,5 if OBS==['Girl'] else 9 if PART=='Skirt' else 3)
M=H.argmax(1)
# where two materials meet: points on the border line and the two materials there
def borders():
    t3=M[F0]; k=(t3[:,0]!=t3[:,1])|(t3[:,1]!=t3[:,2]); f=F0[k]; pts=[];mm=[]
    for a,b in((0,1),(1,2),(2,0)):
        i,j=f[:,a],f[:,b]; A,B=M[i],M[j]; q=A!=B; d=H[i,A]-H[i,B]; e=H[j,A]-H[j,B]; u=np.where(q,d/np.where(q,np.maximum(d-e,1e-6),1),.5); pts.append(V[i]*(1-u)[:,None]+V[j]*u[:,None]); mm.append(np.where(q[:,None],np.c_[A,B],-1))
    P_=[];M_=[]
    for a,b in((0,1),(1,2),(2,0)):
        q=(mm[a][:,0]>=0)&(mm[b][:,0]>=0)
        for u in(0,.25,.5,.75): P_.append(pts[a][q]*(1-u)+pts[b][q]*u); M_.append(mm[a][q])
    return (np.vstack(P_).astype(np.float32),np.vstack(M_).astype(np.int16)) if P_ and sum(map(len,P_)) else (np.zeros((1,3),np.float32)+9,np.zeros((1,2),np.int16))
BP,BM=borders(); BT=cKDTree(BP); vb=np.minimum(BT.query(V,workers=8,distance_upper_bound=.03)[0],.03).astype(np.float32)
CLOTH=['red','blue','khaki','tan','skred','skmid','trouser','wrap','armwrap','binding','lining','sandal']
cloth_v=np.isin(M,[MI[k] for k in CLOTH]); cur=cur.astype(np.float32); cS=relax(cur,14); cur=np.where(cloth_v[:,None],cS,cur); s=s.astype(np.float32); sS=relax(s,8); s=np.where((cloth_v|(M==MI['skin']))[:,None],sS,s)
# ---------- tone of the form (soft, no fixed sun): open places light, creases dark, upper sides a little lighter
ao,near,sky=np.maximum(s[:,0],.38),s[:,1],s[:,2]; cs=np.clip(s[:,3]/.10,-1,1),np.clip(s[:,4]/.45,-1,1),np.clip(s[:,5]/1.7,-1,1)
raw=.30*np.clip((ao-.35)/.6,0,1)+.12*near+.075*cs[1]+.15*cs[2]+.17*N[:,1]+.05*N[:,2]
MEAN=dict(skin=.45,hair=.40,bone=.58,brass=.42,metal=.33,bead=.38,red=.45,blue=.42,khaki=.42,tan=.48,leather=.33,belt=.30,bag=.35,skred=.38,skmid=.44,lining=.25,trouser=.43,wrap=.42,armwrap=.42,sandal=.40,band=.48,stone=.52,wood=.45); STD=dict(skin=.17,hair=.18,bone=.18,brass=.22,bead=.18,metal=.17,brow=.08,lining=.12,stone=.13,wood=.13,red=.27,blue=.25,trouser=.20,tan=.19,wrap=.19)
fv=np.linalg.norm(np.cross(V[F0[:,1]]-V[F0[:,0]],V[F0[:,2]]-V[F0[:,0]]),axis=1); va=np.bincount(F0.ravel(),np.repeat(fv,3),len(V)); tone=raw.copy()
for i in np.unique(M):
    k=M==i; w_=va[k]/va[k].sum(); mu=(raw[k]*w_).sum(); sd=np.sqrt(((raw[k]-mu)**2*w_).sum())
    if MATS[i]=='hair':
        if PART=='Body': np.save('pt/hn.npy',[mu,sd])
        elif PART!='Head': mu,sd=np.load('pt/hn.npy')
    z=(raw[k]-mu)/max(sd,.05); z=np.where(z<0,1.9*np.tanh(z/1.9),1.7*np.tanh(z/1.7)); tone[k]=MEAN.get(MATS[i],.45)+z*STD.get(MATS[i],.18)
# big colour zones from the reference
def zone(c,w): return np.exp(-(c/w)**2)
hue=np.zeros((len(V),3),np.float32)      # extra colour, added in 0..255
if PART in('Body','Head'):
    sk=M==MI['skin']; soft=np.interp(row,[575,660,900,1500],[.72,.85,.85,1.]); tone=np.where(sk,.46+(tone-.46)*soft,tone); hd_=sk&(row<575); nS=relax(N.astype(np.float32),10); tone=np.where(hd_,tone+.20*(np.clip(nS[:,2],-.1,1)-.72)+.05*np.clip(nS[:,1],-1,.6)-.03,tone)
    tr=M==MI['trouser']; kn=tr*zone(row-1392,34)*np.clip(N[:,2],0,1); hue+=np.outer(kn,[3,1,0]); tone=np.where(tr,tone+.04*kn-.05*np.clip((1230-row)/120,0,1)*0,tone)
    wr=M==MI['wrap']; tone=np.where(wr,tone+.05*np.clip(V[:,0]*np.sign(-V[:,0]),-1,1)*0,tone)
if PART=='Skirt':
    hem=np.clip((row-1180)/170,0,1); rd=M==MI['skred']; hue+=np.outer(rd*np.clip((row-1140)/110,0,1),[-8,26,20]); bk=(M==MI['tan'])*np.clip((.035-V[:,2])/.10,0,1)*np.clip(((750-xp)+190)/90+ (V[:,2]<-.05)*1.,0,1); hue+=np.outer(bk*np.clip((row-1215+.35*(xp-750))/90,0,1),[0,-14,-12]); hue+=np.outer((M==MI['skmid'])*np.clip((row-1290)/80,0,1),[12,18,12]); tone+=.03*hem*(M!=MI['lining'])
tone=tone.astype(np.float32)
# ---------- default stroke direction where the surface is flat
dv=np.zeros((len(V),3),np.float32); dv[:,1]=-1; armv=(np.abs(xp-750)>150)&(row<760); dv[armv]=[1,.0,.0]; f=np.clip(st/.02,0,1)[:,None]; sg=np.sign((D*dv).sum(1,keepdims=True)); sg[sg==0]=1; Dv=D*sg*f+dv*(1-f); Dv-=(Dv*N).sum(1,keepdims=True)*N; Dv/=np.maximum(np.linalg.norm(Dv,axis=1),1e-6)[:,None]
# ---------- texture pixels
p2=UV.reshape(-1,2)*SZ-.5; fid,bc,_=zbuf(np.c_[p2[:,0],SZ-1-p2[:,1],np.zeros(len(p2))],np.arange(len(p2)).reshape(-1,3),SZ,SZ,0); ys,xs=np.where(fid>=0); f=F[fid[ys,xs]]; w=np.c_[1-bc[ys,xs].sum(1),bc[ys,xs]].astype(np.float32); del bc
g=lambda A:(A[f]*w[...,None]).sum(1) if A.ndim==2 else (A[f]*w).sum(1)
P=g(V.astype(np.float32)); n=g(N.astype(np.float32)); n/=np.linalg.norm(n,axis=1,keepdims=True); T('pixels %.1fM'%(len(P)/1e6))
best=np.zeros(len(P),np.float32); second=best.copy(); m=np.zeros(len(P),np.int16)
for i in np.where(H.max(0)>0)[0]:
    h=g(H[:,i]); up=h>best; second=np.where(up,best,np.maximum(second,h)); m[up]=i; best=np.where(up,h,best)
t=g(tone); t_s=t.copy(); C=g(cur.astype(np.float32)); S=g(s.astype(np.float32)); hu=g(hue); px,pr,pz=750+P[:,0]/K,1837-P[:,1]/K,P[:,2]/K; T('fields')
# ---------- brush dabs
rng=np.random.default_rng(7); fa=fv/2
SC=dict(red=1.9,blue=1.9,tan=1.7,khaki=1.5,skred=1.7,skmid=1.6,trouser=1.7,stone=1.0,wood=.9,skin=2.0,hair=.8,brass=1.9,bone=.8,metal=.7,bead=.5,band=.5,brow=.35,stud=.3,leather=.8,belt=.8,bag=.95,wrap=.9,sandal=.6,armwrap=.75); sc=np.array([SC.get(k,1.) for k in MATS],np.float32)
AS=dict(wood=2.5,red=1.7,blue=1.9,tan=1.8,skred=2.,skmid=2.,trouser=1.7,leather=1.6,belt=1.8,hair=2.2,brass=.8,skin=.9,bone=1.5); asp=np.array([AS.get(k,1.) for k in MATS],np.float32)
@njit(parallel=True,fastmath=True,cache=True)
def dab(P,nn,m,t,j,h1,h2,Q,Nq,Dq,Lq,Wq,tq,cq,mq,pq,sd,op):
    out=t.copy(); hx=np.zeros((len(P),2),np.float32); k=j.shape[1]
    for i in prange(len(P)):
        idx=np.empty(k,np.int64); c=0
        for a in range(k):
            q=j[i,a]
            if q<len(Q) and mq[q]==m[i]: idx[c]=q; c+=1
        for a in range(1,c):                                    # paint in random order
            q=idx[a]; b=a-1
            while b>=0 and pq[idx[b]]>pq[q]: idx[b+1]=idx[b]; b-=1
            idx[b+1]=q
        T_=t[i]; H0=0.; H1=0.
        for a in range(c):
            q=idx[a]; dx=P[i,0]-Q[q,0]; dy=P[i,1]-Q[q,1]; dz=P[i,2]-Q[q,2]
            if nn[i,0]*Nq[q,0]+nn[i,1]*Nq[q,1]+nn[i,2]*Nq[q,2]<.35: continue
            u=(dx*Dq[q,0]+dy*Dq[q,1]+dz*Dq[q,2])/Lq[q]
            bx=Nq[q,1]*Dq[q,2]-Nq[q,2]*Dq[q,1]; by=Nq[q,2]*Dq[q,0]-Nq[q,0]*Dq[q,2]; bz=Nq[q,0]*Dq[q,1]-Nq[q,1]*Dq[q,0]; v=(dx*bx+dy*by+dz*bz)/Wq[q]
            v+=.22*u*u*sd[q]
            br=np.sin(v*17+sd[q]*40)*.5+np.sin(v*31+sd[q]*90)*.3+np.sin(v*57+sd[q]*7)*.2      # bristles
            r=np.abs(v)**2.6+np.abs(u+.10*br)**4
            al=(1.-r)/.16
            if al<=0: continue
            al=min(al,1.)*(1-.32*max(0.,u+.1)*(1+br)*.8)*op; al=min(max(al,0.),1.)
            T_+=(tq[q]+.018*br-T_)*al; H0+=(cq[q,0]-H0)*al; H1+=(cq[q,1]-H1)*al
        out[i]=T_; hx[i,0]=H0; hx[i,1]=H1
    return out,hx
jit=np.array([dict(skin=.013,hair=.05,brass=.020,bone=.02,brow=.05,metal=.02,bead=.02,red=.034,blue=.036,tan=.036,khaki=.036,skred=.036,skmid=.036,trouser=.036).get(k,.048) for k in MATS],np.float32)
hx=0
for L0,rat,cov,jm,op in ((.024,.40,2.2,1.0,.75),(.0125,.36,1.5,1.1,.62)):
    scv=sc[M]*(np.interp(row,[560,625],[.72,1.]) if OBS==['Girl'] else 1.); sf=scv[F0[:,0]]; pw=fa/sf**1.6; num=int(pw.sum()/(L0*L0*rat*.55)*cov); fi=rng.choice(len(F0),num,p=pw/pw.sum()); r1=np.sqrt(rng.random(num)); r2=rng.random(num); w3=np.c_[1-r1,r1*(1-r2),r1*r2].astype(np.float32); q=F0[fi]; gq=lambda A:(A[q]*w3[...,None]).sum(1) if A.ndim==2 else (A[q]*w3).sum(1)
    Q=gq(V).astype(np.float32); Nq=gq(N); Nq/=np.linalg.norm(Nq,axis=1,keepdims=True); Dq=gq(Dv)+rng.normal(0,.16,(num,3)); Dq-=(Dq*Nq).sum(1,keepdims=True)*Nq; Dq/=np.maximum(np.linalg.norm(Dq,axis=1,keepdims=True),1e-6); mq=M[q[:,0]].astype(np.int16)
    sz=np.exp(rng.normal(0,.28,num)); Lq=(L0/2*sz*sf[fi]*asp[mq]**.7).astype(np.float32); Wq=(L0/2*rat*sz*sf[fi]/asp[mq]**.3).astype(np.float32); tq=(gq(tone)+rng.normal(0,1,num)*jit[mq]*jm).astype(np.float32); cq=rng.normal(0,1,(num,2)).astype(np.float32)
    tr_=cKDTree(Q); pq_=rng.random(num).astype(np.float32); sd_=rng.uniform(-1,1,num).astype(np.float32); res=[dab(P[i:i+3000000],n[i:i+3000000].astype(np.float32),m[i:i+3000000],t[i:i+3000000].astype(np.float32),tr_.query(P[i:i+3000000],k=14 if cov>2 else 11,workers=10,distance_upper_bound=float(np.percentile(Lq,97)))[1],0,0,Q,Nq.astype(np.float32),Dq.astype(np.float32),Lq,Wq,tq,cq,mq,pq_,sd_,op) for i in range(0,len(P),3000000)]; t=np.concatenate([r[0] for r in res]); hh=np.concatenate([r[1] for r in res]); hx=hx*(1-op*.6)+hh; T('dabs %d'%num); del res
# ---------- hair: thin strands along each lock, then the twist marks across it
hp=np.where(m==MI['hair'])[0]
if len(hp):
    hf=np.where((M[F0]==MI['hair']).all(1))[0]; ar_=fa[hf]; Lh,Wh=.019,.00125
    def pick(num):
        fi=hf[rng.choice(len(hf),num,p=ar_/ar_.sum())]; r1=np.sqrt(rng.random(num)); r2=rng.random(num); w3=np.c_[1-r1,r1*(1-r2),r1*r2].astype(np.float32); q=F0[fi]; gq=lambda A:(A[q]*w3[...,None]).sum(1) if A.ndim==2 else (A[q]*w3).sum(1)
        Q=gq(V).astype(np.float32); Nq=gq(N); Nq/=np.linalg.norm(Nq,axis=1,keepdims=True); Dq=gq(Dv); Dq-=(Dq*Nq).sum(1,keepdims=True)*Nq; Dq/=np.maximum(np.linalg.norm(Dq,axis=1,keepdims=True),1e-6); return Q,Nq.astype(np.float32),Dq,gq(tone),gq(s[:,0])
    num=int(ar_.sum()/(Lh*Wh*.6)*2.4); Q,Nq,Dq,tq,aq=pick(num); Dq=Dq+rng.normal(0,.055,(num,3)); Dq-=(Dq*Nq).sum(1,keepdims=True)*Nq; Dq/=np.linalg.norm(Dq,axis=1,keepdims=True)
    sz=np.exp(rng.normal(0,.3,num)); kind=rng.random(num); tq=.40+(tq-.40)*1.15+rng.normal(0,.075,num)+np.where(kind>.84,.24*np.clip((aq-.45)/.4,0,1),0)-np.where(kind<.20,.15,0); tr_=cKDTree(Q); cq=rng.normal(0,1,(num,2)); pq_=rng.random(num); sd_=rng.uniform(-1,1,num); f4=lambda *a:[x.astype(np.float32) for x in a]
    for i in range(0,len(hp),700000):
        h_=hp[i:i+700000]; j=tr_.query(P[h_],k=46,workers=10,distance_upper_bound=Lh*.75)[1]; a,b=dab(*f4(P[h_],n[h_]),m[h_],*f4(t[h_]),j,0,0,*f4(Q,Nq,Dq,Lh/2*sz,Wh/2*sz**.5,tq,cq),np.full(num,MI['hair'],np.int16),*f4(pq_,sd_),.72); t[h_]=a; hx[h_]=hx[h_]*.5+b*.9
    T('strands %d'%num)
    # twist marks, evenly spread along the locks
    nc=int(ar_.sum()/(.006*.008)*5); Q,Nq,Dq,_,aq=pick(nc); B_=np.cross(Nq,Dq); nb=cKDTree(Q).query(Q,k=48,workers=10,distance_upper_bound=.014)[1]
    @njit(fastmath=True)
    def spread(Q,Nq,Dq,B_,nb):
        ok=np.zeros(len(Q),np.bool_)
        for i in range(len(Q)):
            g_=True
            for q in nb[i]:
                if q>=len(Q) or not ok[q]: continue
                d=Q[i]-Q[q]; u=(d*Dq[q]).sum(); v=(d*B_[q]).sum(); u-=.5*v
                if (u/.0100)**2+(v/.0105)**2<1 and (Nq[i]*Nq[q]).sum()>.2: g_=False; break
            if g_: ok[i]=True
        return ok
    ok=spread(Q.astype(np.float64),Nq.astype(np.float64),Dq,B_,nb); Q,Nq,Dq,B_,aq=Q[ok],Nq[ok],Dq[ok],B_[ok],aq[ok]; am=(rng.uniform(.45,1.,len(Q))*np.clip((aq-.3)/.35,.25,1)).astype(np.float32); trm=cKDTree(Q)
    @njit(parallel=True,fastmath=True)
    def marks(P,n,j,Q,Nq,Dq,B_,am):
        o=np.zeros(len(P),np.float32)
        for i in prange(len(P)):
            for a in range(j.shape[1]):
                q=j[i,a]
                if q>=len(Q): continue
                x,y,z=P[i,0]-Q[q,0],P[i,1]-Q[q,1],P[i,2]-Q[q,2]
                if n[i,0]*Nq[q,0]+n[i,1]*Nq[q,1]+n[i,2]*Nq[q,2]<.1: continue
                u=(x*Dq[q,0]+y*Dq[q,1]+z*Dq[q,2])*1000; v=(x*B_[q,0]+y*B_[q,1]+z*B_[q,2])*1000; u=u-.55*v-.05*v*v; w=np.exp(-(v/6.0)**4)*am[q]
                o[i]+=w*(-.11*np.exp(-(u/.75)**2)-.09*np.exp(-((u+1.6)/1.8)**2)+.13*np.exp(-((u-2.6)/1.9)**2))
        return o
    for i in range(0,len(hp),2000000): h_=hp[i:i+2000000]; t[h_]+=marks(*f4(P[h_],n[h_]),trm.query(P[h_],k=6,workers=10,distance_upper_bound=.012)[1],*f4(Q,Nq,Dq,B_),am)
    T('twists %d'%len(Q))
# ---------- fine grain and patterns, computed on the model so nothing breaks at texture borders
@njit(parallel=True,fastmath=True,cache=True)
def vn(P,fx,fy,fz,seed):                    # smooth value noise
    o=np.empty(len(P),np.float32)
    def hsh(a,b,c): 
        q=(a*374761393+b*668265263+c*2147483647+seed*1274126177)&0xffffffff; q=((q^(q>>13))*1274126177)&0xffffffff; return ((q^(q>>16))&0xffff)/65535.
    for i in prange(len(P)):
        x,y,z=P[i,0]*fx,P[i,1]*fy,P[i,2]*fz; a,b,c=int(np.floor(x)),int(np.floor(y)),int(np.floor(z)); u,v,w=x-a,y-b,z-c; u=u*u*(3-2*u);v=v*v*(3-2*v);w=w*w*(3-2*w); s=0.
        for d in range(2):
            for e in range(2):
                for f in range(2): s+=hsh(a+d,b+e,c+f)*(u if d else 1-u)*(v if e else 1-v)*(w if f else 1-w)
        o[i]=s
    return o
is_=lambda *a:np.isin(m,[MI[k] for k in a]); ss=lambda a,b,x:(lambda q:q*q*(3-2*q))(np.clip((x-a)/(b-a),0,1)); line=lambda d,w,s=.8:1-ss(w-s,w+s,np.abs(d))
grain=vn(P,900,900,900,1)-.5; blotch=vn(P,55,55,55,2)-.5; t=np.where(np.isin(m,[MI['skin']]),(lambda k:t_s*(1-k)+t*k)(np.interp(pr,[560,640],[.36,.62])),np.where(np.isin(m,[MI['brass'],MI['metal'],MI['bead'],MI['bone']]),t_s*.35+t*.65,t)).astype(np.float32); smooth_=np.isin(m,[MI[k] for k in('skin','brass','metal','bead','bone')]); t+=np.where(smooth_,.012,.022)*grain+np.where(smooth_,.014,.040)*blotch
cl_=np.isin(m,[MI[k] for k in CLOTH+['leather','belt','bag']])
weave=is_('red','blue','khaki','tan','skred','skmid','trouser','wrap','armwrap'); wv=vn(P,1500,160,1500,5)-.5; t+=weave*.035*wv
if PART=='Skirt':
    az_=np.arctan2(P[:,0],P[:,2]-.02); ca_,sa_=np.cos(az_+(pr-1050)*.0005),np.sin(az_+(pr-1050)*.0005); fp=np.c_[sa_*5.2,pr*.0055,ca_*5.2].astype(np.float32); fo=vn(fp,1.,1.,1.,91)-.5; fp2=np.c_[sa_*13.,pr*.007,ca_*13.].astype(np.float32); fo2=vn(fp2,1.,1.,1.,92)-.5; t+=(1-is_('lining')*.8)*(.26*fo+.17*fo2)*np.interp(pr,[1040,1150],[.6,1.])
if PART=='Body':
    bg=(vn(P,26,14,26,93)-.5); t+=is_('trouser','red','khaki')*.15*bg; a_,b_=(px-750)*.80+(pr-760)*.60,(pr-760)*.80-(px-750)*.60; sp_=np.c_[a_*.010,b_*.062,pz*.012].astype(np.float32); t+=is_('blue')*(px>640)*.60*(vn(sp_,1.,1.,1.,96)-.5); sl_=np.c_[(px-750)*.055,(px-750)*.0,pz*.03].astype(np.float32); t+=is_('blue')*(px<=640)*.36*(vn(np.c_[px*.05+pr*.03,pr*.02,pz*.04].astype(np.float32),1.,1.,1.,97)-.5)
    wf=np.c_[(px-750)*.014,(pr-860)*.070+np.abs(px-745)*.022,pz*.014].astype(np.float32); t+=is_('red')*(.20+.18*ss(780,860,pr))*(vn(wf,1.,1.,1.,98)-.5); t-=is_('red')*.07*ss(.55,.0,n[:,2])
    sa=is_('sandal'); q=((pr-1722)+(pz-10)*.55+5*np.sin((np.abs(px-750)-127)/16)+3*(vn(P,70,70,70,11)-.5))/13.; fr=q-np.floor(q); t+=sa*.13*(fr-.5); sad=sa*(1-ss(.03,.12,np.minimum(fr,1-fr)))
wob=.05*(vn(P,420,130,420,94)-.5)+.045*(vn(P,140,60,140,95)-.5); q=(t+wob)*6.5; f_=q-np.floor(q); sf_=np.where(is_('red','blue'),.12,.0); st6=(np.floor(q)+ss(.26-sf_,.74+sf_,f_))/6.5; t=np.where(cl_,t*.42+st6*.58,t)
if is_('trouser').any():
    sl=np.c_[(px*.8+pr*.6)*.030,(pr*.8-px*.6)*.145,pz*.03].astype(np.float32); kp=is_('trouser')*ss(.44,.56,.50*vn(sl,1.,1.,1.,9)+.50*vn(sl,2.3,2.3,2.,10)+.22*np.exp(-((pr-1394)/26)**2)-.10)*np.exp(-((pr-1404)/38)**2)*ss(.15,.75,n[:,2]); t+=.10*kp; hu+=kp[:,None]*np.float32([5,1,-2])
dk=np.zeros(len(P),np.float32); lt=dk.copy()
if PART=='Body': dk=np.maximum(dk,sad*.62).astype(np.float32)
#          # painted dark lines / light touches (0..1)
warp=(vn(P,70,70,70,11)-.5)
if PART=='Body':
    # criss-cross straps on the shins (tilted rings round each leg)
    for sg in(1,-1):
        lg=(is_('wrap')|is_('binding'))&(P[:,0]*sg>0)&(pr>1535)&(pr<1722); cx,cz=750+sg*127,-26; ph=np.arctan2(px-cx,pz-cz-0)*sg
        for h0,a,p0,hw in((1561,15,.35,3.9),(1572,-17,-.1,4.3),(1608,18,.5,3.9),(1622,-14,.2,4.4),(1655,13,-.2,3.8),(1669,-14,.45,4.1),(1702,7,.3,3.8)):
            d=pr-(h0+a*np.sin(ph+p0)+3*warp); k=lg*(1-ss(hw-.25,hw+.25,np.abs(d))); sh_=lg*np.exp(-np.clip(np.abs(d-1.6)-hw,0,99)/2.6)*.17; t=np.where(k>0,t,t-sh_); dk=dk*(1-k); tb=.33+.07*np.clip(d*-.30,-1,1)+.16*(vn(P,420,60,420,int(h0))-.5)+.30*(t-.45)*.3; t=t*(1-k)+tb*k; hu=hu*(1-k)[:,None]-k[:,None]*np.float32([22,20,17]); dk=np.maximum(dk,lg*line(np.abs(d)-hw,.55,.35)*.85); lt=np.maximum(lt*(1-k),lg*line(d+hw-1.5,.5,.6)*.22)
        an=is_('wrap')&(P[:,0]*sg>0)&(pr>1535)&(pr<1722); 
    # cloth strips on the forearms: each turn overlaps the last
    aw=is_('armwrap'); u=np.where(px<750,381-px,px-1116); pa=np.arctan2(P[:,1]-(1837-680)*K,P[:,2]+.03); q=(u+7*np.sin(pa*1+.6)+3*warp)/19.; fr=q-np.floor(q); t=np.where(aw,t+.10*(fr-.45),t); dk=np.maximum(dk,aw*(1-ss(.03,.12,np.minimum(fr,1-fr)))*.8); q2=(u-9*np.sin(pa+2.)+4*warp)/46.; f2=q2-np.floor(q2); dk=np.maximum(dk,aw*(1-ss(.012,.04,np.minimum(f2,1-f2)))*.55)
    ab=is_('leather')&(px>950)&(px<1000); q=np.sin(pa*3); dk=np.maximum(dk,ab*np.maximum(line((px-975)-9*q,1.0,.9),line((px-975)+9*q,1.0,.9))*.75)
    # seams on the red top, stitches along the straps
    fr_=(n[:,2]>.05)
    def poly(pts,wd,mask):
        d=np.full(len(P),99.,np.float32); 
        for (x0,y0),(x1,y1) in zip(pts[:-1],pts[1:]): vx,vy=x1-x0,y1-y0; s_=np.clip(((px-x0)*vx+(pr-y0)*vy)/(vx*vx+vy*vy),0,1); d=np.minimum(d,np.hypot(px-x0-s_*vx,pr-y0-s_*vy))
        return mask*(1-ss(wd-.5,wd+.7,d))
    rd=is_('red')&fr_; c1=[(634,842),(668,826),(700,803),(724,776),(738,745)]; c2=[(752,758),(780,800),(812,842),(838,868)]
    for c in(c1,[(x+3,y+5) for x,y in c1],c2,[(x-5,y+3) for x,y in c2]): dk=np.maximum(dk,poly(c,.8,rd)*.5)
    # rosettes on the belt
    for cx,cy in((707,929),(755,930)): r=np.hypot(px-cx,pr-cy); k=is_('stud','belt')&fr_; dk=np.maximum(dk,k*(line(r-10.5,.9,.7)*.8+line(r-4.5,.8,.6)*.6)); lt=np.maximum(lt,k*(r<9)*line(r-7.5,1.2,1.)*.4)
if PART=='Skirt':
    fr_=n[:,2]>.1; sm=[(767,1111),(790,1139),(815,1163),(846,1193),(878,1228),(905,1262)]; d=np.full(len(P),99.,np.float32); al_=np.zeros(len(P),np.float32); L_=0
    for (x0,y0),(x1,y1) in zip(sm[:-1],sm[1:]): vx,vy=x1-x0,y1-y0; ln=np.hypot(vx,vy); s_=np.clip(((px-x0)*vx+(pr-y0)*vy)/ln**2,0,1); e_=((px-x0)*-vy+(pr-y0)*vx)/ln; dd=np.hypot(px-x0-s_*vx,pr-y0-s_*vy); k=dd<np.abs(d); d=np.where(k,dd*np.sign(e_),d); al_=np.where(k,L_+s_*ln,al_); L_+=ln
    tn=is_('tan')&fr_&(pz>0); d=d+2.5*warp; dk=np.maximum(dk,tn*line(d,.5+.35*np.sin(al_*.21),.7)*.62); lt=np.maximum(lt,tn*line(d-1.9,.8,.8)*.35); id_=np.floor(al_/7.4); q=al_/7.4-id_; rr=np.abs(np.sin(id_*12.9898)*43758.5453)%1; on=(rr>.30); dk=np.maximum(dk,tn*on*(1-ss(2.4+2.2*rr,3.4+2.2*rr,np.abs(d-1.0)))*(1-ss(.05,.14,np.abs(q-.5-.09*d-.12*(rr-.5))))*.42); t-=tn*.10*np.exp(-np.clip(-d,0,99)/7)*(d<0)
if PART=='Head':
    ba=is_('band'); an=np.arctan2(P[:,0]/K,pz-15); c=np.interp(pz,[-25,-10,10,30,50,80,95],[447,445.5,442.5,436.5,429.5,415.8,414.8]); v=np.clip((pr-c)/5.8,-1.1,1.1)
    u=np.abs(an)*6.6; av=np.abs(v); row2=(v>0)*.5; q=u+av*.95+row2; fr=q-np.floor(q); cell=np.maximum(1-ss(.04,.15,np.minimum(fr,1-fr)),line(v*5.8,.7,.8)*.9*0+(1-ss(.03,.16,av))*.85); inb=ba&(np.abs(pr-c)<6.8); dk=np.maximum(dk,inb*cell*.85); t=np.where(ba,t*.55+.20+.42*(fr*(1-fr)*4-.62)*inb+.10*(np.abs(av-.5)<.32)*inb-.10*(v>0)*inb,t)
hr=is_('hair'); 
if hr.any(): stv=vn(P,420,90,420,21)-.5; hs=np.abs(vn(P,900,120,900,22)-.5); t=np.where(hr,t+.04*stv,t); hu+=(hr*ss(.45,.8,vn(P,46,30,46,23))*ss(.5,.8,S[:,0]))[:,None]*np.float32([13,5,0])
if PART=='Spear':
    an=np.arctan2(px-767,pz); kh=is_('khaki'); q=(pr+7*np.sin(an+.5)+4*warp-698)/27.; fr=q-np.floor(q); dk=np.maximum(dk,kh*(1-ss(.02,.09,np.minimum(fr,1-fr)))*.8); t=np.where(kh,t+.14*(fr-.5),t); q=(pr-26*np.sin(an-1.)+5*warp-700)/83.; fr=q-np.floor(q); dk=np.maximum(dk,kh*(1-ss(.006,.026,np.minimum(fr,1-fr)))*.6)
    wo=is_('wood'); g1=np.abs(vn(P,420,9,420,71)-.5); t=np.where(wo,t+.16*(vn(P,300,7,300,72)-.5),t); dk=np.maximum(dk,wo*(1-ss(.0,.045,g1))*.45); st_=is_('stone'); t=np.where(st_,t+.16*(vn(P,60,34,60,73)-.5)+.10*(vn(P,170,120,170,74)-.5)+.10*np.sign(n[:,0])*np.sign(n[:,2])*.5,t); sc_=np.abs(vn(P+warp[:,None]*.004,240,90,240,75)-.5); dk=np.maximum(dk,st_*(1-ss(.0,.03,sc_))*(vn(P,60,60,60,76)>.55)*.35)
if is_('bone').any():
    bo=is_('bone'); root=np.clip((1050-pr)/34,0,1)*bo; t=np.where(bo,t-.30*root,t); hu-=root[:,None]*np.float32([10,16,20]); cr=vn(P,520,26,520,31); t=np.where(bo,t-.09*ss(.35,.12,cr)+.10*n[:,1]*(1-root)-.10*ss(.1,-.7,n[:,0]),t)
if is_('brass').any(): br=is_('brass'); sp=ss(.25,1.,n[:,1]*.75+n[:,2]*.35+.10*(vn(P,60,60,60,41)-.5)); t=np.where(br,t+.17*sp-.09+.05*(vn(P,34,34,34,42)-.5),t); sr=np.abs(vn(P,140,1100,600,43)-.5); lt=np.maximum(lt,br*(sr<.010)*(vn(P,70,70,70,44)>.68)*.12); pt_=vn(P,330,330,330,45); t=np.where(br,t-.10*ss(.80,.92,pt_),t)
if is_('leather','belt','bag','sandal').any(): le=is_('leather','belt','bag','sandal'); sr=np.abs(vn(P,900,220,900,51)-.5); lt=np.maximum(lt,le*(sr<.02)*(vn(P,90,90,90,52)>.62)*.08); t+=le*.05*(vn(P,240,240,240,53)-.5)
# ---------- creases and worn edges
fine=np.clip(-C[:,0]/.10,0,1); cre=np.clip(-C[:,1]/.45,0,1); clos=np.clip((.62-S[:,1])/.45,0,1); edge=np.clip(C[:,0]/.16,0,1)*.6+np.clip(C[:,1]/.8,0,1)*.7; dry=ss(.30,.62,vn(P,260,260,260,61)+.25*edge); cl=np.isin(m,[MI[k] for k in CLOTH])
dkw=np.array([dict(skin=.38,hair=.62,brow=.3,red=.55,blue=.6,bone=.5,brass=.62,metal=.6).get(k,.66) for k in MATS],np.float32)[m]; skf=np.where(is_('skin'),np.interp(pr,[575,660,900,1500],[.35,.5,.5,.9]),1.) if PART in('Head','Body') else 1.; dkw=dkw*skf; crease=np.clip(np.where(cl,.45*ss(.10,1.3,cre*1.0+fine*.35)+.34*clos,.6*ss(.25,1,fine)+.6*ss(.25,1,cre)+.42*clos),0,1)*dkw
# line where two materials meet, soft shadow under the upper one, light along its edge
PRI=dict(skin=0,hair=.5,lining=.5,trouser=.9,red=1,skred=1,skmid=1.1,blue=1.3,wrap=1.2,armwrap=1.25,khaki=1.4,tan=1.5,sandal=1.4,sole=1.3,binding=1.6,stone=.8,wood=.7,leather=2,belt=2,bag=2,band=2.2,bone=2.5,brass=3,metal=3,stud=3,bead=3,brow=.1); pri=np.array([PRI.get(k,1.) for k in MATS],np.float32)
bd=np.full(len(P),.03,np.float32); ot=m.copy(); nr=np.where(g(vb)<.011)[0]
if len(nr):
    d_,i_=BT.query(P[nr],workers=10,distance_upper_bound=.0095); k=i_<len(BP); nr,d_,i_=nr[k],d_[k],i_[k]; bd[nr]=d_; ot[nr]=np.where(BM[i_,0]==m[nr],BM[i_,1],BM[i_,0])
mmB=bd*1000; dp=pri[ot]-pri[m]; pen=.75+.7*(vn(P,120,120,120,62)-.5); soft_=(is_('hair')&(ot==MI['skin']))|(is_('skin')&(ot==MI['hair']))|(ot==MI['brow'])|is_('brow')
border=(1-ss(.25*pen,.95*pen,mmB))*np.where(soft_,.12,np.where(is_('skin'),.55,.80)); under=np.where((dp>.05)&(mmB<9.4),np.exp(-mmB/2.7),0)*np.where(soft_,.30,.42)
hard=is_('leather','belt','bag','brass','metal','stud','band','bead'); rim=(dp<-.05)*line(mmB-1.75,.55,.6)*np.where(hard,.34,.16)*np.where(soft_|is_('bone'),0,1)*ss(.25,.6,vn(P,150,150,150,63)); lt=np.maximum(lt,rim); inn=is_('leather')*(dp<-.05); dk=np.maximum(dk,inn*line(mmB-4.4,.32,.35)*.55); lt=np.maximum(lt,inn*line(mmB-5.1,.30,.4)*.20)
t=t-under*.34
ltw=np.array([dict(skin=.03,hair=.16,brass=.24,metal=.30,bead=.26,bone=.22,brow=.0,lining=.15,sole=.3,red=.18,blue=.25,stone=.45).get(k,.36) for k in MATS],np.float32)[m]
t+=ltw*.42*np.clip(edge,0,1)*np.where(is_('brass','metal','bead'),.45+.55*dry,dry); t=np.clip(t,0,1)
i0=t*255; a=np.floor(i0).astype(int); b1=np.minimum(a+1,255); fr=(i0-a)[:,None].astype(np.float32); col=LUT[m,a]*(1-fr)+LUT[m,b1]*fr+hu
hw_=np.array([dict(stone=.2,wood=.6,brass=.5,bone=.35,bead=.3,metal=.3,skin=.30,hair=1.1,leather=.6,belt=.6).get(k,.45) for k in MATS],np.float32)[m][:,None]; col*=1+hw_*(hx[:,:1]*np.float32([[.030,.0,-.030]])+hx[:,1:]*np.float32([[-.008,.012,.004]]))
if PART in('Body','Head'):                    # warmer blood tones on skin edges and joints
    sk=is_('skin'); red=sk*(np.clip(.80-S[:,0],0,.5)*.9+.8*under+.25*np.exp(-((np.abs(px-750)-455)/25)**2)); col*=1+red[:,None]*np.float32([[.02,-.13,-.14]])*np.interp(pr,[1000,1700],[1,.45])[:,None]
k=np.clip(crease,0,.85)[:,None]; col=col*(1-k)+LUT[m,18]*k; col=np.where((is_('skin')&(pr>1650))[:,None],col*np.float32([[.93,.98,1.]]),col) if PART=='Body' else col; line_c=LUT[m,0]*.70; k=np.clip(np.maximum(border,dk),0,.90)[:,None]; col=col*(1-k)+line_c*k; li=LUT[m,245]; k=np.clip(lt,0,1)[:,None]; col=col*(1-k)+li*k
gold=np.zeros(len(P),np.float32)
# ---------- drawn face and gold marks
def samp(I,u,v,o=cv2.INTER_LINEAR):
    n_=len(u); W=4096; pad=(-n_)%W; mu=np.pad(u.astype(np.float32),(0,pad),constant_values=-1).reshape(-1,W); mv=np.pad(v.astype(np.float32),(0,pad),constant_values=-1).reshape(-1,W); r=cv2.remap(I,mu,mv,o,borderMode=cv2.BORDER_CONSTANT); return r.reshape((-1,)+r.shape[2:])[:n_]
if PART in('Head','Body'):
    fc=np.load('pt/face.npz'); u,v=(px-660)*8-.5,(pr-400)*8-.5; gold=samp(fc['gold'].astype(np.float32)/255,u,v)*ss(.02,.25,n[:,2])*(pz>-40)*is_('skin')
    if PART=='Head':
        import facemap; g_=facemap.maps(); fs=facemap.S; u,v=(px-660)*fs-.5,(pr-400)*fs-.5; fr_=pz>40; A={k:samp(x,u,v) for k,x in g_.items()}; A={k:np.where(fr_,x,99.) for k,x in A.items()}
        sk=(is_('skin','brow')&fr_); skin_c=LUT[np.full(len(P),MI['skin']),np.clip(t*255,0,255).astype(int)]
        bw=is_('brow')&(A['brow']>.55); col=np.where(bw[:,None],skin_c,col)                                     # brow colour only where the sculpted brow is
        def put(k,c):
            global col
            k=(np.clip(k,0,1)*sk)[:,None].astype(np.float32); col=col*(1-k)+np.float32(c)*k
        ri_=np.exp(-((px-750)/4.2)**2)*ss(462,476,pr)*ss(508,498,pr)*ss(.5,.95,n[:,2]); fh_=np.exp(-((px-750)/26)**2-((pr-436)/13)**2)*ss(.6,.95,n[:,2]); ck_=np.exp(-((np.abs(px-750)-27)/10)**2-((pr-489)/8)**2); col=col*(1+(sk*(.13*ri_+.07*fh_+.07*ck_))[:,None]*np.float32([[1.,1.05,1.1]])); tw=(t-.46)[:,None]; warm=np.exp(-((np.abs(px-750)-33)/15)**2-((pr-500)/14)**2)+.8*np.exp(-((px-750)/11)**2-((pr-500)/10)**2)+.5*np.exp(-((np.abs(px-750)-34)/17)**2-((pr-464)/9)**2); col=col*(1+(warm*sk)[:,None]*np.float32([[.0,-.07,-.075]]))
        sd_=np.sign(px-750); hu_=(np.abs(px-750)-10)*.95+(457-pr)*.32; hv_=(457-pr)*.95-(np.abs(px-750)-10)*.32; HP=np.c_[hu_*.16,hv_*1.0,sd_*3].astype(np.float32); hn_=.6*vn(HP,1.6,3.2,1,81)+.4*vn(HP,3.4,7.5,1,83); hb_=np.float32([[36,23,18]])+np.float32([[34,23,17]])*(ss(.35,.8,hn_)[:,None]+tw*1.2)
        put(ss(.42,-.02,A['brow']+.35*(hn_-.5)),hb_)
        grl=vn(P,2200,500,2200,82)[:,None]-.5; cx_=np.abs(px-750)/20; mo_=A['mouth']; ex_=lambda a,c,w:np.exp(-((a-c)/w)**2); up_=ss(478,466,pr)*(A['lash']<50); dn_=ss(468,476,pr)
        lash_=np.maximum(A['lash'],0); put(.62*up_*np.exp(-lash_/3.6)*ss(.0,2.2,A['brow']),[92,40,30]); put(.26*up_*np.exp(-lash_/9.)*ss(.0,2.5,A['brow']),[112,46,34]); put(.40*dn_*np.exp(-np.maximum(A['low'],0)/2.6),[98,46,36]); put(.18*dn_*np.exp(-np.maximum(A['low'],0)/7.),[116,54,42])
        put(ss(.45,-.55,A['lolip']),np.float32([[152,80,60]])+tw*50+grl*6+(24*ex_(mo_,4.6,2.6)*np.exp(-(cx_/.55)**2)-34*ss(.55,1.02,cx_)-22*ss(2.2,.2,mo_)-14*ex_(A['lolip'],0,1.6))[:,None]*np.float32([[1,.86,.80]]))
        put(ss(.45,-.55,A['uplip']),np.float32([[120,60,46]])+tw*45+grl*5+(14*ex_(A['uplip'],-.4,1.5)-26*ss(2.6,.2,mo_)-14*ss(.55,1.,cx_))[:,None]*np.float32([[1,.8,.75]])); put(.80*ss(.85,.10,mo_)*ss(1.04,.92,cx_),[58,24,21]); put(.35*ss(3.2,.3,np.hypot(np.abs(px-750)-20.,pr-532.)),[92,42,33])
        ns_=np.exp(-((np.abs(px-750)-8.5)/7.)**2-((pr-507.5)/4.5)**2); put(.75*ns_*ss(.0,-.55,n[:,1]),[84,38,29]); put(.60*ss(.3,-.3,A['lid']),np.float32([[146,78,60]])+tw*60); put(.80*ss(1.0,.2,A['low'])*(A['lash']>0),[66,31,25]); put(ss(.12,-.12,A['open'])*(pr>471.6),[104,50,42]); put(np.maximum(ss(.45,-.10,A['lash']),ss(.05,-.1,A['open'])*(pr<=471.6)),[27,15,13])
        gold=gold*ss(-.1,.5,A['brow'])
    else:
        from goldmarks import *
        G=draw(SH,110*12,55*12,12,852,600).astype(np.float32) if False else draw(SH,1320,660,12,852,600); g2=samp(G,(px-852)*12,(pr-4-600)*12)*is_('skin')*ss(-.05,.2,n[:,2]+.5*n[:,1]); gold=np.maximum(gold,g2)
gc=np.float32([236,186,98])*(.80+.42*np.clip(t,0,1))[:,None]; rough=np.array([ROUGH.get(k,.85) for k in MATS],np.float32)[m]-.10*(t-.5); rough=np.where(is_('skin'),rough-.06*np.clip(t-.45,0,1),rough)
if PART=='Head': rough=np.where(sk&((A['lolip']<.2)|(A['uplip']<.2)),.40,rough)
metal=np.array([METAL.get(k,0.) for k in MATS],np.float32)[m]
img=np.zeros((SZ,SZ,3),np.float32); img[ys,xs]=np.clip(col,3,252); G=np.zeros((SZ,SZ),np.float32); G[ys,xs]=gold; GC=np.zeros((SZ,SZ,3),np.uint8); RM=np.zeros((SZ,SZ,2),np.float32); RM[ys,xs]=np.c_[rough,metal]
# grow the colours past the island borders
mk=np.zeros((SZ,SZ),np.uint8); mk[ys,xs]=1; _,lb=cv2.distanceTransformWithLabels(1-mk,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL); lu=np.zeros(lb.max()+1,np.int64); lu[lb[mk>0]]=np.where(mk.ravel()>0)[0]; fl=lu[lb]; img=img.reshape(-1,3)[fl]; G=G.reshape(-1)[fl]; RM=RM.reshape(-1,2)[fl]
gcol=np.clip(img*.25+np.float32([236,188,100])*.80,0,255); g_=G[...,None]; full=img*(1-g_)+gcol*g_
np.savez(f'pt/tx_{PART}.npz',base=img.round().astype('u1'),gold=(G*255).round().astype('u1'),full=full.round().astype('u1'),rm=(RM.clip(0,1)*255).round().astype('u1')); T('done')
