"""Pencil plan for one film frame. All lines live on the models (borders of planes, locks of hair, hatching) or on their outline as the camera sees it.
python lines.py <folder> <frame name> [more names]     reads NAME.npz, NAME_g.npz, NAME_e.npz, writes NAME_s.npz for inkfilm.py"""
import sys,numpy as np,cv2
from scipy.ndimage import gaussian_filter1d as g1
F=np.float32; ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((np.asarray(x,float)-a)/(b-a),0,1)); G=lambda a,s:cv2.GaussianBlur(a.astype(F),(0,0),s); nrm=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
SKIN,BROW,LASH,EYE,HAIR,TOP,BAND,WRAP,SKIRT,LILY,SPEAR,TIP,LEATHER,BEAD=range(1,15); INK=(.24,.09,.15); LIT,SHD,DRK=(1.,.95,.84),(.66,.62,.94),(.22,.08,.16)
class Pen:
    def __init__(s): s.O=[]
    def put(s,p,r,c,o,rng,taper=.35):
        """one stroke: points, radius (cm), colour, pressure; thin at both ends, never perfectly even"""
        n=len(p)
        if n<3: return
        u=np.linspace(0,1,n); w=np.clip(np.minimum(u,1-u)/taper,0,1)**.7; w=w*(.85+.25*g1(rng.normal(0,1,n),max(n/8,1.))*2); s.O.append((p.astype(F),(1.3*np.asarray(r)*np.clip(w,.08,1.4)).astype(F),np.asarray(c,F),(np.asarray(o)*np.clip(.55+.45*w,0,1)).astype(F)))
class View:
    def __init__(s,Z,w,h,x0=0,y0=0): c=Z['cam'].astype(float); s.c=c[:3,3]; s.R=c[:3,:3]; s.f=float(Z['lens'])/36*w; s.w,s.h,s.x0,s.y0=w,h,x0,y0
    def px(s,p): q=(p-s.c)@s.R; z=np.maximum(-q[...,2],1e-3); return np.stack([q[...,0]/z*s.f+s.w/2-s.x0,-q[...,1]/z*s.f+s.h/2-s.y0],-1)
    def at(s,x,y,d): v=np.stack([(x+s.x0-s.w/2)/s.f,-(y+s.y0-s.h/2)/s.f,-np.ones_like(x)],-1); return s.c+nrm(v)@s.R.T*np.asarray(d)[...,None]
def samp(M,q): return M[np.clip(q[...,1],0,M.shape[0]-1).astype(int),np.clip(q[...,0],0,M.shape[1]-1).astype(int)]
def runs(ok,least=4): i=np.flatnonzero(np.diff(np.concatenate([[0],ok.astype(int),[0]]))); return [(a,b) for a,b in zip(i[::2],i[1::2]) if b-a>=least]
def chains(a,b):
    """joins point pairs into long lines; returns point numbers and pair numbers"""
    ad={}
    for i,(x,y) in enumerate(zip(a.tolist(),b.tolist())): ad.setdefault(x,[]).append((y,i)); ad.setdefault(y,[]).append((x,i))
    used=bytearray(len(a)); L=[]
    for st in sorted(ad,key=lambda k:len(ad[k])==2):
        for y,i in ad[st]:
            if used[i]: continue
            pts,eds=[st,y],[i]; used[i]=1
            while len(ad[y])==2:
                n=[q for q in ad[y] if not used[q[1]]]
                if not n: break
                y,e=n[0]; used[e]=1; pts.append(y); eds.append(e)
            L.append((pts,eds))
    return L
def cracks(H,Vv,near,least,sig):
    """lines between neighbouring picture points. H,Vv = where a line runs (left/right pairs, up/down pairs); near = picture of values taken from the closer side. Gives smooth picture lines with those values"""
    h,w=near[0].shape; y,x=np.nonzero(H); a=y*(w+1)+x+1; b=(y+1)*(w+1)+x+1; e=[np.where(N[y,x]<N[y,x+1],0,1) for N in near[:1]][0]; k1=y*w+x+e; y,x=np.nonzero(Vv); a2=(y+1)*(w+1)+x; b2=(y+1)*(w+1)+x+1; e=np.where(near[0][y,x]<near[0][y+1,x],0,1); k2=(y+e)*w+x; A,B,K=np.r_[a,a2],np.r_[b,b2],np.r_[k1,k2]
    for p,e in chains(A,B):
        if len(p)<least: continue
        p=np.array(p); q=np.stack([p%(w+1),p//(w+1)],1).astype(float); q=np.stack([g1(q[:,i],sig,mode='nearest') for i in(0,1)],1); k=K[np.r_[e,e[-1]]]; yield q,k
def full(Z):
    """puts the compact pixels of the girl back into pictures; W,H = the size of the whole picture"""
    m=Z['m']; h,w=m.shape; b=Z['box']; W,H=3840,2160; x0,y1=int(b[0]*W),int(b[3]*H); y0=H-y1
    def g(k,fill=0): v=Z[k]; o=np.full((h,w)+v.shape[1:],fill,v.dtype if v.dtype!=np.float16 else F); o[m]=v; return o
    return g,m,W,H,x0,y0
def girl(Z,E,pen,f=0):
    g,m,W,H,x0,y0=full(Z); V=View(Z,W,H,x0,y0); I=g('I'); cl=I%100; h,w=cl.shape; P=g('P'); D=np.where(m,np.linalg.norm(P-V.c,axis=2),1e6).astype(F); key=G(g('L_key'),2); rim=G(g('L_rim'),2); sky=g('L_sky'); R=g('R'); RX,RY=np.abs(R[...,0]),R[...,1]; dist=float(np.median(D[m&(cl!=LILY)])); cm=dist/V.f; far=np.clip(cm/.055,1.,4.)                                    # far away the pencil gets thicker compared with her
    ins=lambda q:(q[...,0]>=0)&(q[...,0]<w)&(q[...,1]>=0)&(q[...,1]<h)
    def vis(p,tol=.45): q=V.px(p); c=samp(cl,q); return ins(q)&(samp(D,q)>np.linalg.norm(p-V.c,axis=1)-tol)&(c!=EYE)&(c>0)
    # outline and the borders inside her figure
    use=(cl>0)&~np.isin(cl,[BROW,LASH,EYE,HAIR,LILY]); n0=len(pen.O); rng=np.random.default_rng(1); thr=np.minimum(D,2000)*.004+.55
    for mat,(al,ra) in enumerate(((.60,.032),(.34,.024))):
        if mat==0: J=lambda a,b,ua,ub,ta,tb,ia,ib:((b-a>ta)&ua)|((a-b>tb)&ub)
        else: J=lambda a,b,ua,ub,ta,tb,ia,ib:(ia!=ib)&(np.abs(a-b)<=np.minimum(ta,tb))&ua&ub
        Hh=J(D[:,:-1],D[:,1:],use[:,:-1],use[:,1:],thr[:,:-1],thr[:,1:],I[:,:-1],I[:,1:]); Vv=J(D[:-1],D[1:],use[:-1],use[1:],thr[:-1],thr[1:],I[:-1],I[1:])
        for q,k in cracks(Hh,Vv,(D,),36,3.):
            d=g1(D.ravel()[k].astype(float),3); r=g1(rim.ravel()[k].astype(float),6); s=slice(None,None,max(2,int(.30/cm/2))); face=(cl.ravel()[k]==SKIN)&(RY.ravel()[k]>158); p=V.at(q[:,0],q[:,1],d-.12)[s]; a=(al*(1-.62*ss(.25,.7,r))*np.where(face&(mat==0),.8,1))[s]; pen.put(p,ra*far**.75,INK,a,rng,.12)
    L_=V.px; lil=(cl==LILY); 
    if lil.sum()>400:
        Hh=(I[:,:-1]!=I[:,1:])&(lil[:,:-1]|lil[:,1:]); Vv=(I[:-1]!=I[1:])&(lil[:-1]|lil[1:]); N=g('N'); up=np.abs(np.diff(N,axis=1)).sum(2)>.55; Hh|=up&lil[:,:-1]&lil[:,1:]; up=np.abs(np.diff(N,axis=0)).sum(2)>.55; Vv|=up&lil[:-1]&lil[1:]
        for q,k in cracks(Hh,Vv,(D,),30,2.): d=np.minimum(g1(D.ravel()[k].astype(float),2),1e4); s=slice(None,None,3); pen.put(V.at(q[:,0],q[:,1],d-.1)[s],.030*far**.6,(.45,.03,.24),.70,rng,.2)
    n1=len(pen.O)
    # borders of her planes
    for nm in [k[3:] for k in E.files if k.startswith('Ea|')]:
        a,b,pa,pb,na,nb,cv=[E[f'E{k}|{nm}'] for k in('a','b','pa','pb','n1','n2','cvx')]; pos=np.zeros((max(a.max(),b.max())+1,3)); pos[a]=pa; pos[b]=pb; body=nm=='Body'
        for pts,eds in chains(a,b):
            p=pos[pts]; L=np.linalg.norm(np.diff(p,axis=0),axis=1).sum()
            if L<1.6 or len(p)<6: continue
            rg=np.random.default_rng([int(min(pts)),len(pts)]); n=nrm((na[eds]+nb[eds]).mean(0)); p=np.stack([g1(p[:,k],5,mode='nearest') for k in range(3)],1); s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]; mm=int(max(8,L/.22)); u=np.linspace(0,1,mm); p=np.stack([np.interp(u*s[-1],s,p[:,k]) for k in range(3)],1); bend=np.degrees(np.arccos(np.clip((na[eds]*nb[eds]).sum(1),-1,1))).mean(); convex=cv[eds].mean()>.5; k=0; ok=None
            while k<mm-5:                                      # cut into pencil strokes first, then hidden parts are left out, so nothing jumps when she moves
                e=min(mm,k+int(rg.uniform(2.5,8.)/.22)); dr=rg.random()<.86; q=p[k:e]; ov=rg.uniform(.05,.45,2); wob=np.stack([g1(rg.normal(0,1,len(q)+2),4) for _ in range(3)],1)*.05; ra,op=rg.uniform(.7,1.35),rg.uniform(.6,1.1); k=e+int(rg.uniform(0,3))
                if len(q)<6 or not dr: continue
                q=np.concatenate([[q[0]-nrm(q[1]-q[0])*ov[0]],q,[q[-1]+nrm(q[-1]-q[-2])*ov[1]]])+wob; x=V.px(q); on=body and samp(RY,x).mean()>158 and samp(cl,x[len(x)//2])==SKIN
                if on and ((np.hypot((samp(RX,x)-5.6)/4.6,(samp(RY,x)-177.5)/3.4).min()<1) or (np.hypot(samp(RX,x)/4.4,(samp(RY,x)-168)/2.3).min()<1)): continue
                l=float(np.median(samp(key,x))); r=(.026 if on else .040)*ra*np.clip(bend/38,.7,1.5)*far**.6; o=(.34 if on else .50)*op*np.clip(bend/32,.5,1.2)
                for i,j in runs(vis(q+n*.05),5): pen.put(q[i:j],r*(1 if convex else 1.15),(LIT if l>.18 else SHD) if convex else DRK,o*(1 if convex else 1.12),rg)
    n2=len(pen.O)
    # hatching just inside the shadows, switched by the light
    kb=G((key>.14).astype(F),16/far); face=(cl==SKIN)&(RY>158)
    for nm in [k[3:] for k in E.files if k.startswith('Gc|')]:
        C,d,n,r=[E[f'G{k}|{nm}'].astype(float) for k in 'cdnr']; x=V.px(C); ok=ins(x)&vis(C+n*.1,.8); on=(r[:,1]>158)&(nm=='Body'); b=samp(kb,x); k_=samp(key,x); sk=samp(sky,x); a=ss(.05,.12,b)*ss(.46,.36,b)*ss(.13,.07,k_)*.42; deep=ss(.05,.02,k_)*ss(.3,.5,sk)*(nm=='Body')*.26*(np.modf(np.abs(r[:,0]*7.7))[0]<.3); lit=(ss(.5,.65,k_)*.30*(np.modf(np.abs(r[:,1]*3.3))[0]<.35))*(nm in('Top','SkirtFlap_0','SkirtFlap_1')); a=np.where(on,a*.85,a); em=on&((np.hypot((np.abs(r[:,0])-5.6)/4.8,(r[:,1]-177.5)/3.6)<1.1)|(np.hypot(r[:,0]/4.6,(r[:,1]-168)/2.6)<1.1)|(r[:,1]>181)|(np.abs(r[:,0])<4)); a=np.where(em,0,a); deep=np.where(on,0,deep); T=a+deep+lit; keep=ok&(T>.04)
        for i in np.flatnonzero(keep):
            rg=np.random.default_rng([i,7]); s_=.62 if on[i] else 1.; v=np.cross(n[i],d[i]); mm=rg.integers(4,8); L=3.6*s_*rg.uniform(.8,1.2)*far**.5; gap=.50*s_*far**.6; col=(1.,.62,.50) if lit[i]>max(a[i],deep[i]) else SHD if deep[i]>a[i] or rg.random()<.4 else ((.34,.08,.14) if nm=='Body' else (.05,.05,.10))
            for j in range(mm):
                l=L*rg.uniform(.6,1.1)*(1-.35*abs(j/(mm-1)-.5)); u=np.linspace(-.5,.5,12); q=C[i]+v*((j-mm/2)*gap*rg.uniform(.85,1.15)+(u*2)[:,None]**2*L*.03)+d[i]*((u*l+rg.normal(0,L*.07))[:,None])+n[i]*.06
                for e,f_ in runs(vis(q,.9)&(np.abs(samp(D,V.px(q))-np.linalg.norm(q-V.c,axis=1))<1.6),6): pen.put(q[e:f_],.030*s_*rg.uniform(.7,1.2)*far**.6,col,T[i]*rg.uniform(.6,1.1),rg,.45)
    n3=len(pen.O)
    # hair: long pencil lines along the locks
    st=np.r_[0,np.cumsum(E['Hn'])]; P_,O_=E['Hp'].astype(float),E['Ho'].astype(float)
    for i in range(int(len(st)*(1/far**.8)**.9)-1):
        rg=np.random.default_rng([i,3]); a,b=st[i],st[i+1]; q=P_[a:b]+O_[a:b]*.10; q=np.stack([g1(q[:,k],1.5,mode='nearest') for k in range(3)],1); ln=rg.uniform(.35,1.); s0=int(rg.uniform(0,1-ln)*len(q)); q=q[s0:s0+max(8,int(ln*len(q)))]; u=rg.random(); w1,w2,z=rg.uniform(.6,1.5),rg.uniform(.6,1.1),rg.random()
        if z>.62 or len(q)<6: continue
        q=np.stack([np.interp(np.linspace(0,len(q)-1,len(q)*2),np.arange(len(q)),q[:,k]) for k in range(3)],1)
        for e,f_ in runs(vis(q,.5)&(samp(cl,V.px(q))==HAIR),10):
            x=V.px(q[e:f_]); k,rm=np.median(samp(key,x)),np.median(samp(rim,x)); c,o=((.80,.56,.38),.55) if k>.2 and u<.75 else ((.40,.62,.70),.55) if (rm>.25 and u<.6) or u<.28 else ((.13,.05,.09),.60); pen.put(q[e:f_],.030*w1*far**.5,c,o*w2,rg,.45)
    print('girl: outline',n1-n0,'planes',n2-n1,'hatching',n3-n2,'hair',len(pen.O)-n3,'cm per point',round(cm,3))
def swamp(Z,pen,fog):
    I=Z['I'].astype(int); her=I>100; h,w=I.shape; V=View(Z,w,h); D=np.where(I>0,np.linalg.norm(Z['P']-V.c,axis=2),1e5).astype(F); N=Z['N'].astype(F); L=Z['L']; q=(Z['RN'].view(np.uint16).astype(np.int64)<<16|Z['RI'].view(np.uint16)); rng=np.random.default_rng(2); near=np.exp(-np.maximum(D-260,0)/(fog*.55)); lit=np.clip(Z['L_key'].astype(F)*.8+Z['L_rim'].astype(F)*.8,0,1); lit=G(lit,1.5); n0=len(pen.O)
    PADc,GR,LF,WD,RK,PT,SP,FL=22,23,24,25,26,27,28,29; hard=np.isin(I,[PADc,WD,RK,PT,SP,FL]); C1=dict(zip([PADc,WD,RK,PT,SP,FL,GR,LF],[(.08,.22,.36),(.24,.18,.34),(.28,.24,.42),(.50,.10,.32),(.30,.46,.62),(.06,.20,.34),(.16,.24,.38),(.16,.22,.38)]))
    big=np.isin(I,[LF,GR])&(D<700)&~her; ob=np.where(hard|big,I*0+1,0)
    def line(kind,al,ra,least):
        def J(sa,sb): a,b=D[sa],D[sb]; hh=~(her[sa]|her[sb]); t=np.minimum(a,b)*.012+1.2; o1=(ob[sa]>0)&(a<=b)|(ob[sb]>0)&(b<=a); dif=q[sa]!=q[sb]; j=np.abs(a-b)>t; same=(I[sa]==I[sb])&(L[sa]!=L[sb])&((N[sa]*N[sb]).sum(-1)<.955)&np.isin(I[sa],[WD,RK,PADc]); return hh&o1&(np.minimum(a,b)<2600)&((dif|j)&((I[sa]!=I[sb])|j) if kind==0 else same&~j&~dif)
        H=J((slice(None),slice(None,-1)),(slice(None),slice(1,None))); Vv=J((slice(None,-1),),(slice(1,None),))
        for p,k in cracks(H,Vv,(D,),least,2.2):
            c=int(np.bincount(I.ravel()[k]).argmax())
            if c not in C1 or (c in(LF,GR) and len(p)<34): continue
            d=g1(np.minimum(D.ravel()[k],1e4).astype(float),2); nr=g1(near.ravel()[k].astype(float),4); l=g1(lit.ravel()[k].astype(float),6); s=slice(None,None,2); m=float(np.median(d)); conv=kind==1 and rng.random()<.5 and l.mean()>.25
            if conv and c==PADc: continue
            gap=ss(.18,.42,g1(rng.random(len(d)),9,mode='wrap')*3.2-1.05+.25)*(.55 if c==PADc else 1.)+(.12 if c==PADc else 0.); pen.put(V.at(p[:,0],p[:,1],d*.996-.3)[s],np.full(len(d[s]),ra*m/V.f),(1.,.95,.84) if conv else C1[c],(al*gap*np.clip(nr*1.15,0,1)*(1-.45*ss(.35,.8,l)*(kind==0)))[s],rng,.18)
    line(0,.55,.75,14); n1=len(pen.O); line(1,.36,.60,12); print('swamp: outline',n1-n0,'planes',len(pen.O)-n1)
def plan(folder,name,fog):
    Z,g,E=[np.load(f'{folder}/{name}{e}.npz') for e in('','_g','_e')]; pen=Pen(); swamp({k:Z[k] for k in Z.files},pen,fog); m=len(pen.O); girl(g,E,pen); O=pen.O; n=np.array([len(o[0]) for o in O],np.int32); np.savez(f'{folder}/{name}_s.npz',n=n,p=np.concatenate([o[0] for o in O]),r=np.concatenate([o[1] for o in O]),o=np.concatenate([o[3] for o in O]),c=np.array([o[2] for o in O],F),back=m,cam=Z['cam'],lens=Z['lens']); print(name,'strokes',len(n),'points',n.sum())
if __name__=='__main__':
    import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from looks import LOOK
    for n in sys.argv[2:]: plan(sys.argv[1],n,LOOK[n[:3]]['fog'])
