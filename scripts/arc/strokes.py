"""Decides where the pencil goes. Every stroke is a line of 3D points on the models, with width, colour and pressure; ink.py turns them into Grease Pencil strokes.
python strokes.py <figure passes> <set passes> <tiger passes> <out.npz>"""
import sys,os,numpy as np,cv2; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from scipy.ndimage import gaussian_filter1d as g1
F=np.float32; ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((np.asarray(x,float)-a)/(b-a),0,1)); G=lambda a,s:cv2.GaussianBlur(a.astype(F),(0,0),s); nrm=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
rng=np.random.default_rng(12); OUT=[]
def put(p,r,c,o,taper=.35,PEN=1.3):
    """one stroke: points, radius (cm), colour, pressure; thin at both ends, never perfectly even"""
    n=len(p)
    if n<3: return
    u=np.linspace(0,1,n); w=np.clip(np.minimum(u,1-u)/taper,0,1)**.7; w=w*(.85+.25*g1(rng.normal(0,1,n),max(n/8,1.))*2); OUT.append((p.astype(F),(PEN*r*np.clip(w,.08,1.4)).astype(F),np.asarray(c,F),(o*np.clip(.55+.45*w,0,1)).astype(F)))
class View:
    def __init__(s,cam,lens,P,w,h): s.c=cam[:3,3].astype(float); s.R=cam[:3,:3].astype(float); s.f=lens/36*w; s.w,s.h=w,h; s.D=np.linalg.norm(P-s.c,axis=2)
    def px(s,p): q=np.einsum('...j,jk->...k',p-s.c,s.R); z=np.maximum(-q[...,2],1e-3); return np.stack([q[...,0]/z*s.f+s.w/2,-q[...,1]/z*s.f+s.h/2],-1)
    def at(s,x,y,d): v=np.stack([(x-s.w/2)/s.f,-(y-s.h/2)/s.f,-np.ones_like(x)],-1); return s.c+nrm(v)@s.R.T*np.asarray(d)[...,None]
def runs(ok,least=4):
    i=np.flatnonzero(np.diff(np.concatenate([[0],ok.astype(int),[0]]))); return [(a,b) for a,b in zip(i[::2],i[1::2]) if b-a>=least]
def chains(a,b):
    """joins point pairs into long lines"""
    ad={}; [(ad.setdefault(int(x),[]).append((int(y),i)),ad.setdefault(int(y),[]).append((int(x),i))) for i,(x,y) in enumerate(zip(a,b))]; used=np.zeros(len(a),bool); L=[]
    for st in sorted(ad,key=lambda k:len(ad[k])==2):
        for y,i in ad[st]:
            if used[i]: continue
            pts,eds=[st],[]; x,y_,e=st,y,i
            while True:
                used[e]=True; pts.append(y_); eds.append(e); nx=[q for q in ad[y_] if not used[q[1]]]
                if len(ad[y_])!=2 or not nx: break
                y_,e=nx[0]
            L.append((pts,eds))
    return L
def plane_edges(Z,key,V,vis,light,scale=1.,face=None):
    a,b,pa,pb,n1,n2,cv=[Z[f'E{k}|{key}'] for k in('a','b','pa','pb','n1','n2','cvx')]; pos={}; [pos.__setitem__(int(i),p) for i,p in zip(a,pa)]; [pos.__setitem__(int(i),p) for i,p in zip(b,pb)]
    for pts,eds in chains(a,b):
        p=np.array([pos[i] for i in pts],float); L=np.linalg.norm(np.diff(p,axis=0),axis=1).sum()
        if L<1.6*scale or len(p)<6: continue
        nn=nrm((n1[eds]+n2[eds]).mean(0)); p=np.stack([g1(p[:,k],5,mode='nearest') for k in range(3)],1); s=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]); m=int(max(8,s[-1]/(.22*scale))); p=np.stack([np.interp(np.linspace(0,s[-1],m),s,p[:,k]) for k in range(3)],1); bend=np.degrees(np.arccos(np.clip((n1[eds]*n2[eds]).sum(1),-1,1))).mean(); convex=cv[eds].mean()>.5; ok=vis(p+nn*.05)
        for i,j in runs(ok,6):
            k=i
            while k<j-5:
                e=min(j,k+int(rng.uniform(2.5,8.)/.22)); q=p[k:e]
                if len(q)>5 and rng.random()<.86:
                    t=nrm(q[1]-q[0]),nrm(q[-1]-q[-2]); ov=rng.uniform(.05,.45,2)*scale; q=np.concatenate([[q[0]-t[0]*ov[0]],q,[q[-1]+t[1]*ov[1]]]); q=q+np.stack([g1(rng.normal(0,1,len(q)),4) for _ in range(3)],1)*.05*scale; light(q,nn,bend,convex)
                k=e+int(rng.uniform(0,3))
def flow_lines(V,D,ok,dx,dy,seeds,length,step,dep=1.2):
    """follows a direction field over the picture and returns 3D lines on the surface"""
    h,w=ok.shape; R=[]
    for (x,y),l in zip(seeds,length):
        pt=[]; x,y=float(x),float(y); d0=None; vx=vy=None
        for _ in range(int(l/step)):
            i,j=int(y),int(x)
            if not(0<=i<h and 0<=j<w) or not ok[i,j]: break
            d=D[i,j]
            if d0 is not None and abs(d-d0)>dep: break
            d0=d; ux,uy=dx[i,j],dy[i,j]; n=np.hypot(ux,uy)
            if n<1e-6: break
            ux,uy=ux/n,uy/n
            if vx is not None:
                if ux*vx+uy*vy<0: ux,uy=-ux,-uy
                ux,uy=.7*vx+.3*ux,.7*vy+.3*uy
            pt.append((x,y,d)); vx,vy=ux,uy; x+=ux*step; y+=uy*step
        if len(pt)>4: q=np.array(pt); q[:,2]=g1(q[:,2],2); R.append(V.at(q[:,0],q[:,1],q[:,2]-.12))
        else: R.append(None)
    return R
def hatch(V,D,ok,where,n,ang,L,gap,style):
    """little groups of parallel strokes"""
    yx=np.argwhere(where)
    if not len(yx): return
    taken=[]
    for y,x in yx[rng.permutation(len(yx))[:n*30]]:
        if any((x-a)**2+(y-b)**2<(L*1.25)**2 for a,b in taken): continue
        taken.append((x,y)); a=np.radians(ang+rng.normal(0,7)); u=np.array([np.cos(a),np.sin(a)]); v=np.array([-u[1],u[0]]); m=rng.integers(4,8)
        for i in range(m):
            l=L*rng.uniform(.6,1.1)*(1-.35*abs(i/(m-1)-.5)); t=np.linspace(-.5,.5,12)[:,None]*l; q=np.array([x,y])+v*(i-m/2)*gap*rng.uniform(.85,1.15)+u*(t+rng.normal(0,L*.07))+v*(np.linspace(-1,1,12)[:,None]**2*L*.03); xi,yi=q[:,0].astype(int),q[:,1].astype(int); k=(xi>=0)&(xi<V.w)&(yi>=0)&(yi<V.h); k[k]&=ok[yi[k],xi[k]]
            if k.sum()<7: continue
            j=max(runs(k,3),key=lambda r:r[1]-r[0],default=None)
            if j is None: continue
            q=q[j[0]:j[1]]; d=D[q[:,1].astype(int),q[:,0].astype(int)]
            if np.ptp(d)>4: continue
            style(V.at(q[:,0],q[:,1],g1(d,2)-.1),x,y)
        if len(taken)>=n: break
def girl(path):
    Z=np.load(path); I=Z['I']; h,w=I.shape; cl=I%100; V=View(Z['cam'],float(Z['lens']),Z['P'],w,h); D=np.where(I>0,V.D,1e6).astype(F); key=G(Z['L_key'],2); sky=Z['L_sky'].astype(F)
    def samp(M,p): q=V.px(p); return M[np.clip(q[...,1],0,h-1).astype(int),np.clip(q[...,0],0,w-1).astype(int)]
    vis=lambda p:(samp(D,p)>np.linalg.norm(p-V.c,axis=1)-.45)&(samp(cl,p)!=4)&(samp(cl,p)>0)
    LI,SH,DK=(1.,.90,.74),(.42,.72,.78),(.075,.05,.09)
    RY=Z['R'][...,1]; RX=np.abs(Z['R'][...,0]); face=(cl==1)&(RY>158)
    def style(kind):
        def f(q,nn,bend,convex):
            lit=float(np.median(samp(key,q))); onf=kind=='Girl_Body' and samp(face,q).mean()>.5
            if onf:
                m=samp(np.hypot((RX-5.6)/4.6,(RY-177.5)/3.4),q).min()<1 or samp(np.hypot(RX/4.4,(RY-168)/2.3),q).min()<1
                if m: return
            r=(.026 if onf else .040)*rng.uniform(.7,1.35)*np.clip(bend/38,.7,1.5)
            if convex: put(q,r,LI if lit>.18 else SH,(.34 if onf else .50)*rng.uniform(.6,1.1)*np.clip(bend/32,.5,1.2))
            else: put(q,r*1.15,DK,(.36 if onf else .58)*rng.uniform(.6,1.1)*np.clip(bend/32,.5,1.2))
        return f
    for k in [k[3:] for k in Z.files if k.startswith('Ea|')]: plane_edges(Z,k,V,vis,style(k))
    n0=len(OUT)
    # hatching just inside the shadows
    kb=G((key>.14).astype(F),16); body=np.isin(cl,[1,6,8,9,13]); near=(kb>.06)&(kb<.42)&(key<.10)&body; em=(RX<9.5)&(np.hypot((RX-5.6)/4.8,(RY-177.5)/3.6)<1.05)|(np.hypot(RX/4.6,(RY-168.)/2.6)<1.05); near&=~(face&(em|(RY>181)))
    hatch(V,D,body,near&~face,64,58,92,13,lambda p,x,y:put(p,.036*rng.uniform(.7,1.2),(.05,.05,.10) if rng.random()<.6 else SH,.42*rng.uniform(.6,1.1),.45))
    hatch(V,D,face,near&face,9,62,64,11,lambda p,x,y:put(p,.024*rng.uniform(.7,1.2),(.16,.05,.07),.36*rng.uniform(.6,1.1),.45))
    deep=(key<.03)&(sky>.35)&(cl==1); hatch(V,D,deep&(~face|(RX>7.5)),deep&(~face|((RX>8.5)&(RY<176))),12,-32,80,14,lambda p,x,y:put(p,.030*rng.uniform(.7,1.2),SH,.30*rng.uniform(.6,1.1),.45))
    litc=(key>.55)&np.isin(cl,[6,9]); hatch(V,D,np.isin(cl,[6,9]),litc,16,66,96,14,lambda p,x,y:put(p,.034*rng.uniform(.7,1.2),(1.,.55,.45),.34*rng.uniform(.6,1.1),.45)); n1=len(OUT)
    # hair: long pencil lines along the locks
    H=cl==5; T=Z['T'].astype(F); q=np.einsum('hwj,jk->hwk',T,V.R.astype(F)); s=[tuple(a[::-1]) for a in np.argwhere(H)[rng.choice(H.sum(),620)]]; Ls=flow_lines(V,D,H,q[...,0],-q[...,1],s,rng.uniform(70,460,len(s)),6,.9); rimm=Z['L_rim'].astype(F)
    for p,(x,y) in zip(Ls,s):
        if p is None: continue
        k,rm=key[y,x],rimm[y,x]; u=rng.random(); c,o=((.80,.56,.38),.55) if k>.2 and u<.75 else ((.40,.62,.70),.55) if (rm>.25 and u<.6) or u<.28 else ((.025,.02,.035),.75); put(p,.030*rng.uniform(.6,1.5),c,o*rng.uniform(.6,1.1),.45)
    print('girl: plane edges',n0-m,'hatching',n1-n0,'hair',len(OUT)-n1)
def hunter(tp,ep):
    t,Z=np.load(tp),np.load(ep); A=t['A']; h,w=A.shape; P=t['P']/np.maximum(A,1e-3)[...,None]; V=View(Z['cam'],float(Z['lens']),P,w,h); D=np.where(A>.5,V.D,1e6).astype(F); I=Z['I']; ds=np.linalg.norm(Z['P']-V.c,axis=2); ds[I==0]=1e6; free=(ds>V.D-4)|(A<=.5); see=(A>.5)&free; C=np.clip(t['C']/np.maximum(A,1e-3)[...,None],0,1)
    lit=np.clip(t['L_side']*1.1+t['L_back']*.8+t['L_sky']*.25,0,1); eyes=V.px(t['eyes']); em=np.min([np.hypot(*(np.mgrid[0:h,0:w][::-1]-e[:,None,None])) for e in eyes],0); nose=V.px(t['nose'][None])[0]
    def samp(M,p): q=V.px(p); return M[np.clip(q[...,1],0,h-1).astype(int),np.clip(q[...,0],0,w-1).astype(int)]
    vis=lambda p:(samp(D,p)>np.linalg.norm(p-V.c,axis=1)-1.6)&samp(see,p)&(samp(em,p)>15)
    def style(q,nn,bend,convex):
        l=float(np.median(samp(lit,q))); r=.10*rng.uniform(.7,1.3)
        if convex and l>.25: put(q,r,(1.,.80,.52),.34*rng.uniform(.5,1.1))
        elif not convex: put(q,r,(.03,.03,.05),.45*rng.uniform(.5,1.1))
    n0=len(OUT); plane_edges(t,'Tiger',V,vis,style,3.)
    # fur: short flicks, away from the nose and down; longer at the outline
    yy,xx=np.mgrid[0:h,0:w].astype(F); dx,dy=xx-nose[0],yy-nose[1]; l=np.hypot(dx,dy)+1e-3; q=np.einsum('hwj,jk->hwk',(t['N']/np.maximum(A,1e-3)[...,None]).astype(F),V.R.astype(F)); fx=dx/l*.8+q[...,0]*1.0; fy=dy/l*.55-q[...,1]*.9+.45; rim=np.clip(1-np.abs(q[...,2]),0,1); W=see*(em>17)*(l>26)*(.12+rim**2*1.6)*(xx<w*.97); idx=rng.choice(h*w,1500,p=(W/W.sum()).ravel(),replace=False)
    for i in idx:
        y,x=divmod(int(i),w); a=np.arctan2(fy[y,x],fx[y,x])+rng.normal(0,.22); L=rng.uniform(6,13)*(1+1.1*rim[y,x]); u=np.linspace(0,1,8); b=a+u*rng.normal(.15,.2); X,Y=x+np.cumsum(np.cos(b))*L/8,y+np.cumsum(np.sin(b))*L/8; xi,yi=np.clip(X,0,w-1).astype(int),np.clip(Y,0,h-1).astype(int)
        if not free[yi,xi].all(): continue
        c=C[y,x]; lt=float(lit[y,x]); g=c.mean(); c=np.clip((c**(1/2.2))*(.45+.75*lt)+(.04,.08,.10),0,1) if rng.random()<.80 or rim[y,x]>.45 else np.array([.03,.035,.05]); put(V.at(X,Y,np.full(8,D[y,x]-.5)),.085*rng.uniform(.6,1.4),c,.62*rng.uniform(.6,1.1),.6)
    print('tiger',len(OUT)-n0)
def swamp(ep,tp):
    Z=np.load(ep); t=np.load(tp); I=Z['I']; h,w=I.shape; V=View(Z['cam'],float(Z['lens']),Z['P'],w,h); D=np.where(I>0,V.D,1e6).astype(F); A=t['A']; dt=np.linalg.norm(t['P']/np.maximum(A,1e-3)[...,None]-V.c,axis=2); hid=(A>.5)&(dt<V.D+6); near=np.exp(-np.maximum(V.D-260,0)/900.); lit=np.clip(Z['L_back'].astype(F)*1.2+Z['L_side']*.7,0,1); n0=len(OUT)
    # veins and edges of the leaves
    lf=np.isin(I,[2,3,4])&~hid; q=(Z['RN'].view(np.uint16).astype(np.int64)<<16|Z['RI'].view(np.uint16)); same=lf.copy(); same[:,1:]&=q[:,1:]==q[:,:-1]; same[1:]&=q[1:]==q[:-1]; _,cc=cv2.connectedComponents(same.astype(np.uint8),connectivity=4); lf=same; yx=np.argwhere(lf); j=cc[lf]; n=np.bincount(j); o=np.argsort(j,kind='stable'); st=np.concatenate([[0],np.cumsum(n)]); big=np.argsort(-(n*(n<9000)))[:900]
    for b in big:
        p=yx[o[st[b]:st[b+1]]].astype(float)
        if len(p)<70: continue
        m=p.mean(0); e,v=np.linalg.eigh(np.cov((p-m).T)); ax=v[:,1]; s=(p-m)@ax; a,c=np.percentile(s,[4,96]); u=np.linspace(a,c,12)[:,None]; q_=m+ax*u+v[:,0]*np.sqrt(max(e[0],0))*.25*np.sin(np.linspace(0,np.pi,12))[:,None]; xi,yi=q_[:,1].astype(int).clip(0,w-1),q_[:,0].astype(int).clip(0,h-1); y0,x0=int(m[0]),int(m[1]); nr=near[y0,x0]; l=float(lit[yi,xi].mean())
        if not lf[yi,xi].mean()>.75: continue
        d=float(np.median(D[yi,xi][lf[yi,xi]])); r=d/V.f; put(V.at(q_[:,1],q_[:,0],np.full(12,d-1.)),r*.55*rng.uniform(.7,1.3),(.66,.90,.52) if l>.2 else (.02,.07,.08),np.clip(nr*.95,0,.6)*rng.uniform(.5,1.),.5)
    n1=len(OUT)
    # bark lines along trunks and the fallen log
    wd=(I==5)&~hid; N=Z['N'].astype(F); gx=sum(cv2.Sobel(G(N[...,i],1.5),-1,1,0)**2 for i in range(3)); gy=sum(cv2.Sobel(G(N[...,i],1.5),-1,0,1)**2 for i in range(3)); gxy=sum(cv2.Sobel(G(N[...,i],1.5),-1,1,0)*cv2.Sobel(G(N[...,i],1.5),-1,0,1) for i in range(3)); a,b,c=G(gx,14),G(gy,14),G(gxy,14); an=.5*np.arctan2(2*c,a-b)+np.pi/2; W=wd*np.clip(near,.12,1); s=[(int(i%w),int(i//w)) for i in rng.choice(h*w,420,p=(W/W.sum()).ravel())]
    for p,(x,y) in zip(flow_lines(V,D,wd,np.cos(an),np.sin(an),s,rng.uniform(30,190,420),4,14.),s):
        if p is not None: l=lit[y,x]; put(p,D[y,x]/V.f*rng.uniform(.4,1.),(.62,.80,.70) if l>.3 and rng.random()<.6 else (.02,.05,.06),np.clip(near[y,x]*.95,.14,.6)*rng.uniform(.5,1.),.4)
    print('leaves',n1-n0,'bark',len(OUT)-n1)
swamp(sys.argv[2],sys.argv[3]); hunter(sys.argv[3],sys.argv[2]); m=len(OUT); girl(sys.argv[1])
n=np.array([len(o[0]) for o in OUT],np.int32); np.savez(sys.argv[4],n=n,p=np.concatenate([o[0] for o in OUT]),r=np.concatenate([o[1] for o in OUT]),o=np.concatenate([o[3] for o in OUT]),c=np.array([o[2] for o in OUT],F),back=m); print('strokes',len(n),'points',n.sum())
