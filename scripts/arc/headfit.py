"""Turns the realistic base head into her face: fits it to her skull, sculpts it towards the film's style, then paints it by hand-made rules: colour zones, dark creases, light ridges, lids, lips, all laid down as brush dabs.
python headfit.py <headbase.npz> <out.npz>      units: her resting body (x = her left, y = up, z = front)"""
import sys,os,numpy as np,scipy.sparse as sp; from scipy.spatial import cKDTree
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import figure as G, facerig as FR
np.seterr(all='ignore'); ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((np.asarray(x,float)-a)/(b-a),0,1)); nr=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9); L=lambda *c:(np.array(c)/255)**2.2
EX,EY,EZ=5.02,177.15,18.05; KE=1.38                         # middle of the eye after sculpting, how much larger it gets
MOUTH=lambda a:167.18-.020*a*a                          # height of the line between the lips
def fit(Z):
    c=(Z['Vl'].mean(0)+Z['Vr'].mean(0))/2; f=lambda v:np.c_[(v[:,0]-c[0])*143,(v[:,2]-c[2])*150+177.4,-(v[:,1]-c[1])*156+18.5]; return f(Z['Vh']),Z['Fh'],f(Z['Vl'])
def normals(V,F): n=np.cross(V[F[:,2]]-V[F[:,0]],V[F[:,3]]-V[F[:,1]]); N=np.stack([sum(np.bincount(F[:,k],n[:,j],len(V)) for k in range(4)) for j in range(3)],1); return nr(N)
def sculpt(V,N):
    """a girl of about fourteen: large eyes, short small nose, full cheeks, soft jaw"""
    P=V.copy(); x,y,z=V.T; s=np.sign(x); a=np.abs(x); D=np.zeros_like(P)
    def add(c,r,d,w=1.): m=np.exp(-((a-c[0])/r[0])**2-((y-c[1])/r[1])**2-((z-c[2])/r[2])**2)*w; D[:,0]+=s*d[0]*m; D[:,1]+=d[1]*m; D[:,2]+=d[2]*m
    # round forehead, light brow
    add((0,186.5,20.),(6.,4.,5.),(0,0,.45)); add((2.0,180.3,21.5),(1.6,1.1,3.),(-.10,-.20,-.10)); add((6.0,181.0,20.),(2.6,1.0,3.),(0,-.10,.10)); add((2.4,178.2,20.),(.8,1.0,2.),(0,0,-.15))
    # full cheeks, no hollow, soft narrow jaw, small chin
    add((6.2,171.2,17.5),(2.7,2.6,4.),(.42,.10,.80)); add((7.2,168.2,14.),(2.4,2.4,4.),(.30,0,.35)); add((8.6,165.6,8.),(2.4,2.4,4.),(-.75,.25,.0)); add((4.6,163.0,17.),(2.0,1.7,4.),(-.35,.25,-.10)); add((0,161.6,21.),(2.4,1.4,4.),(0,.20,-.25)); add((3.6,170.0,20.),(1.1,1.8,2.),(0,0,.35))
    # nose: short, soft, a little hollow on the bridge, round tip turned up slightly
    n_=ss(3.6,2.2,a)*ss(169.9,171.3,y)*ss(179.0,176.5,y); f0=20.9-.10*a*a; D[:,2]-=np.maximum(z-f0,0)*.30*n_; D[:,0]-=x*.22*ss(3.4,1.4,a)*ss(170.2,171.6,y)*ss(179.5,177.,y)*ss(19.5,21.5,z); add((0,172.6,25.),(1.7,1.5,2.5),(0,.45,.10)); add((0,175.4,23.),(1.3,1.5,2.),(0,0,-.22)); add((2.2,171.6,22.2),(1.0,1.0,1.6),(-.22,.35,-.05))
    # small full mouth
    m=np.exp(-((y-167.2)/2.0)**2)*ss(9.,12.,z)*ss(5.6,3.4,a); D[:,0]-=x*.16*m; D[:,2]-=.45*m*ss(4.5,1.,a); add((.9,168.4,23.8),(1.5,.55,1.6),(0,.10,.0)); add((0,166.2,23.4),(1.9,.65,1.6),(0,-.06,-.05)); add((0,164.7,22.4),(2.2,.55,1.6),(0,0,-.22)); add((3.4,167.,21.5),(.8,.7,1.5),(0,.14,-.15))
    P+=D; x,y,z=P.T; a=np.abs(x)
    # lips rest together, a hair's breadth open in the middle only
    ln=MOUTH(a); lw=np.where(np.abs(y-ln)<.45,(N[:,1]>0)*1.,(y<ln)*1.); P[:,1]-=.07*lw*ss(1.9,.4,a)*ss(163.5,165.8,y)*ss(18,20.5,z)
    # slim neck
    k=ss(163,157,y)*ss(150,154,y); P[:,0]*=1-.13*k; P[:,2]=P[:,2]-(z-2.)*.10*k
    # larger eyes: lids and all
    e=np.stack([s*4.70,0*x+177.4,0*x+18.5],1); d=P-e; r=np.sqrt(d[:,0]**2+(d[:,1]*1.05)**2); w=(ss(5.3,2.5,r)*ss(9,14,z)*ss(.1,2.0,np.abs(P[:,0])))[:,None]; new=np.stack([s*EX,0*x+EY,0*x+EZ],1)+d*KE; P=P*(1-w)+new*w
    q=np.exp(-((np.abs(P[:,0])-EX)/2.6)**2)*np.exp(-((P[:,1]-179.0)/.80)**2)*ss(16.5,18.5,P[:,2]); P[:,1]-=.26*q; P[:,2]+=.05*q
    # shorter face below the eyes
    d=np.maximum(SY-P[:,1],0); g=.13*ss(0,9.,d); P[:,1]+=np.where(d>0,g*np.minimum(d,17.5),0)
    return P
SY=175.4                                                      # from here down the face is a little shorter
def low(y):
    """height on the face after it was made shorter"""
    d=np.maximum(SY-np.asarray(y,float),0); return y+.13*ss(0,9.,d)*np.minimum(d,17.5)
def lap(F,n):
    e=np.r_[F[:,[0,1]],F[:,[1,2]],F[:,[2,3]],F[:,[3,0]]]; A=sp.coo_matrix((np.ones(len(e)*2),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),(n,n)).tocsr(); A.data[:]=1.; return sp.diags(1/np.maximum(np.asarray(A.sum(1)).ravel(),1))@A
def bumps(V,N,W):
    """how far every point stands out (+, ridge) or lies in (-, crease), for fine, middle and wide shapes"""
    O=[]; S=V.copy(); k=0
    for n in(6,45,260):
        while k<n: S=.5*S+.5*(W@S); k+=1
        O.append(((V-S)*N).sum(1))
    return O
def lids(V,N,R):
    """outline of the open eye (her left one), seen from the front"""
    g=.03; x0,y0=EX-4.2,EY-2.6; nx,ny=int(8.4/g),int(5.2/g); H=np.full((ny,nx),-99.); k=(V[:,0]>x0)&(V[:,0]<x0+8.4)&(V[:,1]>y0)&(V[:,1]<y0+5.2)&(N[:,2]>-.2)&(V[:,2]>10); ix,iy=((V[k,0]-x0)/g).astype(int),((V[k,1]-y0)/g).astype(int); 
    for dx in range(-2,3):
        for dy in range(-2,3): np.maximum.at(H,(np.clip(iy+dy,0,ny-1),np.clip(ix+dx,0,nx-1)),V[k,2])
    X,Y=np.meshgrid(x0+(np.arange(nx)+.5)*g,y0+(np.arange(ny)+.5)*g); r2=R*R-(X-EX)**2-(Y-EY)**2; ball=np.where(r2>0,EZ+np.sqrt(np.maximum(r2,0)),-50); op=ball>H; import cv2
    op=cv2.morphologyEx(op.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((9,9),np.uint8)); n_,lb,st,_=cv2.connectedComponentsWithStats(op); j=1+st[1:,4].argmax(); op=lb==j; c=np.flatnonzero(op.any(0)); up=np.array([[X[0,i],Y[np.flatnonzero(op[:,i]).max(),0]] for i in c]); lo=np.array([[X[0,i],Y[np.flatnonzero(op[:,i]).min(),0]] for i in c]); sm=lambda q:np.c_[q[:,0],np.convolve(np.pad(q[:,1],9,'edge'),np.ones(19)/19,'valid')]; up[:,1]+=.06; lo[:,1]-=.06; return sm(up),sm(lo)
def paint(V,N,F,B,up,lo,rng):
    x,y,z=V.T; yy=np.linspace(140,200,3000); y=np.interp(y,low(yy),yy); a=np.abs(x); f=ss(8,14,z)*ss(158,161,y); G_=lambda cx,cy,rx,ry:np.exp(-((a-cx)/rx)**2-((y-cy)/ry)**2)*f; C=np.tile(L(198,140,112),(len(V),1))
    def mix(m,c,k=1.): m=np.clip(m*k,0,1)[:,None]; C[:]=C*(1-m)+L(*c)*m
    def mul(m,c,k=1.): m=np.clip(m*k,0,1)[:,None]; C[:]=C*(1-m*(1-np.array(c)/255.))
    # big zones: golden forehead, red middle, cool jaw
    mix(ss(182,186,y)*f,(214,160,126),.55); mix(G_(6.4,172.6,3.4,2.6),(206,106,86),.62); mix(G_(0,172.6,2.4,1.9),(208,108,86),.62); mix(ss(168,162,y)*f,(178,124,112),.50); mix(ss(8,11,a)*ss(160,163,y)*(1-ss(9,14,z)*0),(168,108,98),.45); mix(ss(163.5,160.5,y),(150,94,84),.60); mix(ss(11,9,z)*ss(8.6,10.2,a)*ss(167.5,169.5,y)*ss(179,176,y)*ss(-1,2,z),(204,104,84),.55)
    # round the eyes and beside the nose
    mix(G_(4.6,179.6,3.6,1.15),(158,88,80),.55); mix(G_(2.3,178.4,1.1,1.6),(142,74,68),.60); mix(G_(5.2,174.6,2.6,.8),(180,112,106),.40); mix(G_(7.4,176.6,1.2,1.5),(160,92,84),.4); mix(G_(3.1,172.3,.8,1.3),(168,84,70),.40)
    # dark creases and light ridges, as a painter would put them into the texture
    b1,b2,b3=B; mul(ss(.004,.035,-b1)*f,(168,100,90),.60); mul(ss(.02,.16,-b2)*ss(2,8,z),(160,92,84),.55); mul(ss(.10,.55,-b3),(190,132,122),.40); hi=ss(.004,.03,b1)*.35+ss(.03,.16,b2)*.55; mix(hi*f,(238,184,152),.45)
    mul(ss(1.15,.55,np.hypot((a-1.0)/.62,(y-171.95)/.50))*(N[:,1]<-.05)*(z>20),(70,26,26),.92); mul(np.exp(-((a-2.05)/.22)**2-((y-172.4)/.8)**2)*(z>19)*f,(170,92,80),.55)
    # lips
    ln=MOUTH(a)-.1*np.clip(1-(a/3.4)**2,0,1); t=np.clip(1-(a/3.45)**2,0,1); d=y-ln; hu=1.85*t**.60*(1-.16*np.exp(-(a/.42)**2))+.25*t; hl=1.75*t**.62; fr=(z>18.5)&(N[:,2]>-.75); u=ss(.12,-.12,d-hu)*(d>0)*(t>0)*fr; l=ss(.14,-.14,-d-hl)*(d<=0)*(t>0)*fr; lip=np.maximum(u,l); mix(u,(160,74,78),.85); mix(l,(196,104,104),.85); mix(np.exp(-((d-hu-.12)/.12)**2)*(t>.05)*fr*f,(222,160,130),.45); mul(np.exp(-(d/.16)**2)*(a<3.9)*fr*f,(90,34,44),.75); mul(np.exp(-((a-3.35)/.35)**2-((y-MOUTH(3.7))/.3)**2)*f,(150,84,78),.35)
    vert=.5+.5*np.sin(a*9.+np.sin(y*3)*1.5); mul(lip*vert,(214,180,186),.35)
    inside=(z<21.0)&(a<3.6)&(np.abs(y-167)<3.4)&(z>12)&(N[:,2]>-2)&(np.abs(d)<3.2); 
    # lids: soft dark make-up line, darker lid, wet lower rim
    q=np.c_[a,V[:,1]]; Tu,Tl=cKDTree(up),cKDTree(lo); du,dl=Tu.query(q)[0],Tl.query(q)[0]; eye=ss(14,16,z)*(a<11); above=V[:,1]>np.interp(a,up[:,0],(up[:,1]+lo[:,1])/2); tu=np.clip((a-up[0,0])/(up[-1,0]-up[0,0]),0,1); wu=.05+.27*np.sin(np.pi*tu**1.25)**.8; wl=.03+.075*ss(.15,.75,tu)*ss(1.,.9,tu); kohl=np.maximum(ss(wu+.06,wu-.04,du)*above,ss(wl+.05,wl-.03,dl)*(~above)*.75)*(a>up[0,0])*(a<up[-1,0])
    def tip(c,dx,dy,w,k): t=((a-c[0])*dx+(V[:,1]-c[1])*dy)/(dx*dx+dy*dy); e=np.abs((a-c[0])*dy-(V[:,1]-c[1])*dx)/np.hypot(dx,dy); wd=w*np.clip(1-t,0,1)**1.2; return ss(wd+.03,wd-.03,e)*(t>-.12)*(t<1)*k
    kohl=np.maximum(kohl,np.maximum(tip(up[-1],.85,.34,.13,1.),tip(up[0],-.42,-.16,.07,.8)))*eye; mul(ss(1.6,.2,du)*above*eye,(160,96,90),.60); mul(ss(1.0,.1,dl)*(~above)*eye,(176,112,108),.5)
    # brush dabs: every dab flattens the colour under it to one tone, with its own small shift
    Fq=np.r_[F[:,[0,1,2]],F[:,[0,2,3]]]; keep=(V[Fq][:,:,2]>4).all(1)&(V[Fq][:,:,1]>156).all(1)&(V[Fq][:,:,1]<190).all(1); Vd=V.copy(); 
    for(Lg,Wd),r,j in(((2.6,1.1),.55,.045),((1.3,.55),.40,.040),((.6,.26),.25,.035)):
        st=G.seed(Vd,Fq[keep],None,G.SKIN,Lg,Wd,30,5.,rng); i,al,_,_=G.cover(V.astype(np.float32),st,.35); k=np.maximum(i,0); n=len(st[0]); w=np.bincount(k,minlength=n)+1e-9; m=np.stack([np.bincount(k,C[:,c],n)/w for c in range(3)],1)*(1+rng.normal(0,j,(n,1)))*(1+rng.normal(0,j*.45,(n,3))); fine=np.clip(1-lip*.75-ss(1.2,.3,np.minimum(du,dl))*eye*.8,0,1); C+=(m[k]-C)*((i>=0)*al*r*fine)[:,None]
    fr_=np.random.default_rng(12); K=cKDTree(V)
    for i in range(110):
        fx,fy=fr_.choice([-1,1])*min(abs(fr_.normal(4.4,2.3)),8.5),fr_.normal(173.6,1.35); c=np.flatnonzero((np.abs(x-fx)<.5)&(np.abs(y-fy)<.5)&(z>13)&(N[:,2]>0)); 
        if len(c): rr=fr_.uniform(.05,.13); m=ss(rr*1.5,rr*.5,np.hypot(x[c]-fx,y[c]-fy))*fr_.uniform(.25,.8); C[c]*=1-(m*.7)[:,None]*(1-np.array([120,62,54])/255)
    for x0,y0,x1,y1 in((6.4,173.4,8.3,171.9),(6.9,173.9,8.7,172.7),(6.0,172.6,7.4,171.4)): t=np.clip(((x-x0)*(x1-x0)+(y-y0)*(y1-y0))/((x1-x0)**2+(y1-y0)**2),0,1); m=ss(.10,.035,np.hypot(x-x0-t*(x1-x0),y-y0-t*(y1-y0)))*np.sin(np.clip(t,.03,.97)*np.pi)**.5*(z>10); mix(m,(168,66,58),.62)
    hr=np.maximum(ss(185.3,186.3,y),np.maximum(ss(178.3,179.3,y)*ss(8.5,6.5,z),ss(168,171,y)*ss(1.,-1.,z)))[:,None]; C[:]=C*(1-hr)+L(104,62,48)*hr      # scalp under the hair
    C[:]=C*(1-kohl[:,None]*.95)+L(28,13,18)*kohl[:,None]*.95; mk=np.stack([lip,np.clip(ss(1.6,.3,np.minimum(du,dl))*eye,0,1),ss(163,160,y)],1); return np.clip(C,0,1),mk,inside
def strands(V,N,up,lo,rng):
    """brow hairs and lashes as fine curves lying on the face"""
    k=np.flatnonzero((N[:,2]>.05)&(V[:,2]>12)&(V[:,1]>174)&(V[:,1]<187)); T=cKDTree(V[k,:2]); on=lambda q:(lambda d,i:(lambda w:((V[k][i]*w[...,None]).sum(1)/w.sum(1)[:,None],nr((N[k][i]*w[...,None]).sum(1))))(1/(d+.02)**2))(*T.query(q,4)); O=[]; W=[]
    ctr=np.array([[1.8,180.10],[2.9,180.42],[4.4,180.85],[6.0,181.12],[7.5,181.05],[8.7,180.35]]); hw=np.array([.17,.26,.25,.19,.11,.03]); s_=np.linspace(0,1,6)
    for sd in(1,-1):
        n=560; t=rng.beta(1.0,1.15,n); c=np.stack([np.interp(t,s_,ctr[:,j]) for j in(0,1)],1); tg=nr(np.stack([np.interp(np.clip(t+.03,0,1),s_,ctr[:,j])-np.interp(np.clip(t-.03,0,1),s_,ctr[:,j]) for j in(0,1)],1)); no=np.stack([-tg[:,1],tg[:,0]],1); h=np.interp(t,s_,hw); o=rng.uniform(-1,1,n); p=c+no*(o*h)[:,None]; an=np.interp(t,[0,.12,.4,1],[.95,.55,.22,.02])*np.where(o>.2,.6-.9*(o-.2)*(t>.25),1.)+rng.normal(0,.10,n); d=tg*np.cos(an)[:,None]+no*np.sin(an)[:,None]; Lh=np.interp(t,[0,.2,.8,1],[.45,.70,.72,.45])*rng.uniform(.7,1.15,n); u=np.linspace(0,1,8); q=p[:,None]+d[:,None]*(Lh[:,None]*u)[...,None]+tg[:,None]*(.18*Lh[:,None]*u**2)[...,None]; q[...,0]*=sd; b,nn=on(q.reshape(-1,2)); O.append((b+nn*(.03+.10*np.tile(np.sin(u*2.6),n)*np.repeat(rng.uniform(.3,1.,n),8))[:,None]).reshape(n,8,3)); W.append(np.full(n,.034))
        for cv,n,Lr,sg in((up,46,(.45,.90),1),):
            t=.34+.65*rng.uniform(0,1,n)**.8; i=np.clip((t*(len(cv)-1)).astype(int),0,len(cv)-1); p=cv[i]; zz=EZ+np.sqrt(np.maximum((1.87*KE)**2-(p[:,0]-EX)**2-(p[:,1]-EY)**2,0))+.10; out=(p[:,0]-EX)/2.5; d=nr(np.stack([out*1.15+.10*rng.normal(0,1,n),np.full(n,.30*sg),np.full(n,1.)],1)); Lh=rng.uniform(*Lr,n)*(.40+.60*t); u=np.linspace(0,1,8); q=np.c_[p,zz][:,None]+d[:,None]*(Lh[:,None]*u)[...,None]; q[...,1]+=sg*.45*(Lh[:,None]*u**2.2); q[...,0]*=sd; O.append(q); W.append(np.full(n,.024))
    return np.concatenate(O),np.concatenate(W)
if __name__=='__main__':
    Z=np.load(sys.argv[1]); V0,F,E=fit(Z); N0=normals(V0,F); V=sculpt(V0,N0); W=lap(F,len(V)); a,y_=np.abs(V[:,0]),V[:,1]; g=lambda cx,cy,rx,ry:np.exp(-((a-cx)/rx)**2-((y_-cy)/ry)**2)*(V[:,2]>9)
    m=np.clip(g(8.8,174.6,1.8,1.7)+g(4.2,171.0,1.2,2.2)*.9+g(5.0,173.2,3.0,1.1)+g(0,178.2,1.2,2.0)*.6+g(6.5,168.5,2.6,2.6)*.8+g(2.5,165.0,2.4,1.0)*.5+g(3.0,185,6,3.),0,1)[:,None]
    for _ in range(260): V=V+(W@V-V)*m*.95                                     # grown-up folds of the scan melt away
    V=FR.crown(V); R=1.87*KE; EYE=(EX,EY,EZ,R)
    for _ in range(6): up,lo=lids(V,normals(V,F),R); V=FR.turn(V,up,lo,*FR.petal(EYE),EYE)          # the opening becomes a lotus petal
    a=np.abs(V[:,0]); U,Lw=FR.petal(EYE); yl=np.interp(a,Lw[:,0],Lw[:,1]); m=(np.exp(-((a-7.3)/1.0)**2-((V[:,1]-175.6)/1.2)**2)*FR.ss(yl-.10,yl-.45,V[:,1])*(V[:,2]>9))[:,None]
    for _ in range(220): V=V+(W@V-V)*np.clip(m*1.6,0,1)*.95                         # no fold under the outer corner
    N=normals(V,F); B=bumps(V,N,W); up,lo=lids(V,N,R); print('petal miss',np.abs(np.interp(U[8:-8,0],up[:,0],up[:,1])-U[8:-8,1]).max().round(2),np.abs(np.interp(Lw[8:-8,0],lo[:,0],lo[:,1])-Lw[8:-8,1]).max().round(2)); up,lo=U,Lw; print('lids x',up[0].round(2),up[-1].round(2),'open',(up[:,1]-lo[:,1]).max().round(2)); rng=np.random.default_rng(5); C,mk,_=paint(V,N,F,B,up,lo,rng); P,r=strands(V,N,up,lo,rng)
    np.savez(sys.argv[2],V=V.astype(np.float32),F=F.astype(np.int32),C=C.astype(np.float32),M=mk.astype(np.float32),H=P.astype(np.float32),Hr=r.astype(np.float32),eye=np.array([EX,EY,EZ,R]),up=up,lo=lo); print('HF',len(V))
    if len(sys.argv)>3:
        sys.path.insert(0,sys.argv[3]); import lm; X,Y,Z_=np.eye(3); a=np.radians(55); d=np.array([np.sin(a),0,np.cos(a)]); u=np.array([np.cos(a),0,-np.sin(a)]); L_=nr(np.array([-.5,.6,.65])); A=lm.view(V,N,X,Y,Z_,-9,9,159,187,30,L_,sys.argv[3]+'/z.png',50); B_=lm.view(V,N,u,Y,d,-21,9,159,187,30,nr(np.array([.1,.6,.7])),sys.argv[3]+'/z.png',50); import cv2; cv2.imwrite(sys.argv[3]+'/z.png',np.hstack([A,B_]))
