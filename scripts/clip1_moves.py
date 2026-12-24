"""Clip 1, "The flower": what the girl does in the six shots, and where the camera is.  Same places and timing as previz.py.
blender -b assets/girl/girl_v2.blend --python scripts/clip1_moves.py -- bake <out.blend>                 keys every shot, simulates hair and skirt, saves only the moves
blender -b <that file> --python scripts/clip1_moves.py -- look <outdir> <every n-th> <shot>...           quick grey pictures to judge the acting"""
import bpy,sys,os,math,numpy as np
from mathutils import Matrix,Vector
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from actor import *
FPS=24.; HL,HP,RK=A(70,-235,0),A(101,-221,2),A(-225,-478,12); STEP=[A(-150,-430,1.5),A(-88,-385,1.5),A(-22,-345,1.5),A(28,-296,1.5)]; BUSH=A(330,140,0); BACK=nrm((HP-BUSH)*[1,1,0]); YB=face_to(BACK); RP=A(116,-212,1.5)
SHOTS=[('s11',72),('s12',60),('s13',30),('s14',80),('s15',44),('s16',64)]; LILY_POND=2.3
m_=lambda v,ax:A(v[0]*ax,v[1],v[2]); right=lambda yaw:A(-math.cos(math.radians(yaw)),-math.sin(math.radians(yaw)),0); front=lambda yaw:A(math.sin(math.radians(yaw)),-math.cos(math.radians(yaw)),0)
def swing(a,S,g,o,e,inn=0.,curl=22,w=0.,to='chest'):
    """arm from the shoulder: g forward, o away from the body, e elbow bend, inn forearm turned inward, w wrist bend"""
    n,ax=SIDE[S]; b=a.b; b.solve(); sh=b.h[P+n+'Arm']; u=Z(ax*o)@T(-g)@A(0,-1,0); R=Z(ax*o)@Y(-ax*inn)@T(-(g+e)); f=R@A(0,-1,0); el=sh+u*27.5; wr=el+f*26.2; k=el-(sh+wr)/2; a.arm_(S,wr,k/max(np.linalg.norm(k),1e-6),to,R@T(-w)@A(0,-1,0),R@T(-w)@A(0,0,1),curl)
def to_tip(a,S,q,pole,to,d,across,n=4,**k):
    """moves the hand until the place between finger and thumb is at q (body space)"""
    b=a.b; w=np.asarray(q,float).copy()
    for _ in range(n):
        a.arm_(S,w,pole,'body',d,across,**k); b.solve(); w=w+(q-a.tip(S))
LM={}                                                            # shot -> list of (4x4 world matrix, scale, shape keys) of the lily, one per frame
def lily_pond(k=LILY_POND,dz=0.): return np.array(Matrix.LocRotScale(Vector((HL[0],HL[1],6.5+dz)),__import__('mathutils').Euler((.14,-.08,.5)),Vector((.75*k,)*3)))
def b2m(a,M,k):
    """body-space matrix -> world, k = size (1 = the size it has in her hair)"""
    W=np.eye(4); W[:3,:3]=a.Rw*SC; W[:3,3]=a.pos-a.Rw@A(0,a.sole,0)*SC; o=W@M; o[:3,:3]=o[:3,:3]*k; return o
def mixm(A_,B_,k):
    a,b=Matrix(A_.tolist()).decompose(),Matrix(B_.tolist()).decompose(); return np.array(Matrix.LocRotScale(a[0].lerp(b[0],k),a[1].slerp(b[1],k),a[2].lerp(b[2],k)))
def hair_slot(a): b=a.b; X=np.eye(4); k=P+'Head'; X[:3,:3]=b.Q[k]; X[:3,3]=b.p[k]-b.Q[k]@b.h[k]; return X@a.slot
# ------------------------------------------------------------------ 1.1  on the rock, she has seen something
def s11(a,t):
    y=face_to(HL-RK); up=K(t,(.15,0),(.62,1)); tip=K(t,(1.25,0),(1.75,1),(2.35,1),(2.75,.15)); lean=K(t,(.5,0),(1.15,1),(2.4,1),(2.95,.4)); w=wob(t,1)
    a.root(RK,y-6); a.torso((2.2*(1-tip)+.8*w,-3.4+8.5*tip,-1+5*lean),(3+5*lean,-6*(1-lean),2.5*(1-tip)),(4+9*lean,-3+2*w,-4*(1-tip)),lsh=(2+3*tip,2),rsh=(12*up,4*up))
    look=lerp(A(-60,-90,40),HL+A(0,0,10),K(t,(.35,0),(.95,1))); a.head(look,(-2-5*tip,2*w,5*K(t,(1.1,0),(1.6,1),(2.6,0))))
    lf,rf=RK+right(y)*-9+front(y)*(9-2),RK+right(y)*10+front(y)*4; a.leg('L',lf,y+10,34*tip); a.leg('R',rf,y-14,30*tip+4*(1-tip)*0)
    q=lerp((-27,100,10),(-13.5,184,24),up); q=q+A(0,0,14*math.sin(math.pi*up)); a.arm_('R',q,lerp((-.6,.1,-.9),(-1,.15,.05),up),'head' if up>.999 else 'body',lerp((-.1,-1,.15),(.93,.10,.28),up),lerp((.3,.05,1),(.10,.42,-.80),up),curl=lerp(20,4,up).item(),spread=2) if up<1 else a.arm_('R',(-14.5,183,23.5),(-1,-.25,.05),'head',(.93,.08,.25),(.12,.42,-.80),curl=4,spread=2)
    g=K(t,(.0,4),(1.2,-6),(1.8,-20),(2.8,0)); swing(a,'L',g,8+13*tip,14+12*tip,8,curl=18+10*tip,w=6*tip); a.face(Smile=.25+.5*lean,Soft=.4)
# ------------------------------------------------------------------ 1.2  one careful foot on the first pad
def s12(a,t):
    d=nrm((STEP[0]-RK)*[1,1,0]); y=face_to(d); R=RK+d*32; hold=R+right(y)*8+d*4; touch=STEP[0]-d*17+right(y)*4+A(0,0,1); sink=pad12(t); w=K(t,(.12,0),(.72,.62),(.98,.7),(1.42,1),(1.62,.85),(1.98,0)); wb=K(t,(1.12,0),(1.3,1),(1.45,-1),(1.6,1.2),(1.85,-.5),(2.1,0))
    p=K(t,(.06,tuple(hold)),(.36,tuple(lerp(hold,touch,.55)+A(0,0,19))),(.70,tuple(touch+A(0,0,3))),(.80,tuple(touch)),(.90,tuple(touch+A(0,0,3.2))),(1.0,tuple(touch)),(1.44,tuple(touch+A(0,0,-11))),(1.56,tuple(touch+A(0,0,-10.5))),(1.76,tuple(lerp(hold,touch,.55)+A(0,0,24))),(2.02,tuple(hold+d*-2)),(2.5,tuple(hold+d*-2))); pt=K(t,(.06,0),(.3,28),(.72,44),(1.0,36),(1.4,8),(1.56,14),(1.72,38),(2.0,6),(2.1,0))
    st=K(t,(1.95,0),(2.3,1)); a.root(R-d*8*st,y); a.torso((9*w*.5+2.2*wb-3*(1-w)*.5+4*w,-4-17*w-2*st,2+15*w-7*st),(8*w+3,-10*w,-5*w+3*wb),(9+9*w-10*st,-4*w,4*w-4*wb),lsh=(6*w,0),rsh=(6*w,0)); a.head(STEP[0]+A(0,0,0),(3-10*st,0,4*wb))
    a.leg('L',R-right(y)*8+d*(3-0),y+12,0,.35); a.leg('R',p,y-5,pt,.25); o=20+34*w; swing(a,'L',14*w+10*wb,o+12*wb,24+14*w,4,curl=10,w=-12*w); swing(a,'R',10*w-10*wb,o-12*wb,28+12*w,4,curl=10,w=-12*w); a.face(Soft=.8,Brows=.4*w,Open=.35*ss(1.3,1.5,t))
def pad12(t): return K(t,(.78,0),(.84,.10),(.93,.04),(1.0,.12),(1.44,.96),(1.6,.80),(2.0,.12),(2.2,.02),(2.4,.06))
# ------------------------------------------------------------------ 1.3  "faster, then"
def s13(a,t):
    y=face_to(HL-RK); d=front(y); up=K(t,(.34,0),(.66,1)); br=K(t,(.5,0),(.85,1),(1.25,.55)); a.root(RK+d*30,y); a.torso((1.2*math.sin(t*2),-3.5+1.2*br,1+2.5*up),(3,0,0),(7-7*br,3-6*up,2),lsh=(5*br,2),rsh=(5*br,2)); q=lerp(STEP[0],HL+A(60,30,42),up); a.head(q,(2-6*up,0,-7*(1-up)+5*up),eyes=lerp(STEP[0],HL+A(20,0,66),K(t,(.28,0),(.44,1))),low=15)
    a.leg('L',RK+d*34-right(y)*9,y+8); a.leg('R',RK+d*28+right(y)*9,y-8); swing(a,'L',6+12*up,10,24+22*up,6,30); swing(a,'R',4+8*up,10,24+20*up,6,30)
    bl=math.exp(-((t-.42)/.055)**2); a.face(Smile=1.*ss(.55,.95,t),Soft=.7*(1-up)+.35*up,Brows=.15+.75*ss(.5,.8,t),Blink=bl+.05*ss(.7,1.,t))
# ------------------------------------------------------------------ 1.4  quick hops, pad to pad
HT,H0,CT=.44,.10,.17; PT=[RK+A(30,18,0)]+[p.copy() for p in STEP]+[RP.copy()]; TC=[H0+HT*i for i in range(6)]
def _path(t):
    i=int(np.clip((t-H0)//HT,0,4)); u=np.clip((t-TC[i])/HT,0,1); return lerp(PT[i],PT[i+1],u)
def _bounce(t):
    if t<H0: return -13.-3*(H0-t)/H0
    if t>=TC[5]: return -13.
    i=int((t-H0)//HT); u=(t-TC[i])/HT; return -13+25*4*u*(1-u)*(1.12 if i==4 else 1)
sm=lambda f,t,s=.034:sum(np.asarray(f(t+k*s),float)*w for k,w in ((-2,.06),(-1,.24),(0,.40),(1,.24),(2,.06)))
def s14(a,t):
    y0=face_to(PT[5]-PT[4]); y1=y0+(face_to(HL-RP)-y0)%360; pv=K(t,(TC[5]-.05,0),(TC[5]+.22,.40),(TC[5]+.52,.93),(TC[5]+.66,1)); dirs=lambda q:face_to(sm(_path,q+.10,.06)-sm(_path,q-.10,.06)) if q<TC[5]-.12 else y0
    y=dirs(max(t,.05)) if t<TC[5]-.12 else lerp(y0,y1,pv).item(); base=sm(_path,t); hipy=float(sm(_bounce,t,.026)); ph=math.cos(math.pi*(t-H0)/HT); land=ss(TC[5]-.05,TC[5]+.1,t); run=1-land; cr=K(t,(TC[5],0),(TC[5]+.14,1),(TC[5]+.42,.35),(TC[5]+.66,.45),(3.32,1.7))
    a.root(base*[1,1,0]+A(0,0,base[2]),y); g=hipy*run+(-12-15*cr)*land; wb=math.sin((t-TC[5])*13)*math.exp(-3.2*max(t-TC[5],0))*land
    a.torso((2.6*ph*run+3*wb,g,(3+2*ph)*run+(-3-5*cr)*land),(9*run+(3+9*cr)*land,-13*ph*run,-3*ph*run+4*wb),(9*run+(5+11*cr)*land,18*ph*run,4*ph*run-6*wb),lsh=(6,0),rsh=(6,0))
    nx=PT[min(int(np.clip((t-H0)/HT+1.35,1,5)),5)]; look=lerp(nx+front(y)*150+A(0,0,95),HL+A(0,0,14),ss(TC[4]+.3,TC[5]+.45,t)); a.head(look,(-4*run,0,-6*ph*run),w=.9,low=26)
    for S in 'LR':
        ax=SIDE[S][1]; par=0 if S=='L' else 1; c=[i for i in range(6) if i%2==par]; cen=lambda i:PT[i]-right(dirs(TC[i]) if i<5 else y0)*ax*(5.5 if i else 8); yi=lambda i:(dirs(max(TC[i],.05)) if i<5 else y0)+ax*5
        prev=[i for i in c if t>=TC[i]-CT/2]; nxt=[i for i in c if t<TC[i]-CT/2]
        if S=='R' and t>=TC[5]-CT/2:                             # she turns round on this foot
            a.leg('R',RP+A(0,0,0)+pad_dip(4,t),y-6,16*math.sin(math.pi*np.clip(pv,0,1))+6*(1-land),.3)
        elif S=='L' and not nxt:                                  # the other foot swings round and joins
            i=c[-1]; t0,t1=TC[i]+CT/2,TC[5]+.58; end=RP-right(y1)*17-front(y1)*9+pad_dip(4,t); u=np.clip((t-t0)/(t1-t0),0,1); st=cen(i); mid=RP-right(y)*30-front(y)*(6-8*u)
            if t<t0: a.leg('L',st+pad_dip(i-1,t),yi(i),26*ss(TC[i],t0,t),.25)
            else: q=(1-u)**2*st+2*u*(1-u)*(mid*1.0)+u*u*end if u<1 else end; q=lerp(q,mid,.5*math.sin(math.pi*u)) if u<1 else q; q=q+A(0,0,30*math.sin(math.pi*u)*(1-.35*u)); a.leg('L',q,lerp(yi(i),y+14,ss(0,.6,u)).item(),K(u,(0,38),(.25,58),(.7,20),(1,0)),.45)
        elif prev and t<=TC[prev[-1]]+CT/2:                        # on the pad
            i=prev[-1]; a.leg(S,cen(i)+(pad_dip(i-1,t) if i else A(0,0,0)),yi(i),34*ss(TC[i]+.01,TC[i]+CT/2,t)-7*(1-ss(TC[i]-CT/2,TC[i]-.02,t))*(i>0),.2)
        else:                                                      # through the air
            i=prev[-1] if prev else None; j=nxt[0]; q0=cen(i) if i is not None else RK+A(30,18,0)-right(dirs(.05))*ax*8-front(dirs(.05))*26; t0=TC[i]+CT/2 if i is not None else -.30; t1=TC[j]-CT/2; u=np.clip((t-t0)/(t1-t0),0,1); e=u*u*(3-2*u)*.6+u*.4; q=lerp(q0,cen(j),e)+A(0,0,K(u,(0,0),(.35,30),(.72,26),(1,0))); a.leg(S,q,lerp(yi(i) if i is not None else dirs(.05),yi(j),e).item(),K(u,(0,34),(.3,62),(.68,8),(.92,-9),(1,-7)),.2)
    spin=math.sin(math.pi*np.clip((t-TC[5]+.1)/.75,0,1)); end=ss(TC[5]+.45,3.3,t)
    for S,sg in (('L',-1),('R',1)): gg=sg*ph*46+6; swing(a,S,(gg)*run+(10+22*end)*land,(24+6*abs(ph))*run+(20+56*spin+4*end)*land,(62-18*sg*ph)*run+(30-10*spin+24*end)*land,14*run+20*end*land,curl=14,w=-10*spin)
    a.face(Smile=.9,Open=.45*run*ss(.1,.4,t)+.25*spin,Soft=.4,Brows=.5,Blink=.0)
def pad_dip(i,t):
    """how a pad gives way under a quick foot (cm)"""
    if i<0: return A(0,0,0)
    q=t-(TC[i+1]-CT/2); k=.35 if i==4 else 1; return A(0,0,K(q,(0,0),(.09,-3.6),(.17,-2.6),(.45,-6.5),(1.0,-2.),(1.7,0))*k)
# ------------------------------------------------------------------ 1.5  she picks it
def s15(a,t):
    y=face_to(HL-RP); f=front(y); r=right(y); up=K(t,(.86,0),(1.7,1)); w=wob(t,3); reach=K(t,(0,.35),(.5,1)); tug=K(t,(.66,0),(.78,1),(.9,0)); a.root(RP+f*9,y); a.torso((1+.6*w,-54+7*up-1.2*tug,2+5*reach-7*up),(20-12*up,-10*reach+4*up,0),(22+20*reach-34*up,-16*reach+10*up,5*reach*(1-up)),lsh=(3+4*reach*(1-up),16*reach*(1-up)),rsh=(2,4))
    hand=lerp(HL+f*-3+A(0,0,14),HL+A(0,0,20),0); a.leg('R',RP+r*13+f*20,y-10,0,.42); a.leg('L',RP-r*10-f*26,y+6,56,.10)
    tipw=K(t,(0,tuple(HL+f*-20-r*14+A(0,0,34))),(.30,tuple(HL+f*-9-r*3+A(0,0,16))),(.56,tuple(STEM+A(0,0,0))),(.70,tuple(STEM+A(0,0,-1.4))),(.88,tuple(STEM+A(0,0,3)))) ; hold=a.b2w(a.place((9,141,33),'chest')); tw=lerp(tipw,hold,up)+A(0,0,9*math.sin(math.pi*up)*.6)
    dn=lerp((-.25,-.62,.74),(-.62,.42,.62),up); ac=lerp((-.80,.45,.10),(-.40,.86,-.05),up); to_tip(a,'L',a.w2b(tw),(1,-.45,-.35),'body',dn,ac,curl=16,pinch=K(t,(.2,.25),(.6,1)))
    a.arm_('R',(-15,65.5,24),(-1,.05,-.1),'body',(.25,-.55,.8),(.75,.1,.35),curl=30,spread=4) if False else a.arm_('R',a.b2w(kneetop(a,'R')),(-1,.35,-.3),'world',(.30,-.62,.72),(.80,.05,.30),curl=34,spread=5,dto='body')
    lp=lily_pond(); M=b2m(a,lily_in(a.tip('L'),lerp((.10,.62,.75),(.04,.98,-.05),up),20),lerp(LILY_POND,1.45,up).item()); k=ss(.62,.86,t); LM.setdefault('s15',[]).append((mixm(lp,M,k),dict(InPond=1-ss(.74,1.0,t),Cup=.0)))
    c=mixm(lp,M,k)[:3,3]; a.head(c+A(0,0,3),(-2*up,0,7*up),w=.9,eyes=c+A(0,0,3),low=lerp(12,20,up).item()); a.face(Smile=.45+.55*ss(.8,1.3,t),Soft=.8,Brows=.25+.5*ss(.8,1.2,t),Open=.18*ss(.75,1.,t)*(1-ss(1.2,1.6,t)),Blink=math.exp(-((t-.30)/.06)**2))
def kneetop(a,S): n=SIDE[S][0]; b=a.b; b.solve(); return b.p[P+n+'Leg']+(b.p[P+n+'UpLeg']-b.p[P+n+'Leg'])*.10+A(SIDE[S][1]*1.,8.5,3.)
STEM=None
# ------------------------------------------------------------------ 1.6  into the headband; very proud
def s16(a,t):
    pr=K(t,(1.22,0),(1.72,1)); w=wob(t,5); y=YB; lift=K(t,(.08,0),(.72,1)); bob=K(t,(1.72,0),(1.9,1),(2.12,0),(2.3,.6),(2.6,0)); a.root(HP+A(0,0,-1.5),y); a.torso((4.5*pr+.5*w,-3.5-.8*bob,1),(0,4*pr,-4*pr),(2-9*pr,-6*lift*(1-pr)-3*pr,5*pr),lsh=(9*lift*(1-pr)+3*pr,0),rsh=(3*pr,0))
    a.leg('L',HP-right(y)*13+front(y)*(2+2),y+20,0,.3); a.leg('R',HP+right(y)*11+front(y)*2,y-14,0,.3)
    cam=CAM['s16'](t)[0]; ey=HP+BACK*90+A(0,0,60); a.head(lerp(HP+BACK*110-right(y)*30+A(0,0,95),cam,K(t,(.5,0),(1.3,1))),(1-8*pr,-6*lift*(1-pr),-9*lift*(1-pr)+7*pr),w=.8,eyes=lerp(HP+BACK*60-right(y)*20+A(0,0,100),cam,K(t,(.35,0),(.55,.6),(1.15,1))))
    slot=hair_slot(a); st=(slot@A(1.8,.57,-9.6,1))[:3]; out=slot[:3,:3]@A(0,0,1); low=a.place((11,140,34),'chest'); rel=K(t,(.98,0),(1.62,1)); q=lerp(low,st+out*2,lift)+A(13*math.sin(math.pi*lift),0,9*math.sin(math.pi*lift)); q=lerp(q,st,ss(.7,.86,t))
    if rel<=0: to_tip(a,'L',q,(1,-.35+.5*lift,-.25),'body',lerp((-.62,.42,.62),(-.80,.30,-.45),lift),lerp((-.40,.86,-.05),(-.15,.55,.80),lift),curl=16,pinch=1.); a._w=(a.b.p[P+'LeftHand']).copy()
    hipw=lambda S:(m_((24.5,101,-1),SIDE[S][1]),m_((1,.1,-.45),SIDE[S][1]),m_((-.62,-.42,.62),SIDE[S][1]),m_((-.10,.62,-.70),SIDE[S][1]))
    if rel>0:
        p1,o1,d1,c1=hipw('L'); p1=a.place(p1,'hips'); q=lerp(a._w,p1,rel)+A(22,0,8)*math.sin(math.pi*rel)*.8; a.arm_('L',q,lerp((1,.15,-.25),o1,rel),'body',lerp((-.80,.30,-.45),d1,rel),lerp((-.15,.55,.80),c1,rel),curl=lerp(16,58,ss(.4,.95,rel)).item(),pinch=1-ss(0,.3,rel))
    rr=K(t,(1.08,0),(1.66,1)); p2,o2,d2,c2=hipw('R'); p2=a.place(p2,'hips'); r0=a.place((-29,98,8),'chest'); a.arm_('R',lerp(r0,p2,rr)+A(-20,0,4)*math.sin(math.pi*rr)*.6,lerp((-.6,.1,-.9),o2,rr),'body',lerp((-.08,-1,.18),d2,rr),lerp((.3,.05,1),c2,rr),curl=lerp(18,58,rr).item())
    hand=b2m(a,lily_in(a.tip('L'),lerp((.04,.98,-.05),out,lift),20),lerp(1.45,1.14,lift).item()) if rel<=0 else None; k=ss(.70,.88,t); hs=b2m(a,slot,1.+.12*(1-ss(.9,1.2,t))); LM.setdefault('s16',[]).append((hs if hand is None or k>=1 else mixm(hand,hs,k),dict(Tucked=k,InPond=0.,Cup=0.)))
    a.face(Smile=.6+.4*pr,Soft=.6-.15*pr,Brows=.45+.35*pr,Blink=.9*math.exp(-((t-1.02)/.07)**2)+.13*pr*(1-bob*.3))
FN=dict(s11=s11,s12=s12,s13=s13,s14=s14,s15=s15,s16=s16)
# ------------------------------------------------------------------ cameras: (place, looks at, lens)
_d1=nrm((HL-RK)*[1,1,0]); _s1=A(_d1[1],-_d1[0],0); _d2=nrm((STEP[0]-RK)*[1,1,0]); _s2=A(_d2[1],-_d2[0],0); _d4=nrm((RP-PT[0])*[1,1,0]); _s4=A(_d4[1],-_d4[0],0)
def c14(t): k=lerp(PT[0],PT[5],ss(-.2,2.55,t))*[1,1,0]; return k+_s4*(395-25*ss(1.8,3.2,t))-_d4*(60-40*ss(1.6,2.8,t))+A(0,0,62),k+_d4*26*(1-ss(2.,2.8,t))+A(0,0,76-12*ss(2.2,3.2,t)),30
CAM=dict(s11=lambda t:(RK-_d1*(400-26*t)+_s1*118+A(0,0,150-4*t),lerp(RK,HL,.60)+A(0,0,56-2*t),35),s12=lambda t:(STEP[0]+_s2*190-_d2*26+A(0,0,34+2*t),STEP[0]-_d2*27+A(0,0,24),44),s13=lambda t:(RK+_d1*(146-9*t)+_s1*40+A(0,0,128),RK+_d1*31+A(0,0,126),62),s14=c14,s15=lambda t:(A(-30,-408,30+22*ss(.7,1.8,t)),A(84,-224,38+20*ss(.7,1.7,t)),43),s16=lambda t:(HP+BACK*(268-9*t)+A(0,0,110),HP+A(0,0,95),50))
def lily_on_her(): return ('s15','s16')
def bake(out,only=None):
    global STEM
    from girl_sim import simulate
    sc=bpy.context.scene; arm=bpy.data.objects['Girl_Rig']; a=Actor(arm); D=bpy.data; arm.animation_data_clear(); arm.location=(0,0,0)
    for pb in arm.pose.bones: pb.matrix_basis=Matrix.Identity(4)
    bpy.context.view_layer.update(); W=np.linalg.inv(np.array(arm.matrix_world)); a.slot=W@np.array(D.objects['Lily_Hair'].matrix_world); a.slot[:3,:3]/=np.linalg.norm(a.slot[:3,0])
    lp=lily_pond(); STEM=(lp@A(1.8,.57,-7.,1))[:3]; STEM[2]=max(STEM[2],2.5); ly=D.objects['Girl_Lily']; ly.parent=None; ly.matrix_parent_inverse=Matrix.Identity(4); [setattr(c,'influence',0.) for c in ly.constraints]; ly.rotation_mode='QUATERNION'
    for n,N in SHOTS:
        if only and n not in only: continue
        LM.pop(n,None); a.shot('C1_'+n); [setattr(c,'influence',1. if c.name=='OnBack' else 0.) for c in D.objects['Girl_Spear'].constraints]
        for f in range(1,N+1): FN[n](a,(f-1)/FPS); a.key(f)
        a.finish(); arm.animation_data.action=a.act; simulate(1,N,arm,pre=34,sub=6,wind=(26,14,0)); L=LM.get(n)
        if L:
            la=D.actions.new(f'C1_{n}|Girl_Lily'); ly.animation_data_create(); ly.animation_data.action=la; ks=ly.data.shape_keys; ks.animation_data_create(); ka=D.actions.new(f'C1_{n}|Girl_Lily|keys'); ks.animation_data.action=ka; pq=None
            for f,(M,kk) in enumerate(L,1):
                l,q,s=Matrix(M.tolist()).decompose()
                if pq is not None and pq.dot(q)<0: q.negate()
                pq=q; ly.location,ly.rotation_quaternion,ly.scale=l,q,s; [ly.keyframe_insert(x,frame=f) for x in('location','rotation_quaternion','scale')]
                for kn in('InPond','Tucked','Cup'): ks.key_blocks[kn].value=kk.get(kn,0.); ks.key_blocks[kn].keyframe_insert('value',frame=f)
            for x in(la,ka): x.use_fake_user=True
            ly.animation_data.action=None; ks.animation_data.action=None
        print('baked',n,flush=True)
    for q in ('FastRun','RunLookBack','ChangeDirection','Idle'):
        if q in D.actions: D.actions.remove(D.actions[q])
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out),compress=True); print('saved',out)
def use(n):
    """puts the moves of shot n on her"""
    D=bpy.data; arm=D.objects['Girl_Rig']; arm.animation_data_create(); arm.rotation_mode='QUATERNION'; ac=D.actions['C1_'+n]; arm.animation_data.action=ac; arm.animation_data.action_slot=ac.slots[0]
    for pb in arm.pose.bones: pb.rotation_mode='QUATERNION'
    for o in D.objects:
        ac=D.actions.get(f'C1_{n}|{o.name}') if o.type=='MESH' and o.data.shape_keys and o.name!='Girl_Lily' else None
        if ac: ad=o.data.shape_keys.animation_data_create(); ad.action=ac; ad.action_slot=ac.slots[0]
    ly=D.objects['Girl_Lily']; ac=D.actions.get(f'C1_{n}|Girl_Lily'); ly.rotation_mode='QUATERNION'
    if ac: ly.animation_data_create(); ly.animation_data.action=ac; ly.animation_data.action_slot=ac.slots[0]; ks=ly.data.shape_keys; ks.animation_data_create(); kc=D.actions[f'C1_{n}|Girl_Lily|keys']; ks.animation_data.action=kc; ks.animation_data.action_slot=kc.slots[0]
    else: ly.matrix_world=Matrix(lily_pond().tolist()); ks=ly.data.shape_keys.key_blocks; ks['InPond'].value=1; ks['Tucked'].value=0
def look(out,step,shots,res=960):
    """grey pictures: pads as discs, the rock as a box"""
    sc=bpy.context.scene; D=bpy.data; os.makedirs(out,exist_ok=True)
    def disc(p,r,c,h=1.): bpy.ops.mesh.primitive_cylinder_add(radius=r,depth=h,location=tuple(p)); o=bpy.context.object; o.color=(*c,1); return o
    pads=[disc(p-A(0,0,.8),31,(.25,.5,.18)) for p in STEP]+[disc(A(101,-221,.4),43,(.2,.45,.18)),disc(A(36,-213,.3),32,(.35,.55,.2)),disc(A(90,-281,.3),24,(.2,.4,.2))]; disc(RK-A(0,0,8.2),62,(.42,.42,.40),16); w=disc(A(0,-300,-13),2500,(.33,.42,.46),1); disc(A(0,2200,-13),1500,(.4,.5,.3),40)
    cam=D.objects.new('C',D.cameras.new('C')); sc.collection.objects.link(cam); sc.camera=cam; cam.data.clip_end=9000; r=sc.render; r.engine='BLENDER_WORKBENCH'; sh=sc.display.shading; sh.light='STUDIO'; sh.color_type='OBJECT'; sh.show_shadows=True; sh.show_cavity=True; r.resolution_x,r.resolution_y=res,res*9//16; r.resolution_percentage=100; r.image_settings.file_format='JPEG'; sc.world=None if False else sc.world; sh.background_type='VIEWPORT'; sh.background_color=(.62,.68,.68)
    C=dict(Body=(.72,.50,.38),Hair=(.16,.11,.09),Top=(.70,.26,.24),Skirt=(.38,.27,.17),Lily=(1,.62,.76),Spear=(.40,.28,.18),Headband=(.62,.32,.16),Eye=(.95,.95,.95),Brows=(.1,.07,.05),Lash=(.05,.04,.04))
    for o in D.objects:
        if o.name.startswith('Girl_') and o.type=='MESH': o.color=(*next((v for k,v in C.items() if o.name[5:].startswith(k)),(.36,.24,.16)),1)
    D.objects['Girl_Lily'].hide_render=D.objects['Girl_Lily'].hide_viewport=False
    for n in shots:
        use(n); N=dict(SHOTS)[n]
        for f in range(1,N+1,step):
            t=(f-1)/FPS; sc.frame_set(f); c,g,l=CAM[n](t); cam.location=c; cam.rotation_euler=Vector(g-c).to_track_quat('-Z','Y').to_euler(); cam.data.lens=l
            for i in range(4): pads[i].location.z=STEP[i][2]-.8+(pad12(t)*-13 if n=='s12' and i==0 else pad_dip(i,t)[2] if n=='s14' else 0)
            r.filepath=f'{out}/{n}_{f:03d}.jpg'; bpy.ops.render.render(write_still=True)
    print('done look',shots)
if __name__=='__main__' and '--' in sys.argv:
    q=sys.argv[sys.argv.index('--')+1:]
    if q[0]=='bake': bake(q[1],q[2:])
    elif q[0]=='look': look(q[1],int(q[2]),q[3:])
