"""The Last Lily, rough version with block figures: 7 clips, about 70 s.
blender -b --factory-startup --python scripts/previz.py -- <outdir> film <k> <n> [shot ids]  every n-th frame from k (run n copies side by side)
                                                       -- <outdir> look <pct> [shot ids]  first, middle and last moment of each shot"""
import sys,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from previz_lib import *
import previz_lib as L
a=sys.argv[sys.argv.index('--')+1:]; OUT,MODE=a[0],a[1]; bpy.ops.wm.read_factory_settings(use_empty=True) if 0 else [bpy.data.objects.remove(o) for o in list(bpy.data.objects)]
PM_=stage(); rn=np.random.default_rng(8); FPS=24
# ================= places =================
HL,HP,RK=A(70,-235,0),A(101,-221,2),A(-225,-478,12); STEP=[A(-150,-430,2),A(-88,-385,2),A(-22,-345,2),A(28,-296,2)]; BUSH=A(330,140,0); EYES=A(306,92,100); LOG=A(-960,440,0); SW=A(-1560,250,0); FB=-1100.; PX,YF=-1450.,-2400.+FB; G6=A(PX,-2335+FB,0); BACK=nrm(HP-BUSH)*[1,1,0]
def ground(x,y):
    if y>-1200: return float(height(x,y))
    e=YF-y+1.4*float(shore(x)); return float(-60+86*ss(-170,90,e)+10*ss(200,900,e))
def patch(x0,x1,y0,y1,s):
    B=[]; C=[]; xs,ys=np.arange(x0,x1+1,s),np.arange(y0,y1+1,s); Zt=np.array([[ground(x,y) for x in xs] for y in ys]); Zt+=rn.normal(0,1.6,Zt.shape)*(Zt>6)
    for j in range(len(ys)-1):
        for i in range(len(xs)-1):
            q=[A(xs[i],ys[j],Zt[j,i]),A(xs[i+1],ys[j],Zt[j,i+1]),A(xs[i+1],ys[j+1],Zt[j+1,i+1]),A(xs[i],ys[j+1],Zt[j+1,i])]
            for tr in ((0,1,2),(0,2,3)) if (i+j)%2 else ((0,1,3),(1,2,3)):
                m=np.mean([q[k] for k in tr],0); trail=max(ss(170,60,abs(m[1]-(440-.0*m[0])))*(m[0]>-1500),ss(260,120,math.hypot(m[0]+1720,m[1]-360)),ss(130,50,abs(m[0]-PX))*(m[1]<330)*(m[1]>-200)); c=lerp(lerp(rgb(126,146,72),rgb(104,130,64),rn.random()),rgb(122,100,72),max(ss(9,1,m[2]),.85*trail)); B+=[q[k] for k in tr]; C+=[c*rn.uniform(.92,1.08)]*3
    newmesh('Ground',np.array(B),[],np.arange(len(B)).reshape(-1,3),np.array(C),0,PM_)
patch(-2760,2160,-180,1500,60); patch(-3300,540,-3840+FB,-2160+FB,60)
GRP=[]
def grp(kind):
    def deco(fn):
        def g_(*a,**k): n=len(W.V); fn(*a,**k); GRP.append((kind,n,len(W.V)))
        return g_
    return deco
W=Boxes(); BK=[rgb(98,88,76),rgb(84,76,66),rgb(116,106,92)]; GR=[rgb(104,136,60),rgb(84,118,58),rgb(126,152,70),rgb(72,104,56)]
def rr(k=25): return Z(rn.random()*360)@X(rn.normal(0,k))@Y(rn.normal(0,k))
@grp('tree')
def tree(x,y,r=26,h=620,lean=0,leaf=1.,low=False):
    z=ground(x,y); c=BK[rn.integers(3)]; p=A(x,y,z-10); d=nrm(A(rn.normal(0,.10)+lean,rn.normal(0,.08),1)); n=4
    for i in range(n): q=p+d*(h/n*(i+.5)); W.add(q,(2*r*(1-.16*i),2*r*(1-.16*i),h/n+14),c*rn.uniform(.93,1.05),bv=.35,R=minrot(A(0,0,1),d)@Z(rn.random()*90)); d=nrm(d+A(rn.normal(0,.07),rn.normal(0,.07),0))
    for k in range(4): a=rn.random()*6.28; W.add((x+math.cos(a)*r*1.2,y+math.sin(a)*r*1.2,z+4),(r*1.7,r*.6,r*.8),c*.9,R=Z(math.degrees(a)))
    top=p+d*h
    for k in range(int(7*leaf)): a=rn.random()*6.28; q=rn.random()**.6*190; W.add(top+A(math.cos(a)*q,math.sin(a)*q,rn.uniform(-90,90)),(rn.uniform(120,230),rn.uniform(120,230),rn.uniform(60,110)),GR[rn.integers(4)]*rn.uniform(.85,1.1),R=Z(rn.random()*360)@X(rn.normal(0,8)))
@grp('bush')
def bush(c,rad,n,col=None,s=(26,58),keep=None):
    for _ in range(n):
        v=nrm(rn.normal(0,1,3)); q=A(*c)+v*A(*rad)*rn.uniform(.55,1.); q[2]=max(q[2],c[2]-rad[2]*.6)
        if keep and not keep(q): continue
        W.add(q,rn.uniform(*s,3)*[1,1,.7],(GR[rn.integers(4)] if col is None else col)*rn.uniform(.75,1.05),R=rr())
@grp('soft')
def tuft(x,y,h=46,n=6):
    z=ground(x,y)
    for _ in range(n): b=h*rn.uniform(.6,1.2); W.add((x+rn.normal(0,9),y+rn.normal(0,9),max(z,-8)+b/2-2),(4.5,2,b),lerp(GR[2],GR[0],rn.random()),tp=(.2,1),R=Z(rn.random()*360)@X(rn.normal(0,13)))
@grp('reed')
def reed(x,y,h=150):
    z=max(ground(x,y),-20); W.add((x,y,z+h/2),(2.2,2.2,h),rgb(112,124,66),R=X(rn.normal(0,3))); W.add((x,y,z+h),(6.5,6.5,24),rgb(104,70,44)); [W.add((x+rn.normal(0,8),y+rn.normal(0,8),max(z,-8)+h*q_*.5),(4,2,h*q_),GR[0],tp=(.2,1),R=Z(rn.random()*360)@X(rn.normal(0,9))) for q_ in (.5,.7,.85)]
# the forest: from the pond up at x=0, a free lane along y=440 (y 310-535), a free path down to the pond at x=-1450; FB = the far bank lies that much further out than in the first version.
# The log lies at x=-960 here, 8.1 m further along the lane than in the real set (log_1_build.py: x=-150, right beside the lily pond): she needs that stretch to get from the pond to it
for x,y,r,h in ((-800,660,40,760),(-700,250,30,700),(-420,680,34,720),(60,700,38,760),(330,640,28,640),(620,690,42,800),(560,235,26,620),(930,300,34,700),(1160,640,40,760),(-1200,640,34,700),(-1130,230,30,680),(-1330,760,44,820),(-1840,700,36,720),(-2150,655,42,760),(-2230,200,34,720),(-1990,60,24,560),(-420,170,24,600),(148,264,22,560),(-900,980,44,820),(-300,1010,40,800),(300,980,44,820),(900,1000,44,820),(-1600,1050,48,860),(-2300,900,44,820),(1470,250,40,760),(-1240,90,22,560),(-1700,840,34,700),(1330,900,44,800),(-2520,420,40,760)): tree(x,y,r,h)
for x,y,r in ((-640,560,48),(-520,272,34),(-800,262,40),(-1110,566,44),(-260,250,34),(260,560,36),(420,330,30),(760,560,44),(1010,350,36),(-1890,520,40),(-2120,330,44),(-1290,560,34),(-1900,110,44),(640,130,60),(850,60,54),(-560,60,46),(-760,40,40),(-1180,62,40),(-2080,-14,38)): bush((x,y,ground(x,y)+r*.5),(r*1.3,r,r*.8),16,s=(r*.4,r*.9))
eye_ax=nrm(HP+A(0,0,90)-EYES); hole=lambda q:np.linalg.norm(np.cross(q-EYES,eye_ax))>44 or (q-EYES)@eye_ax<-30
bush((330,150,82),(160,92,120),190,s=(34,74),keep=hole); W.add((336,142,78),(170,74,130),rgb(16,20,14),R=Z(-22)); GRP[-1]=(*GRP[-1][:2],len(W.V)); HB=GRP[-1][1:]
for _ in range(330): x=rn.uniform(-2600,1500); y=rn.uniform(-30,900); (abs(y-440)>95 or x<-1500) and not(abs(x-PX)<70 and y<330) and tuft(x,y,rn.uniform(24,58))
for _ in range(95):
    x=rn.uniform(-2600,1500); y=float(shore(x))-rn.uniform(25,75)
    if not(-60<x<250) and abs(x-PX)>95: reed(x,y,rn.uniform(110,190))
W.add(RK-A(0,0,22),(120,104,44),rgb(132,130,120),R=Z(20)); W.add(RK+A(-60,-30,-20),(70,60,40),rgb(118,118,110),R=Z(50))
ay=nrm(A(60,390,-6)); LR=frame(ay,A(0,0,1)); LR=np.stack([LR[:,1],LR[:,2],LR[:,0]],1); lp=lambda y:LOG+A(0,0,103)+ay*(y-440)
for y,ln in ((286,215),(608,220)): W.add(lp(y),(80,74,ln),rgb(104,86,66),R=LR,bv=.4); W.add(lp(y)+A(0,0,32),(56,18,ln*.8),rgb(110,138,58),R=LR)
for x,y,s_ in ((LOG[0]-40,196,(120,110,70)),(LOG[0]+38,704,(130,120,64))): W.add((x,y,ground(x,y)+24),s_,rgb(120,120,112),R=Z(30))
for i in range(5): W.add(SW+A(0,0,60+150*i),(88-9*i,88-9*i,160),BK[2]*(.95+.02*i),R=Z(20*i),bv=.35)
W.add(SW+A(-46,34,168),(16,120,15),BK[1],R=Z(50)); [W.add(SW+A(math.cos(q)*62,math.sin(q)*62,10),(70,24,30),BK[2]*.9,R=Z(math.degrees(q))) for q in (0,1.5,2.9,4.2,5.2)]
for k in range(9): q=rn.random()*6.28; W.add(SW+A(math.cos(q)*150,math.sin(q)*150,700+rn.uniform(-70,90)),(190,170,90),GR[rn.integers(4)],R=Z(rn.random()*360))
# the far bank
for x,y,r,h in ((-1180,-2660,30,640),(-1010,-2820,40,760),(-1690,-2760,34,700),(-1900,-2640,26,600),(-1330,-3010,46,820),(-1560,-3120,40,780),(-820,-2700,28,620),(-2130,-2860,44,780),(-1780,-3180,50,840),(-1080,-3200,48,840),(-600,-2900,42,760),(-2420,-2700,34,700),(-400,-3150,50,820),(-2600,-3100,50,820),(-1240,-3440,54,880),(-1660,-3480,54,880),(-900,-3500,54,880),(-2150,-3400,54,880)): tree(x,y+FB,r,h,rn.normal(0,.12))
for x,y,r in ((-1290,-2590,44),(-1660,-2600,54),(-1800,-2520,44),(-1080,-2540,50),(-930,-2560,44),(-2020,-2580,60),(-1560,-2850,60),(-1260,-2820,54)): bush((x,y+FB,ground(x,y+FB)+r*.5),(r*1.3,r,r*.8),18,s=(r*.4,r*.9))
for _ in range(210): x=rn.uniform(-2500,-300); y=rn.uniform(-3000,-2385)+FB; not(abs(x-PX)<75 and y>-2720+FB) and tuft(x,y,rn.uniform(26,62))
for _ in range(60):
    x=rn.uniform(-2500,-300); abs(x-PX)>130 and reed(x,YF+rn.uniform(5,70),rn.uniform(110,190))
keep_=rn; rn=np.random.default_rng(77)
for x,y,r,h in ((1660,620,40,760),(1820,300,34,720),(1980,640,44,800),(1760,960,44,820),(2080,400,30,700)): tree(x,y,r,h)
for _ in range(60): x=rn.uniform(1500,2150); y=rn.uniform(20,800); abs(y-440)>95 and tuft(x,y,rn.uniform(24,58))
rn=keep_; WORLD_=W.make('World',PM_)
WV=np.stack(W.V); dn_=np.repeat(SG[:,2]<0,3); SEG=np.stack([lerp(WV[:,dn_].mean(1),WV[:,~dn_].mean(1),q) for q in np.linspace(0,1,9)],1); THK=np.array([np.sort(np.ptp(v,axis=0))[1]*.45 for v in W.V])
CUT={}                                                        # shot id -> 'tree bush' if those may be taken away as well
def clear(L_):
    """L_ = [(shot id, views)...]: take reeds, grass (and trees or bushes, see CUT) out of the line between camera and subject; the same for all shots that look the same way"""
    V=WV.copy()
    for (sid,views),(kind,a_,b_) in ((p,q) for p in L_ for q in GRP):
        if kind not in ('soft','reed',*CUT.get(sid,'').split()) or b_<=a_: continue
        b_t=a_+4 if kind=='tree' else b_
        q=SEG[a_:b_t].reshape(-1,3); th=np.repeat(THK[a_:b_t],9)
        for c,t_ in views:
            D=np.linalg.norm(t_-c); d=(t_-c)/D; s_=(q-c)@d; lat=np.linalg.norm(q-c-s_[:,None]*d,axis=1)
            if ((s_>-10)&(s_<.93*D)&(lat<10+.17*np.maximum(s_,0)+th)).any() or (np.linalg.norm(q-c,axis=1)<55+th).any(): V[a_:b_]=-5000; break
    global NOW; NOW=V; setworld(V)
def setworld(V): WORLD_.data.vertices.foreach_set('co',V.astype(np.float32).ravel()); WORLD_.data.update()
NOW=WV
def hiding_bush(t,shake=0.,burst=-1.):
    """the bush the tiger hides in: shake = cm of trembling, burst = seconds since the tiger broke through (the leaves on its way fly off)"""
    V=NOW.copy(); a_,b_=HB; Q=V[a_:b_]; c=Q.mean(1); n=len(Q); r=np.random.default_rng(12); ph=r.random((n,3))*6.28; off=np.sin(t*A(31,37,43)+ph)*shake*A(1,1,.6); ang=np.zeros((n,3))
    if burst>=0:
        m=A(330,150,100); q=c-m; ax=BACK; side=q-(q@ax)[:,None]*ax; d=np.linalg.norm(side,axis=1); go=d<r.uniform(80,135,n); u_=side/np.maximum(d,8)[:,None]; vel=u_*r.uniform(140,430,(n,1))+ax*r.uniform(60,460,(n,1))+A(0,0,1)*r.uniform(60,330,(n,1)); z0=c[:,2]-8; tl=(vel[:,2]+np.sqrt(vel[:,2]**2+1960*np.maximum(z0,0)))/980; tt=np.minimum(burst,tl)[:,None]; w=vel*tt-A(0,0,490)*tt**2; w[:,2]=np.maximum(w[:,2],-z0); push=u_*34*(1-math.exp(-7*burst))
        off=np.where(go[:,None],w,off+push); ang=r.normal(0,330,(n,3))*tt*go[:,None]
    R=np.array([Z(x[2])@Y(x[1])@X(x[0]) for x in ang]); sz=1-.62*(go*ss(.9,2,burst) if burst>=0 else 0)*np.ones(n); Q=np.einsum('nij,nkj->nki',R,Q-c[:,None])*sz[:,None,None]+(c+off)[:,None]
    if burst>=0: Q[-1]=-5000                                  # the dark inside
    V[a_:b_]=Q; setworld(V)
mid=Boxes()
for k,y in enumerate((420,462)): mid.add(lp(y),(80-3*k,74,58),rgb(104,86,66)*(1-.06*k),R=LR,bv=.4)
LOGMID=mid.make('LogMid',PM_)
def field(x0,x1,y0,y1,n,fixed,clear,rad=(18,40),keep=(),more=(),no=()):
    """fixed pads, then the ones from more that find room, then chance; keep = places without a pad, no = pads of the other field"""
    P=[(*p[:2],r) for p,r in (*keep,*fixed)]; free=lambda x,y,r:max(ground(x,y+r),ground(x,y-r))<-6 and all(math.hypot(x-a,y-b)>r+c+5 for a,b,c in (*P,*no)); [P.append((x,y,r)) for x,y,r in more if free(x,y,r)]
    for _ in range(n*30):
        x,y,r=rn.uniform(x0,x1),rn.uniform(y0,y1),rn.uniform(*rad)
        if free(x,y,r) and clear(x,y,r): P.append((x,y,r))
        if len(P)>=n: break
    return P[len(keep):]
RUNP=[A(PX+(12 if i%2 else -12),-92-120*i,1.5) for i in range(27)]; LD=A(PX+82,G6[1]+12,0)      # LD = where the lily comes down in clip 7
PAINT=[(PX+x,G6[1]+y,r) for x,y,r in ((-112,44,29),(118,82,27),(-30,96,25),(48,112,30),(-150,-14,25),(140,-8,24),(70,-42,20),(-78,-46,21),(-128,150,33),(128,172,34),(62,196,27),(-60,206,31),(-196,84,27),(196,60,28),(-178,232,35),(178,262,36),(-86,290,34),(80,300,36),(236,150,30),(-250,170,30),(-262,20,24),(250,-6,24),(-215,330,38),(150,372,38),(-120,392,36),(250,330,34))]
PNEAR=field(-900,900,-900,-85,130,[(STEP[0],27),(STEP[1],31),(STEP[2],33),(STEP[3],30),(HP,32),((250,-112),34),((-20,-170),34),((-10,-72),30)],lambda x,y,r:y<shore(x)-70,keep=[(RK,75),(HL,24)])
PADS=Pads(PNEAR+field(-2300,-600,YF+70,-90,300,[(p,37) for p in RUNP]+[((PX-58,-2215+FB),32)],lambda x,y,r:math.hypot(x-PX,y-G6[1])>70+r and not(abs(x-PX)<75 and y>G6[1]+185),keep=[(LD,20)],more=PAINT,no=PNEAR),PM_)
g=Girl(PM_); T=Tiger(PM_); fx=Cubes(PM_); ring=Rings(PM_)
class Small:
    def __init__(s,name,B): s.V=np.concatenate(B.V); q,t=boxfaces(len(B.V)); s.d=Dyn(name,s.V,q,t,np.concatenate(B.C),np.concatenate(B.G),PM_)
    def put(s,p,yaw=0,k=1.,V=None): s.d.set((s.V if V is None else V)*k@Z(yaw).T+A(*p))
b=Boxes(); FG,FY=rgb(112,158,58),rgb(214,206,120); b.add((0,0,4),(9,12,6),FG,tp=(.8,.8)); b.add((0,-5,3),(8,5,4),FY); [b.add((q*3,-4,8),(3.2,3.2,3.4),FG).add((q*3.3,-5.2,8.2),(2.2,1.6,2.2),BLK) for q in (1,-1)]; [b.add((q*6,3,2.4),(4,9,3.4),FG*.85).add((q*5,-5,1),(3,5,1.6),FG*.9) for q in (1,-1)]; FROG=Small('Frog',b)
b=Boxes(); [b.add((q*11,0,0),(9,2.4,6.4),AMB,1.5) for q in (1,-1)]; [b.add((q*11,-1.1,0),(2.4,2,6.4),BLK) for q in (1,-1)]; EY=Small('Eyes',b)
pl=bpy.data.lights.new('LilyGlow','POINT'); pl.color=(1,.62,.66); pl.shadow_soft_size=6; pl.specular_factor=0; PL=bpy.data.objects.new('LilyGlow',pl); sc.collection.objects.link(PL)
def eyes(p,yaw,o=1.): V=EY.V.copy(); V[:,2]*=max(o,.03); EY.put(p,yaw,V=V) if o>.02 else None
def bloom(k=1.6,z=13): g.put_lily((HL[0],HL[1],z),Z(20),k); PL.location=(HL[0],HL[1],z+16); pl.energy=7e4
WET=rgb(206,222,222); MUD=rgb(92,70,50); LEAF=rgb(104,136,60)
def splash(t,c,k=1.,seed=1,dirn=(0,0,0)):
    fx.burst(t,(*c[:2],2),int(34*k),330*k**.5,7*k**.35,WET,seed,1.25,spread=.55,dirn=dirn,life=1.6); ring.drop(t,c,3,.16,v=120*k**.4,life=1.5,w=8)
S1=dict(fogdist=3000,col=(214,228,208),sun=3.4); S3=dict(fogdist=2400,col=(200,220,196),sun=3.0,az=-60,el=44); S5=dict(fogdist=2800,col=(212,226,216),sun=3.4,az=-70,el=40); S6=dict(fogdist=1500,col=(202,218,212),sun=2.1,az=-130,el=52)
YB=face_to(BACK); at=lambda p,yaw,l:A(*p)+Z(yaw)@A(*l)       # her own space -> world
EXT=int(np.argmax([T.act['Run'][1][f][T.f('L Foot'),1]+T.act['Run'][1][f][T.f('R Foot'),1]-T.act['Run'][1][f][T.f('L Hand'),1]-T.act['Run'][1][f][T.f('R Hand'),1] for f in range(12)])); GAT=int(np.argmin([T.act['Run'][1][f][T.f('L Foot'),1]+T.act['Run'][1][f][T.f('R Foot'),1]-T.act['Run'][1][f][T.f('L Hand'),1]-T.act['Run'][1][f][T.f('R Hand'),1] for f in range(12)]))
F0=min(range(16),key=lambda f:(lambda p:abs(p[g.i['LeftFoot'],1]-p[0,1])+2*p[g.i['LeftFoot'],2])(g.fk(g.move('FastRun',f))[1])); print('tiger stretched at',EXT,'gathered',GAT,'her left foot down at',F0)
run=lambda d:g.move('FastRun',F0+d/15.)
trun=lambda d:T.move('Run',d/380*12)
def gz(p): return A(p[0],p[1],ground(p[0],p[1]))
STANCE=dict(hip=(0,2,-7),lean=8,lf=(13,-20,0),rf=(-13,16,0),rfr=-8,lh=(4,-25,121),rh=(-20,-17,86),lp=(.8,.2,-.6),rp=(-.8,.5,-.3)); SPD=nrm(A(.52,-.17,.86))
def held(pos,yaw,P=None,rh=None): c=A(*(rh if rh is not None else STANCE['rh']))+A(0,-3,0); return at(pos,yaw,c-SPD*46),at(pos,yaw,c+SPD*109)
CR_=g.pose(hip=(0,3,-17),lean=26,lh=(27,20,76),rh=(-27,20,76)); AIR=g.pose(hip=(0,0,5),lean=8,lf=(8,-26,22),rf=(-8,24,20),rfr=30,lh=(40,-8,122),rh=(-40,-4,118)); ST=g.pose(lean=2)
def hops(t,P,T_,h=34):
    k=min(int(t/T_),len(P)-1); u=t/T_-k
    if k>=len(P)-1: return P[-1],g.seq(t-(len(P)-1)*T_,[(0,CR_),(.45,ST)]),k,0
    gd=.24; v=np.clip((u-gd)/(1-gd),0,1); p=lerp(P[k],P[k+1],v); p[2]+=4*h*v*(1-v); return p,g.seq(u,[(0,CR_),(gd,g.mix(CR_,AIR,.3)),(.6,AIR),(1,CR_)]),k,u
# ================= shots =================
def s11(t,u):
    mood(**S1); y=face_to(HL-RK); d=nrm(HL-RK); sd=A(d[1],-d[0],0); g.draw(g.pose(lean=4,rh=(-9,-17,139),rp=(-1,.2,-.4),head=(0,-2+2*math.sin(t),0)),RK,y,spear='back',lily=None); bloom(1.9,15); cam(RK-d*(430-70*u)+sd*105+A(0,0,132),lerp(RK,HL,.62)+A(0,0,52),36)
def s12(t,u):
    mood(**S1); d=nrm((STEP[0]-RK)*[1,1,0]); y=face_to(d); R=RK+d*34; f=keys(t,[(0,(-9,0,0)),(.45,(-6,-34,20)),(.8,(-4,-56,-9)),(1.5,(-4,-56,-33)),(1.95,(-6,-30,14)),(2.3,(-9,0,0))]); w=float(keys(t,[(0,0),(.8,.6),(1.4,1),(1.9,0)])); g.draw(g.pose(hip=(-3*w,-17*w,-12*w),lean=14*w,rf=f,rfr=8*w,head=(0,26,0),lh=(34,4,92),rh=(-36,2,94)),R,y,lily=None); dz=float(keys(t,[(.75,0),(1.5,-25),(1.95,-15),(2.3,2),(2.5,0)])); PADS.press(STEP[0],dz,(4*w,-6*w)); bloom()
    ring.drop(t-.85,STEP[0],4,.25,r0=26,v=60); fx.burst(t-.85,(*STEP[0][:2],1),14,130,3.5,WET,3,life=.9); fx.burst(t-1.7,(*STEP[0][:2],4),12,110,3,WET,4,life=.8); sd=A(d[1],-d[0],0); cam(STEP[0]+sd*205-d*20+A(0,0,46),STEP[0]-d*22+A(0,0,16),40)
def s13(t,u):
    mood(**S1); y=face_to(HL-RK); d=nrm(HL-RK); h=keys(t,[(.3,(0,26,0)),(.65,(0,-3,0))]); g.draw(g.pose(lean=5,head=h),RK+d*30,y,lily=None,face=dict(brow=(-.4,4+10*ss(.5,.9,t)),mouth='flat' if t<.8 else 'smile',look=(0,-.8 if t<.4 else .2),eye=1 if not .42<t<.5 else .1)); bloom(); cam(RK+d*(140-10*u)+A(d[1],-d[0],0)*42+A(0,0,140),RK+d*28+A(0,0,130),50)
def pick(t): return g.pose(hip=(0,2,-40+20*ss(.85,1.6,t)),lean=54-28*ss(.8,1.6,t),rf=(-12,-14,0),lf=(11,16,2),lfr=25,lh=keys(t,[(0,(19,-22,62)),(.55,(4,-43,13)),(.8,(4,-43,13)),(1.55,(17,-33,80))]),lp=(1,.3,.2),rh=(-20,-10,40),head=(0,4-14*ss(.9,1.5,t),0))
RP=A(116,-212,2)                                             # where she stands to pick it
def s14(t,u):
    mood(**S1); P=[RK+A(30,18,0)]+[p.copy() for p in STEP]+[RP.copy()]; H=.44; p,Q,k,v=hops(t,P,H); q=P[min(k+1,5)]-P[min(k,4)]; y1=face_to(P[5]-P[4]); Q=g.mix(Q,pick(0),.6*ss(2.7,3.25,t)); g.draw(Q,p,face_to(q) if k<5 else lerp(y1,y1+(face_to(HL-RP)-y1)%360,ss(.05,.5,t-5*H)),lily=None,hair=20+16*math.sin(v*6.3),face=dict(mouth='open' if k<5 else 'smile'))
    for i,s_ in enumerate(STEP+[HP]): tl=t-H*(i+1); PADS.press(s_,float(np.interp(tl,[0,.08,.16,.5,1.1,1.8],[0,-6,-4,-13,-9,-3]))*(1 if i<4 else .4),(5*math.exp(-3*max(tl,0))*math.sin(9*tl)*(tl>0),0)); ring.drop(tl,s_,2,.2,r0=30,v=80); fx.burst(tl,(*s_[:2],2),14,190,4,WET,20+i,life=.8)
    bloom(); m=lerp(P[0],P[-1],ss(-.2,2.6,t)); d=nrm(P[-1]-P[0]); cam(m+A(d[1],-d[0],0)*470-d*60+A(0,0,92-m[2]),m+d*30+A(0,0,88-m[2]),30)
def s15(t,u):
    mood(**S1); R=RP; y=face_to(HL-R); g.draw(pick(t),R,y,lily=None,hair=4,face=dict(mouth='smile',eye=1.2)); h=g.p['LeftHand']; k=ss(.6,.8,t); g.put_lily(lerp((HL[0],HL[1],15),h+A(-7,-5,11),k),Z(20)@X(12*k),1.6-.45*k); PL.location=lerp(HL,h,k)+A(-20,-30,34); pl.energy=2.5e4; ring.drop(t-.75,HL,3,.2); fx.burst(t-.78,(*HL[:2],6),10,120,2.6,WET,9,life=.8); cam((-30,-430,62+14*u),(92,-222,46+20*u),40)
def s16(t,u):
    mood(**S1); l=keys(t,[(0,(19,-25,97)),(.75,(19,-9,139)),(1.05,(19,-9,139)),(1.5,(22,-1,85))]); w=ss(1.1,1.6,t); g.draw(g.pose(lean=-3*w,lh=l,lp=(1,.3,-.2),rh=lerp((-23,1,74),(-22,-1,85),ss(1.1,1.5,t)),rp=(-1,.2,-.1),head=(-8+8*w,-4*w,5*math.sin(t*3)*w),hip=(2.5*w,0,-1)),HP,YB,lily=t>.75,face=dict(mouth='smile' if t<1.2 else 'grin',eye=1-.65*w,brow=(1.2*w,-4*w)));
    if t<=.75: g.put_lily(g.p['LeftHand']+A(-3,-6,10),Z(YB)@X(40),1.1)
    cam(HP+BACK*(265-25*u)+A(0,0,116),HP+A(0,0,98),44)
def s21(t,u):
    mood(fogdist=2200,col=(196,214,190),sun=3.0); g.draw(g.pose(lean=16,head=(12*math.sin(t*1.7),16,8*math.sin(t*1.3)),lh=(20,-8,138),lp=(1,.3,-.2),rh=(-23,1,83),rp=(-1,.2,0)),HP,YB+62+14*math.sin(t*1.2),face=dict(mouth='smile')); d=nrm(HP-EYES); s_=A(-d[1],d[0],0); c=EYES+eye_ax*(38+16*u)+A(0,0,3*math.sin(t*2.4)); cam(c,HP+A(0,0,88),38); r=np.random.default_rng(4)
    for k in range(24): q=r.random()*6.28; fx.add(c+eye_ax*r.uniform(62,84)+(s_*math.cos(q)*1.55+A(0,0,1)*math.sin(q))*r.uniform(26,36)+A(0,0,1)*math.sin(t*1.5+k)*.6,A(*r.uniform(5,17,3)),rgb(20,28,16),r.random(3)*360)
def s22(t,u):
    mood(**S1); F=A(250,-112,3); g.draw(g.pose(lean=14,head=(0,14,0)),HP,YB); j=np.clip((t-1.15)/.42,0,1); p=F+A(-62,-10,0)*j+A(0,0,80*j*(1-j)-8*j); V=FROG.V.copy(); V[:,2]+=.7*(math.sin(t*14)>0)*(V[:,2]<5)*(V[:,1]<-3)*(t<.75); j<1 and FROG.put(p,-95+(25*ss(.7,.85,t)),2.0,V=V); ring.drop(t-1.57,F+A(-62,-10,0),3,.14); fx.burst(t-1.57,(*(F+A(-62,-10,0))[:2],2),16,200,4,WET,5,life=.8); PADS.press(F,-3*math.exp(-4*max(t-1.15,0))*(t>1.15)); cam((150,-205,27),(222,-116,15),42)
def s23(t,u):
    mood(**S1); h=float(keys(t,[(.35,0),(.75,1),(1.25,1),(1.6,0)])); g.draw(g.pose(tw=-34*h,head=(-66*h,3,0),lh=(20,-8,86),rh=(-22,-1,85),rp=(-1,.2,0)),HP,YB,face=dict(mouth='smile' if t<.3 else 'flat',eye=1+.2*h,brow=(1.2*h,-5*h),look=(-1.*h,0))); eyes(EYES+eye_ax*42,YB+12,ss(1.5,1.62,t)); sl_=A(BACK[1],-BACK[0],0); cam(HP+BACK*320+sl_*95+A(0,0,122),HP+sl_*24+A(0,0,112),50)
def s24(t,u):
    mood(fogdist=9000,col=(60,74,56),sun=.7,amb=.5); o=float(np.interp(t,[0,.55,.62,.7,1.5],[1,1,.05,1,.55])); eyes(EYES+eye_ax*20-A(0,0,9*ss(.8,1.5,t)),YB,o); cam(EYES+eye_ax*(230-50*u)+A(0,0,6),EYES+A(0,0,-4),50)
def s31(t,u):
    mood(**S1); w=ss(.7,1.,t); fz=ss(1.4,1.6,t); sl_=A(BACK[1],-BACK[0],0); hiding_bush(t*.85,11*w); eyes(EYES+eye_ax*42,YB+14,.55)
    g.draw(g.pose(lean=4,hip=(2*math.sin(t*3)*(1-fz),0,0),head=(-10*(1-fz),4,(9*math.sin(t*3)+4)*(1-fz)),lh=(20,-8,138),lp=(1,.3,-.2),rh=(-23,1,83),rp=(-1,.2,0)),HP,YB,face=dict(mouth='smile' if t<1.45 else 'flat',eye=.8 if t<1.45 else 1.45,brow=(0,0) if t<1.45 else (1.,-6)))
    r=np.random.default_rng(6)
    for k in range(26):
        tk=.7+r.random()*1.; q=A(300,85,0)+BACK*r.uniform(10,150)-sl_*r.uniform(-130,110); z=r.uniform(120,190)-120*(t-tk)-50*(t-tk)**2; t>tk and z>1 and fx.add((q[0]+9*math.sin(t*6+k),q[1],z),A(11,8,2.5),LEAF*r.uniform(.9,1.4),(40*math.sin(t*5+k),k*40,t*200+k*50))
    [ring.drop(t-1.-.18*k,HP-BACK*(190-45*k)+sl_*(60-14*k),2,.16,r0=8,v=95,w=4) for k in range(4)]
    cam(HP+BACK*(345-20*u)+sl_*122+A(0,0,44),HP+sl_*50+A(0,0,84),32)
def s32(t,u):
    mood(**S1); hiding_bush(t,5); g.draw(g.pose(lean=10,head=(0,6-8*ss(0,.3,t),0),lh=(20,-10,120),rh=(-18,-14,104)),HP,YB,hair=5,face=dict(mouth='open',eye=1.5,brow=(2.4,-10),look=(0 if t<.4 else 1.3,0))); cam(HP+BACK*(128-14*u)+A(0,0,131),HP+BACK*6+A(0,0,128),50,.25,t)
HOP=A(-20,-170,2)                                           # the pad she jumps to; from here route() leads into the forest
def s33(t,u):
    """the bush trembles, then the tiger comes through it: slow while it breaks out, then full speed"""
    mood(**S1); x=t-.55; q_=0 if x<0 else .42*x if x<.55 else .231+(x-.55); v=min(q_/1.12,1); hiding_bush(t,8*ss(0,.3,t),q_-.095 if q_>.095 else -1)
    p=lerp(A(330,150,-4)-BACK*175,A(HP[0]-10,HP[1]-10,10),v); p[2]+=4*98*v*(1-v)
    if x>-.05: q=T.mix(T.body(T.move('Walk',0),dz=-38),T.mix(T.move('Run',GAT),T.move('Run',EXT),ss(.1,.4,v)),ss(0,.14,v)); T.draw(T.look(q,0,4,36*ss(.08,.3,v)),p,YB,pitch=(22-48*v)*ss(0,.12,v))
    else: eyes(EYES+eye_ax*42,YB,1)
    fx.burst(q_-.1,A(318,125,105),120,600,10,LEAF,2,.8,spread=1.,dirn=BACK*380,life=2)
    e=np.clip((t-1.12)/.72,0,1); G=lerp(HP,HOP,e); G[2]+=4*44*e*(1-e); hd=ss(.12,.4,t)*(1-ss(1.,1.2,t))
    g.draw(g.seq(t,[(0,g.pose(lean=6,lh=(26,-10,104),rh=(-24,-12,98))),(.3,g.pose(lean=2,tw=34,head=(70,0,0),lh=(28,-10,100),rh=(-26,-12,96))),(.8,g.pose(lean=2,tw=34,head=(74,0,0),lh=(28,-10,100),rh=(-26,-12,96))),(1.02,g.pose(hip=(0,0,-8),lean=-8,lh=(38,-20,122),rh=(-38,-20,122),tw=20,head=(30,0,0))),(1.16,CR_),(1.4,AIR)]),G,YB-75*ss(1.,1.22,t),hair=10+22*ss(.9,1.2,t),face=dict(mouth='open',eye=1.6,brow=(2,-10)))
    cam((196-150*ss(1.05,1.9,t),-556,74),lerp((208,20,98),(22,-200,100),ss(1.05,1.8,t)),28,1.6*ss(.7,.9,t),t)
def route(P,n=5):
    """a rounded way through the points: d cm along it -> x,y,heading; straight on before and after"""
    P=np.array(P,float)
    for _ in range(n): Q=np.empty((2*len(P),2)); Q[0],Q[-1]=P[0],P[-1]; Q[1:-1:2]=.75*P[:-1]+.25*P[1:]; Q[2:-1:2]=.25*P[:-1]+.75*P[1:]; P=Q
    P=P[np.r_[True,np.linalg.norm(np.diff(P,axis=0),axis=1)>1e-6]]; s_=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]
    def f(d):
        e=np.clip(d,0,s_[-1]); a=lambda q:np.array([np.interp(q,s_,P[:,0]),np.interp(q,s_,P[:,1])]); h=nrm(a(min(e+12,s_[-1]))-a(max(e-12,0))); p=a(e)+h*(d-e); return p[0],p[1],face_to((h[0],h[1]))
    f.len=s_[-1]; return f
WAY=route([HOP[:2],(-10,-72),(0,40),(0,240),(-45,385),(-180,440),(-420,440),(-2100,440)]); DX=lambda x:WAY.len-(x+2100)      # DX: how far along the way a place in the lane is
def on(d): x,y,h=WAY(d); return A(x,y,max(ground(x,y),1.5)),h
def steps(d,t,v):
    for i,(q,a_) in enumerate(((HOP,0),((-10,-72),98))): tl=(d-a_)/v; PADS.press(q,float(np.interp(tl,[0,.07,.3,.9],[0,-7,-10,-3]))*(tl>0),(0,0)); ring.drop(tl,q,2,.18,r0=28,v=95); fx.burst(tl,(*q[:2],2),10,210,4,WET,110+i,life=.7)
def s34(t,u):
    """it comes down where she stood, still flying away from the bush, and has to turn round in the water"""
    mood(**S1); v=np.clip(t/.26,0,1); q=lerp(A(131,-167),A(66,-272),v); tn=ss(.4,1.05,t); e=max(t-1.05,0); up=ss(.75,1.15,t); yw=YB-(YB-188)*tn; z=lerp(48,-80,v**1.5)+35*ss(.5,1.,t); p=A(q[0]-60*e,q[1]+150*e**1.5,z+26*ss(1.15,1.5,t))
    P=T.mix(T.move('Run',EXT),T.body(T.move('Walk',0),dz=-20),ss(.1,.35,t)); P=T.mix(P,T.move('Run',EXT),up*.8); T.draw(T.look(P,-24*math.sin(math.pi*tn),4-10*up,20+22*up),p,yw,pitch=-20*(1-ss(.2,.5,t))+15*ss(1.05,1.4,t),roll=9*math.sin(math.pi*tn))
    splash(t-.2,(66,-272),4.5,3); fx.burst(t-.26,(66,-272,0),70,560,11,WET,7,1.6,spread=.5,life=1.7); [splash(t-.5-.14*k,q[:2]+A(60*math.cos(2.2*k),60*math.sin(2.2*k)),1.3,8+k) for k in range(4)]; fx.burst(t-1.12,(*p[:2],16),44,380,8,WET,9,1.2,dirn=(0,200,0),life=1.); PADS.press(HP,-60*ss(.05,.25,t),(24*ss(.05,.3,t),0))
    d=t*450; p,h=on(d); g.draw(run(d),p,h,hair=50,face=dict(mouth='open',eye=1.5,brow=(2,-10))); steps(d,t,450); cam((-165,520,70),lerp((38,-200,70),(24,-150,72),u),30,.9*ss(.2,.3,t)*math.exp(-2*max(t-.3,0)),t)
def tr(x,off=0): p,h=on(DX(x)); return A(p[0],p[1]+off,p[2]),h
def s41(t,u):
    """out of the pond, round the corner and into the lane"""
    mood(**S3); d=370+t*400; p,h=on(d); lb=float(keys(t,[(.55,0),(.85,1),(1.2,1),(1.5,0)])); P=g.add(run(d),Neck=Z(30*lb),Head=Z(48*lb),Spine1=Z(18*lb)); g.draw(P,p,h,tilt=Y(-7*ss(.5,.1,t)),hair=48,face=dict(mouth='open',eye=1.4,brow=(1.5,-8),look=(1*lb,0))); e=d-(560-100*u); q,hq=on(e); q[2]=max(ground(q[0],q[1])+9,-30); T.draw(T.look(trun(e),0,0,16),q+A(0,12,0),hq)
    for k in range(7): a=-70+150*k; b_,_=on(a); fx.burst((e-a)/500,(b_[0],b_[1],max(b_[2],3)),9,200,7,WET if b_[1]<10 else MUD,k,life=.8)
    c,_=on(d+330-95*ss(.9,2.,t)); cam((c[0]+30*(1-ss(0,.7,t)),lerp(c[1]+20,c[1]-112,ss(.1,1.1,t)),70+4*math.sin(t*13)),lerp(p+A(120,-190,70),p+A(130,-10,84),ss(.25,1.5,t)),27,.5,t)
def s42(t,u):
    mood(**S3); lx=LOG[0]; x=lx+float(np.interp(t,[0,.3,.52,.95,1.22,1.6],[262,125,42,-108,-165,-325])); p,_=tr(x); p[2]+=12*ss(.98,1.1,t)*(1-ss(1.2,1.4,t)); sl=g.pose(hip=(0,14,-66),hr=X(-74),lean=9,lf=(8,-58,10),rf=(-7,-40,24),lfr=-20,rfr=-30,lh=(34,30,38),rh=(-30,34,32),head=(0,42,0)); up=g.pose(hip=(0,0,-32),lean=34,lf=(10,-24,0),rf=(-10,22,2),rfr=25,lh=(26,-26,52),rh=(-24,18,60)); r1,r2=run(lx+230-x),run(lx-165-x); P=g.seq(t,[(.2,r1),(.46,sl),(1.,sl),(1.24,up),(1.42,r2)]) if .2<t<1.42 else (r1 if t<1 else r2); g.draw(P,p,-90,hair=10 if .3<t<1.1 else 46,face=dict(mouth='open',eye=1.3))
    for k in range(9): fx.burst(t-.34-.075*k,(lx+118-26*k,440,8),7,170,7,MUD if k%2 else LEAF,40+k,life=.7,dirn=(-90,0,0))
    e=DX(lx+200)-470*(1.6-t); q,hq=on(e); q[2]+=9; T.draw(T.look(trun(e),0,0,14),q,hq); cam((lx-350,352,36),(lx+(x-lx)*.18,440,52),32,.4,t)
def smash(t):
    """the middle of the log, t = seconds since the tiger hit it (large t = as it lies there afterwards)"""
    LOGMID.hide_render=t>0
    if t<=0: return
    r=np.random.default_rng(3); n=54; v=np.stack([-r.uniform(120,430,n),r.normal(0,105,n),r.uniform(60,400,n)],1); s0=LOG+A(0,0,100)+np.stack([r.normal(0,22,n),r.uniform(-60,60,n),r.normal(0,24,n)],1); tl=(v[:,2]+np.sqrt(v[:,2]**2+1960*(s0[:,2]-14)))/980; tt=np.minimum(t,tl)[:,None]; p=s0+v*tt-A(0,0,490)*tt**2+v*[.25,.25,0]*(1-np.exp(-4*np.maximum(t-tl,0)))[:,None]; sz=np.stack([r.uniform(6,20,n),r.uniform(30,88,n),r.uniform(6,18,n)],1); a0,a1=r.random((n,3))*[60,60,360],r.normal(0,260,(n,3)); fl=ss(-.12,0,t-tl)[:,None]*[1,1,0]; fx.add(p,sz,np.array([rgb(176,134,88),rgb(104,86,66)])[r.integers(2,size=n)],(a0+a1*tt)*(1-fl)); fx.burst(t,LOG+A(-10,0,100),70,420,8,rgb(190,150,102),5,1.,dirn=(-260,0,0),life=1.6)
def s43(t,u):
    """full speed up to the hit, then slow motion"""
    mood(**S3); th=.5; q=(t if t<th else th+(t-th)*.35)-th; x=LOG[0]+123-q*760; p,_=tr(x); a=ss(-.2,0,q)*(1-ss(.3,.5,q)); P=T.mix(trun(LOG[0]-x),T.move('Run',EXT),a); p[2]+=9+20*a; smash(q); T.draw(T.look(P,0,-10*a,34*a+8),p,-90,pitch=5*a); cam((-1385-30*u,262,62),(LOG[0]-20-150*ss(.5,1.7,t),440,92+12*ss(.5,1.7,t)),27,2.6*ss(th-.02,th,t)*math.exp(-3*max(t-th,0)),t)
SR=92.; S0,S1_=80.,202.; wh=lambda d,r=SR:SW+A(math.cos(math.radians(d))*r,math.sin(math.radians(d))*r,0); OUTW=route([wh(S1_)[:2],(-1622,120),(-1520,70),(PX-4,20),(PX,-12)])      # round the swing tree, then down to the water
def swing(t):
    """her way round the tree, t = seconds since she grabs it, 1 s for the swing"""
    if t<0: x=SW[0]+16-t*450; p=A(x,SW[1]+SR+60*ss(0,.6,-t),0); g_=run((-t)*-450+960); return g_,p,-90+8*ss(0,.3,-t),I3
    if t<1: th=S0+(S1_-S0)*t; w=math.sin(t*math.pi)**.6; P=g.pose(hip=(0,0,0),lf=(4,20,26),rf=(-20,-14,16),lh=(24,-10,146),rh=(17,-22,152),head=(-8,0,0),lean=-4); return g.mix(run(960),P,ss(0,.18,t)*(1-ss(.86,1,t))),wh(th,SR+30*w)+A(0,0,10*math.sin(t*math.pi)),th-180,Y(21*w)
    d=min((t-1)*450,OUTW.len); x,y,h=OUTW(d); return run(d),A(x,y,0),h,I3
def swinger(t,**k): P,p,h,tl=swing(t); p[2]+=ground(p[0],p[1]); g.draw(P,p,h,tilt=tl,hair=46,**k)
def skid(q):
    """the tiger, q = seconds since it brakes beside the tree: slides on 420 cm, comes round, goes after her"""
    sx=lambda q:-1590-(720*q if q<0 else 420*(1-math.exp(-1.6*min(q,1.5)))/(1-math.exp(-2.4))); b=ss(-.08,.2,q); go=ss(1.5,1.8,q); x=sx(q); w=360*max(q-1.6,0)**1.4; p=gz((x+.79*w,434-10*b-.61*w)); p[2]+=9*(1-b*(1-go)); br=T.body(T.move('Walk',0),dz=-32,pitch=-9,feet={0:(10,-42,0),1:(-10,-34,0),2:(14,-30,0),3:(-14,-18,0)})
    P=T.mix(T.mix(trun(-1190-x),br,b),T.move('Run',(q-1.5)*24),go); T.draw(T.look(P,24*b*(1-go),0,20+6*b),p,-90+142*ss(.45,1.6,q),roll=-7*b*(1-go))
    for k in range(16): tk=.03+.07*k; fx.burst(q-tk,(sx(tk)-60,424-20*math.sin(k),10),11,300*(1-k/19),10,MUD,60+k,1.,dirn=(-260*(1-k/16),-40,0),life=.9)
    if q>0:
        for a in (-34,-24,-14,14,24,34): ln=-1610-x; ln>4 and fx.add(A(-1630-ln/2,424+a,ground(-1630-ln/2,424)+2.),(ln,4.5,3),rgb(52,38,28))
def s44(t,u):
    """seen from the end of the lane: she swings round the tree out of its way, it shoots past"""
    mood(**S3); swinger(t-.6,face=dict(mouth='open' if t<1.5 else 'grin',eye=1.3)); skid(t-.875); fx.burst(t-.6,(SW[0]-20,SW[1]+50,150),24,160,9,LEAF,3,.4,life=1.6); cam((-1985,330,118),lerp((-1520,322,100),(-1590,262,92),ss(.3,1.4,t)),31,1.2*ss(.8,1.2,t),t)
def s45(t,u):
    mood(**S3); q=t+.65; skid(q); t<.9 and swinger(q+.275,face=dict(mouth='open',eye=1.3)); cam((-2240+20*u,60,66),(lerp(-1690,-1850,ss(.0,.7,t))+90*ss(1.2,2.,t),lerp(400,370,ss(1.2,2.,t)),74),29,1.2*(1-ss(.5,1.,t)),t)
S4=dict(fogdist=2600,col=(206,223,206),sun=3.2,az=-65,el=42); BK_=dict(hip=(0,2,-8),lean=10,lh=(26,-10,72),rh=(-26,-10,72))       # BK_ = how she stands at the water
def prowl(e): return T.look(T.body(T.move('Walk',e/115*40),dz=-24,pitch=-5),0,4,12)
def s46(t,u):
    """from behind the tree to the water; it comes running from its skid, sees that she is stuck and walks"""
    mood(**S4); v=np.clip(t/.85,0,1); d=60+(OUTW.len-60)*(1-(1-v)**1.7); x,y,h=OUTW(d); p=gz((x,y)); h=lerp(h,0,ss(.6,.85,t)); stp=g.pose(hip=(0,12,-14),lean=-12,lf=(11,-26,0),rf=(-10,-8,0),lfr=-14,lh=(46,-20,118),rh=(-48,-10,104),head=(0,8,0)); lk=g.pose(**{**BK_,'lf':(11,-8,0),'rf':(-11,8,0),'head':(float(keys(t,[(1.2,0),(1.4,30),(1.55,30),(1.85,-80)])),4,0),'tw':float(keys(t,[(1.55,0),(1.85,-40)]))}); r_=run(d); P=g.seq(t,[(.62,r_),(.85,stp),(1.05,stp),(1.3,lk)]) if t>.62 else r_; g.draw(P,p,h,hair=44*(1-ss(.7,1.,t))+6,face=dict(mouth='open',eye=1.5,brow=(2,-10),look=(-1.*ss(1.7,1.8,t),-.8 if t<1.2 else 0)))
    for k in range(5): fx.burst(t-.64-.05*k,(PX+6*k-12,-14,1),7,150,6,MUD,k,dirn=(0,-150,0),life=.8)
    b=1.5-t; e=302-130*b-(b>0)*270*(b*b/.8 if b<.4 else b-.2); T.draw(T.mix(T.look(trun(e),0,0,14),prowl(e),ss(1.1,1.5,t)),gz((-2010+.79*e,424-.61*e)),52); cam((PX+90,-345,40),(PX-50,40+40*(1-v),92),33)
def s51(t,u):
    mood(**S5); hd_=float(keys(t,[(0,-1),(.35,-1),(.7,0)])); kw=dict(lf=(11,-8,0),rf=(-11,8,0),tw=40*hd_,head=(80*hd_,4+12*ss(.6,.9,t),0)); g.draw(g.seq(t,[(1.1,g.pose(**{**BK_,**kw})),(1.45,g.pose(hip=(0,8,-22),lean=30,lh=(28,24,70),rh=(-26,-24,76),lf=(9,-14,0),rf=(-9,20,2),rfr=25))]),gz((PX,-12)),0,hair=6,face=dict(eye=1.4)); cam((PX+120,250-20*u,196),(PX-20,-420,40),27)
def fly(d,y0=28.): return A(PX,y0-d,1.5)                      # her way over the pads: a pad every 120 cm, one per foot
def dips(d,y0=28.,v=480.,k=1.):
    for i,q in enumerate(RUNP):
        tl=(d-(y0-q[1]))/v+.03
        if -.01<tl<2.2: PADS.press(q,float(np.interp(tl,[0,.07,.14,.35,.8,1.6],[0,-6,-3,-9,-5,0]))*k,(0,0)); ring.drop(tl,q,2,.18,r0=30,v=95,w=5); fx.burst(tl,(*q[:2],2),9,210,4.2,WET,100+i,life=.7,dirn=(0,40,0))
def s52(t,u):
    mood(**S5); v=300.; d=52+t*v; g.draw(run(d-120),fly(d),0,hair=44); dips(d,v=v); y=28-d; cam((PX+215,y-18,34),(PX,y-6,24),38)
def s53(t,u):
    mood(**S5); v=430; d=455+t*v; g.draw(run(d-120),fly(d),0,hair=48,face=dict(mouth='open',eye=1.2)); dips(d,v=v); ty=lambda t_:28-455-t_*v+float(np.interp(t_,[0,1.2,2.8],[640,450,350])); y_=ty(t); w=((t-.42)/.4)%1; wet=y_<-10
    T.draw(T.look(T.mix(trun(560-y_),T.move('Run',EXT),.7*math.sin(w*math.pi)*wet),0,0,20),(PX+6-.1*max(y_+10,0),y_,max(ground(PX,y_)+8,2)+34*4*w*(1-w)*wet),6*ss(-40,30,y_),pitch=9*math.cos(w*math.pi)*wet)
    for k in range(7): tk=.42+.4*k; splash(t-tk,(PX+6,ty(tk)-60),1.5,5+k)
    y=28-d; cam((PX+610,y+150-60*u,92),(PX,y+105-30*u,62),29)
def s54(t,u):
    mood(**S5); v=410; d=1650+t*v; w=ss(.75,1.25,t); dn=float(keys(t,[(0,0),(.25,1),(.8,1),(1.1,0)])); P=run(d-120); P=g.add(P,Neck=X(16*dn),Head=X(22*dn-10*w)); 
    if w>0: P=g.mix(P,g.reach(g.reach(P,'Lh',(56,2,124)),'Rh',(-56,2,120)),.85*w)
    g.draw(P,fly(d),0,hair=46,face=dict(mouth='open' if t<.55 else 'laugh',eye=1.4 if t<.7 else .5,brow=(2,-6),look=(0,-1*dn))); dips(d,v=v); ty=lambda t_:28-1650-v*t_+365-30*t_; T.draw(T.look(trun(1650+440*t),0,0,22),(PX+6,ty(t),2),0); 
    for k in range(7): splash(t-.33*k+.1,(PX,ty(.33*k-.1)-90),1.1,30+k)
    y=28-d; cam((PX+58,y-265,78),(PX+4,y+26,92),36,.4,t)
Y5=-2095.; YL=Y5-520*.95                                     # where it starts and where it comes down in 5.5
def s55(t,u):
    mood(**S5); y0,v,yl=Y5,520,YL; k=t<.95; d=28-Y5+310+t*410; t<1.75 and (g.draw(run(d-120),fly(d),0,hair=46,face=dict(mouth='laugh',eye=.6,brow=(2,-6))),dips(d,v=410))
    if k: q=T.look(trun(t*v),0,0,20); p=A(PX,y0-t*v,3); w=np.clip((t-.62)/.33,0,1); p[2]+=4*34*w*(1-w); pit=10*(1-2*w)*(w>0)
    else: s_=t-.95; q=T.look(T.mix(T.move('Run',EXT),T.move('Run',GAT),ss(0,.5,s_)),0,18,46); p=A(PX+5*math.sin(s_*20),yl-120*(1-math.exp(-2.6*s_)),3-120*ss(0,.55,s_)-90*ss(.45,1.0,s_)); pit=-8-26*ss(0,.4,s_)+44*ss(.45,.9,s_)
    t<2.1 and T.draw(q,p,0,pitch=pit,roll=10*ss(.95,1.5,t)); [splash(t-tt,(PX,y0-v*tt-55),1.2,50+i) for i,tt in enumerate((.12,.45))]; splash(t-.97,(PX,yl-60),5,55); fx.burst(t-1.02,(PX,yl-60,0),90,640,12,WET,56,1.7,spread=.45,life=1.9); splash(t-1.45,(PX,yl-110),3,57); ring.drop(t-1.1,(PX,yl-90),6,.2,v=190,life=2.2,w=12)
    for q in PADS.P:
        if abs(q[0]-PX)<110 and abs(q[1]-yl+70)<130: PADS.press((q[0],q[1]),-30*ss(.95,1.15,t),(30*ss(.95,1.2,t),10))
    cam((PX+255-40*u,yl-430,52),(PX,lerp(y0-250,yl-130,ss(.2,1.,t)),58),32,2.*ss(.95,1.,t)*math.exp(-2.4*max(t-.95,0)),t)
def s56(t,u):
    mood(**{**S5,'fogdist':9000}); c=(PX,YL-90); ring.drop(t+.8,c,9,.24,v=150,life=2.4,w=10); d=28+3010+t*290; g.draw(run(d-120),fly(d),0,hair=46); dips(d,v=290); cam((PX+40,YL-270,1150),(PX,YL-330+8*u,0),34)
def s61(t,u):
    mood(**S6); b=.5+.5*math.sin(t*7.5); up=ss(1.05,1.6,t); P=g.mix(g.pose(hip=(0,8,-14),lean=46+5*b,lf=(12,-6,0),rf=(-12,-6,0),lh=(13,-14,52+2*b),rh=(-13,-14,52+2*b),lp=(1,.4,0),rp=(-1,.4,0),head=(0,-22+4*b,0)),g.pose(lean=6+3*b,head=(0,2,0),lh=(20,-12,78),rh=(-23,0,74)),up); g.draw(P,(G6[0],G6[1],ground(*G6[:2])),180,hair=2,face=dict(mouth='open' if t<1.2 else 'flat',eye=1-.3*b*(1-up),brow=(1,-6))); ring.drop(t%1.0+.4,G6,2,.5,r0=16,v=30,life=1.4,w=3); cam((PX+74,G6[1]+325+15*u,78),(PX,G6[1],70),46)
def s62(t,u):
    mood(**S6); g.draw(g.pose(lean=6,head=(0,4,0)),(G6[0],G6[1],ground(*G6[:2])),180,hair=3); f=ss(.5,1.6,t)
    for k in range(26):
        tk=.45+.043*k; y=lerp(-1720+FB,-2215+FB,k/25); x=lerp(PX+60,PX-40,k/25)+14*math.sin(k*1.7); s_=t-tk
        if 0<s_<.5: fx.add(A(x,y,1.5+3*math.sin(s_*6)),4+5*s_*2*(1-s_)*2,WET,(k*40,0,k*20)); ring.ring(s_,(x,y),2,34,.7,2.5)
    cam((PX-88,G6[1]-141,150),(PX+34,G6[1]+355,16),31)
def s63(t,u):
    """what she sees: it climbs out on the far side of the pad"""
    mood(**S6); F=A(PX-58,-2215+FB,3); j=ss(.2,.46,t); q=A(12,36,0); p=F+q*(1-j)+A(0,0,-15*(1-j)+34*j*(1-j)); FROG.put(p,face_to((.3,-1)),2.1); ring.drop(t-.12,F+q,3,.15,r0=5); fx.burst(t-.17,(*(F+q)[:2],1),12,130,3,WET,3,life=.6); PADS.press(F,-4*math.exp(-5*max(t-.44,0))*(t>.42)); cam((PX-24,G6[1]+38,42),(F[0]+3,F[1]+6,11),42)
TP=A(PX-66,-2585+FB,0); TK=1.15; GZ=ground(*G6[:2]); GT=ground(*TP[:2]); G6G=A(G6[0],G6[1],GZ); S7=dict(fogdist=2300,col=(206,224,216),sun=2.7,az=-130,el=50)
def tig7(t,jaw=20,paw=1.,**k): return T.wag(T.look(T.body(T.move('Walk',0),dz=-32+1.5*math.sin(t*2.6),pitch=-7,feet={0:(4,-26*paw,30*paw),1:(-8,-16,0),2:(10,-12,0),3:(-10,6,0)}),**{**dict(yaw=0,pitch=-2,jaw=jaw),**k}),46*math.sin(t*1.7)+20,38)
TY=face_to((-.10,1)) 
def stand7(t,dy=0): b=math.sin(t*3.1); return g.pose(**{**STANCE,'hip':(0,2+dy,-7+.6*b)})
def tiger7(t,jaw=20,paw=1.,eye=1.,dy=0,**k): T.draw(tig7(t,jaw,paw,**k),(TP[0],TP[1]+dy,GT),TY,eye=eye,k=TK)
# ---- it was under water all the time: out of the pond, over her head, down on the bank behind her
JE=A(PX+8,G6[1]+440,0); JL=TP+A(0,34,0); JT=1.35
def leap(v):
    """v = 0 under water in front of her, about .5 right above her, 1 on the bank behind her"""
    z=228-518*((.5-v)/.5)**2 if v<.5 else 228-(228-ground(*JL[:2]))*((v-.5)/.5)**2
    return A(lerp(JE[0],JL[0],ss(.35,1,v)),lerp(JE[1],JL[1],v),z),float(np.interp(v,[0,.2,.5,.8,1],[66,48,4,-26,-14]))
def leaper(v,**k):
    """it keeps its eyes on her all the way over"""
    p,pit=leap(v); q=T.mix(T.move('Run',GAT),T.move('Run',EXT),ss(.05,.25,v)); q=T.mix(q,T.body(T.move('Walk',0),dz=-30,feet={0:(6,-26,4),1:(-6,-34,14)}),ss(.78,1.,v)); sp=ss(.08,.24,v)*(1-ss(.76,.92,v))
    for n_,a_ in ((0,36),(1,-36),(2,-20),(3,20)): q=T.turn(q,T.legs[n_][0],Z(a_*sp))                # claws spread
    h=p+A(0,-120,120); e=math.degrees(math.atan2(h[2]-GZ-133,max(h[1]-G6[1],1))); T.draw(T.look(q,0,-float(np.clip(e+pit,0,74))*ss(.06,.16,v)*(1-ss(.62,.8,v)),14+34*ss(.04,.16,v)*(1-ss(.8,1.,v))),p,0,pitch=pit,k=TK,**k); return p
def drips(v,n=70,lo=.1,eye=None):
    """water that runs off it"""
    rr_=np.random.default_rng(21)
    for i in range(n):
        vk=rr_.uniform(lo,.95); d=(v-vk)*JT; o=A(rr_.normal(0,24),rr_.uniform(-130,130),rr_.uniform(70,95)); w=A(rr_.normal(0,30),rr_.normal(-150,60),rr_.uniform(-40,60)); sz=rr_.uniform(2.,5.)
        if 0<d<.8: p=leap(vk)[0]+o+w*d-A(0,0,490)*d*d; p[2]>0 and (eye is None or np.linalg.norm(p-eye)>75) and fx.add(p,A(sz,sz,sz*1.5),WET,rr_.random(3)*360)
def boil(t,k=1.):
    """the water over it: bubbles, rings, pads that rock"""
    if t<=0: return
    rr_=np.random.default_rng(5)
    for i in range(int(46*k)):
        b_=(t*rr_.uniform(1.2,2.2)+rr_.random())%1; a_=rr_.random()*6.28; q=rr_.random()**.7*(26+44*min(t,1)); fx.add(JE+A(math.cos(a_)*q,math.sin(a_)*q,1+7*math.sin(b_*3.14)*min(t*2,1)),(3+9*b_)*min(t*2.5,1),WET,rr_.random(3)*360)
    for i in range(7): ring.ring(t-.13*i,JE,20,120,1.3,5)
    for q in PADS.P:
        d=math.hypot(q[0]-JE[0],q[1]-JE[1])
        if d<230: m=min(t,1)*(1-d/260); PADS.press((q[0],q[1]),4*m*math.sin(t*15-d*.05),(9*m*math.sin(t*14+d),7*m*math.sin(t*12)))
FQ=A(PX-58,-2215+FB,3)                                       # the frog's pad
def s64(t,u):
    """she laughs at the frog; the frog leaves; the water in front of her starts to boil"""
    mood(**S6); w=ss(.08,.35,t)*(1-ss(.92,1.12,t)); z=ss(1.0,1.2,t); j=float(np.clip((t-.62)/.36,0,1)); p=FQ+A(-92,34,0)*j+A(0,0,130*j*(1-j)-10*j); j<1 and FROG.put(p,face_to((.3,-1))+(-125*ss(.48,.6,t)),2.1); ring.drop(t-.98,FQ+A(-92,34,0),2,.14); fx.burst(t-.98,(*(FQ+A(-92,34,0))[:2],2),14,190,4,WET,5,life=.8); PADS.press(FQ,-4*math.exp(-5*max(t-.62,0))*(t>.62))
    boil(t-.8); g.draw(g.pose(hip=(0,3*z,0),lean=-4*w-7*z,head=(0,9-15*w-3*z,8*w),lh=lerp((18,-8,92),(25,-20,104),z),rh=lerp((-7,-14,107),(-22,-18,104),z),rp=(-1,.1,-.3)),G6G,180,hair=3+6*z,face=dict(mouth='flat' if t<.1 or .95<t<1.1 else 'laugh' if t<1. else 'open',eye=1-.6*w+.5*z,brow=(1.5*w+2*z,-6*w-9*z),look=(0,-.7*ss(.9,1.,t)))); k=ss(.62,1.02,t); cam((PX+250,G6[1]+645-10*u,104),lerp((PX-24,G6[1]+30,66),(PX-48,G6[1]+215,26),k),lerp(66,37,k),.7*z,t)
VT=np.linspace(0,3,301); VS=np.cumsum(np.where(VT<.42,0,lerp(1.,.44,ss(.58,.74,VT)*(1-ss(1.85,2.1,VT))))*.01)/JT
def s65(t,u):
    """her eyes, from below: out of the water, right over us"""
    mood(**{**S6,'fogdist':3600,'sun':2.6}); v=float(np.interp(t,VT,VS)); boil(t+.7,1.3) if v<.1 else None; e=G6G+A(0,8,133); v>0 and leaper(v,eye=1.2); drips(v,150,.12,e)
    d=(v-.1)*JT; fx.burst(d,(*JE[:2],2),120,560,11,WET,3,1.5,spread=.5,dirn=(0,-110,0),life=1.6); fx.burst(d-.05,(*JE[:2],2),60,380,8,WET,4,1.7,spread=.8,life=1.5); ring.drop(d,JE,6,.12,r0=30,v=230,life=1.6,w=10)
    for q in PADS.P:
        h=math.hypot(q[0]-JE[0],q[1]-JE[1])
        if h<190 and d>0: m=(1-h/210)*math.exp(-1.5*d); PADS.press((q[0],q[1]),20*m*math.sin(d*11),(38*m*math.sin(d*9+h),30*m))
    c=leap(v)[0]+A(0,0,80*TK); c=lerp(T.head,c,.4+.5*ss(.6,.75,v)) if v>0 else c; el=math.degrees(math.atan2(c[2]-e[2],c[1]-e[1])); el+=360*(el<-90); cam_up(e-A(0,0,5*ss(.5,.9,t)),lerp(-14,float(np.clip(el,-14,124)),ss(.42,.62,t)),lerp(14.5,lerp(26,18,ss(1.75,2.05,t)),float(np.clip((t-.6)/1.2,0,1))),1.5*ss(.42,.5,t)*math.exp(-1.3*max(t-.5,0)),t)
def s66(t,u):
    """it comes down on the bank behind her and turns round, she spins and pulls the spear"""
    mood(**S6); D=2.4; v=.7+t*.72/JT; tl=(1-.7)*JT/.72; s_=t-tl
    if v<1: leaper(v); drips(v,110,.3)
    else:
        tn=ss(.12,1.12,s_); q=T.body(T.move('Walk',34*s_*(1-ss(.95,1.2,s_))*2),dz=-30-16*math.exp(-6*s_)*math.cos(9*s_),pitch=-7*tn-5*(1-tn)); q=T.mix(T.look(q,34*math.sin(math.pi*ss(0,1.05,s_)),0,14),tig7(t-D,18+4*math.sin((t-D)*2),.9+.1*math.sin((t-D)*1.4)),ss(1.,1.6,s_)); p=lerp(JL,TP,1-math.exp(-5*s_)); p[2]=GT; T.draw(q,p,(360+TY)*tn,k=TK)
        for k in range(9): fx.burst(s_-.11*k,(TP[0]+60*math.sin(k*1.9),TP[1]+80*math.cos(k*1.9),GT+4),8,190,8,MUD if k%2 else LEAF,70+k,life=.8)
    fx.burst(s_,(JL[0],JL[1]-40,GT+4),46,330,9,LEAF,8,1.,life=1.4); fx.burst(s_,(JL[0],JL[1]-40,GT+4),30,260,8,MUD,9,1.,life=1.2)
    x=max(t-.34,0); up=1-ss(.22,.6,t); yaw=180-180*ss(.3,1.35,x); p=G6G; r_=keys(x,[(.1,(-22,0,76)),(.6,(-15,6,146)),(1.0,(-22,-6,158)),(1.75,STANCE['rh'])]); l_=keys(x,[(.2,(24,2,76)),(.9,(34,-20,104)),(1.75,STANCE['lh'])]); r_=lerp(r_,(-30,-16,110),up); l_=lerp(l_,(30,-18,112),up); k=ss(.2,1.7,x)
    P=g.pose(hip=lerp((0,0,-4),STANCE['hip'],k)+A(0,0,-9*up),lean=8*k-13*up,tw=-22*math.sin(math.pi*ss(.1,1.4,x)),lf=lerp((9,0,0),STANCE['lf'],k),rf=lerp((-9,0,0),STANCE['rf'],k),rh=r_,lh=l_,rp=(-1,.3,.2),lp=(.9,.2,-.5),head=(-30*math.sin(math.pi*ss(0,1.2,x)),-34*up,0)); fc=dict(mouth='open',eye=1.5,brow=(1,-8+12*ss(.5,1.,x))); hr=20+25*math.sin(math.pi*ss(.3,1.8,x))-12*up; g.draw(P,p,yaw,hair=hr,face=fc,spear='back'); b0,e0=g.sp; m=ss(.72,1.7,x)
    if m>0: c=g.p['RightHand']; d0=nrm(e0-b0); d1=Z(yaw)@SPD; d=nrm(lerp(d0,d1,m)+A(0,0,.6*math.sin(m*math.pi))); g.draw(P,p,yaw,hair=hr,face=fc,spear=(lerp(b0,c-d*46,ss(0,.45,m)),lerp(b0,c-d*46,ss(0,.45,m))+d*155))
    fx.burst(x*.45-.05,(G6[0],G6[1],2),40,250,5,WET,5,1.3,life=1.6); ring.drop(x*.6,G6,3,.3,r0=16,v=70); ring.drop(t+.5,JE,5,.16,r0=30,v=200,life=2.2,w=8); a_=ss(.1,.9,t); cam((PX+480-50*u,G6[1]-50+40*u,64),(PX,lerp(G6[1]-95,G6[1]-118,a_),lerp(165,92,a_)),lerp(21,27,a_),2.*(s_>0)*math.exp(-5*max(s_,0)),t)
def s71(t,u):
    mood(**S7); tiger7(t,18+4*math.sin(t*2),.9+.1*math.sin(t*1.4)); g.draw(stand7(t),G6G,0,hair=5,spear=held(G6G,0)); ring.drop((t%1.1)+.3,G6G,2,.5,r0=18,v=32,life=1.4,w=3); cam((PX+44,G6[1]+470-30*u,200),(PX-22,G6[1]-60,62),38)
def s72(t,u):
    """what she sees, past the point of her spear"""
    mood(**S7); o=float(keys(t,[(.1,16),(.4,50),(1.05,52),(1.3,34)])); k=ss(.1,.4,t); tiger7(t+2.6,o,.4,1-.45*k,pitch=4+8*k); g.draw(stand7(t+2.6),G6G,0,spear=held(G6G,0),lily=True); hd_=A(*T.head); cam((PX+17,G6[1]-32-8*u,86),hd_+A(2,16,-10),24,2.2*k,t); fx.burst(t-.32,hd_+A(0,40,-12),26,300,1.3,WET,5,.35,dirn=(0,420,0),life=.9,floor=-5)
def s73(t,u):
    mood(**S7); p=G6G; tiger7(t+3.9,46-14*ss(.5,1.,t),.4,.6,pitch=10); w=ss(.05,.3,t); off=np.clip((t-.36)/.64,0,1); P=g.pose(**{**STANCE,'lean':2,'head':(10*w,-8*w,-6*w)}); g.draw(P,p,0,hair=12+66*w+6*math.sin(t*40),spear=held(p,0),lily=t<.36,face=dict(mouth='flat',eye=.35,brow=(-1.2,10)))
    if t>=.36: h=g.p['Head']+A(12,-6,20); g.put_lily(lerp(h,LD+A(-8,-2,0),off)*[1,1,0]+A(0,0,h[2]+34*math.sin(off*2.4)-16*off),X(-420*off)@Y(200*off)@Y(90),1.1)
    fx.burst(t-.05,p+A(0,-90,120),30,120,3,WET,9,.3,g=200,dirn=(0,560,0),life=1.); cam((PX+175,G6[1]+20,108),(PX+4,G6[1]-8,100),34,1.2*w,t)
def s74(t,u):
    mood(**S7); v=np.clip(t/.42,0,1); p=LD+A(-8*(1-v),-2*(1-v),0); p[2]=lerp(96,5,v**1.6) if v<1 else 5+.8*math.sin(t*5); ring.drop(t-.42,LD,4,.2,r0=8,v=60); fx.burst(t-.42,(*LD[:2],2),9,90,2.4,WET,3,life=.6); tiger7(t+4.9,24,.6); g.draw(stand7(t),G6G,0,hair=8,spear=held(G6G,0),lily=None); g.put_lily(p,Z(90*t)@X(38*(1-v)),1.4); PL.location=(p[0],p[1],p[2]+18); pl.energy=7e4; cam((PX+128,G6[1]+168,28),(LD[0]-16,LD[1]-10,30),36)
def s75(t,u):
    mood(**S7); p=G6G; h=keys(t,[(.05,(40,17,0)),(.42,(40,17,0)),(.7,(0,2,0))]); P=g.pose(**{**STANCE,'head':h,'tw':12*h[0]/40,'rh':(-13,-17,60),'lh':(9,-24,96)}); g.draw(P,p,0,hair=6,lily=None,spear=held(p,0,rh=(-13,-17,60)),face=dict(mouth='flat' if t<.82 else 'grin',eye=1 if t<.8 else .75,brow=(0,2) if t<.72 else (-.6,12),look=(1.1,-.8) if t<.5 else (0,0))); g.put_lily((LD[0],LD[1],5+.6*math.sin(t*5)),Z(90),1.4); PL.location=(LD[0],LD[1],24); pl.energy=7e4; cam((PX+6,G6[1]-155+12*u,104),(PX+15,G6[1],100),42)
def s76(t,u):
    mood(**S7); w=ss(.15,.8,t); p=G6G-A(0,34*w,0); p[2]=ground(p[0],p[1]); rf=lerp((-13,16,0),(-13,-46,0),w); rf[2]=20*math.sin(w*math.pi); lf=lerp((13,-20,0),(13,14,0),w); P=g.pose(**{**STANCE,'lf':lf,'rf':rf,'rfr':-8*(1-w),'lean':12}); g.draw(P,p,0,hair=6,lily=None,spear=held(p,0)); g.put_lily((LD[0],LD[1],5+.6*math.sin(t*5)),Z(90),1.4); PL.location=(LD[0],LD[1],24); pl.energy=7e4; tiger7(t+6,28,.5*(1-w),dy=-10*w); ring.drop(t-.75,p+A(-13,-40,0),3,.14,r0=10,v=90); fx.burst(t-.75,(PX-13,G6[1]-76,2),16,180,4,WET,3,life=.8); cam((PX+56,G6[1]+190,30),(PX-4,G6[1]-50,62),30)
C=['The flower','The eyes','The burst','The forest','Running on water','Too quiet','Face to face']
SHOTS=[('1.1',s11,3.,'One glowing lily, far out in the pond'),('1.2',s12,2.5,'She tries a pad, slowly. It sinks.'),('1.3',s13,1.2,'Faster, then.'),('1.4',s14,3.2,'Quick hops. The pads hold!'),('1.5',s15,1.7,'She picks the lily'),('1.6',s16,2.5,'Into the headband. Very proud.'),
 ('2.1',s21,2.5,'Something is watching her'),('2.2',s22,1.9,'The frog goes quiet, then leaves'),('2.3',s23,2.1,'She looks round. Nothing. Then two eyes open.'),('2.4',s24,1.5,'The hunter gets ready'),
 ('3.1',s31,2.,'She admires the lily. Behind her, the bush moves.'),('3.2',s32,.9,'Frozen'),('3.3',s33,1.9,'The tiger breaks out of the bush'),('3.4',s34,1.8,'It lands in the pond, she is already running'),
 ('4.1',s41,2.,'Through the forest, the tiger gaining'),('4.2',s42,1.6,'She slides under the log'),('4.3',s43,1.7,'The tiger goes straight through it'),('4.4',s44,1.55,'She swings round a tree'),('4.5',s45,1.8,'The tiger skids wide'),('4.6',s46,2.4,'Dead end: only water ahead'),
 ('5.1',s51,1.7,'Slow sinks. Fast floats.'),('5.2',s52,1.4,'The pads hold'),('5.3',s53,2.8,'The tiger comes straight after her'),('5.4',s54,2.,'She sees it is working, and laughs'),('5.5',s55,2.6,'The tiger crashes through and goes under'),('5.6',s56,1.3,'Gone'),
 ('6.1',s61,1.8,'Almost at the far bank. Out of breath.'),('6.2',s62,1.7,'Flat water. Then bubbles, coming closer.'),('6.3',s63,1.1,'Only the frog'),('6.4',s64,1.6,'She laughs. Then the water starts to boil.'),('6.5',s65,2.45,'From below: the tiger leaps out of the water, right over her'),('6.6',s66,2.4,'It lands behind her. She spins and pulls the spear.'),
 ('7.1',s71,2.6,'The painting'),('7.2',s72,1.3,'The roar'),('7.3',s73,1.,'The lily blows off'),('7.4',s74,1.,'It lands on the water'),('7.5',s75,1.3,'She looks at the flower, then at the tiger. And grins.'),('7.6',s76,1.2,'She steps forward. Cut to black.')]
CUR=[None]; AT={q[0]:i for i,q in enumerate(SHOTS)}
SAME=[('1.6','2.3','3.1','3.2'),('4.6','5.1'),('6.1','6.4','7.1','7.4','7.6')]          # shots that look the same way: the same plants stand in all of them
def views(i):
    _,f,d,_=SHOTS[i]; v=[]
    for q in (0,.25,.5,.75,1): f(q*d,q); v.append((L.AIM[0].copy(),L.AIM[1].copy())); fx.a=[]; ring.a=[]; PADS.dz={}
    if SHOTS[i][0]=='4.6': v+=[(c,A(x,y,60)) for c,_ in v for x,y in ((-1830,285),(-1700,190))]     # it as well
    if SHOTS[i][0]=='3.1': v+=[(c,EYES+A(q,0,0)) for c,_ in v for q in (-70,0,70)]     # the bush must be seen as well
    return v
def show(i,t):
    global NOW
    sid,f,d,_=SHOTS[i]
    if CUR[0]!=sid:
        clear([(q,views(AT[q])) for q in next((G for G in SAME if sid in G),(sid,))]); CUR[0]=sid
        if i>AT['3.3']: hiding_bush(0,0,9.); V=np.empty(NOW.size,np.float32); WORLD_.data.vertices.foreach_get('co',V); NOW=V.reshape(NOW.shape).astype(float)     # from now on the bush is broken
        for o in (g.m,g.l,T.m,fx.d,ring.d,PADS.m,FROG.d,EY.d): o.used=False
    LOGMID.hide_render=i>AT['4.3']; AT['4.3']<i<=AT['4.6'] and smash(9.); pl.energy=0; WATER_=L.WATER.node_tree.nodes['flow']; WATER_.inputs['Location'].default_value=(t*7,t*3,t*5); f(t,t/d); g.m.flush(); g.l.flush(); T.m.flush(); fx.flush(); ring.flush(); PADS.flush(t); FROG.d.flush(); EY.d.flush()
FR=[(i,k/FPS) for i,s in enumerate(SHOTS) for k in range(round(s[2]*FPS))]
if __name__=='__main__':
    os.makedirs(OUT,exist_ok=True); json.dump(dict(fps=FPS,clips=C,shots=[(s[0],round(s[2]*FPS),s[3]) for s in SHOTS]),open(OUT+'/shots.json','w'))
    if MODE=='look':
        sc.render.resolution_percentage=int(a[2]); ids=a[3:]
        for i,s in enumerate(SHOTS):
            if ids and s[0] not in ids and s[0][0]+'.' not in ids: continue
            for j,q in enumerate((.08,.5,.93)):
                try: show(i,q*s[2])
                except Exception: print('PROBLEM in',s[0],q); raise
                sc.render.filepath=f'{OUT}/L_{s[0]}_{j}.jpg'; bpy.ops.render.render(write_still=True)
        print('done look')
    else:
        import time; t0=time.time(); k,n=int(a[2]),int(a[3])
        L_=[q for q in range(len(FR)) if not a[4:] or SHOTS[FR[q][0]][0] in a[4:]]
        for q in L_[k::n]: show(*FR[q]); sc.render.filepath=f'{OUT}/{q:05d}.jpg'; bpy.ops.render.render(write_still=True)
        print('done film',len(FR),'frames in all, this part took',round(time.time()-t0),'s')
