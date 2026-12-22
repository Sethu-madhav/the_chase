"""blender -b pond.blend --python bush_1_build.py -- <out.blend> : hiding bush, shrubs, ferns, broad-leaf plants, mud bank with paw prints + sunbreak light"""
import bpy,sys,os,math,numpy as np
sys.path.insert(0,os.path.dirname(__file__)); from env_lib import *; import sunbreak
OUT=sys.argv[-1]; rng=np.random.default_rng(31); up=np.array([0,0,1.]); veg=bpy.data.materials['Foliage']
HERO=np.array([70.,-235,10]); EYES=np.array([318.,118,112])                # tiger's eyes sit here, looking at the hero lily
bpy.data.objects.remove(bpy.data.objects['Bush_Right'],do_unlink=True)
def leaves(P,dr,N,L,W,c,fold=.25,droop=.25):
    """real leaf shapes: base, two shoulders, midrib and tip; P base points, dr directions, N face normals"""
    n=len(P); dr=nrm(dr); s=nrm(np.cross(dr,N)); N=np.cross(s,dr); L=np.broadcast_to(L,(n,))[:,None]; W=np.broadcast_to(W,(n,))[:,None]; q=lambda t,w,h:P+dr*L*t+s*W*w+N*W*h-up*L*droop*t*t
    V=np.stack([q(0,0,0),q(.16,-.33,fold*.7),q(.18,0,0),q(.16,.33,fold*.7),q(.40,-.48,fold),q(.42,0,0),q(.40,.48,fold),q(.70,-.31,fold*.7),q(.72,0,0),q(.70,.31,fold*.7),q(1.,0,0)],1).reshape(-1,3)
    f=np.array([[0,2,1],[0,3,2],[1,2,5],[1,5,4],[2,3,6],[2,6,5],[4,5,8],[4,8,7],[5,6,9],[5,9,8],[7,8,10],[8,9,10]]); F=(np.arange(n)[:,None,None]*11+f).reshape(-1,3); k=np.array([.82,.98,.80,.98,1.04,.86,1.04,1.08,.92,1.08,1.14]); C=(c[:,None]*k[None,:,None]).reshape(-1,3); return V,F,C
def shrub(name,rx,ry,h,n,L,c0,c1,seed,window=None,lobes=9,stems=16):
    """leafy mass from twigs; window=(point,axis,radius_h,radius_v) leaves a gap to look through"""
    r=np.random.default_rng(seed); B=Build(); lc=np.c_[r.uniform(-.62,.62,lobes)*rx,r.uniform(-.55,.55,lobes)*ry,h*(.30+.48*r.random(lobes))]; lr=np.c_[r.uniform(.36,.56,lobes)*rx,r.uniform(.40,.62,lobes)*ry,r.uniform(.22,.34,lobes)*h]
    k=r.integers(lobes,size=n); d=nrm(r.normal(size=(n,3))+[0,0,.25]); rad=r.random(n)**.30; sp_=r.random(n)<.09; rad=np.where(sp_,r.uniform(1.0,1.32,n),rad); bump=1+.22*np.sin(d[:,0]*7+k)*np.sin(d[:,2]*8+2*k)+.10*np.sin(d[:,1]*15+k); P=lc[k]+d*lr[k]*(rad*bump)[:,None]; P[:,2]=np.maximum(P[:,2],4+8*r.random(n)); keep=np.ones(n,bool)
    if window:
        p,ax,rh,rv=window; ax=nrm(ax[None])[0]; sd=nrm(np.cross(ax,up)[None])[0]; vv=np.cross(sd,ax); rel=P-p; fr=np.maximum(-(rel@ax),0); e=np.hypot(rel@sd/(rh+.16*fr),rel@vv/(rv+.12*fr)); keep=(e>1+.35*np.sin(rel@sd*.5)*np.sin(rel@vv*.7))|((r.random(n)<.02)&(e>.8))
    P,d,rad,k=P[keep],d[keep],rad[keep],k[keep]; n=len(P); dr=nrm(d+r.normal(0,.55,(n,3))+[0,0,-.12]); Nf=nrm(d*.75+up*.75+r.normal(0,.38,(n,3))); m=np.clip(.10+.72*ss(.45,1.,rad)*(.45+.55*np.clip(Nf[:,2],0,1))+r.normal(0,.14,n),0,1)[:,None]; c=c0*(1-m)+c1*m; y=r.random(n)<.007; c[y]=rgb(206,176,70)
    V,F,C=leaves(P,dr,Nf,L*r.uniform(.65,1.3,n),L*.62*r.uniform(.7,1.25,n),c); B.add(V,F,C,0,.45)
    for i in range(stems):
        t=lc[r.integers(lobes)]+r.normal(0,1,3)*[rx*.12,ry*.12,h*.05]; b=np.array([t[0]*.28+r.normal(0,5),t[1]*.28+r.normal(0,5),-6]); u=np.linspace(0,1,7)[:,None]; Q=b+(t-b)*u+np.array([r.normal(0,9),r.normal(0,9),0])*np.sin(u*math.pi)
        if window and (np.abs((Q-p)@sd)<rh+22).any() and Q[:,2].max()>p[2]-26: continue
        V,F=tube(Q,np.linspace(1.9,.5,7)*r.uniform(.6,1.2),6); B.V.append(V); f=np.asarray(F)+B.n; B.F.append(np.concatenate([f[:,[0,1,2]],f[:,[0,2,3]]])); B.C.append(np.broadcast_to(rgb(86,66,46),(len(V),3))); B.G.append(np.zeros(len(V))); B.S.append(np.zeros(len(V))); B.n+=len(V)
    return B.mesh(name,veg)
sunny=(rgb(30,60,26),rgb(140,178,66)); deep=(rgb(24,52,30),rgb(96,146,66)); lime=(rgb(44,76,28),rgb(176,196,80))
# the hiding bush: mass in front of and around the tiger, with a slit for the eyes
HB=np.array([330.,140.]); gz=float(height(HB[0],HB[1])); ax=EYES-HERO; w=(EYES-np.array([HB[0],HB[1],gz]),ax,28.,13.)
o=put(shrub('HidingBush',150,62,205,26000,8.5,*sunny,3,window=w,lobes=15,stems=26),'HidingSpot',(HB[0],HB[1],gz),name='HidingBush')
S_=[shrub('Shrub_A',95,75,150,11000,8.5,*sunny,11),shrub('Shrub_B',75,65,105,8000,7,*lime,12,lobes=7),shrub('Shrub_C',120,95,240,15000,10.5,*deep,13,lobes=13)]
G=lambda x,y:float(height(np.float64(x),np.float64(y)))
for i,x,y,s in ((0,520,150,1.),(1,190,205,.85),(2,640,330,1.2),(2,430,430,1.45),(0,760,190,1.1),(1,640,110,.8),(2,900,430,1.4),(0,300,330,1.2),(1,60,360,1.),(0,-560,230,1.1),(1,-690,150,.9),(2,-800,380,1.3),(1,-400,330,.9),(0,1150,260,1.2),(2,1350,420,1.4),(1,-1100,200,1.1),(0,-1300,330,1.3)): put(S_[i],'Shrubs',(x,y,G(x,y)-3),rng.random()*6.28,s)
# ---------- ferns ----------
def fern(name,seed,fronds,Lf):
    r=np.random.default_rng(seed); PP,DD,NN,LL,WW,CC=[],[],[],[],[],[]; B=Build()
    for i in range(fronds):
        a=i/fronds*6.283+r.normal(0,.2); l=Lf*r.uniform(.75,1.15); e0=math.radians(r.uniform(52,78)); e1=math.radians(r.uniform(-35,5)); u=np.linspace(0,1,30); an=e0+(e1-e0)*u**1.25; st=l/29; x=np.r_[0,np.cumsum(np.cos(an[:-1])*st)]; z=np.r_[0,np.cumsum(np.sin(an[:-1])*st)]; H=np.array([math.cos(a),math.sin(a),0]); Q=H*x[:,None]+up*z[:,None]; T=nrm(np.gradient(Q,axis=0)); sd=np.array([-math.sin(a),math.cos(a),0]); Nn=nrm(np.cross(T,sd)); Nn*=np.sign(Nn[:,2:3]+1e-6)
        V,F=tube(Q,np.linspace(.55,.12,30),4); F=np.asarray(F); B.add(V,np.concatenate([F[:,[0,1,2]],F[:,[0,2,3]]]),rgb(116,128,58),0,np.repeat(.5*u,4)); w=l*.27*np.sin(np.pi*np.clip(u*.93+.05,0,1)**.62)**.9; t=r.random()
        for sg in (-1,1):
            k=slice(4,30); PP.append(Q[k]); DD.append(nrm(sd*sg+T[k]*.42)); NN.append(Nn[k]); LL.append(w[k]); WW.append(np.full(26,l*.036)*(.5+.5*np.sin(np.pi*u[k]))); c=rgb(48,96,34)*(1-t)+rgb(120,168,58)*t; CC.append(c*(.72+.55*u[k,None]))
    V,F,C=leaves(np.concatenate(PP),np.concatenate(DD),np.concatenate(NN),np.concatenate(LL),np.concatenate(WW)*1.25,np.concatenate(CC),.12,.22); B.add(V,F,C,0,.5); return B.mesh(name,veg)
FE=[fern('Fern_A',1,13,62),fern('Fern_B',2,10,46),fern('Fern_C',3,16,78)]
# ---------- broad-leaf plants (heart-shaped, rain-wet) ----------
def broad(name,seed,n,R):
    r=np.random.default_rng(seed); B=Build(); K,Q=54,8; th=np.linspace(-math.pi,math.pi,K); f=np.linspace(0,1,Q)
    ou=(1-.20*np.cos(th))*(1+.34*np.exp(-(th/.30)**2))*(1-.55*np.exp(-((np.abs(th)-math.pi)/.34)**2))
    for i in range(n):
        a=i*2.4+r.normal(0,.25); h=R*r.uniform(1.0,2.1); out=R*r.uniform(.5,1.25); s=R*r.uniform(.62,1.05); H=np.array([math.cos(a),math.sin(a),0]); u=np.linspace(0,1,7)[:,None]; P=H*out*u**1.5+up*h*np.sin(u*math.pi/2); V,F=tube(P,np.linspace(R*.05,R*.028,7),6); F=np.asarray(F); B.add(V,np.concatenate([F[:,[0,1,2]],F[:,[0,2,3]]]),rgb(120,140,72),0,np.repeat(.3*u[:,0],6))
        dn=r.uniform(.35,.85); fw=nrm((H-up*dn)[None])[0]; sd=np.array([-H[1],H[0],0]); Nn=np.cross(fw,sd); Nn*=np.sign(Nn[2]); X=(f[:,None]*ou*np.cos(th))*s; Y=(f[:,None]*ou*np.sin(th))*s*.86; rr=np.hypot(X,Y)/s; Z=s*(.10*np.abs(Y/s)-.16*rr**2+.018*np.sin(th*9)*f[:,None]); V=(P[-1]+fw*X[...,None]+sd*Y[...,None]+Nn*Z[...,None]).reshape(-1,3)
        v=np.abs(((np.abs(th)*6/math.pi+.5)%1)-.5)*2; vein=np.exp(-(v/.20)**2)*np.sin(np.pi*np.clip(f[:,None],0,1)*.9)+np.exp(-(th/.07)**2)*f[:,None]; t=r.random(); c=rgb(62,104,40)*(1-t)+rgb(128,164,62)*t; C=c*(.85+.25*rr[...,None])+rgb(206,220,130)*.40*np.clip(vein,0,1)[...,None]; F=grid(Q,K); B.add(V,np.concatenate([F[:,[0,1,2]],F[:,[0,2,3]]]),C.reshape(-1,3),0,.35)
    return B.mesh(name,veg)
BR=[broad('Broadleaf_A',1,12,18),broad('Broadleaf_B',2,8,14),broad('Broadleaf_C',3,15,23)]
# ---------- mud bank with paw prints ----------
MX0,MX1,MY0,MY1=96,560,-62,150; nx,ny=330,150; gx,gy=np.meshgrid(np.linspace(MX0,MX1,nx),np.linspace(MY0,MY1,ny),indexing='ij'); ex=np.minimum(ss(MX0,MX0+55,gx),1-ss(MX1-70,MX1,gx)); yy=gy-shore(gx); em=ex*ss(-60,-42,yy)*(1-ss(58+16*np.sin(gx/31),92+16*np.sin(gx/31),yy)); base=height(gx,gy); r=np.random.default_rng(8)
lump=sum(a*np.sin(gx*fx+p)*np.sin(gy*fy+q) for a,fx,fy,p,q in ((1.6,.055,.07,0,1),(.8,.13,.11,2,.5),(.35,.31,.27,1,3),(.18,.62,.55,.3,2))); Z=base-3.5*(1-em)+em*(8.+lump); wetm=np.zeros_like(Z)
def paw(cx,cy,ang,s=1.):
    global Z,wetm
    c_,s_=math.cos(ang),math.sin(ang); u=((gx-cx)*c_+(gy-cy)*s_)/s; v=(-(gx-cx)*s_+(gy-cy)*c_)/s; blob=lambda a,b,ra,rb:np.exp(-(np.clip(((u-a)/ra)**2+((v-b)/rb)**2,0,40))**1.6); pr=blob(-2.2,0,5.4,6.8)+blob(-5.2,-4.0,3.2,3.2)+blob(-5.2,4.0,3.2,3.2)+sum(blob(a,b,3.5,2.6) for a,b in ((6.6,-7.8),(9.8,-2.8),(9.8,2.8),(6.6,7.8))); pr=np.clip(pr,0,1); al=np.exp(-((u-1)/14)**4-((v)/13)**4); Z=Z-em*(5.0*pr-1.5*al*(1-pr)); wetm=np.maximum(wetm,pr*em)
aim=math.atan2(HERO[1]-EYES[1],HERO[0]-EYES[0]); prints=[]
T0=np.array([500.,float(shore(500.))+22]); T1=np.array([318.,58.]); dv=T1-T0; an=math.atan2(dv[1],dv[0]); sd=np.array([-math.sin(an),math.cos(an)])
for i in range(5): p=T0+dv*i/4.4+sd*(13 if i%2 else -13); paw(p[0],p[1],an+rng.normal(0,.08),1.12); prints.append(p)
P1=(262.,float(shore(262.))+30); P2=(300.,float(shore(300.))+20); paw(*P1,aim,1.25); paw(*P2,aim+.12,1.25); prints+=[P1,P2]
C=rgb(112,78,50)*(1-wetm[...,None]*.42)*(.88+.09*lump[...,None]); C=C*(1-.35*ss(6,-2,Z)[...,None]) if False else C; C=np.clip(C*(1+.10*r.normal(size=gx.shape)[...,None]),0,1)
mm=bpy.data.materials.new('Mud'); mm.use_nodes=True; t=mm.node_tree; b=next(n for n in t.nodes if n.type=='BSDF_PRINCIPLED'); a=t.nodes.new('ShaderNodeAttribute'); a.attribute_name='col'; t.links.new(a.outputs['Color'],b.inputs['Base Color']); gw=t.nodes.new('ShaderNodeAttribute'); gw.attribute_name='glow'; mr=t.nodes.new('ShaderNodeMapRange'); mr.inputs['To Min'].default_value=.30; mr.inputs['To Max'].default_value=.08; t.links.new(gw.outputs['Fac'],mr.inputs['Value']); t.links.new(mr.outputs[0],b.inputs['Roughness']); b.inputs['Specular IOR Level'].default_value=.6
q=t.nodes.new('ShaderNodeGroup'); q.node_tree=bpy.data.node_groups['Mist']; o_=next(n for n in t.nodes if n.type=='OUTPUT_MATERIAL'); t.links.new(b.outputs[0],q.inputs[0]); t.links.new(q.outputs[0],o_.inputs['Surface'])
F=grid(nx,ny)[:,::1]; me=mesh('MudBank',np.stack([gx,gy,Z],-1).reshape(-1,3),F,C.reshape(-1,3),mm,glow=wetm.ravel()); put(me,'Mud',name='MudBank')
def onmud(x,y): return (x>MX0+18)&(x<MX1-25)&(y-shore(x)<72+16*np.sin(x/31))
for nm in ('Grass_Shore','Grass_Bank'):                          # clear the grass off the mud and out of the bush
    d_=bpy.data.objects[nm].data; n=len(d_.vertices); co=np.empty(n*3,np.float32); d_.vertices.foreach_get('co',co); co=co.reshape(-1,5,3); m=onmud(co[:,0,0],co[:,0,1])&(rng.random(len(co))>.004); co[m]=[0,0,-300]; d_.vertices.foreach_set('co',co.ravel()); d_.update()
# ---------- planting ----------
place=lambda kind,c,L:[put(kind[i],c,(x,y,G(x,y)-1.5),rng.random()*6.28,s,(rng.normal(0,.05),rng.normal(0,.05))) for i,x,y,s in L]
place(FE,'Ferns',[(0,212,96,1.),(1,176,64,.95),(2,455,98,.95),(1,520,74,1.),(0,130,150,1.1),(1,406,72,.8),(2,-420,120,1.),(0,-500,80,.9),(1,-250,110,.9),(2,700,90,1.),(0,-30,230,1.),(1,860,80,1.),(0,-900,120,1.1),(2,1000,140,1.1),(1,90,90,.85)])
place(BR,'Broadleaf',[(0,560,40,.9),(1,142,30,1.),(2,596,92,.9),(1,212,58,.8),(2,-360,66,1.3),(0,-300,36,1.3),(2,-620,90,1.4),(2,-60,52,1.3),(0,820,40,1.4),(0,20,34,1.2),(0,1200,60,1.1)])
fl=[]; 
for _ in range(60): x,y=rng.uniform(120,540),rng.uniform(-25,75); fl.append((x,y))
fl=np.array(fl); z=np.array([Z[np.abs(gx[:,0]-x).argmin(),np.abs(gy[0]-y).argmin()] for x,y in fl]); a=rng.random(60)*6.28; V,F,C=leaves(np.c_[fl,z+.6],np.c_[np.cos(a),np.sin(a),0*a],np.tile(up,(60,1))+rng.normal(0,.2,(60,3)),rng.uniform(4,8,60),rng.uniform(2.5,4.5,60),np.array([rgb(*[(186,142,52),(150,96,48),(128,150,60)][i]) for i in rng.integers(3,size=60)]),.2,.0); put(mesh('FallenLeaves',V,F,C,veg,sway=0.),'Mud',name='FallenLeaves')
sunbreak.apply(); sc=bpy.context.scene; sc['eyes']=EYES.tolist(); sc['paw']=[float(v) for v in prints[-1]]
bpy.data.orphans_purge(do_recursive=True); bpy.ops.wm.save_as_mainfile(filepath=OUT,compress=True); print('saved env, tris',sum(len(o.data.polygons) for o in bpy.data.objects if o.type=='MESH'))
