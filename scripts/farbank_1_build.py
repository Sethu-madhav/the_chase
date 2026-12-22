"""blender -b environment.blend --python farbank_1_build.py -- <far_bank.blend> : the far bank (clips 6 and 7), staged like the painting.
Camera side is the pond (y<0), the tiger's stage is on the bank round (40,110), the girl stands in the shallows round (0,-175). Behind the camera, 14 m away, is the first bank (turned round)."""
import bpy,sys,os,math,numpy as np
from mathutils import Matrix,Vector
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import env_lib; from env_lib import *
from tree_lib import *; from env_lib import height as h0; from env_fix import *
OUT=sys.argv[-1]; rng=np.random.default_rng(77); sc=bpy.context.scene; W_=360.
def height(x,y):
    """ground of the far bank: shallow shelf in front, a low rise where the tiger stands, the first bank on the other side"""
    x,y=np.asarray(x,float),np.asarray(y,float); e=y-shore(x); w=np.exp(-((x-10)/W_)**4); s=np.interp(e,[-620,-420,-260,-140,-40,0,28,60],[-45,-42,-27,-15,-7,1,8,9.5]); k=w*ss(90,40,e); h=h0(x,y)*(1-k)+s*k+17*np.exp(-((x-50)/190)**2-((y-165)/85)**2)
    return np.where(y<-700,h0(-x,-1400-y),h)
G=lambda x,y:float(height(x,y)); M=bpy.data.materials; veg,bark,blade,mudm,padm=M['Foliage'],M['Bark'],M['Grass'],M['Mud'],M['Pad']; ME=bpy.data.meshes
# ---------- keep the first bank as copies turned 180 degrees, clear this one ----------
TURN=Matrix.Translation((0,-1400,0))@Matrix.Rotation(math.pi,4,'Z')
for o in list(bpy.data.objects):
    if o.type=='MESH' and (o.name.split('_')[0][:4]=='Tree' or o.name.split('.')[0] in ('Bush_Back','Grass_Bank','Grass_Far','Grass_Shore','HidingBush','MossyTree_Wood','MossyTree_Moss','BoughLeaves','Shrub_A','Shrub_B','Shrub_C','Cattail_A','Cattail_B','Cattail_C','Reeds')):
        c=o.copy(); c.name='Home_'+o.name; coll('FirstBank').objects.link(c); c.matrix_world=TURN@o.matrix_world; c.visible_shadow=False
for c in ('FallenLog','SwingTree','CloseTrees','Vines','Moss','MossyTree','HeroLily','SinkingPads','HidingSpot','Mud','Shrubs','Broadleaf','Ferns','Pads','SmallLilies','Cattails'):
    if c in ('Moss','Vines','FallenLog','CloseTrees'):                    # meshes we use again below
        for o in bpy.data.collections[c].objects:
            if o.name.split('.')[0].split('_')[0] in ('HangingMoss','Vine','Rock','Mushrooms') and not o.data.use_fake_user: o.data.use_fake_user=True; o.data['px'],o.data['py']=(sum(v[0] for v in o.bound_box)/8,sum(v[1] for v in o.bound_box)/8)
    for o in list(bpy.data.collections[c].objects): bpy.data.objects.remove(o,do_unlink=True)
for n in ('Ground','WaterPlane','Grass_Shore','Grass_Bank','Reeds'):
    if bpy.data.objects.get(n): bpy.data.objects.remove(bpy.data.objects[n],do_unlink=True)
for o in list(bpy.data.objects):                                        # open up the view, like the painting: tall trees left and right, light in the middle
    if o.name[:4]=='Tree' and (-420<o.location.x<900 and o.location.y<900): bpy.data.objects.remove(o,do_unlink=True)
# ---------- ground ----------
ax=np.unique(np.r_[np.linspace(-5200,-520,70),np.arange(-520,520,6.),np.linspace(520,5200,70)]); ay=np.unique(np.r_[np.linspace(-7500,-1500,60),np.linspace(-1500,-1300,30),np.linspace(-1300,-470,20),np.arange(-470,330,6.),np.linspace(330,1500,90),np.linspace(1550,7000,50)])
X,Y=np.meshgrid(ax,ay,indexing='ij'); Z=height(X,Y); P3=np.stack([X,Y,Z],-1).reshape(-1,3); near=np.exp(-((X-10)/480)**4).ravel()*ss(-560,-430,P3[:,1])*ss(420,300,P3[:,1]); n1,n2=noise3(P3*[1,1,0],.035,4),noise3(P3*[1,1,0],.16,5); P3[:,2]+=near*(1.5*n1+.7*n2)
r=rng.random(len(P3))[:,None]; soil=rgb(40,46,26)*(1-r)+rgb(76,88,42)*r; k=np.clip(.5+.5*n2+.25*n1,0,1)[:,None]; bed=rgb(96,76,54)*(1-k)+rgb(142,118,84)*k; dk=rgb(58,44,32); wet=(1-ss(2,10,P3[:,2]))[:,None]; low=ss(1.5,-2.5,P3[:,2])[:,None]; C=soil*(1-wet)+(dk*(1-low)+bed*low)*wet
put(mesh('Ground',P3,grid(len(ax),len(ay))[:,::1],C,M['Soil']),'Stage',name='Ground')
# wet, shiny mud along the water's edge
u,v=np.meshgrid(np.linspace(-430,450,420),np.linspace(-34,46,60),indexing='ij'); yy=v+shore(u)+8*np.sin(u/31)*np.sin(u/77); q=np.stack([u,yy,0*u],-1).reshape(-1,3); a,b=noise3(q,.11,8),noise3(q,.42,9); ed=(ss(-34,-22,v)*ss(46,26,v)*ss(-430,-390,u)*ss(450,410,u)).ravel(); q[:,2]=height(q[:,0],q[:,1])+1.1*a+.5*b+2.2*ed-1.9; wm=np.clip(.55-.5*a-.25*b,0,1); C=rgb(104,78,54)*(1-wm[:,None]*.45)*(1+.22*b[:,None]); put(mesh('ShoreMud',q,grid(420,60),C,mudm,glow=wm),'Stage',name='ShoreMud')
def bed(x,y): z=height(x,y); return np.maximum(z,np.where((x>-430)&(x<450),z+.4,z))
def clear(x,y):
    """what the water shader sees: brown see-through water over the shelf, broken by streaks of open sky, like the painting"""
    z=bed(x,y); q=np.stack([np.ravel(x)*.0075,np.ravel(y)*.026,0*np.ravel(x)],1); st=noise3(q,1.,21).reshape(np.shape(x)); near=np.exp(-((x-60)/420)**4)*ss(-560,-440,y); k=np.clip(.52-.95*st-.25*ss(150,-250,x),.12,1.5); d=-z; return -np.where(d<4,d,4+(d-4)*(1-near+near*k))
water_sheet(clear,[(-560,70)],(-1460,-1210))
# ---------- grass: long curved blades ----------
patch=lambda x,y:np.sin(x/95.+np.sin(y/70.)+2.)*np.sin(y/60.+x/300.)
def scatter(n,x0,x1,y0,y1,k,r,keep):
    x,y=rng.uniform(x0,x1,n),rng.uniform(y0,y1,n); q=keep(x,y); x,y=x[q],y[q]; X=np.repeat(x,k)+rng.normal(0,r,len(x)*k); Y=np.repeat(y,k)+rng.normal(0,r,len(x)*k); q=height(X,Y)>-1.5; return np.stack([X[q],Y[q],height(X[q],Y[q])-1],1)
stage=lambda x,y:np.exp(-(np.hypot((x-50)/165,(y-120)/72))**4)          # shorter grass where the tiger lands
P=scatter(5200,-560,600,-8,330,16,7,lambda x,y:(patch(x,y)>-.75)|(rng.random(len(x))<.4)); e=P[:,1]-shore(P[:,0]); H=(30+14*patch(P[:,0],P[:,1])+16*np.exp(-((e-18)/16)**2))*(1-.52*stage(P[:,0],P[:,1])); put(blades('Grass_Stage',P,H,2.0,.55,MD,LT,seed=2),'Stage',name='Grass_Stage')
P=scatter(9000,-3000,3000,-10,640,14,12,lambda x,y:(np.abs(x-20)>540)|(y>315)); put(blades('Grass_Wide',P,32+10*patch(P[:,0],P[:,1]),3.0,.5,MD,LT,rows=4,seed=3),'Stage',name='Grass_Wide')
# ---------- sedge tussocks ----------
TU=[tussock('Tussock_A',420,13,66,1,MD,LT),tussock('Tussock_B',300,10,52,2,MD,rgb(140,160,72)),tussock('Tussock_C',560,18,84,3,rgb(66,96,42),rgb(132,150,64))]
spots=[(-250,-52,0,1.),(-205,-38,1,1.),(-300,-70,2,.9),(-150,-22,1,.95),(-96,-12,0,.8),(168,-26,1,.9),(208,-44,0,1.05),(250,-30,2,.95),(292,-66,0,1.),(330,-40,1,1.1),(372,-60,2,1.),(-60,2,1,.8),(120,4,1,.8),(-366,-46,0,1.1),(-420,-60,2,1.),(430,-52,0,1.1),(214,18,0,.9),(-190,20,0,.95),
    (262,-392,2,1.05),(300,-428,0,1.2),(232,-440,1,1.1),(340,-398,2,1.),(286,-470,2,.95),(372,-450,0,1.1),(-520,-120,2,1.),(-560,-90,0,1.),(520,-110,2,1.)]
for x,y,i,s in spots: y2=y+shore(x)*(y>-200); put(TU[i],'Tussocks',(x,y2,max(G(x,y2),-3.) if y>-200 else -1.),rng.random()*6.28,s*rng.uniform(.9,1.1),name='Tussock')
isl=[]
for x,y,s in ((258,-404,36),(300,-436,42),(234,-442,27),(342,-402,30),(288,-474,28),(372,-452,31)):       # a low mossy hump under each front tussock, with short grass down to the water
    a_=np.linspace(0,1.55,12); t_=np.arange(36)/36*6.283; A,T_=np.meshgrid(a_,t_,indexing='ij'); q=np.stack([x+s*1.2*np.sin(A)*np.cos(T_),y+s*np.sin(A)*np.sin(T_),-7+15*np.cos(A)],-1).reshape(-1,3); q+=noise3(q,.07,3)[:,None]*[3,3,1.8]; k=ss(1,5,q[:,2])[:,None]; put(mesh('Islet',q,grid(12,36,0,True),rgb(44,34,24)*(1-k)+rgb(70,86,38)*k,M['Soil']),'Tussocks',name='Islet')
    a=rng.random(420)*6.283; d=np.sqrt(rng.random(420)); isl.append(np.stack([x+s*1.12*d*np.cos(a),y+s*.94*d*np.sin(a),-8+15*np.sqrt(1-(d*.95)**2)],1))
isl=np.concatenate(isl); put(blades('Grass_Islet',isl,rng.uniform(12,30,len(isl)),1.3,.8,MD,LT,seed=12),'Tussocks',name='Grass_Islet')
# ---------- trees ----------
def grow(name,parts,mask=None,density=2.4,h=1.4):
    J,K=[],[]
    for nm,(V,F,N,C) in parts:
        mk=np.clip(mask(nm,V,N),0,1) if mask else np.zeros(len(V)); V,C=mossy(V,N,C,mk); J.append((V,F,N,C)); K.append(mk)
    V,F,N,C=join(J); mk=np.concatenate(K); put(mesh(name,V,F,C,bark),'FarTrees',name=name)
    if mk.max()>.05: put(moss_on(name+'_Moss',V,F,N,mk,veg,density,h,seed=len(name))[0],'FarTrees',name=name+'_Moss')
def trunk(name,x,y,pts,Rs,sides,roots,silver=False,pal=WARM,leaf=(4500,66,(9,16),.5),moss=.9,seed=1,w=9.,res=1.6):
    b=np.array([x,y,G(x,y)-10.]); tr,ts=path([b+np.array(p,float) for p in pts],1.6,340); Rt=np.interp(ts,np.linspace(0,ts[-1],len(Rs)),Rs); lob=[(a,r_*1.2,h_*1.9) for a,_,h_,r_ in roots]; parts=[('Trunk',pale(tr,Rt,ts,seed,res=res,lobes=lob) if silver else limb(tr,Rt,ts,seed,w=w,asp=3.6,depth=.34,twist=.3,lobes=lob,pal=pal,res=res))]; tips=[tr[-1]]; r=np.random.default_rng(seed)
    for i,(h_,a,L,z,r0) in enumerate(sides):
        q=int(np.searchsorted(ts,h_)); d=np.array([math.cos(a),math.sin(a),0]); s=np.array([-d[1],d[0],0]); p=tr[min(q,len(tr)-1)]; k=r.normal(0,.12,3); Q,sl=path([p,p+d*L*.22+[0,0,z*.42],p+d*L*.5+s*L*k[0]+[0,0,z*.62],p+d*L*.78+s*L*k[1]+[0,0,z*.92],p+d*L+s*L*k[2]+[0,0,z]],2.2); R=r0*(1-.80*np.linspace(0,1,len(Q)))+r0*.45*np.exp(-sl/(r0*2)); parts.append((f'Limb{i}',pale(Q,R,sl,seed+i,res=1.6) if silver else limb(Q,R,sl,seed+i,res=1.8,w=7,asp=3.6,depth=.3,pal=pal))); tips+=[Q[int(len(Q)*f)] for f in (.62,.82,1-1e-6)]
        for f,sg in ((.45,1),(.68,-1)):                                # smaller branches
            j=int(len(Q)*f); e=nrm((d*.7+s*sg*.8)[None])[0]; L2=L*.42; Q2,s2=path([Q[j],Q[j]+e*L2*.5+[0,0,L2*.22],Q[j]+e*L2+[0,0,L2*.55]],2.2); parts.append((f'Limb{i}{sg}',limb(Q2,np.linspace(r0*.36,1.,len(Q2)),s2,seed+30+i,res=2.,w=5,asp=3,depth=.2,pal=PALE if silver else pal))); tips.append(Q2[-1])
    for i,(a,L,h_,r0) in enumerate(roots): Q,R,k=root_path(b+[0,0,10],a,Rs[0]*.95,L,h_,r0,seed*31+i,ground=height); parts.append((f'Root{i}',limb(Q,R,k,seed+60+i,w=6,asp=3.6,depth=.28,pal=pal if not silver else PALE)))
    z0=G(x,y); grow(name,parts,lambda n,V,N:moss*np.clip(ss(.35,.95,.60*noise3(V,.028,seed)+.95*np.exp(-np.maximum(V[:,2]-z0,0)/(18 if silver else 46))+.35*(N@SD)),0,1)*(V[:,2]<420) if n=='Trunk' else moss*ss(.25,.85,N[:,2]+.5*noise3(V,.03,6))*(0. if silver and n[0]=='L' else 1.))
    n,R,size,a=leaf; put(crown(name+'_Leaves',tips,R,n,veg,seed,size,a),'FarTrees',name=name+'_Leaves'); return tr,ts,parts
SD=nrm(np.array([-.75,-.35,.45])); rt=lambda n,L,h_,r0,ph=0.:[(ph+i*6.283/n+.25*math.sin(i*3.),L*(1+.25*math.sin(i*2.1)),h_,r0) for i in range(n)]
lean=trunk('LeaningTree',215,430,[(0,0,0),(-26,0,110),(-92,6,250),(-176,12,400),(-236,20,570),(-262,30,820)],[33,30,27,24,19,12],[(300,2.9,250,120,13),(330,.5,240,190,12),(455,-2.2,230,110,11),(560,.2,230,150,9)],rt(7,150,62,15,.3),seed=5)
trunk('PaleGiant',430,235,[(0,0,0),(6,0,130),(22,6,300),(16,14,520),(44,20,860)],[34,29,26,22,15],[(395,-2.45,390,60,13),(470,2.8,260,150,11),(520,-.4,260,140,11),(610,1.6,220,150,9)],rt(6,120,50,13,.1),silver=True,seed=21,leaf=(8000,72,(8,15),.62),moss=.75)
trunk('PaleGiant2',600,400,[(0,0,0),(-10,0,140),(-28,6,320),(-18,10,560),(-46,20,880)],[27,23,20,17,11],[(420,-2.8,260,130,10),(520,.3,230,130,9),(600,2.4,220,140,8)],rt(5,100,42,11,.5),silver=True,seed=22,leaf=(4500,66,(8,15),.6),moss=.7)
trunk('PaleGiant3',300,620,[(0,0,0),(8,0,160),(2,6,340),(28,10,600),(20,20,900)],[24,20,18,15,10],[(430,3.0,240,130,9),(540,.1,230,130,8)],rt(5,90,40,10,.9),silver=True,seed=23,leaf=(4000,66,(9,16),.5),moss=.6,res=2.)
trunk('LeftTree',-560,250,[(0,0,0),(10,0,120),(-8,6,260),(30,10,430),(74,20,640),(80,20,860)],[30,26,23,20,16,10],[(290,-.6,290,130,12),(380,2.4,240,150,11),(490,-.1,250,140,10),(560,-2.4,220,120,8)],rt(6,130,52,14,.2),seed=9,leaf=(6500,70,(9,16),.45))
# thin pale saplings on the right, bent by the light
parts=[]; tips=[]
for i,(x,y,h_,lx,ly,r0) in enumerate(((282,150,430,46,-20,3.8),(318,92,360,-40,14,3.0),(352,170,520,24,10,4.6),(395,96,470,70,-10,4.0),(330,215,560,-60,20,4.4),(470,130,500,-30,-30,4.2),(505,60,380,46,0,3.0),(262,232,480,-34,10,3.6))):
    b=np.array([x,y,G(x,y)-4.]); tr,ts=path([b,b+[lx*-.25,ly*.1,h_*.25],b+[lx*.15,ly*.4,h_*.55],b+[lx,ly,h_]],1.5); parts.append((f'S{i}',pale(tr,r0*np.linspace(1.15,.28,len(tr)),ts,60+i,res=.8)))
    for k,f in enumerate((.42,.56,.68,.8,.9)): p=tr[int(len(tr)*f)]; a=rng.random()*6.28; L=h_*.22*rng.uniform(.6,1.2); d=np.array([math.cos(a),math.sin(a),0]); q,s=path([p,p+d*L*.5+up*L*.25,p+d*L+up*L*.7],2.); parts.append((f'T{i}{k}',limb(q,np.linspace(r0*.4,.35,len(q)),s,90+k,w=4,res=1.2,depth=.1,pal=PALE))); tips.append(q[-1])
    tips.append(tr[-1])
grow('Saplings',parts); put(crown('Saplings_Leaves',tips,30,3600,veg,71,(6,11),.8),'FarTrees',name='Saplings_Leaves')
# bare dark saplings and twigs on the left
B=Build(); r=np.random.default_rng(14)
def twig(p,d,L,R,dep):
    n=9; k=np.cumsum(r.normal(0,.13,(n,3)),0); D=nrm(d+k+up*np.linspace(0,.35,n)[:,None]); Q=p+np.r_[[[0,0,0]],np.cumsum(D[:-1]*L/(n-1),0)]; V,F=tube(Q,R*np.linspace(1,.38 if dep else .15,n),7 if R>1 else 5); B.add(V,F,rgb(70,56,48)*r.uniform(.8,1.25),0,np.repeat(np.linspace(0,.35,n),7 if R>1 else 5))
    if dep:
        for _ in range(r.integers(2,5)): j=r.integers(3,n); s=nrm(r.normal(size=(1,3))*[1,1,.4])[0]; twig(Q[j],nrm((D[j]*.7+s*.8)[None])[0],L*r.uniform(.35,.62),R*.52,dep-1)
for x,y,h_,R in ((-300,62,200,2.4),(-338,96,270,3.1),(-262,120,170,2.),(-420,70,240,2.8),(-388,150,300,3.4),(-470,120,220,2.5),(610,40,210,2.4)): twig(np.array([x,y,G(x,y)-4.]),nrm(np.array([[r.normal(0,.12),r.normal(0,.1),1.]]))[0],h_,R,3)
put(B.mesh('BareSaplings',bark),'FarTrees',name='BareSaplings')
# broken old posts with moss
parts=[]
for i,(x,y,h_,R,lx) in enumerate(((-176,96,142,6.5,8),(236,66,150,7.5,-10),(-540,60,170,8,14),(-232,-70,64,6,-14))):
    b=np.array([x,y,G(x,y)-12.]); tr,ts=path([b,b+[lx*.3,0,h_*.4],b+[lx,3,h_+12]],1.2); V,F,N,C=limb(tr,R*np.interp(ts,[0,12,h_],[1.45,1.05,.72]),ts,200+i,w=5,asp=4,depth=.35,twist=.8,pal=OAK,res=.8); sd=len(V)//len(tr); th=np.arange(sd)/sd*6.283; j=len(tr)-1; V=V.reshape(len(tr),sd,3); k=ss(.82,1.,np.linspace(0,1,len(tr)))[:,None]; V[...,2]+=k*(9*np.abs(np.sin(th*2.5+i))+5*np.sin(th*7))[None]*1.3; parts.append((f'P{i}',(V.reshape(-1,3),F,N,C*.8)))
    t=tr[-1]; q=t+[0,0,-2]; a=np.arange(sd)/sd*6.283; V=np.r_[[q],np.stack([t[0]+R*.7*np.cos(a),t[1]+R*.7*np.sin(a),np.full(sd,t[2]-1)],1)]; F=np.stack([np.zeros(sd,int),1+np.arange(sd),1+(np.arange(sd)+1)%sd,1+(np.arange(sd)+1)%sd],1); parts.append((f'Cap{i}',(V,F,np.tile(up,(sd+1,1)),np.tile(rgb(110,84,58),(sd+1,1)))))
grow('OldPosts',parts,lambda n,V,N:.95*ss(.30,.9,.6*noise3(V,.06,3)+.5*(N@SD)+.45*np.exp(-np.maximum(V[:,2],0)/30)) if n[0]=='P' else 0*V[:,2],3.,1.3)
# driftwood, half in the water
DRIFT=dict(crack=rgb(52,42,34),lo=rgb(112,102,86),hi=rgb(166,154,130),odd=rgb(140,112,84))
b=np.array([-330.,-64,4.]); tr,ts=path([b,b+[60,-24,9],b+[130,-40,7],b+[214,-74,-5],b+[262,-96,-16]],1.3); R=np.interp(ts,[0,14,120,280],[13,15,12.5,7]); parts=[('Drift',limb(tr,R,ts,44,w=3.6,asp=12,depth=.36,twist=.35,pal=DRIFT,res=.6))]
for i,(f,d,L,r0) in enumerate(((.34,(.35,-.25,.9),74,4.6),(.55,(.6,.5,.6),52,3.6),(.12,(-.5,-.5,.7),46,4.4),(.02,(-.8,.3,.5),40,5.))): d=np.array(d); p=tr[int(len(tr)*f)]; q,s=path([p,p+d*L*.5+[4,0,0],p+d*L+up*L*.12],1.3); parts.append((f'D{i}',limb(q,np.linspace(r0,1.,len(q)),s,50+i,w=2.4,asp=11,depth=.34,pal=DRIFT,res=.6)))
grow('Driftwood',[(n,(V,F,N,C*np.where(V[:,2:3]<3.5,.45,.92))) for n,(V,F,N,C) in parts],lambda n,V,N:.9*ss(.55,1.05,N[:,2]*.9+.55*noise3(V,.05,9))*(V[:,2]>4),7.,1.)
# ---------- things we already have, planted again ----------
def tint(name,src,mul,add=0.):
    me=ME[src].copy(); me.name=name; a=me.color_attributes['col'].data; c=np.empty(len(a)*4,np.float32); a.foreach_get('color',c); c=c.reshape(-1,4); c[:,:3]=c[:,:3]*mul+np.asarray(add)*c[:,:3].mean(1,keepdims=True); a.foreach_set('color',c.ravel()); return me
soft=tint('Bush_Light','Shrub_C',(1.55,1.45,1.05),(.25,.22,0)); fresh=tint('Bush_Fresh','Shrub_A',(1.10,1.08,.95))
for me,x,y,s in ((soft,286,330,1.28),(soft,150,400,.95),(soft,410,430,1.35),(fresh,214,300,1.0),(fresh,520,190,1.1),(ME['Shrub_C'],720,240,1.2),(ME['Shrub_A'],-640,170,1.1),(ME['Shrub_B'],-450,260,1.1),(ME['Shrub_B'],-690,330,1.4),(ME['Shrub_C'],-800,420,1.3),(ME['Shrub_B'],600,90,1.)): put(me,'FarPlants',(x,y,G(x,y)-3),rng.random()*6.28,s)
for n,x,y,s in (('Fern_A',-140,150,.9),('Fern_C',320,130,1.),('Fern_B',246,128,1.),('Fern_A',400,150,1.1),('Fern_C',-500,170,1.1),('Fern_B',-330,170,1.),('Broadleaf_A',382,60,1.),('Broadleaf_C',-232,70,.8),('Broadleaf_B',300,40,.9)): put(ME[n],'FarPlants',(x,y,G(x,y)-1),rng.random()*6.28,s)
for n,x,y,s in (('Cattail_A',-362,-34,1.),('Cattail_C',-404,-52,1.05),('Cattail_B',-322,-26,.9),('Cattail_C',-455,-30,1.),('Cattail_A',476,-40,1.),('Cattail_B',520,-46,1.05),('Cattail_C',-760,-50,1.1),('Cattail_A',760,-46,1.),('Cattail_B',-505,-405,.8),('Cattail_A',-540,-440,.8)): y2=y+shore(x)*(y>-200); put(ME[n],'FarPlants',(x,y2,0),rng.random()*6.28,s)
def again(me,x,y,z,s=1.,rot=0.,name=None):                               # these meshes were built in place: turn them round their own middle
    p=Vector((me.get('px',0.),me.get('py',0.),0)); zz=min(v.co.z for v in me.vertices) if z is not None else 0; o=bpy.data.objects.new(name or me.name,me); coll('FarPlants').objects.link(o); o.matrix_world=Matrix.Translation((x,y,z))@Matrix.Rotation(rot,4,'Z')@Matrix.Scale(s,4)@Matrix.Translation(-p-Vector((0,0,zz))); return o
rk=[m for m in ME if m.name.startswith('Rock') and 'Moss' not in m.name and m.use_fake_user]
print('rocks to reuse',[m.name for m in rk][:8])
if rk:
    mo={m.name.replace('_Moss',''):m for m in ME if m.name.startswith('Rock_Moss')}
    for i,(x,y,s,z) in enumerate(((-118,-58,1.1,-9),(-76,-84,.8,-9),(-150,-86,.7,-8),(142,-40,.7,-6),(-28,-46,.55,-7),(330,-96,.9,-10),(-262,18,.9,3))):
        a_=rk[i%len(rk)]; ro=again(a_,x,y,z,s,i*1.9,'FarRock'); mm=mo.get(a_.name)
        if mm: om=bpy.data.objects.new('FarRock_Moss',mm); coll('FarPlants').objects.link(om); om.matrix_world=ro.matrix_world.copy()

# ---------- pads, lilies, floating leaves ----------
def curl(name,src,seed,fold,c1):
    """a pad with one side lifted out of the water, so its dark underside shows"""
    me=ME[src].copy(); me.name=name; n=len(me.vertices); co=np.empty(n*3,np.float32); me.vertices.foreach_get('co',co); co=co.reshape(-1,3); R=np.hypot(co[:,0],co[:,1]).max(); q=np.maximum(co[:,0]+R*.15,0); A=fold*q/(R*1.15); co[:,0]=np.where(q>0,-R*.15+np.sin(A)/np.maximum(fold/(R*1.15),1e-6),co[:,0]); co[:,2]+=(1-np.cos(A))/max(fold/(R*1.15),1e-6)+.05*R*np.sin(co[:,1]/R*3+seed)*(q/R); me.vertices.foreach_set('co',co.ravel()); me.update(); return me
CU=[curl('PadCurl_A','Pad_0',1,1.5,0),curl('PadCurl_B','Pad_4',2,1.15,0),curl('PadCurl_C','Pad_1',3,1.9,0)]; PR=[30,24,34,20,27,22,38,17]
used=[(0,-178,34),(262,-420,62),(320,-440,56),(-250,-110,30)]; cnt=0
def ok(x,y,R): return y<shore(x)-30-R*.6 and all((x-a)**2+(y-b_)**2>(.90*(R+c_))**2 for a,b_,c_ in used)
hand=[(-62,-240,6,1.),(58,-226,2,1.),(-20,-292,0,1.05),(66,-306,4,1.),(-110,-318,6,1.05),(8,-372,2,1.1),(-70,-398,0,1.),(92,-392,6,1.),(-160,-256,3,1.),(118,-172,0,1.),(150,-236,1,1.),(-86,-176,4,1.),(70,-128,3,1.),(-128,-128,2,.9),(20,-104,1,.9),(-40,-122,5,1.),(-190,-196,0,1.),(170,-120,6,.8),(-230,-352,4,1.),(-16,-452,4,1.1)]
for x,y,i,s in hand: used.append((x,y,PR[i]*s)); put(ME[f'Pad_{i}'],'FarPads',(x,y,rng.uniform(.1,.6)),rng.random()*6.28,s,(rng.normal(0,.02),rng.normal(0,.02))); cnt+=1
for x,y,i,s,ro in ((-150,-380,0,1.,2.6),(-196,-300,1,1.,.4),(112,-262,2,.95,1.2),(-118,-212,1,.85,3.6),(44,-420,0,.8,5.)):
    used.append((x,y,20)); put(CU[i],'FarPads',(x,y,.4),ro,s)
for _ in range(1500):
    c=rng.integers(9); x=(-330,-180,190,330,-60,-640,700,-250,120)[c]+rng.normal(0,95); y=(-170,-140,-150,-190,-110,-200,-190,-420,-330)[c]+rng.normal(0,55); i=rng.integers(8); s=rng.uniform(.6,1.0); R=PR[i]*s
    if not ok(x,y,R): continue
    used.append((x,y,R)); put(ME[f'Pad_{i}'],'FarPads',(x,y,rng.uniform(0,.5)),rng.random()*6.28,s,(rng.normal(0,.02),rng.normal(0,.02))); cnt+=1
    if rng.random()<.13: f=['SmallLily_White','SmallLily_Pink','SmallLily_HalfOpen','LilyBud'][rng.integers(4)]; a=rng.random()*6.28; put(ME[f],'FarPads',(x+R*math.cos(a),y+R*math.sin(a),rng.uniform(2,6)),rng.random()*6.28,rng.uniform(.8,1.1),(rng.normal(0,.14),rng.normal(0,.14)))
n=150; x,y=rng.normal(0,230,n),rng.uniform(-480,120,n); z=np.maximum(height(x,y),0)+.9; a=rng.random(n)*6.28; pal_=np.array([rgb(206,160,62),rgb(168,104,48),rgb(150,166,70)]); V,F,C=ovals(np.c_[x,y,z],np.c_[np.cos(a),np.sin(a),0*a],up+rng.normal(0,.12,(n,3)),rng.uniform(4,8,n),pal_[rng.integers(3,size=n)]); put(mesh('FloatingLeaves',V,F,C,veg,sway=0.),'FarPads',name='FloatingLeaves')
# hanging moss and vines from the leaning tree and the pale tree's long branch
q=[]; r_=np.random.default_rng(6); x=r_.uniform(-430,450,260); e=r_.normal(-34,34,260); y=e+shore(x); k=height(x,y)<12; put(pebbles('Pebbles_Far',np.stack([x,y,height(x,y)+.4],1)[k],(.9+3.0*r_.random(260)**3)[k],9),'Stage',name='Pebbles_Far')
hm=[m for m in ME if m.name.startswith('HangingMoss')]; vn=[m for m in ME if m.name.startswith('Vine')]
def hang(src,parts,name,ks,fr,seed):
    r=np.random.default_rng(seed); V=dict(parts)[name][0]
    for k,f in zip(ks,fr):
        a,b=np.argsort(np.linalg.norm(V[:,:2]-V[0,:2],axis=1))[[int(len(V)*f),-1]]; p=V[a]; me=src[k%len(src)]; top=max(v.co.z for v in me.vertices); q=Vector((me.get('px',0.),me.get('py',0.),top)); o=bpy.data.objects.new('Far_'+me.name,me); coll('FarPlants').objects.link(o); o.matrix_world=Matrix.Translation(Vector(p)+Vector((0,0,2)))@Matrix.Rotation(r.random()*6.28,4,'Z')@Matrix.Scale(r.uniform(.8,1.15),4)@Matrix.Translation(-q)
if hm: hang(hm,lean[2],'Limb0',(0,1,2,0),(.3,.5,.7,.88),1); hang(hm,lean[2],'Limb2',(1,2,0),(.35,.6,.85),2)
for m in ME: m.use_fake_user=False
sc['girl_spot']=(0.,-178.,G(0,-178)); sc['tiger_spot']=(48.,118.,G(48,118)); sc.name='FarBank'
bpy.data.orphans_purge(do_recursive=True); bpy.ops.wm.save_as_mainfile(filepath=OUT,compress=True); print('saved far bank: pads',cnt,'girl depth %.0f cm'%-G(0,-178),'tiger ground %.0f'%G(48,118),'verts',sum(len(m.vertices) for m in ME))
