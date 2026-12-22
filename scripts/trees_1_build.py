"""blender -b environment.blend --python trees_1_build.py -- <out.blend> : close-up trees with real bark and roots (clip 4). Run after vines_1_build.py. Safe to re-run."""
import bpy,sys,os,math,numpy as np
sys.path.insert(0,os.path.dirname(__file__)); from env_lib import *; from tree_lib import *
OUT=sys.argv[-1]; rng=np.random.default_rng(7); veg,bark=bpy.data.materials['Foliage'],bpy.data.materials['Bark']; tot=0; feet=[]
if bpy.data.collections.get('CloseTrees'):
    for o in list(bpy.data.collections['CloseTrees'].objects): bpy.data.objects.remove(o,do_unlink=True)
for o in list(bpy.data.objects):                                # the old plain tree that stood in this spot
    if o.name.startswith('Tree') and abs(o.location.x+900)<2 and abs(o.location.y-640)<2: bpy.data.objects.remove(o,do_unlink=True)
# move the older shrubs out of this corner, to the back and sides
spots=iter([(-1500,640,1.5),(-1180,720,1.5),(-760,740,1.4),(-430,640,1.3),(-1620,420,1.3),(-1420,760,1.6),(-560,800,1.5),(-960,800,1.6),(-1700,250,1.2),(-1560,130,1.)])
for o in sorted(bpy.data.objects,key=lambda o:o.name):
    if o.name.split('.')[0][:5] in ('Shrub','Broad') and -1450<o.location.x<-470 and 70<o.location.y<600:
        q=next(spots,None); print('moved',o.name,tuple(round(c) for c in o.location),'->',q)
        if q: o.location=(q[0],q[1],float(height(q[0],q[1]))-2); o.scale=(q[2],)*3
def add(name,parts,x,y,mossmask,density=2.6,h=1.5):
    """join limbs, grow moss, place"""
    global tot; J,M=[],[]
    for nm,(V,F,N,C) in parts: mk=np.clip(mossmask(nm,V,N),0,1); V,C=mossy(V,N,C,mk); J.append((V,F,N,C)); M.append(mk)
    V,F,N,C=join(J); mk=np.concatenate(M); put(mesh(name,V,F,C,bark),'CloseTrees',name=name)
    if mk.max()>.05: me,n=moss_on(name+'_Moss',V,F,N,mk,veg,density,h,seed=len(name)); put(me,'CloseTrees',name=name+'_Moss'); tot+=n
def limbs(tr,ts,Rt,spec,seed,**kw):
    """spec: (height on trunk, world angle, length, rise, radius) -> side limbs + crown centres"""
    out,tips=[],[]; r=np.random.default_rng(seed)
    for i,(h,a,L,z,r0) in enumerate(spec):
        q=int(np.searchsorted(ts,h)); d=np.array([math.cos(a),math.sin(a),0]); s=np.array([-d[1],d[0],0]); p=tr[q]; k=r.normal(0,.12,3); P,sl=path([p,p+d*L*.22+[0,0,z*.42],p+d*L*.5+s*L*k[0]+[0,0,z*.62],p+d*L*.78+s*L*k[1]+[0,0,z*.92],p+d*L+s*L*k[2]+[0,0,z]],2.2); R=r0*(1-.80*np.linspace(0,1,len(P)))+r0*.45*np.exp(-sl/(r0*2)); out.append((f'Limb{i}',limb(P,R,sl,seed+i,res=1.8,**kw))); tips+=[P[int((len(P)-1)*f)]+r.normal(0,18,3) for f in (.62,.78,.9,1.)]
    return out,tips
def roots(base,spec,Rt,seed,**kw):
    out=[]
    for i,(a,L,h,r0,fk) in enumerate(spec):
        P,R,k=root_path(base,a,Rt,L,h,r0,seed+i); out.append((f'Root{i}',limb(P,R,k,seed+i,**kw))); feet.append(np.c_[P[:,:2],R])
        for j in range(fk):                                    # forks
            q=int(len(P)*(.34+.17*j)); t=P[q+3]-P[q-3]; b=math.atan2(t[1],t[0])+(.62 if (i+j)%2 else -.62); L2=L*(.58-.12*j); u=np.linspace(0,1,120); g=np.random.default_rng(seed*7+i+j); lat=L2*.13*np.sin(u*5+g.random()*6)*u; X=P[q,0]+math.cos(b)*L2*u-math.sin(b)*lat; Y=P[q,1]+math.sin(b)*L2*u+math.cos(b)*lat; R2=R[q]*.74*(1-u)**.65+.8; Z=height(X,Y)+(P[q,2]-height(P[q,0],P[q,1]))*np.exp(-u*5)+R2*.25*(1-u)-R2*.6*u-6*ss(.82,1,u); P2=np.stack([X,Y,Z],1); s2=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P2,axis=0),axis=1))]; e=np.r_[np.arange(0,s2[-1],1.3),s2[-1]]; P2=np.stack([np.interp(e,s2,P2[:,m]) for m in range(3)],1); R2=np.interp(e,s2,R2); out.append((f'Fork{i}{j}',limb(P2,R2,e,seed+20+i+j,**kw))); feet.append(np.c_[P2[:,:2],R2])
    return out
G=lambda x,y:float(height(x,y))
# ---------- 1 the old giant: huge trunk, buttress roots, knots, moss, shelf mushrooms ----------
x,y=-820,340; b=np.array([x,y,G(x,y)-12.]); spec=[(-2.55,250,120,24,2),(-1.75,215,105,22,1),(-1.05,240,125,25,2),(-.25,230,100,21,1),(.75,190,95,20,0),(1.9,180,95,20,0),(2.85,230,110,22,1)]
tr,ts=path([b,b+[-4,0,120],b+[4,6,260],b+[-10,12,430],b+[-34,24,640],b+[-40,40,900]],1.3,370); Rt=np.interp(ts,[0,60,330,900],[62,57,50,36]); P=[('Trunk',limb(tr,Rt,ts,3,w=12,asp=3.3,depth=.36,twist=.12,lobes=[(a,r*1.25,h*1.9) for a,_,h,r,_ in spec],knots=[(1.05,168,15,.55),(2.2,262,12,.6),(5.2,120,10,.5)]))]; P+=roots(b+[0,0,12],spec,62,40,w=8,asp=3.8,depth=.30); L,tp=limbs(tr,ts,Rt,[(330,-2.6,330,170,22),(420,-.3,380,190,24),(470,2.3,300,170,20),(560,-1.5,300,190,18),(700,.8,280,190,16)],50,w=9,asp=3.6,depth=.30); P+=L
sd=nrm(np.array([-.75,-.35,.45])); add('OldGiant',P,x,y,lambda n,V,N:ss(.36,.98,.62*noise3(V,.021,5)+.95*np.exp(-np.maximum(V[:,2]-G(x,y),0)/42)*(.6+.6*np.maximum(N[:,2],0))+.50*(N@sd))*(V[:,2]<420) if n=='Trunk' else ss(.18,.78,N[:,2]+.55*noise3(V,.03,6))*(V[:,2]<560)); put(crown('OldGiant_Leaves',tp+[tr[-1]],85,9000,veg,1,(10,18)),'CloseTrees',name='OldGiant_Leaves'); giant=(tr,ts,Rt); TV=np.concatenate([v[0] for n_,v in P if n_=='Trunk' or n_[:4]=='Root'])
# ---------- 2 the stilt tree: stands on arched roots with a gap below ----------
x,y=-1150,310; b=np.array([x,y,G(x,y)]); tr,ts=path([b+[2,0,92],b+[0,0,150],b+[8,4,270],b+[-12,0,400],b+[14,10,560],b+[30,20,800]],1.3,300); Rt=np.interp(ts,[0,14,40,90,240,720],[9,24,35,33,27,16]); P=[('Trunk',limb(tr,Rt,ts,8,w=8,asp=3.6,depth=.33,twist=.45,knots=[(1.1,120,9,.6)],pal=WARM))]; r=np.random.default_rng(12)
for i in range(17):
    big=i%3==0; a=i/17*6.283+r.normal(0,.20); rx=r.uniform(80,128) if big else r.uniform(34,112); z0=r.uniform(140,190) if big else r.uniform(98,165); r0=r.uniform(12,16.5) if big else r.uniform(3.2,8.); c=np.array([math.cos(a),math.sin(a),0]); s_=np.array([-c[1],c[0],0]); u=np.linspace(0,1,150); k=np.minimum(u/.62,1); d=12+rx*np.sin(k*math.pi/2)**1.15+np.maximum(u-.62,0)*r.uniform(150,300); w_=r.normal(0,26)*np.sin(u*3.6)+r.uniform(4,10)*np.sin(u*r.uniform(8,14)+i)*u; Q=b+c*d[:,None]+s_*w_[:,None]; zz=z0*np.cos(k*math.pi/2)**.85; R=r0*(.62+.75*np.exp(-u*5)+.22*np.exp(-((u-.60)/.12)**2)+.10*np.sin(u*19+i))*(1-.82*ss(.62,1,u)); Q[:,2]=height(Q[:,0],Q[:,1])+zz+R*.3*(1-ss(.6,1,u))-(R*.8+3)*ss(.72,1,u); s2=np.r_[0,np.cumsum(np.linalg.norm(np.diff(Q,axis=0),axis=1))]; e=np.r_[np.arange(0,s2[-1],1.3),s2[-1]]; Q=np.stack([np.interp(e,s2,Q[:,m]) for m in range(3)],1); Q[:-1]=smooth(Q[:-1],12); R=np.interp(e,s2,R); P.append((f'Stilt{i}',limb(Q,R,e,60+i,w=7.5 if big else 5,asp=4.6,depth=.30,twist=.5,pal=WARM))); feet.append(np.c_[Q[:,:2],R][Q[:,2]<30])
L,tp=limbs(tr,ts,Rt,[(230,-2.9,260,130,13),(330,.2,280,150,14),(430,-1.3,240,150,12),(520,1.8,220,150,11)],70,w=7,asp=3.8,depth=.28,pal=WARM); P+=L
add('StiltTree',P,x,y,lambda n,V,N:ss(.05,.62,N[:,2]*.95+.60*noise3(V,.032,9)+.25*ss(60,150,V[:,2]))*(V[:,2]<430) if n!='Trunk' else ss(.45,1.,.75*noise3(V,.028,4)+.55*np.exp(-np.abs(V[:,2]-140)/40)+.35*(N@sd))*(V[:,2]<360)); put(crown('StiltTree_Leaves',tp+[tr[-1]],70,6500,veg,2,(9,16),.6),'CloseTrees',name='StiltTree_Leaves')
# ---------- 3 the forked, twisted tree ----------
x,y=-640,500; b=np.array([x,y,G(x,y)-10.]); spec=[(-2.3,170,70,15,1),(-1.3,190,80,16,1),(-.3,150,62,14,0),(.9,130,60,13,0),(2.1,130,60,13,0),(3.1,160,72,15,1)]
tr,ts=path([b,b+[8,-4,90],b+[-12,2,190],b+[-52,6,320],b+[-70,14,500],b+[-130,30,760]],1.3,320); Rt=np.interp(ts,[0,50,170,220,760],[40,36,33,24,13]); P=[('Trunk',limb(tr,Rt,ts,15,w=9.5,asp=3.6,depth=.35,twist=.75,lobes=[(a,r_*1.2,h*1.9) for a,_,h,r_,_ in spec],knots=[(1.5,112,12,.7)],pal=WARM))]; q=tr[int(np.searchsorted(ts,150))]; t2,s2=path([q-[0,0,20],q+[26,0,50],q+[66,-8,130],q+[74,-4,280],q+[120,10,560]],1.3,260); R2=np.interp(s2,[0,60,560],[25,22,11]); P.append(('Trunk2',limb(t2,R2,s2,16,w=8.5,asp=3.6,depth=.34,twist=.6,pal=WARM))); P+=roots(b+[0,0,10],spec,38,80,w=7,asp=3.8,depth=.30,pal=WARM)
L,tp=limbs(tr,ts,Rt,[(400,-2.7,220,130,10),(520,1.9,200,130,9)],90,w=6,asp=3.8,depth=.28,pal=WARM); P+=L; L,t3=limbs(t2,s2,R2,[(280,-.4,230,130,10),(390,-1.8,200,130,9)],95,w=6,asp=3.8,depth=.28,pal=WARM); P+=L
add('ForkTree',P,x,y,lambda n,V,N:ss(.42,1.,.70*noise3(V,.026,7)+.85*np.exp(-np.maximum(V[:,2]-G(x,y),0)/36)+.40*(N@sd))*(V[:,2]<380) if n[:5]=='Trunk' else ss(.20,.80,N[:,2]+.5*noise3(V,.03,8))*(V[:,2]<480)); put(crown('ForkTree_Leaves',tp+t3+[tr[-1],t2[-1]],70,6500,veg,3,(9,16)),'CloseTrees',name='ForkTree_Leaves')
# ---------- 4 slim silver trees ----------
for i,(x,y,r0,lx,ly) in enumerate(((-985,520,13,20,10),(-1035,565,10,-46,6),(-930,600,15,30,-10),(-1330,520,14,-20,10),(-470,360,11,30,20),(-1290,190,11,-30,-14))):
    b=np.array([x,y,G(x,y)-6.]); tr,ts=path([b,b+[lx*.2,ly*.1,150],b+[lx*.3,ly*.5,330],b+[lx,ly,560],b+[lx*1.3,ly*1.5,780]],1.4,320); Rt=r0*np.interp(ts,[0,14,60,780],[1.42,1.18,1.,.42]); sp=[(a+i,70+14*k,34,r0*.30,0) for k,a in enumerate((-2.4,-1.2,-.1,1.4,2.8))]; P=[('Trunk',pale(tr,Rt,ts,20+i,res=.9,lobes=[(a_,r_*1.5,h_*1.7) for a_,_,h_,r_,_ in sp]))]; ro=[]
    for k,(a,L,h,rr,_) in enumerate(sp): p,R,e=root_path(b+[0,0,6],a,r0*1.2,L,h,rr,200+10*i+k); ro.append((f'Root{k}',limb(p,R,e,200+k,w=4,asp=4,depth=.2))); feet.append(np.c_[p[:,:2],R])
    P+=ro; tp=[]
    for k,(h,a) in enumerate(((300,-2.5),(380,.1),(450,-1.2),(530,2.2),(610,-.4))): q=tr[int(np.searchsorted(ts,h))]; d=np.array([math.cos(a+i),math.sin(a+i),0]); L=rng.uniform(90,170); p,e=path([q,q+d*L*.4+[0,0,L*.35],q+d*L+[0,0,L*.7]],2.5); P.append((f'Limb{k}',pale(p,np.linspace(r0*.34,1.2,len(p)),e,300+k,res=.9))); tp+=[p[int(len(p)*.7)],p[-1]]
    add(f'SilverTree_{i}',P,x,y,lambda n,V,N:.9*ss(.35,.95,.55*noise3(V,.05,i)+1.05*np.exp(-np.maximum(V[:,2]-G(x,y),0)/11)),2.8,1.3); put(crown(f'SilverTree_{i}_Leaves',tp+[tr[-1]],48,2600,veg,30+i,(7,12),.75),'CloseTrees',name=f'SilverTree_{i}_Leaves')
# ---------- shelf mushrooms on the giant, small mushrooms in the moss ----------
B=Build(); tr,ts,Rt=giant
for k,(a,h,sz) in enumerate(((-1.52,128,19),(-1.72,146,13),(-1.40,158,15),(-1.62,172,10),(-1.36,182,8),(-2.2,214,13),(-2.05,228,9))):
    q=int(np.searchsorted(ts,h)); d=np.array([math.cos(a),math.sin(a),0]); s=np.array([-d[1],d[0],0]); w_=TV-tr[q]; n_=(np.abs(w_[:,2])<3)&(np.abs(w_@s)<sz*.55)&(w_@d>0); c=tr[q]+d*(np.percentile((w_@d)[n_],30)-sz*.22); u=np.linspace(0,1,12); t=np.linspace(-1.62,1.62,36); w=1+.07*np.sin(t*5+k)+.04*np.sin(t*11); U,Tt=np.meshgrid(u,t,indexing='ij'); X=(U*w)[...,None]*(np.cos(Tt)[...,None]*d*sz*.95+np.sin(Tt)[...,None]*s*sz)
    top=c+X+up*((1-U)*sz*.34+.10*sz*(1-U**2)+1.2*np.sin(U*15)*U*(1-U))[...,None]; bot=c+X-up*((1-U)*sz*.42+.12*sz*np.sqrt(np.maximum(1-U**2,0)))[...,None]; band=.5+.5*np.sin(U*13+k); col=rgb(150,86,44)*(1-band[...,None])+rgb(214,160,92)*band[...,None]; e=ss(.86,.97,U)[...,None]; col=col*(1-e)+rgb(226,204,160)*e; B.add(top.reshape(-1,3),grid(12,36),col.reshape(-1,3)); B.add(bot.reshape(-1,3),grid(12,36)[:,::-1],rgb(186,160,122))
def shroom(p,h,r,c0,lean):
    u=np.linspace(0,1,8)[:,None]; P=p+up*h*u+np.array([*lean,0])*u**2; V,F=tube(P,r*np.linspace(.26,.17,8),9); B.add(V,F,rgb(240,228,204)); a=np.linspace(0,1.72,12); t=np.linspace(0,2*math.pi,22,endpoint=False); A,Tt=np.meshgrid(a,t,indexing='ij'); rr=r*np.sin(np.minimum(A,1.57))*(1-.14*np.maximum(A-1.5,0)*5); V=P[-1]+np.stack([rr*np.cos(Tt),rr*np.sin(Tt),r*.62*np.cos(A)],-1); k=ss(.2,1.6,A)[...,None]; B.add(V.reshape(-1,3),grid(12,22,0,True),(c0*(1-k)+(c0*.45+rgb(250,226,170)*.55)*k).reshape(-1,3))
for cx,cy,n,s in ((-905,232,9,1.),(-778,222,7,.9),(-1095,232,6,.8),(-690,418,6,.8),(-960,300,5,.8)):
    for _ in range(n): px,py=cx+rng.normal(0,9),cy+rng.normal(0,7); sz=rng.uniform(1.6,4.2)*s; shroom(np.array([px,py,G(px,py)-1.]),sz*rng.uniform(2.4,3.6)+3,sz,rgb(206,104,52) if rng.random()<.7 else rgb(226,160,84),rng.normal(0,1.6,2))
put(B.mesh('Mushrooms',bark),'CloseTrees',name='Mushrooms')
# sunbeams that would slice through a trunk are switched off
me=bpy.data.objects['Sunbeams'].data; k=len(me.vertices)//81; v=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get('co',v); v=v.reshape(k,81,3); g=np.empty(k*81,np.float32); me.attributes['glow'].data.foreach_get('value',g); g=g.reshape(k,81); off=0
for i in range(k):
    f=v[i].reshape(9,9,3); u=np.linspace(0,1,60)[:,None,None]; L=np.stack([np.interp(u[:,0,0]*8,np.arange(9),f[:,j,c]) for j in range(9) for c in range(3)],1).reshape(-1,3); L=L[L[:,2]<650]
    if any((np.hypot(L[:,0]-x,L[:,1]-y)<r).any() for x,y,r in ((-820,340,120),(-1150,310,110),(-640,500,110),(-440,135,70),(-610,330,130))): g[i]=0; off+=1
me.attributes['glow'].data.foreach_set('value',g.ravel()); print('beams off',off,'of',k)
# ---------- forest floor: thin the grass over the roots, leaf litter, twigs, ferns ----------
FT=np.concatenate(feet); cen=np.array([[-820,340,150],[-1150,310,135],[-640,500,95]])
for nm in ('Grass_Shore','Grass_Bank','Grass_Far'):
    me=bpy.data.objects[nm].data; v=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get('co',v); v=v.reshape(-1,5,3); p=v[:,0]; box=np.where((p[:,0]>-1560)&(p[:,0]<-380)&(p[:,1]>60)&(p[:,1]<760)&(p[:,2]>-100))[0]; hid=np.zeros(len(box),bool); shr=np.ones(len(box))
    for lo in range(0,len(FT),400): d=np.hypot(p[box,0][:,None]-FT[lo:lo+400,0],p[box,1][:,None]-FT[lo:lo+400,1])-FT[lo:lo+400,2]; m=d.min(1); hid|=m<2.5; shr=np.minimum(shr,.30+.70*ss(4,42,m))
    for cx,cy,rad in cen: d=np.hypot(p[box,0]-cx,p[box,1]-cy); hid|=(d<rad)&(rng.random(len(box))<.80)
    w=v[box]; w=w[:,:1]+(w-w[:,:1])*np.where(np.abs(shr[:,None,None])<.999,shr[:,None,None],1.); w[hid,:,2]=-300; v[box]=w; me.vertices.foreach_set('co',v.ravel()); me.update(); print(nm,'blades cleared',int(hid.sum()),'of',len(box))
n=5200; px=rng.uniform(-1500,-430,n); py=rng.uniform(110,700,n); near=np.min([np.hypot(px-cx,py-cy)/rad for cx,cy,rad in cen],0); q=rng.random(n)<np.where(near<1.35,1.,.35); px,py=px[q],py[q]; n=len(px); a=rng.random(n)*6.283; dr=np.stack([np.cos(a),np.sin(a),rng.normal(.05,.2,n)],1); col=np.array([rgb(176,112,46),rgb(140,84,42),rgb(206,156,66),rgb(120,92,52),rgb(150,150,62)])[rng.integers(5,size=n)]*rng.uniform(.7,1.15,(n,1)); V,F,C=ovals(np.stack([px,py,height(px,py)+rng.uniform(.5,2.2,n)],1),dr,up+rng.normal(0,.28,(n,3)),rng.uniform(5,10,n),col); put(mesh('LeafLitter',V,F,C,veg,sway=0.),'CloseTrees',name='LeafLitter')
B=Build()
for _ in range(90): px,py=rng.uniform(-1450,-450),rng.uniform(130,650); a=rng.random()*6.283; L=rng.uniform(16,60); u=np.linspace(-.5,.5,9); X=px+math.cos(a)*L*u-math.sin(a)*L*.10*np.sin(u*6); Y=py+math.sin(a)*L*u+math.cos(a)*L*.10*np.sin(u*6); V,F=tube(np.stack([X,Y,height(X,Y)+1.+rng.uniform(0,2)*u],1),np.linspace(1.2,.35,9)*rng.uniform(.6,1.4),6); B.add(V,F,rgb(110,88,68)*rng.uniform(.6,1.2))
put(B.mesh('Twigs',bark),'CloseTrees',name='Twigs')
# mossy soil under the big trees, so no bare flat ground shows
for i,(cx,cy,rad) in enumerate(cen):
    gx,gy=np.meshgrid(np.linspace(-1,1,110)*rad*1.45,np.linspace(-1,1,110)*rad*1.45,indexing='ij'); d=np.hypot(gx,gy)/rad; X,Y=cx+gx,cy+gy; bump=np.sin(X/13+np.sin(Y/17))*np.sin(Y/11+X/40); k=1-ss(.85,1.4,d+.12*bump); Z=height(X,Y)-3+k*(3.6+1.3*bump); V=np.stack([X,Y,Z],-1).reshape(-1,3); F=grid(110,110); nz=noise3(V,.035,i+3); m=ss(-.55,.30,nz)*k.ravel(); C=rgb(70,62,46)*(1-m[:,None])*(.85+.25*bump.reshape(-1,1))+(MOSS_LO*.55+MOSS_HI*.24)*m[:,None]; put(mesh(f'ForestFloor_{i}',V,F,C,bark),'CloseTrees',name=f'ForestFloor_{i}'); me,c=moss_on(f'FloorMoss_{i}',V,F,np.tile(up,(len(V),1)),m*(k.ravel()>.3),veg,1.3,2.0,seed=i); put(me,'CloseTrees',name=f'FloorMoss_{i}'); tot+=c
for k,x,y,s in (('A',-985,250,.75),('B',-700,215,.8),('A',-1290,330,.9),('B',-1010,430,.9),('C',-520,440,.8),('A',-745,560,.9),('B',-1240,460,.8),('C',-900,480,.8)): put(bpy.data.meshes['Fern_'+k],'CloseTrees',(x,y,G(x,y)-1),rng.random()*6.283,s,name='ForestFern')
bpy.data.orphans_purge(do_recursive=True); bpy.ops.wm.save_as_mainfile(filepath=OUT,compress=True); print('saved trees; moss tufts',tot,'| verts',sum(len(o.data.vertices) for o in bpy.data.collections['CloseTrees'].objects))
