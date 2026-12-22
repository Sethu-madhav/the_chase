"""blender -b environment.blend --python vines_1_build.py -- <out.blend> : hanging vines, climbing ivy, lianas, hanging moss, moss carpet. Safe to re-run."""
import bpy,sys,os,math,numpy as np
sys.path.insert(0,os.path.dirname(__file__)); from env_lib import *; from tree_lib import *
OUT=sys.argv[-1]; rng=np.random.default_rng(41); veg,bark=bpy.data.materials['Foliage'],bpy.data.materials['Bark']
for c in ('Vines','Moss','MossyTree'):
    if bpy.data.collections.get(c):
        for o in list(bpy.data.collections[c].objects): bpy.data.objects.remove(o,do_unlink=True)
def vine(name,L,seed,flowers=0):
    r=np.random.default_rng(seed); B=Build()
    for k in range(r.integers(2,4)):
        l=L*(1. if k==0 else r.uniform(.45,.85)); n=int(l/5.2); u=np.linspace(0,1,n); a=r.random()*6.28; off=r.normal(0,3.5,2)*(k>0); wob=lambda q:np.sin(u*l/q+r.random()*6.28); P=np.stack([off[0]+math.cos(a)*9*np.sin(u*2.2)+1.7*wob(16)+2.6*wob(37),off[1]+math.sin(a)*9*np.sin(u*2.2)+1.7*wob(18)+2.6*wob(41),-l*u+1.5*(1-u)],1); sw=3.2*(u*l/250)**1.15
        V,F=tube(P,np.linspace(.75,.20,n),6); B.add(V,F,np.repeat(rgb(96,92,54)*(1-u[:,None])+rgb(118,142,62)*u[:,None],6,0),0,np.repeat(sw,6))
        i=np.repeat(np.arange(1,n),2)[r.random(2*(n-1))<.80]; m=len(i); az=i*2.4+r.normal(0,.6,m); H=np.stack([np.cos(az),np.sin(az),0*az],1); sz=r.uniform(5.,9.2,m)*(1-.52*u[i]**2); pet=P[i]+H*sz[:,None]*.32-up*sz[:,None]*.05; dr=H*.55-up*r.uniform(.55,1.15,m)[:,None]+r.normal(0,.18,(m,3)); Nn=H*.9+up*.55+r.normal(0,.22,(m,3)); V,F,C=ivy(pet,dr,Nn,sz,leafcol(m,r,.42+.25*u[i].mean())); B.add(V,F,C,0,np.repeat(sw[i],IN))
        for j in range(flowers):                              # small white trumpet blossoms
            q=r.integers(n//4,n-1); az=r.random()*6.28; h=np.array([math.cos(az),math.sin(az),-.15]); c=P[q]+h*5; t=nrm(np.cross(h,up)[None])[0]; b=np.cross(h,t); th=np.linspace(0,2*math.pi,21); rr=2.7*(1+.22*np.cos(5*th)); ring=c+h*1.6+np.outer(np.cos(th)*rr,t)+np.outer(np.sin(th)*rr,b); V=np.concatenate([[c-h*.8],ring]); F=np.array([[0,g+1,g+2] for g in range(20)]); C=np.concatenate([[rgb(250,206,110)],np.tile(rgb(255,248,246),(21,1))]); B.add(V,F,C,0,sw[q])
    return B.mesh(name,veg)
VN=[vine('Vine_Short',85,1),vine('Vine_Mid',135,2),vine('Vine_Long',200,3),vine('Vine_Blossom',150,4,flowers=5),vine('Vine_Mid_B',115,5)]
# ---------- hanging moss: pale, stringy beards ----------
def beard(name,L,n,w,seed):
    r=np.random.default_rng(seed); K=14; u=np.linspace(0,1,K); l=L*r.beta(2.2,1.6,n)*1.15+5; b=np.c_[r.normal(0,w,n),r.normal(0,w*.45,n),r.uniform(-1,1.5,n)]; a,p=r.random(n)*6.28,r.random(n)*6.28; gx=.10*l[:,None]*np.sin(u*r.uniform(4,9,n)[:,None]+p[:,None])*u; gy=.08*l[:,None]*np.sin(u*r.uniform(4,9,n)[:,None]+a[:,None])*u; pinch=1-.45*u[None]**.8
    cu=1.5*u[None]**.5*np.sin(u[None]*l[:,None]*r.uniform(.25,.6,n)[:,None]+p[:,None]); cv=1.5*u[None]**.5*np.cos(u[None]*l[:,None]*r.uniform(.25,.6,n)[:,None]+a[:,None])
    P=np.stack([b[:,0:1]*pinch+gx+cu,b[:,1:2]*pinch+gy+cv,b[:,2:3]-l[:,None]*u],-1); s=np.stack([np.cos(a),np.sin(a),0*a],1)[:,None]; W=(.24*(1-u**2.4)*(.8+.4*np.sin(u*23)))[None,:,None]*r.uniform(.6,1.3,n)[:,None,None]; V=np.stack([P-s*W,P+s*W],2).reshape(-1,3); i=np.arange(K-1); f=np.stack([2*i,2*i+1,2*i+3,2*i+2],1); F=(np.arange(n)[:,None,None]*2*K+f).reshape(-1,4); m=r.random((n,1,1)); C=(rgb(92,110,72)*(1-m)+rgb(184,194,138)*m)*(.62+.50*u[None,:,None]); C=np.repeat(C,2,1).reshape(-1,3); sw=np.repeat((2.2*(l[:,None]*u/90)**1.1),2,1).ravel()
    return mesh(name,V,F,C,veg,sway=sw)
BD=[beard('HangingMoss_A',62,380,7,1),beard('HangingMoss_B',36,280,9,2),beard('HangingMoss_C',92,460,8,3)]
# ---------- liana: two woody stems twisted into a rope ----------
def liana(name,Q,r0,seed):
    """Q: world-space path"""
    r=np.random.default_rng(seed); Q=np.asarray(Q,float); t=np.linspace(0,1,len(Q)); u=np.linspace(0,1,90); P=np.stack([np.interp(u,t,Q[:,k]) for k in range(3)],1)
    for _ in range(14): P[1:-1]=.5*P[1:-1]+.25*(P[2:]+P[:-2])
    T=nrm(np.gradient(P,axis=0)); a=nrm(np.cross(T,[.3,.9,.1])); b=np.cross(T,a); B=Build(); ln=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]
    for k in range(2): ph=ln/13+k*math.pi; q,sq=path(P+(a*np.cos(ph)[:,None]+b*np.sin(ph)[:,None])*r0*.85,.8,k=2); V,F,_,C=limb(q,r0*(1+.10*np.sin(sq/5+k)),sq,seed+k,w=1.9,asp=5,depth=.30,pal=WARM,res=.45); B.add(V,F,C)
    return B.mesh(name,bark),P
# ---------- mossy tree with a bough over the pond ----------
tx,ty=-440.,135.; tz=float(height(tx,ty)); base=np.array([tx,ty,tz-10]); parts=[]
RA=[(-2.0,150,60,15),(-.75,170,72,17),(.5,120,55,13),(1.6,110,50,12),(2.75,150,66,15),(-2.9,120,48,12)]      # root angle, length, height up the trunk, thickness
tr,ts=path([base,base+[6,4,110],base+[-4,8,230],base+[10,14,360],base+[34,20,520],base+[52,30,760]],1.4,330); at=lambda h:int(np.searchsorted(ts,h)); Rt=np.interp(ts,[0,40,760],[37,34,20]); parts.append(('Trunk',limb(tr,Rt,ts,2,w=8.5,twist=.10,lobes=[(a,r*1.1,h*1.7) for a,_,h,r in RA],knots=[(1.2,150,9,.8)],pal=WARM)))
for q,(a,L,h,r0) in enumerate(RA):
    P,R,k=root_path(base+[0,0,10],a,36,L,h,r0,70+q); parts.append((f'Root{q}',limb(P,R,k,30+q,w=6,asp=4,depth=.28,pal=WARM)))
j=tr[at(218)]; bg,bs=path([j,j+[55,-36,34],j+[130,-84,58],j+[220,-134,60],j+[310,-176,40],j+[392,-206,8]],1.3); bq=lambda q:bg[min(int(q/149*(len(bg)-1)),len(bg)-1)]; Rb=lambda q:float(np.interp(q,[0,30,149],[19,13,3.2])); parts.append(('Bough',limb(bg,np.interp(np.linspace(0,149,len(bg)),[0,30,149],[19,13,3.2]),bs,5,w=6,asp=4,depth=.30,pal=WARM)))
p=bq(78); b2,s2=path([p,p+[38,26,34],p+[92,40,52],p+[150,34,50]],2.); parts.append(('Bough_b',limb(b2,np.linspace(6.8,1.6,len(b2)),s2,7,w=5,asp=4,depth=.24,pal=WARM))); p=tr[at(300)]; b3,s3=path([p,p+[-70,-20,52],p+[-170,-46,96]],2.); parts.append(('Bough_c',limb(b3,np.linspace(13,4,len(b3)),s3,9,w=6,asp=4,depth=.28,pal=WARM)))
b2,b3=[b[np.linspace(0,len(b)-1,70).astype(int)] for b in (b2,b3)]; tot=0; J=[]; M=[]
for nm,(V,F,Nn,C) in parts:
    nz=noise3(V,.030,3); side=Nn@nrm(np.array([-.6,-.5,.3])); mk=ss(.02,.62,Nn[:,2]+.42*nz)*(1. if nm!='Trunk' else 0) if not nm.startswith('Trunk') else ss(.30,.95,.70*nz+.80*np.exp(-(V[:,2]-tz)/60)+.45*side)
    mk=mk*(V[:,2]<tz+430); V,C=mossy(V,Nn,C,mk); J.append((V,F,Nn,C)); M.append(mk)
V,F,Nn,C=join(J); mk=np.concatenate(M); put(mesh('MossyTree_Wood',V,F,C,bark),'MossyTree'); me,n=moss_on('MossyTree_Moss',V,F,Nn,mk,veg,2.6,1.5); put(me,'Moss'); tot+=n
# leaves at the end of the bough and at the top
P=[];D_=[]
for lim,a in ((bg[np.linspace(0,len(bg)-1,150).astype(int)],95),(b2,18),(b3,34)):
    for q in range(a,len(lim)): k=rng.integers(1,5); d=rng.normal(0,1,(k,3))+[0,0,.25]; P.append(lim[q]+nrm(d)*rng.uniform(2,24,k)[:,None]); D_.append(d)
P,D_=np.concatenate(P),np.concatenate(D_); n=len(P); V,F,C=ivy(P,nrm(D_)-up*.35,nrm(D_)*.4+up+rng.normal(0,.3,(n,3)),rng.uniform(9,15,n),leafcol(n,rng,.55)); put(mesh('BoughLeaves',V,F,C,veg,sway=.6),'MossyTree',name='BoughLeaves')
# ---------- hang everything ----------
def under(lim,R,q): return bq(q)-up*R(q)*.75
for q,k,s in ((26,1,.9),(36,3,.95),(47,2,1.),(55,0,1.),(64,4,1.05),(75,2,.88),(86,3,1.),(97,0,1.1),(106,1,1.),(118,4,.9),(128,0,.9),(139,1,.62)): put(VN[k],'Vines',under(bg,Rb,q),rng.random()*6.28,s)
for q,k in ((22,0),(48,3),(64,4)): put(VN[k],'Vines',b3[q]-up*4,rng.random()*6.28,.9)
for q,k in ((30,4),(52,0)): put(VN[k],'Vines',b2[q]-up*2,rng.random()*6.28,.9)
for q,k,s in ((31,0,.9),(42,1,1.),(51,2,.8),(59,0,1.),(70,1,1.1),(81,0,.85),(92,2,.72),(102,1,1.),(113,0,.8),(124,1,.9),(134,0,.6)): put(BD[k],'Moss',under(bg,Rb,q),math.atan2(-134,220)+rng.normal(0,.2),s)
for q,k in ((26,0),(40,2),(56,1)): put(BD[k],'Moss',b3[q]-up*5,.3,.9)
for q,k in ((22,1),(44,0)): put(BD[k],'Moss',b2[q]-up*2,.1,.8)
me,_=liana('Liana_Swag',[tr[at(292)]+[20,-22,0],tr[at(250)]+[70,-62,-62],tr[at(218)]+[140,-96,-88],bq(70)+[10,-6,-52],bq(86)-up*3],2.0,1); put(me,'Vines',name='Liana_Swag'); me,lp=liana('Liana_Drop',[bq(40)-up*8,bq(40)+[6,4,-90],bq(40)+[-8,-4,-190],bq(40)+[4,6,-262]],2.3,2); put(me,'Vines',name='Liana_Drop')
# ivy climbing the trunk: three runners winding round it
for run in range(4):
    r=np.random.default_rng(60+run); hh=np.arange(16,600-48*run,4.); q=np.searchsorted(ts,hh); g=hh/4; a=-1.9+run*.85+.016*g*(1 if run%2 else -1)+.22*np.sin(g/9+run); Tn=nrm(np.gradient(tr,axis=0)); u0=nrm(np.cross(Tn,[.02,.99,.13])); w0=np.cross(Tn,u0); H=u0[q]*np.cos(a)[:,None]+w0[q]*np.sin(a)[:,None]; rad=Rt[q]+2.6+9*np.exp(-hh/45); Pp=tr[q]+H*rad[:,None]; B=Build(); V,F=tube(Pp,np.linspace(1.1,.3,len(q)),6); B.add(V,F,rgb(104,92,58)); i=np.repeat(np.arange(len(q)),4); i=i[r.random(len(i))<.85]; m=len(i); Tg=nrm(np.cross(H[i],Tn[q][i])); off=r.normal(0,5.5,m)[:,None]; dr=Tg*np.sign(off)*.8-up*r.uniform(.2,1.,m)[:,None]+r.normal(0,.2,(m,3)); V,F,C=ivy(Pp[i]+Tg*off+H[i]*r.uniform(1.,3.4,m)[:,None],dr,H[i]+up*.35+r.normal(0,.20,(m,3)),r.uniform(6,10.5,m),leafcol(m,r,.45)); B.add(V,F,C,0,.12); put(B.mesh(f'Ivy_{run}',veg),'Vines',name=f'Ivy_{run}')
# moss cushions on the ground round the roots
for x,y,s in ((-388,78,15),(-352,96,10),(-486,74,13),(-420,62,9),(-330,124,12),(-510,104,9)):
    a,b=np.meshgrid(np.linspace(0,math.pi/2,14),np.linspace(0,2*math.pi,40,endpoint=False),indexing='ij'); rr=s*np.sin(a)*(1+.12*np.sin(b*3+x)+.06*np.sin(b*7)); V=np.stack([x+rr*np.cos(b),y+rr*np.sin(b),float(height(x,y))-1.5+s*.55*np.cos(a)*(1+.10*np.sin(b*4+a*5))],-1).reshape(-1,3); F=grid(14,40,0,True); Nn=nrm((V-[x,y,float(height(x,y))-s*.4])); put(mesh('Cushion',V,F,MOSS_LO*.55+MOSS_HI*.24,bark),'Moss'); me,n=moss_on('CushionMoss',V,F,Nn,np.ones(len(V)),veg,4.,1.5,seed=int(s)); put(me,'Moss'); tot+=n
bpy.data.orphans_purge(do_recursive=True); bpy.ops.wm.save_as_mainfile(filepath=OUT,compress=True); print('saved vines; moss tufts',tot,'| liana end',lp[-1].round(),'| bough',bq(40).round(),bq(75).round(),bq(149).round())
