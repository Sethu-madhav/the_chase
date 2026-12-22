"""blender -b environment.blend --python log_1_build.py -- <out.blend> : the fallen log (whole, but made of pieces that can burst) and the swing tree with its skid mud (clip 4).
Run after trees_1_build.py. Safe to re-run. log_burst.py makes the log break."""
import bpy,sys,os,math,numpy as np
from mathutils import Vector
sys.path.insert(0,os.path.dirname(__file__)); from env_lib import *; from tree_lib import *
OUT=sys.argv[-1]; rng=np.random.default_rng(17); M=bpy.data.materials; veg,bark,mudm=M['Foliage'],M['Bark'],M['Mud']; G=lambda x,y:float(height(x,y)); feet=[]
for c in ('FallenLog','SwingTree'):
    if bpy.data.collections.get(c):
        for o in list(bpy.data.collections[c].objects): bpy.data.objects.remove(o,do_unlink=True)
MOSSC=MOSS_LO*.55+MOSS_HI*.24; FRESH=np.array([rgb(206,160,102),rgb(184,132,78),rgb(224,186,130)]); LOGP=dict(crack=rgb(46,34,28),lo=rgb(92,78,66),hi=rgb(152,136,114),odd=rgb(112,116,92))
SW=np.array([-1560.,250.])                                     # swing tree
sp=iter([(-1560,830,1.5),(-2080,540,1.4),(-2110,250,1.3),(-1930,780,1.5),(-1320,700,1.3),(-2060,80,1.),(-2250,400,1.4)])
for o in sorted(bpy.data.objects,key=lambda o:o.name):          # clear the skid zone
    if o.name.split('.')[0][:5] in ('Shrub','Broad') and -2000<o.location.x<-1330 and 40<o.location.y<650:
        q=next(sp); o.location=(q[0],q[1],G(q[0],q[1])-2); o.scale=(q[2],)*3
sp=iter([(-330,790,1.3),(-20,830,1.4),(-470,720,1.2),(160,760,1.3),(-200,880,1.4)])
for o in sorted(bpy.data.objects,key=lambda o:o.name):          # and the slide lane
    if o.name.split('.')[0][:5] in ('Shrub','Broad') and -470<o.location.x<30 and 230<o.location.y<680:
        q=next(sp); print('moved',o.name,[round(c) for c in o.location]); o.location=(q[0],q[1],G(q[0],q[1])-2); o.scale=(q[2],)*3
def child(me,parent,c,name,rot=0.,loc=None,s=1.):
    o=put(me,c,name=name); o.parent=parent; o.rotation_euler[2]=rot; o.scale=(s,)*3
    if loc is not None: o.location=Vector(loc)-parent.location
    return o
def rock(name,r,sc,seed,c):
    g=np.random.default_rng(seed); a,b=np.meshgrid(np.linspace(0,math.pi,60),np.linspace(0,2*math.pi,110,endpoint=False),indexing='ij'); d=np.stack([np.sin(a)*np.cos(b),np.sin(a)*np.sin(b),np.cos(a)],-1).reshape(-1,3); q=np.full(len(d),1.12)
    for _ in range(15): n=nrm(g.normal(size=(1,3)))[0]; k=np.maximum(d@n,1e-3); q=np.minimum(q,g.uniform(.74,.95)/k)
    q=q*(1+.05*noise3(d,2.6,seed)+.022*noise3(d,9,seed+1)); V=d*q[:,None]*r*np.array(sc); F=grid(60,110,0,True); fn=np.cross(V[F[:,2]]-V[F[:,0]],V[F[:,3]]-V[F[:,1]]); N=np.zeros_like(V)
    for j in range(3): N[:,j]=sum(np.bincount(F[:,k],fn[:,j],len(V)) for k in range(4))
    N=nrm(N); 
    if (N*d).sum()<0: N=-N; F=F[:,::-1]
    m=np.clip(.5+.35*noise3(V,.09,seed+2)+.18*noise3(V,.5,seed+3),0,1)[:,None]; C=rgb(94,92,96)*(1-m)+rgb(166,160,150)*m; li=ss(.55,.75,noise3(V,.22,seed+5))[:,None]*.6; C=C*(1-li)+rgb(176,182,140)*li; mk=ss(.20,.75,N[:,2]+.45*noise3(V,.06,seed+6)); V,C=mossy(V,N,C,mk,.6); return V,F,N,C,mk
def place_rock(x,y,r,sc,seed,c,z=None,name='Rock'):
    V,F,N,C,mk=rock(name,r,sc,seed,c); V=V+[x,y,(G(x,y)+r*sc[2]*.35) if z is None else z]; put(mesh(name,V,F,C,bark),c,name=name); me,_=moss_on(name+'_Moss',V,F,N,mk,veg,2.4,1.5,seed=seed); put(me,c,name=name+'_Moss'); return V
# =====================  THE LOG  =====================
A,B_=np.array([-205.,215.]),np.array([-98.,672.]); ax=nrm(np.array([[*(B_-A),0.]]))[0]; side=np.array([ax[1],-ax[0],0]); LEN=float(np.linalg.norm(B_-A)); MID=LEN*.50; RAD=33.; TH=6.5
at=lambda l,z=0.:np.array([A[0]+ax[0]*l,A[1]+ax[1]*l,z]); z0=G(*at(MID)[:2])+101.                                      # height of the log's centre line
P,s=path([at(0,z0-3),at(LEN*.25,z0+2),at(LEN*.5,z0),at(LEN*.75,z0-5),at(LEN,z0-14)],1.35,k=260); R=np.interp(s,[0,LEN*.5,LEN*.86,LEN],[28,RAD,36,44]); X,F,N,C=limb(P,R,s,21,w=9,asp=4,depth=.34,twist=.22,knots=[(2.2,LEN*.27,9,.7),(5.,LEN*.72,10,.6)],pal=LOGP); n=len(P); sd=len(X)//n
mk=ss(.10,.74,N[:,2]+.50*noise3(X,.028,11)); X,C=mossy(X,N,C,mk); cen=np.repeat(P,sd,0); rad=np.linalg.norm(X-cen,axis=1)[:,None]; XI=cen+(X-cen)*((rad-TH-1.3*noise3(X*[1,1,1],.12,5)[:,None])/rad); th=np.tile(np.arange(sd)/sd,n); L=np.repeat(s,sd)
fib=.5+.5*np.sin(th*2*math.pi*31+2*np.sin(L/17)); CI=(rgb(70,46,32)*(1-fib[:,None])+rgb(132,92,58)*fib[:,None])*(.75+.25*noise3(XI,.07,8)[:,None])
print('gap under the log at the crossing: %.0f cm; log top %.0f cm'%((X[(abs(L-MID)<45),2].min()-G(*at(MID)[:2])),X[(abs(L-MID)<45),2].max()-G(*at(MID)[:2])))
def teeth(seed,k,a):                                            # splintery outline round the trunk
    g=np.random.default_rng(seed); h=g.random(k)**1.6; ph=g.random(3)*6.28
    return lambda t:a*(np.interp(t*k%k,np.arange(k+1),np.r_[h,h[0]])+.45*np.abs((t*k*2.7+ph[0])%1-.5)+.35*np.sin(2*math.pi*2*t+ph[1]))
tq=(np.arange(sd)+.5)/sd; Tq=np.tile(tq,n-1); Lq=np.repeat((s[1:]+s[:-1])/2,sd); zl,zr,ze=MID-88+teeth(1,19,34)(Tq),MID+88-teeth(2,19,34)(Tq),teeth(3,23,24)(Tq)
_,cid,_=cells(Tq*8+.16*np.sin(Lq/8),Lq/66+.10*np.sin(Tq*70)+9,8,33); pid=np.where(Lq<zl,-1.,np.where(Lq>zr,-2.,cid)); pid[Lq<ze]=-9; PID=pid.reshape(n-1,sd); ids=[i for i in np.unique(pid) if i!=-9]
def piece(name,sel,role):
    """a chunk of the hollow trunk: bark outside, rot inside, pale fresh wood on the broken faces, with long splinters"""
    q=np.where(sel)[0]; f=F[q]; u,inv=np.unique(f,return_inverse=True); inv=inv.reshape(f.shape); k=len(u); o=X[u].mean(0); e=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,3]],f[:,[3,0]]]); key=np.sort(e,1)@np.array([len(X),1]); _,ix,ct=np.unique(key,return_index=True,return_counts=True); e=e[ix[ct==1]]; a,b=e[:,0],e[:,1]; m=len(e)
    W=np.stack([X[b],X[a],XI[a],XI[b]],1); wn=nrm(np.cross(W[:,1]-W[:,0],W[:,3]-W[:,0])); g=np.random.default_rng(len(q)); fc=FRESH[g.integers(3,size=m)]*g.uniform(.72,1.08,(m,1)); wc=np.stack([fc*.55,fc*.55,fc,fc],1); Vs=[X[u],XI[u],W.reshape(-1,3)]; Fs=[inv,inv[:,::-1]+k,np.arange(4*m).reshape(-1,4)+2*k]; Cs=[C[u],CI[u],wc.reshape(-1,3)]; Ns=[N[u],-N[u],np.repeat(wn,4,0)]; nn=2*k+4*m
    ends=np.where(np.abs((X[b]-X[a])@ax)<.75)[0]; ks=min(len(ends),max(4,len(ends)//3)); qc=((q//sd)[:,None]); ml=s[q//sd].mean()
    for j in g.choice(ends,ks,replace=False) if len(ends) else []:
        mid=(X[a[j]]+X[b[j]]+XI[a[j]]+XI[b[j]])/4; sgn=1. if wn[j]@ax>0 else -1.; l=g.uniform(4,24)*(1 if g.random()<.8 else 1.5); rd=nrm((X[a[j]]-cen[a[j]])[None])[0]; tg=np.cross(ax,rd); wd=g.uniform(.5,1.7); tk=g.uniform(.4,1.2); mid=mid+rd*g.uniform(-1.4,1.4); c0=mid-ax*sgn*3; V=np.array([c0+tg*wd+rd*tk,c0-tg*wd+rd*tk,c0-tg*wd-rd*tk,c0+tg*wd-rd*tk,mid+ax*sgn*l*.55+tg*wd*.6+rd*tk*.7,mid+ax*sgn*l*.55-tg*wd*.7+rd*tk*.7,mid+ax*sgn*l*.55-tg*wd*.7-rd*tk*.6,mid+ax*sgn*l*.55+tg*wd*.6-rd*tk*.6,mid+ax*sgn*l+tg*g.normal(0,.5)])
        ff=[[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7],[4,5,8,8],[5,6,8,8],[6,7,8,8],[7,4,8,8]]; VV=[];FF=[];NN=[]
        for t in ff:
            pts=V[t]; nm=np.cross(pts[1]-pts[0],pts[3]-pts[0]); oc=pts.mean(0)-V[:8].mean(0)
            if nm@oc<0: pts=pts[::-1]; nm=-nm
            FF.append(np.arange(4)+4*len(VV)); VV.append(pts); NN.append(np.repeat(nrm(nm[None]),4,0))
        cc=FRESH[g.integers(3)]*g.uniform(.8,1.12); Vs.append(np.concatenate(VV)); Fs.append(np.array(FF)+nn); Ns.append(np.concatenate(NN)); Cs.append(np.tile(cc,(32,1))); nn+=32
    V=np.concatenate(Vs); fa=np.concatenate(Fs); tri=fa[:,2]==fa[:,3]; me=mesh(name,V-o,fa,np.concatenate(Cs),bark,normals=np.concatenate(Ns)); ob=put(me,'FallenLog',o,name=name); ob['role']=role; ob['out']=list(nrm((o-P[np.argmin(np.linalg.norm(P-o,axis=1))])[None])[0]) if role=='shard' else [0,0,1]
    mm=mk[u]
    if mm.max()>.12 and (mm>.1).sum()>30: mo,_=moss_on(name+'_Moss',X[u]-o,inv,N[u],mm,veg,2.8,1.5,seed=len(u)); child(mo,ob,'FallenLog',name+'_Moss')
    return ob
near=piece('Log_NearEnd',pid==-1,'near'); far=piece('Log_FarEnd',pid==-2,'far'); shards=[]
for i in ids:
    if i in (-1,-2): continue
    sel=pid==i
    if sel.sum()<60: pid[sel]=-9; continue
    shards.append(piece(f'Log_Shard_{len(shards):02d}',sel,'shard'))
near['pivot']=list(at(40,z0-29)); far['pivot']=list(at(LEN-4,z0-62)); near['axis']=far['axis']=list(side); print('log pieces: 2 ends,',len(shards),'shards, tiny gaps',int((pid==-9).sum()-(Lq<ze).sum()))
# loose splinters: only shown when it bursts
for k in range(7):
    g=np.random.default_rng(90+k); l=g.uniform(7,26); w=g.uniform(.5,1.6); u=np.linspace(0,1,7); V,f=tube(np.stack([(u-.5)*l,.05*l*np.sin(u*3),0*u],1),w*np.array([.25,.8,1,.9,.7,.4,.05]),5); me=mesh(f'Splinter_{k}',V,f,FRESH[k%3]*np.repeat(g.uniform(.7,1.1,7),5)[:,None],bark)
    for j in range(13): l_=MID+rng.normal(0,34); a=rng.random()*6.283; r=rng.uniform(2,22); o=put(me,'FallenLog',at(l_,z0)+side*math.cos(a)*r+up*math.sin(a)*r,rng.random()*6.28,rng.uniform(.6,1.3),name='LogSplinter'); o['role']='splinter'; o.hide_render=o.hide_viewport=True
# broken branch stubs
def stubs(par,spec):
    for i,(l,a,ln,r0) in enumerate(spec):
        q=int(np.argmin(np.abs(s-l))); d=side*math.cos(a)+up*math.sin(a); p=P[q]+d*(R[q]-6); Q,e=path([p,p+d*ln*.5+ax*ln*.10,p+d*ln+ax*ln*.32],1.3); V,f,Nn,c=limb(Q,r0*(1-.35*np.linspace(0,1,len(Q)))+r0*.5*np.exp(-e/7),e,70+i,w=5,asp=4,depth=.28,pal=LOGP); sd2=len(V)//len(Q); jag=np.interp(np.arange(sd2)/sd2*9,np.arange(10),np.r_[rng.random(9),0])*r0*1.7; V[-sd2:]+=(ax*.3+d)*jag[:,None]; c[-sd2:]=FRESH[1]; cap=np.array([Q[-1]-d*r0*.3]); V=np.r_[V,cap]; c=np.r_[c,[FRESH[0]*.8]]; j=np.arange(sd2); b=(len(Q)-1)*sd2; tri=np.stack([b+j,b+(j+1)%sd2,np.full(sd2,len(V)-1)],1); m2=ss(.15,.7,np.r_[Nn[:,2],0]); c=c*(1-.8*m2[:,None])+MOSSC*.8*m2[:,None]; child(mesh('LogBranch',V-np.array(par.location),[f,tri],c,bark),par,'FallenLog','LogBranch')
stubs(near,[(LEN*.17,1.15,46,7.5),(LEN*.09,-.35,24,5)]); stubs(far,[(LEN*.80,2.0,62,8.5),(LEN*.74,.25,30,5.5)])
# upturned root plate with soil
E=P[-1]; r=np.random.default_rng(5); parts=[]; v2=np.cross(ax,side)
for i in range(19):
    a=i/19*6.283+r.normal(0,.12); d=side*math.cos(a)+up*math.sin(a); big=i%3==0; ln=r.uniform(95,140) if big else r.uniform(50,105); r0=r.uniform(10,14) if big else r.uniform(4,8); w_=r.normal(0,.22); t=np.cross(ax,d); Q,e=path([E-ax*50+d*10,E-ax*16+d*27,E+ax*r.uniform(8,30)+d*ln*.55+t*ln*w_,E+ax*r.uniform(-6,34)+d*ln*.82+t*ln*w_*1.6,E+ax*r.uniform(-20,44)+d*ln+t*ln*w_*.6],1.4); Q[:,2]=np.maximum(Q[:,2],G(E[0],E[1])-14); u=np.linspace(0,1,len(Q)); V,f,Nn,c=limb(Q,r0*(1-u)**.6*(1+.12*np.sin(u*15+i))+.8,e,100+i,w=5,asp=4,depth=.3,twist=.3,pal=WARM); parts.append((V,f,Nn,c))
    for j in range(2 if big else 1):
        q0=Q[int(len(Q)*r.uniform(.45,.7))]; dd=nrm((d+t*r.choice([-1,1])*r.uniform(.5,1.)+ax*r.normal(0,.5))[None])[0]; l2=ln*r.uniform(.3,.5); Q2,e2=path([q0,q0+dd*l2*.5,q0+dd*l2+up*r.normal(0,8)-up*6],1.6); parts.append(limb(Q2,r0*.45*(1-np.linspace(0,1,len(Q2)))**.7+.5,e2,140+i+j,w=4,asp=4,depth=.25,pal=WARM))
a,b=np.meshgrid(np.linspace(0,1,70),np.linspace(0,2*math.pi,150,endpoint=False),indexing='ij')
for sg in (-1,1):                                               # soil between the roots, front and back
    rr=66*a**.8*(1+.20*np.sin(b*5+1)+.13*np.sin(b*11)+.08*np.sin(b*19)); V=E+(ax*sg*(8*np.sqrt(np.maximum(1-a**2,0))+1)[...,None]+side*(rr*np.cos(b))[...,None]+up*(rr*np.sin(b))[...,None]); V=V.reshape(-1,3); V=V+ax*sg*(4*noise3(V,.09,31)+2.6*noise3(V,.30,32)+1.2*noise3(V,.9,34))[:,None]*(1-a.reshape(-1,1)**6); f=grid(70,150,0,True); fn=np.cross(V[f[:,2]]-V[f[:,0]],V[f[:,3]]-V[f[:,1]]); f=f if (fn@ax).mean()*sg>0 else f[:,::-1]; k=np.clip(.5+.4*noise3(V,.12,33),0,1)[:,None]; parts.append((V,f,np.tile(ax*sg,(len(V),1)),rgb(44,34,28)*(1-k)+rgb(88,70,54)*k))
V,f,Nn,c=join(parts); m=ss(.35,.9,Nn[:,2]+.4*noise3(V,.05,9))*(V[:,2]>E[2]+20); V,c=mossy(V,Nn,c,m,.6); child(mesh('Log_RootPlate',V-np.array(far.location),f,c,bark),far,'FallenLog','Log_RootPlate'); mo,_=moss_on('Log_RootMoss',V-np.array(far.location),f,Nn,m,veg,2.2,1.4,seed=4); child(mo,far,'FallenLog','Log_RootMoss')
# boulder that props up the near end, more rocks
b0=at(40); bV=place_rock(b0[0],b0[1],50,(1.05,.92,.86),3,'FallenLog',z=z0-29-50*.70,name='LogBoulder'); print('boulder top',round(bV[:,2].max()-z0,1),'(log underside about -28)')
for x,y,q,sc,sd_ in ((-262,262,17,(1.2,1,.7),4),(-150,212,12,(1,1.2,.7),5),(-40,560,20,(1.3,1,.7),6),(-215,610,15,(1,1.1,.8),7),(-300,330,8,(1.2,1,.6),8),(-20,330,11,(1,1,.7),9)): place_rock(x,y,q,sc,sd_,'FallenLog')
# things that live on it: ferns, hanging moss, ivy, mushrooms
for l,par,k,s_ in ((LEN*.05,near,'A',.42),(LEN*.70,far,'B',.42),(LEN*.90,far,'A',.55)): q=int(np.argmin(abs(s-l))); child(bpy.data.meshes['Fern_'+k],par,'FallenLog','LogFern',rng.random()*6,P[q]+up*(R[q]-1)-side*5,s_)
for l,par,k,s_ in ((LEN*.07,near,'B',.7),(LEN*.13,near,'A',.6),(LEN*.23,near,'B',.65),(LEN*.72,far,'B',.8),(LEN*.79,far,'A',.75),(LEN*.86,far,'C',.55)): q=int(np.argmin(abs(s-l))); child(bpy.data.meshes['HangingMoss_'+k],par,'FallenLog','LogBeard',math.atan2(ax[1],ax[0]),P[q]-side*(R[q]*.62)-up*R[q]*.72,s_)
for par,l0,l1,sg in ((near,8,LEN*.26,1),(far,LEN*.72,LEN-14,-1),(far,LEN*.76,LEN-6,1)):
    ll=np.arange(l0,l1,3.); q=np.searchsorted(s,ll).clip(0,n-1); an=math.pi/2+sg*(.75+.5*np.sin(ll/23+l0)); H=side*np.cos(an)[:,None]+up*np.sin(an)[:,None]; Q=P[q]+H*(R[q]+2.)[:,None]; B=Build(); V,f=tube(Q,np.linspace(.8,.3,len(ll)),6); B.add(V,f,rgb(104,92,58)); i=np.repeat(np.arange(len(ll)),3); m=len(i); t=np.cross(ax,H[i]); off=rng.normal(0,5,m)[:,None]; V,f,c=ivy(Q[i]+t*off+H[i]*rng.uniform(.6,2.6,m)[:,None],t*np.sign(off)*.7+rng.normal(0,.5,(m,3))-up*.3,H[i]+rng.normal(0,.2,(m,3)),rng.uniform(5,9,m),leafcol(m,rng,.5)); B.add(V,f,c,0,.05); me=B.mesh('LogIvy',veg); v=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get('co',v); me.vertices.foreach_set('co',(v.reshape(-1,3)-np.array(par.location)).ravel()); child(me,par,'FallenLog','LogIvy')
# =====================  THE SWING TREE  =====================
x,y=SW; b=np.array([x,y,G(x,y)-8.]); spec=[(-2.6,120,52,9,1),(-1.6,135,48,9.5,1),(-.5,125,50,9,0),(.5,105,44,8,0),(1.5,95,44,8,0),(2.6,115,48,9,1)]
u=np.linspace(0,1,9); ctr=np.array([[60*q-100*q**2.2,-20*q-26*q**2,720*q] for q in u]); cork=np.stack([np.cos(u*9.4)*17*np.sin(u*math.pi)**.6,np.sin(u*9.4)*17*np.sin(u*math.pi)**.6,0*u],1); tr,ts=path(b+ctr+cork,1.25,330,k=160); Rt=np.interp(ts,[0,30,110,250,720],[24,20,16.5,14.5,8]); parts=[limb(tr,Rt,ts,41,w=6.5,asp=4.2,depth=.34,twist=.55,lobes=[(a,r_*1.25,h*1.8) for a,_,h,r_,_ in spec],knots=[(1.2,92,6,.6)],pal=WARM)]; tn=[1]
hA=lambda h:tr[int(np.searchsorted(ts,h))]; hd=nrm(np.array([[-.80,-.60,0]]))[0]                              # the handle: a branch that loops back into the trunk at hand height
p0,p1=hA(108),hA(196); HP,hs_=path([p0,p0+hd*28+up*2,p0+hd*52+up*22,p0+hd*54+up*50,p1+hd*36-up*8,p1],1.,k=300); hr=3.7+3.6*np.exp(-hs_/8)+2.8*np.exp(-(hs_[-1]-hs_)/8); hv,hf,hn,hc=limb(HP,hr,hs_,43,w=3.4,asp=5,depth=.20,twist=.5,pal=WARM,res=.6); w_=np.exp(-((np.repeat(hs_,len(hv)//len(HP))-hs_[-1]*.5)/(hs_[-1]*.20))**2)[:,None]; hc=hc*(1-.6*w_)+rgb(158,126,94)*.6*w_; parts.append((hv,hf,hn,hc)); tn.append(9); print('handle at %.0f-%.0f cm, reach %.0f cm'%(HP[len(HP)//4,2]-b[2]-8,HP[3*len(HP)//4,2]-b[2]-8,np.linalg.norm((HP[len(HP)//2]-hA(150))[:2])))
for i,(a,Ln,h,r0,fk) in enumerate(spec):
    Q,Rr,k=root_path(b+[0,0,8],a,21,Ln,h,r0,300+i); parts.append(limb(Q,Rr,k,300+i,w=4.5,asp=4.2,depth=.28,twist=.3,pal=WARM)); tn.append(2); feet.append(np.c_[Q[:,:2],Rr])
tips=[]
for i,(h,a,ln,z,r0) in enumerate(((330,-2.4,210,90,7),(385,.4,230,110,7.5),(440,2.0,200,90,6.5),(500,-1.0,220,110,6.5),(570,-3.0,190,100,5.5),(630,1.1,170,80,5))):
    p=hA(h); d=np.array([math.cos(a),math.sin(a),0]); t=np.array([-d[1],d[0],0]); k=rng.normal(0,.14,2); Q,e=path([p,p+d*ln*.25+up*z*.25,p+d*ln*.5+t*ln*k[0]+up*z*.75,p+d*ln*.78+t*ln*k[1]+up*z*.8,p+d*ln+up*z],2.); parts.append(limb(Q,r0*(1-.8*np.linspace(0,1,len(Q)))+r0*.4*np.exp(-e/14),e,320+i,w=4.5,asp=4,depth=.28,twist=.4,pal=WARM,res=1.4)); tn.append(3); tips+=[Q[int((len(Q)-1)*f)]+rng.normal(0,12,3) for f in (.6,.8,1.)]
J=[];MK=[]
for k,(V,f,Nn,c) in zip(tn,parts):
    zz=V[:,2]-b[2]-8; m=ss(.40,1.,.55*noise3(V,.05,7)+.95*np.exp(-np.maximum(zz,0)/26)+.30*(Nn@nrm(np.array([-.6,.7,.3])[None])[0])) if k==1 else 0*zz if k==9 else ss(.15,.75,Nn[:,2]+.5*noise3(V,.05,8)); m=m*(zz<430)*(1-ss(85,100,zz)*(1-ss(205,225,zz))*(k==1)); V,c=mossy(V,Nn,c,m,.7); J.append((V,f,Nn,c)); MK.append(m)
V,f,Nn,c=join(J); m=np.concatenate(MK); put(mesh('SwingTree',V,f,c,bark),'SwingTree',name='SwingTree'); mo,_=moss_on('SwingTree_Moss',V,f,Nn,m,veg,3.,1.3,seed=2); put(mo,'SwingTree',name='SwingTree_Moss'); put(crown('SwingTree_Leaves',tips+[tr[-1]],62,5200,veg,9,(8,14),.62),'SwingTree',name='SwingTree_Leaves')
for x_,y_,q,sc,sd_ in ((-1490,150,13,(1.2,1,.7),14),(-1655,175,17,(1.1,1,.75),15),(-1425,330,10,(1,1.2,.7),16),(-1895,330,19,(1.2,1,.8),17)): place_rock(x_,y_,q,sc,sd_,'SwingTree',name='SwingRock')
# mud where the tiger skids wide round the tree: a clean patch, and one with claw marks to swap in
def arc(q,off):                                                 # centre line of the skid, q 0..1; off = sideways
    cx,cy=SW[0]+90-350*q,SW[1]+178-6*q-46*q**2.2; dx,dy=-350.,-6-101*q**1.2; l=np.hypot(dx,dy); return cx+dy/l*off*-1,cy+dx/l*off
gx,gy=np.meshgrid(np.arange(-215,216,1.15),np.arange(-98,99,1.15),indexing='ij'); mx,my=SW[0]-88,SW[1]+168; ca,sa=math.cos(.13),math.sin(.13); X_=mx+gx*ca-gy*sa; Y_=my+gx*sa+gy*ca; edge=np.hypot(gx/205,gy/86)+.07*np.sin(gx/23+2*np.sin(gy/19))+.05*np.sin(gy/9+gx/31); k=1-ss(.80,1.04,edge); XY=np.stack([X_,Y_,0*X_],-1); lump=noise3(XY,.055,61)*.8+noise3(XY,.17,62)*.5; fine=noise3(XY,.6,63)*.6+noise3(XY,1.3,64)*.4; base=height(X_,Y_)-2.6+k*8.4+k*(1.1*lump+.32*fine); pud=ss(.35,.75,noise3(XY,.030,66)+.2*lump)*k; base=base-1.5*pud
Q=np.stack([X_,Y_,base],-1).reshape(-1,3); fg=grid(*gx.shape); tone=np.clip(.5+.30*lump+.22*fine,0,1)[...,None]; cm=(rgb(50,41,34)*(1-tone)+rgb(94,78,62)*tone)*(1-.40*pud[...,None])
def mud(name,Z,cc): V=np.stack([X_,Y_,Z],-1).reshape(-1,3); f=fg; fn=np.cross(V[f[:,2]]-V[f[:,0]],V[f[:,3]]-V[f[:,1]]); f=f if fn[:,2].mean()>0 else f[:,::-1]; o=put(mesh(name,V,f,cc.reshape(-1,3),mudm),'SwingTree',name=name); return o
mud('SkidMud_Clean',base,cm); Z=base.copy(); cc=cm.copy()
for off,q0,q1,ph in ((-20,.10,.80,0.),(22,.20,.93,1.),(-34,.42,.98,2.),(38,.02,.52,3.)):      # four paws, four claws each
    for c_ in range(4):
        q=np.linspace(q0+.012*abs(c_-1.5),q1-.03*abs(c_-1.5)-rng.uniform(0,.05),260); px,py=arc(q,off+(c_-1.5)*5.4*(1+.25*np.sin(q*5+ph))+7*np.sin(q*4+ph)); pr=np.sin(np.linspace(0.12,math.pi*.93,260))**.5; bx=(X_>px.min()-9)&(X_<px.max()+9)&(Y_>py.min()-9)&(Y_<py.max()+9); xs,ys=X_[bx],Y_[bx]; dm=np.full(len(xs),1e9); am=np.zeros(len(xs))
        for lo in range(0,260,65): d=np.hypot(xs[:,None]-px[lo:lo+65],ys[:,None]-py[lo:lo+65]); i=d.argmin(1); dd=d[np.arange(len(xs)),i]; w=dd<dm; dm=np.where(w,dd,dm); am=np.where(w,pr[lo+i],am)
        Z[bx]+=(-4.4*np.exp(-(dm/1.55)**2)+1.7*np.exp(-((dm-3.3)/1.1)**2))*am; g=(np.exp(-(dm/1.7)**2)*am)[:,None]*.62; cc[bx]=cc[bx]*(1-g)+rgb(38,28,24)*g; h=(np.exp(-((dm-3.3)/1.2)**2)*am)[:,None]*.35; cc[bx]=cc[bx]*(1-h)+rgb(140,118,92)*h
    ex,ey=arc(np.array([q1+.012]),off); d=np.hypot((X_-ex[0])/9,(Y_-ey[0])/16); Z+=5.2*np.exp(-d**2*1.4)*(1+.25*np.sin(X_/1.9)*np.sin(Y_/2.3))   # mud pushed up in front of the paw
o=mud('SkidMud_Clawed',Z,cc); o.hide_render=o.hide_viewport=True
# =====================  GROUND  =====================
hsh=lambda x,y:np.abs(np.sin(x*12.9898+y*78.233)*43758.5453)%1
FT=np.concatenate(feet); lp=np.array([at(l)[:2] for l in np.linspace(-20,LEN+40,14)]); PM=np.array([-150.,440.])
for nm in ('Grass_Shore','Grass_Bank','Grass_Far'):
    me=bpy.data.objects[nm].data; v=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get('co',v); v=v.reshape(-1,5,3); p=v[:,0]; i=np.where((p[:,2]>-100)&(((p[:,0]>-460)&(p[:,0]<150)&(p[:,1]>100)&(p[:,1]<820))|((p[:,0]>-2050)&(p[:,0]<-1330)&(p[:,1]>20)&(p[:,1]<620))))[0]; q=p[i]; h=hsh(q[:,0],q[:,1]); hid=np.zeros(len(i),bool); lim=np.full(len(i),99.)
    d=np.hypot(q[:,0][:,None]-FT[:,0],q[:,1][:,None]-FT[:,1])-FT[:,2]; m=d.min(1); hid|=m<2.5; lim=np.minimum(lim,np.where(m<30,8+m*.6,99)); d=np.hypot(q[:,0]-SW[0],q[:,1]-SW[1]); hid|=(d<95)&(h<.80); lim=np.minimum(lim,np.where(d<140,9+(h*8),99)); e=np.hypot(((q[:,0]-mx)*ca+(q[:,1]-my)*sa)/205,(-(q[:,0]-mx)*sa+(q[:,1]-my)*ca)/86); hid|=(e<.80)|((e<.90)&(h<.75))|((e<1.02)&(h<.4)); lim=np.minimum(lim,np.where(e<1.12,13+h*9,99))
    d=np.hypot(q[:,0][:,None]-lp[:,0],q[:,1][:,None]-lp[:,1]).min(1); lim=np.minimum(lim,np.where(d<85,14+h*9,99)); lane=np.abs((q[:,:2]-PM)@ax[:2]); al=(q[:,:2]-PM)@side[:2]; ln_=(lane<62+14*np.sin(al/30))&(np.abs(al)<250); hid|=ln_&(h<.97); lim=np.minimum(lim,np.where(ln_,8.,99)); hid|=np.hypot(q[:,0]-b0[0],q[:,1]-b0[1])<42; hid|=np.hypot(q[:,0]-E[0],q[:,1]-E[1])<70
    w=v[i]; H=(w[:,4,2]-w[:,0,2]); f_=np.minimum(1,lim/np.maximum(H,1)); w=w[:,:1]+(w-w[:,:1])*f_[:,None,None]; w[hid,:,2]=-300; v[i]=w; me.vertices.foreach_set('co',v.ravel()); me.update(); print(nm,'cleared',int(hid.sum()),'of',len(i))
def floor(name,c,cx,cy,rx,ry,ang,seed,mossy_=.5):
    g_=np.linspace(-1.4,1.4,120); a,b=np.meshgrid(g_,g_,indexing='ij'); X,Y=cx+a*rx*math.cos(ang)-b*ry*math.sin(ang),cy+a*rx*math.sin(ang)+b*ry*math.cos(ang); bump=np.sin(X/13+np.sin(Y/17))*np.sin(Y/11+X/40); k=1-ss(.85,1.35,np.hypot(a,b)+.12*bump); Z=height(X,Y)-3+k*(3.5+1.2*bump); V=np.stack([X,Y,Z],-1).reshape(-1,3); m=ss(.4-mossy_*1.3,1.1-mossy_,noise3(V,.035,seed))*k.ravel(); C=rgb(74,62,46)*(1-m[:,None])*(.85+.25*bump.reshape(-1,1))+MOSSC*m[:,None]; put(mesh(name,V,grid(120,120),C,bark),c,name=name); me,_=moss_on(name+'_Moss',V,grid(120,120),np.tile(up,(len(V),1)),m*(k.ravel()>.3),veg,1.3,1.9,seed=seed); put(me,c,name=name+'_Moss')
floor('LogFloor','FallenLog',PM[0],PM[1],255,72,math.atan2(side[1],side[0]),51,.42); floor('SwingFloor','SwingTree',SW[0],SW[1],115,105,0.,52,.6)
def litter(c,name,n,x0,x1,y0,y1,seed):
    g=np.random.default_rng(seed); px,py=g.uniform(x0,x1,n),g.uniform(y0,y1,n); a=g.random(n)*6.283; dr=np.stack([np.cos(a),np.sin(a),g.normal(.05,.2,n)],1); col=np.array([rgb(176,112,46),rgb(140,84,42),rgb(206,156,66),rgb(120,92,52),rgb(150,150,62)])[g.integers(5,size=n)]*g.uniform(.7,1.15,(n,1)); V,F,C=ovals(np.stack([px,py,height(px,py)+g.uniform(1.,2.4,n)],1),dr,up+g.normal(0,.28,(n,3)),g.uniform(5,10,n),col); put(mesh(name,V,F,C,veg,sway=0.),c,name=name)
litter('FallenLog','LogLitter',700,-400,90,300,580,1); litter('SwingTree','SwingLitter',420,-1720,-1420,130,350,2)
for c,k,x,y,s_ in (('FallenLog','A',-262,205,.75),('FallenLog','B',-160,175,.7),('FallenLog','C',-30,640,.8),('FallenLog','A',-190,690,.8),('SwingTree','B',-1478,205,.6),('SwingTree','A',-1668,140,.7),('SwingTree','C',-1330,420,.8),('SwingTree','B',-1920,300,.8)): put(bpy.data.meshes['Fern_'+k],c,(x,y,G(x,y)-1),rng.random()*6.28,s_,name=c+'_Fern')
me=bpy.data.objects['Sunbeams'].data; k=len(me.vertices)//81; v=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get('co',v); v=v.reshape(k,81,3); g=np.empty(k*81,np.float32); me.attributes['glow'].data.foreach_get('value',g); g=g.reshape(k,81)
for i in range(k):
    f=v[i].reshape(9,9,3); u=np.linspace(0,1,60); Lp=np.stack([np.interp(u*8,np.arange(9),f[:,j,c]) for j in range(9) for c in range(3)],1).reshape(-1,3); Lp=Lp[Lp[:,2]<500]
    if any((np.hypot(Lp[:,0]-x,Lp[:,1]-y)<r).any() for x,y,r in ((-150,440,130),(-1560,250,90))): g[i]=0
me.attributes['glow'].data.foreach_set('value',g.ravel())
bpy.data.orphans_purge(do_recursive=True); bpy.ops.wm.save_as_mainfile(filepath=OUT,compress=True); print('saved log + swing tree')
