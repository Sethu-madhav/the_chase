"""python girl_a_body.py <MakeHuman data folder (mpfb2/src/mpfb/data)> <old rig .npz> <out.npz> : the young swamp hunter's body from the CC0 MakeHuman base.
Shapes it with MakeHuman's own targets to the character sheet, turns it into the Mixamo T-pose (so her Mixamo moves keep working) and scales it to 200 units.
Space: x = her left, y = up, z = front."""
import sys,os,json,gzip,glob,numpy as np
MH,RIG,OUT=sys.argv[1:4]; nrm=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9); ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
V,F,G,grp=[],[],[],None
for l in open(MH+'/3dobjs/base.obj'):
    s=l.split()
    if not s: continue
    if s[0]=='v': V.append([float(x) for x in s[1:4]])
    elif s[0] in 'go': grp=s[1]
    elif s[0]=='f': q=[int(x.split('/')[0])-1 for x in s[1:]]; F.append(q if len(q)==4 else q+q[-1:]); G.append(grp)
V=np.array(V); F=np.array(F); G=np.array(G); JV={g:np.unique(F[G==g]) for g in np.unique(G)}
def tgt(name,k=1.):
    p=f'{MH}/targets/{name}.target.gz'; global V
    for l in gzip.open(p,'rt'):
        s=l.split()
        if len(s)==4 and s[0][0]!='#': D[int(s[0])]+=k*np.array([float(x) for x in s[1:]])
D=np.zeros_like(V)
# ---- who she is: about twelve, mixed features, sturdy
AGE=dict(child=.80,young=.20); RACE=dict(asian=.50,caucasian=.28,african=.22)
for a,ka in AGE.items():
    for r,kr in RACE.items(): tgt(f'macrodetails/{r}-female-{a}',ka*kr)
    for m,km in (('averagemuscle',.55),('maxmuscle',.45)):
        for w,kw in (('averageweight',.88),('minweight',.12)): tgt(f'macrodetails/universal-female-{a}-{m}-{w}',ka*km*kw)
FACE={'head/head-oval':.20,'head/head-age-decr':.60,'chin/chin-triangle':.55,'chin/chin-width-decr':.05,'chin/chin-prominent-incr':.15,'chin/chin-jaw-drop-decr':.2,
 'nose/nose-width3-incr':.18,'nose/nose-width2-decr':.45,'nose/nose-width1-decr':.40,'nose/nose-point-width-incr':.28,'nose/nose-volume-decr':.32,'nose/nose-trans-down':.35,'nose/nose-scale-horiz-decr':.05,'nose/nose-scale-vert-decr':.25,'nose/nose-point-up':.12,'nose/nose-scale-depth-decr':.28,'nose/nose-curve-concave':.15,'nose/nose-base-up':.10,'nose/nose-greek-decr':.10,
 'mouth/mouth-upperlip-volume-decr':.55,'mouth/mouth-lowerlip-volume-decr':.50,'mouth/mouth-scale-vert-decr':.30,'mouth/mouth-cupidsbow-incr':.25,'mouth/mouth-scale-horiz-incr':.08,'mouth/mouth-angles-up':.12,'mouth/mouth-trans-down':.12,'mouth/mouth-trans-backward':.40,'mouth/mouth-scale-depth-decr':.40,
 'eyebrows/eyebrows-trans-down':.25,'forehead/forehead-scale-vert-decr':.10}
for s in 'lr': FACE.update({f'cheek/{s}-cheek-volume-incr':.32,f'eyes/{s}-eye-scale-incr':.55,f'eyes/{s}-eye-corner2-up':.35,f'eyes/{s}-eye-height2-incr':.25,f'eyes/{s}-eye-epicanthus-in':.12,f'ears/{s}-ear-wing-incr':.10})
FACE.update(json.loads(os.environ.get('FACE','{}')))
for n,k in FACE.items(): tgt(n,k)
V=V+D; J=lambda n:V[JV['joint-'+n]].mean(0)
# ---- skin weights (Mixamo names) and joints
W_=json.load(open(MH+'/rigs/standard/weights.mixamo.json'))['weights']; R_=json.load(open(MH+'/rigs/standard/rig.mixamo.json'))['bones']; o=np.load(RIG,allow_pickle=True); BN=[str(x) for x in o['names']]; par=dict(zip(BN,[str(x) for x in o['parents']])); oh=dict(zip(BN,o['heads'])); P='mixamorig:'
W=np.zeros((len(V),len(BN)))
for b,l in W_.items():
    for i,w in l: W[i,BN.index(b)]+=w
W/=np.maximum(W.sum(1,keepdims=True),1e-9)
def pos(e): return J(e['cube_name'][6:]) if e.get('strategy')=='CUBE' else V[e['vertex_indices']].mean(0) if 'vertex_indices' in e else V[e['vertex_index']]
H={b:pos(e['head']) for b,e in R_.items()}
for S,s in (('Left','l'),('Right','r')):
    for f,k in (('Thumb',1),('Index',2),('Middle',3),('Ring',4),('Pinky',5)): H[f'{P}{S}Hand{f}4']=J(f'{s}-finger-{k}-4')
    H[f'{P}{S}Toe_End']=J(f'{s}-toe-2-4'); H[P+S[0]+'eye']=J(s+'-eye')
H[P+'HeadTop_End']=J('head-2')
# ---- into the T-pose
def rot(a,b):
    a,b=nrm(a),nrm(b); v=np.cross(a,b); c=a@b; K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]); return np.eye(3)+K+K@K/(1+c)
def frame(d,u): d=nrm(d); u=nrm(u-(u@d)*d); return np.stack([d,u,np.cross(d,u)],1)
R={}
for S,sx in (('Left',1.),('Right',-1.)):
    h=lambda n:H[P+S+n]; X=np.array([sx,0,0]); Zf=np.array([0,0,1.]); a,e,w=h('Arm'),h('ForeArm'),h('Hand'); cr=(a+w)/2-e; cr=cr if cr@Zf>0 else Zf
    R[S+'Arm']=frame(X,Zf)@frame(e-a,cr).T; fa=frame(X,Zf)@frame(w-e,cr).T; hd=frame(X,Zf)@frame(h('HandMiddle1')-w,h('HandIndex1')-h('HandPinky1')).T; rel=fa.T@hd; tw=np.arctan2((hd@fa.T)[2,1]-(hd@fa.T)[1,2],(hd@fa.T)[1,1]+(hd@fa.T)[2,2]); c,s_=np.cos(tw*.5),np.sin(tw*.5); R[S+'ForeArm']=np.array([[1,0,0],[0,c,-s_],[0,s_,c]])@fa; R[S+'Hand']=hd; print(S,'hand twist',round(np.degrees(tw)))
    for f in ('Index','Middle','Ring','Pinky'):
        for k in (1,2,3): n=f'{S}Hand{f}{k}'; R[n]=rot(hd@(H[f'{P}{S}Hand{f}{k+1}']-H[P+n]),X*1.+np.array([0,-.10*(k-1),0]))@hd
    for k in (1,2,3): n=f'{S}HandThumb{k}'; R[n]=rot(hd@(H[f'{P}{S}HandThumb{k+1}']-H[P+n]),oh[f'{P}{S}HandThumb{k+1}']-oh[P+n])@hd
    ul=rot(h('Leg')-h('UpLeg'),oh[P+S+'Leg']-oh[P+S+'UpLeg']); R[S+'UpLeg']=ul; R[S+'Leg']=rot(h('Foot')-h('Leg'),oh[P+S+'Foot']-oh[P+S+'Leg']); d=h('ToeBase')-h('Foot'); d[1]=0; R[S+'Foot']=R[S+'ToeBase']=rot(d,np.array([0,0,1.]))
Q,p={},{}
for b in BN:
    q=par[b]; Q[b]=R.get(b[len(P):],Q.get(q,np.eye(3)) if q in Q and b[len(P):] not in R else np.eye(3)); hb=H.get(b,oh[b]); p[b]=hb if q not in Q else p[q]+Q[q]@(hb-H.get(q,oh[q])); H.setdefault(b,hb)
VT=np.zeros_like(V)
for i,b in enumerate(BN):
    w=W[:,i]
    if w.any(): m=w>0; VT[m]+=w[m,None]*((V[m]-H[b])@Q[b].T+p[b])
m=W.sum(1)<.5; VT[m]=V[m]; V=VT; H=p
# ---- the sheet's proportions: bigger head, sturdy lower legs; then 200 units tall
body=np.unique(F[G=='body']); hd=W[:,[BN.index(P+x) for x in ('Head','Leye','Reye','HeadTop_End')]].sum(1); nk=H[P+'Head'].copy(); KH=float(os.environ.get('KH','1.33'))
V=V+(V-nk)*(KH-1)*np.where(hd>0,hd,0)[:,None]
for b in ('Leye','Reye','HeadTop_End'): H[P+b]=nk+(H[P+b]-nk)*KH
# ---- the sheet's face: narrower than MakeHuman's, tapering to the chin, shorter nose, longer chin; eyes closer together and a little bigger (the eyeball grows with its lids)
EK,EO=float(os.environ.get('EK','.21')),float(os.environ.get('EO','.09')); NX=float(os.environ.get('NX','1')); eyeL,eyeR=H[P+'Leye'].copy(),H[P+'Reye'].copy(); _q=V[body][hd[body]>.6]; HW=np.abs(_q[np.abs(_q[:,1]-eyeL[1])<.15*(eyeL[0]-eyeR[0])][:,0]).max()*.97; _q=_q[np.abs(_q[:,0])<.1*HW]; CH_=_q[_q[:,2]>_q[:,2].max()-.5*HW][:,1].min(); EC=eyeL[1]-CH_; print('eye to chin',EC,'half width',HW)
def narrow(X,w):
    u=(X[:,1]-eyeL[1])/EC; k=np.interp(u,[-1.1,-.95,-.80,-.62,-.42,-.15,.1,.6,1.2],[.80,.82,.88,.945,.945,.895,.875,.89,.92]); a=np.abs(X[:,0])/HW; return np.stack([-(1-k)*NX*X[:,0]*ss(.08,.80,a),EC*np.interp(u,[-1.5,-1.05,-.85,-.70,-.46,-.2,.05],[-.035,-.035,.005,.036,.042,.018,0]),0*u],1)*w[:,None]
cd={s:narrow(c[None],np.ones(1))[0] for c,s in ((eyeL,1),(eyeR,-1))}; dv=narrow(V,np.clip(hd*1.2,0,1)); gap0=eyeL[0]-eyeR[0]
for c,s in ((eyeL,1),(eyeR,-1)): d=(V-c)[:,:2]/(gap0*np.array([.36,.30])); kk=np.exp(-(d**2).sum(1)**1.6)[:,None]*(V[:,2]>nk[2]+.4*(eyeL[2]-nk[2]))[:,None]; dv=dv*(1-kk)+cd[s]*kk
V=V+dv; eyeL,eyeR=eyeL+cd[1],eyeR+cd[-1]; gap=eyeL[0]-eyeR[0]; front=ss(.3,.75,(V[:,2]-nk[2])/(eyeL[2]-nk[2]))
for s_ in 'LR': H[P+s_+'eye']=eyeL if s_=='L' else eyeR
def big(X,fr=1.):
    Y=X.copy()
    for c,s in ((eyeL,1),(eyeR,-1)): d=(X-c)[:,:2]/(gap*np.array([.50,.40])); kk=np.exp(-(d**2).sum(1)**1.6)*fr; Y=Y+(X-c)*EK*kk[:,None]+np.array([s*EO,.02,-.05])*gap*kk[:,None]
    return Y
hdv=hd>.5; keep=V.copy(); V[hdv]=big(V[hdv],front[hdv])
for g,c,s in (('helper-l-eye',eyeL,1),('helper-r-eye',eyeR,-1)): i=JV[g]; c0=keep[i].min(0)*.5+keep[i].max(0)*.5; V[i]=c+(keep[i]-c0-(dv[i]-dv[i].mean(0)))*(1+EK)+np.array([s*EO,.02,-.05])*gap
for b,c,s in (('Leye',eyeL,1),('Reye',eyeR,-1)): H[P+b]=c+np.array([s*EO,.02,-.05])*gap
y0=V[body][:,1].min(); k=float(os.environ.get('TALL','197'))/np.ptp(V[body][:,1]); kd=k; T=lambda q:(q-[0,y0,0])*k+[0,1.5,0]; V=T(V); H={b:T(q) for b,q in H.items()}
# sturdier legs and arms, shorter neck
def thick(a,b,r,names,t0=-.2,t1=1.1):
    global V
    A,B=H[P+a],H[P+b]; d=(B-A)/((B-A)@(B-A)); w=W[:,[BN.index(P+n) for n in names]].sum(1); t=(V-A)@d; q=V-A-t[:,None]*(B-A); V=V+q*(r(t)*w)[:,None]
for S in ('Left','Right'):
    thick(S+'UpLeg',S+'Leg',lambda t:.03+0*t,(S+'UpLeg',)); thick(S+'Leg',S+'Foot',lambda t:.10-.02*ss(.8,1.05,t),(S+'Leg',)); thick(S+'Arm',S+'ForeArm',lambda t:.01*ss(0,.4,t),(S+'Arm',)); thick(S+'ForeArm',S+'Hand',lambda t:.07+0*t,(S+'ForeArm',))
    f=W[:,[BN.index(P+S+n) for n in ('Foot','ToeBase')]].sum(1); c=H[P+S+'Foot']; V=V+(V-c)*np.array([.14,0,.06])*f[:,None]
dn=lambda q:np.array([0,1.,0])*(-float(os.environ.get('NS','3.0'))*ss(154,169,q[...,1])*(np.abs(q[...,0])<17))[...,None]; V=V+dn(V); H={b:(q+dn(q) if b[len(P):] in ('Neck','Head','HeadTop_End','Leye','Reye') else q) for b,q in H.items()}
# slimmer hips and waist (the clothes follow them)
aw=np.clip(W[:,[i for i,b in enumerate(BN) if 'Arm' in b or 'Hand' in b]].sum(1)*1.5,0,1); slim=lambda y:1-np.interp(y,[62,80,92,104,112,122,132,142],[.04,.10,.14,.13,.08,.03,.02,0])*float(os.environ.get('SLIM','1')); V[:,0]*=1-(1-slim(V[:,1]))*(1-aw)
for b in ('LeftUpLeg','RightUpLeg'): H[P+b]=H[P+b]*np.array([slim(H[P+b][1]),1,1])
chin=V[body][(hd[body]>.6)&(np.abs(V[body][:,0])<.6)&(V[body][:,2]>V[body][hd[body]>.6][:,2].max()-7)][:,1].min(); print('height',round(np.ptp(V[body][:,1]),1),'chin',round(chin,1),'heads',round((V[body][:,1].max()-1.5)/(V[body][:,1].max()-chin),2))
ec_=H[P+'Leye'][1]-chin; FS_=ec_/float(os.environ.get('EC0','15.15')); print('height eye to chin',ec_.round(2),'face scale',FS_.round(3))
for b in ('Hips','Spine2','Neck','Head','Leye','LeftArm','LeftForeArm','LeftHand','LeftHandMiddle4','LeftUpLeg','LeftLeg','LeftFoot','LeftToeBase'): print(b,H[P+b].round(1),'old',oh[P+b].round(1))
# ---- masks and expressions, read off MakeHuman's own targets
def delta(*names):
    global D
    keep=D; D=np.zeros_like(V)
    for n in names:
        n,k=n if isinstance(n,tuple) else (n,1.); tgt(n,k)
    d,D=D,keep; return d
mag=lambda *n:(lambda d:d/d.max())(np.linalg.norm(delta(*n),axis=1))
M=np.stack([np.maximum(mag('mouth/mouth-upperlip-volume-incr'),mag('mouth/mouth-lowerlip-volume-incr')),mag('cheek/l-cheek-volume-incr','cheek/r-cheek-volume-incr'),mag('nose/nose-point-width-incr'),mag('eyes/l-eye-eyefold-down','eyes/r-eye-eyefold-down'),mag('ears/l-ear-scale-incr','ears/r-ear-scale-incr')],1)
def ex(*n): return sum(kr*delta(*[(f'expression/units/{r}/{x[0]}',x[1]) for x in n]) for r,kr in RACE.items())*kd*KH*(1+.6*EK*(np.exp(-(((V-H[P+'Leye'])[:,:2]/[5.,4.])**2).sum(1)**2)+np.exp(-(((V-H[P+'Reye'])[:,:2]/[5.,4.])**2).sum(1)**2)))[:,None]
E={'Smile':ex(('mouth-corner-puller',.75),('mouth-part-later',0.) if 0 else ('mouth-elevation',.12),('cheek-squint' if 0 else 'eye-left-slit',.12),('eye-right-slit',.12)),'Blink':ex(('eye-left-closure',1.),('eye-right-closure',1.)),'Frown':ex(('eyebrows-left-down',.8),('eyebrows-right-down',.8),('nose-left-elevation',.15),('nose-right-elevation',.15)),'Brows':ex(('eyebrows-left-up',.8),('eyebrows-right-up',.8)),'Open':ex(('mouth-open',.8))}
V=V+.11*E['Frown']+.10*E['Blink']; E['Blink']=E['Blink']*.90; np.savez_compressed(OUT,M=M,**{'E_'+a:b.astype(np.float32) for a,b in E.items()},V=V,F=F,G=G,W=W.astype(np.float32),FS=FS_,names=np.array(BN),H=np.array([H[b] for b in BN]))
