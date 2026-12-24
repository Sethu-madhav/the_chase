"""pv.py out.png key(full|base) light(0..1) az scale box [...] : quick look at the painted model"""
import sys; from vw import *
from scipy.spatial import cKDTree
TX={'Girl':('Body','Head'),'Skirt':('Skirt',),'Hair_Back':('Hair',),'Braid_L_Front':('Braids',0),'Braid_L_Side':('Braids',1),'Braid_R_Front':('Braids',2),'Braid_R_Side':('Braids',3)}
a=sys.argv; key,li=a[2],float(a[3]); hide=[]
if key=='spear': TX={'Spear':('Spear',)}; key='full'
if ':' in key: key,h=key.split(':'); hide=h.split(',')
V=[];U=[];T=[];N=[];b=0; tex=[]; names={}
for n,p in TX.items():
    if n in hide: continue
    u=np.load(f'pt/uv_{n}.npz'); v=np.load(f'pt/bv_{n}.npy')[:,[0,2,1]]*[1,1,-1]; F=u['F']; uv=u['uv'].astype(np.float64); k=np.zeros(len(F),int)
    for q in (p if n=='Girl' else p[:1]):
        if q not in names: names[q]=len(tex); tex.append(np.load(f'pt/tx_{q}.npz')[key])
    k[:]=names[p[0]]
    if n=='Girl': k[u['part']]=names['Head']
    if p[0]=='Braids': uv=uv*.5+[.5*(p[1]%2),.5*(p[1]//2)]
    nn=vnorm(v,F); V.append(v[F].reshape(-1,3)); N.append(nn[F].reshape(-1,3)); U.append(uv.reshape(-1,2)); T.append(k)
import os
if os.path.exists('pt/tx_Eyes.npz') and 'Spear' not in TX:
    from eyeuv import eye
    names['Eyes']=len(tex); tex.append(np.load('pt/tx_Eyes.npz')[key if key in('full','base') else 'full'])
    for s in(1,-1): v,uv,F=eye(s); nn=vnorm(v,F); V.append(v[F].reshape(-1,3)); N.append(nn[F].reshape(-1,3)); U.append(uv[F].reshape(-1,2)); T.append(np.full(len(F),names['Eyes']))
V=np.vstack(V);U=np.vstack(U);N=np.vstack(N);T=np.concatenate(T); F=np.arange(len(V)).reshape(-1,3); out=[]
for i in range(4,len(a),3):
    az,s,box=a[i],float(a[i+1]),tuple(int(v) for v in a[i+2].split(',')); ss_=2; fid,bc,_=view(V,F,az,s*ss_,box); ok=fid>=0; f=F[fid[ok]]; w=np.c_[1-bc[ok].sum(1),bc[ok]][...,None]; uv=(U[f]*w).sum(1); n=(N[f]*w).sum(1); t=T[fid[ok]]; c=np.zeros((len(uv),3),np.float32)
    for q in range(len(tex)):
        m=t==q; S=tex[q].shape[0]; x=uv[m,0]*S-.5; y=(1-uv[m,1])*S-.5; x0=np.clip(np.floor(x).astype(int),0,S-2); y0=np.clip(np.floor(y).astype(int),0,S-2); fx,fy=(x-x0)[:,None],(y-y0)[:,None]; I=tex[q]; c[m]=(I[y0,x0]*(1-fx)*(1-fy)+I[y0,x0+1]*fx*(1-fy)+I[y0+1,x0]*(1-fx)*fy+I[y0+1,x0+1]*fx*fy)
    A=np.radians(float(az)) if az not in('top','bot') else 0; L=np.array([-.45*np.cos(A)+.65*np.sin(A),.62,.45*np.sin(A)+.65*np.cos(A)]); L/=np.linalg.norm(L); d=np.clip(n@L*.5+.5,0,1); tex_c=c.copy(); c=c*(1-li+li*(.35+.95*d[:,None])); im=np.full(ok.shape+(3,),(246,246,240),np.float32); im[ok]=c
    if os.environ.get('CMP'):              # plain sculpt on top, painted below, same lamp
        A=np.radians(float(az)); q=np.array([-.62,.55,.56]); L=np.array([q[0]*np.cos(A)+q[2]*np.sin(A),q[1],-q[0]*np.sin(A)+q[2]*np.cos(A)]); L/=np.linalg.norm(L); f2=np.array([.6,.1,.5]); f2=np.array([f2[0]*np.cos(A)+f2[2]*np.sin(A),f2[1],-f2[0]*np.sin(A)+f2[2]*np.cos(A)]); f2/=np.linalg.norm(f2); n1=n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-6); sh=.34+.78*np.clip(n1@L,0,1)+.16*np.clip(n1@f2,0,1); base=tex_c.copy(); im2=im.copy(); im2[ok]=(205*sh)[:,None]; im[ok]=base*sh[:,None]; im=np.vstack([im2,im])
    im=im; im=cv2.resize(im,None,fx=1/ss_,fy=1/ss_,interpolation=cv2.INTER_AREA); out.append(im.clip(0,255).astype('u1')[...,::-1])
h=max(o.shape[0] for o in out); cv2.imwrite(a[1],np.hstack([np.pad(o,((0,h-o.shape[0]),(0,6),(0,0)),constant_values=255) for o in out]))
