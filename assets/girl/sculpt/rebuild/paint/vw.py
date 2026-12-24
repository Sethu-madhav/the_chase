"""vw.py out.png az[,top] scale x0,y0,x1,y1 names [az scale box names ...] : clay pictures with a grid, in view pixels"""
import sys,numpy as np,cv2
from ras import *
_c={}
def load(ns):
    V=[];F=[];Q=[];b=0;ids=[]
    for n in ns:
        d=_c.setdefault(n,np.load(f'pt/vd_{n}.npz')); v=d['V']; V.append(v);F.append(d['F']+b);Q.append(np.c_[d['N'],d['cur'],d['ao'],d['near'],d['sky']]); ids.append(np.full(len(v),0)); b+=len(v)
    return np.vstack(V),np.vstack(F),np.vstack(Q)
ALL=['Girl','Skirt','Hair_Back','Braid_L_Front','Braid_L_Side','Braid_R_Front','Braid_R_Side','Eye_L','Eye_R']
def cam(V,az):                       # view pixels ; az degrees around the vertical, 0 front, 90 her left side, 180 back ; 'top','bot'
    if az=='top': return np.c_[750+V[:,0]/K,1000+V[:,2]/K,V[:,1]]
    if az=='bot': return np.c_[750+V[:,0]/K,1000-V[:,2]/K,-V[:,1]]
    a=np.radians(float(az)); return np.c_[750+(V[:,0]*np.cos(a)-V[:,2]*np.sin(a))/K,1837-V[:,1]/K,V[:,0]*np.sin(a)+V[:,2]*np.cos(a)]
def view(V,F,az,s,box):
    p=cam(V,az); x0,y0,x1,y1=box; q=np.c_[(p[:,0]-x0)*s,(p[:,1]-y0)*s,p[:,2]]; return zbuf(q,F,int((x1-x0)*s),int((y1-y0)*s),0)
def grid(im,s,box,st):
    x0,y0,x1,y1=box
    for x in range(-(-x0//st)*st,x1,st): cv2.line(im,(int((x-x0)*s),0),(int((x-x0)*s),im.shape[0]),(255,170,60),1); cv2.putText(im,str(x),(int((x-x0)*s)+2,11),0,.4,(0,0,200),1)
    for y in range(-(-y0//st)*st,y1,st): cv2.line(im,(0,int((y-y0)*s)),(im.shape[1],int((y-y0)*s)),(255,170,60),1); cv2.putText(im,str(y),(2,int((y-y0)*s)-2),0,.4,(0,0,200),1)
    return im
def clay(V,F,Q,az,s,box):
    fid,bc,_=view(V,F,az,s,box); ok=fid>=0; f=F[np.maximum(fid,0)]; w=np.dstack([1-bc.sum(2),bc])[...,None]; q=(Q[f]*w).sum(2); g=.25+.75*q[...,6]**1.0; g=g*(1+.35*np.clip(q[...,4]/.5,-1,1)); g*=.8+.2*q[...,1]; return np.dstack([np.where(ok,np.clip(g,0,1)*235,150)]*3).astype('u1')
if __name__=='__main__':
    a=sys.argv; out=[]
    for i in range(2,len(a),4):
        ns=ALL if a[i+3]=='all' else a[i+3].split('+'); box=tuple(int(v) for v in a[i+2].split(',')); s=float(a[i+1]); im=clay(*load(ns),a[i],s,box); out.append(grid(im,s,box,50 if s<4 else 20))
    h=max(o.shape[0] for o in out); cv2.imwrite(a[1],np.hstack([np.pad(o,((0,h-o.shape[0]),(0,8),(0,0))) for o in out]))
