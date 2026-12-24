"""tidies the material marks: small stray islands, blue thumb tips, headband spill -> pt/label3.npz"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from ras import *
l=np.load('pt/label.npz'); names=[str(x) for x in l['names']]; I={n:i for i,n in enumerate(names)}; H=l['H'].astype(np.float32).copy(); d=np.load('pt/vd_Girl.npz'); V,F=d['V'],d['F']; x,row,z=750+V[:,0]/K,1837-V[:,1]/K,V[:,2]/K
E=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]); A=np.linalg.norm(np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]),axis=1)/2; va=np.bincount(F.ravel(),np.repeat(A/3,3),len(V))*1e6
def setl(k,n): H[k]=0; H[k,I[n]]=1
M=H.argmax(1); k=np.isin(M,[I['blue'],I['red']])&(np.abs(x-750)>250); setl(k,'skin'); print('thumb',k.sum())
b=M==I['band']; A_=np.c_[np.ones(b.sum()),z[b],np.abs(x[b]-750)]; w=np.ones(b.sum())
for _ in range(20): c=np.linalg.lstsq(A_*w[:,None],row[b]*w,rcond=None)[0]; r=row[b]-A_@c; w=1/(1+(r/4)**2)
print('band plane',c,np.percentile(r,[1,5,25,50,75,95,99]))
az=np.degrees(np.arctan2(np.abs(x[b]-750),z[b]-20))
for a in range(0,180,15):
    q=(az>=a)&(az<a+15)
    if q.sum(): print(a,q.sum(),np.percentile(r[q],[2,10,50,90,98]).round(1))
np.save('pt/band.npy',c)
M=H.argmax(1); setl((M==I['red'])&(z>0)&(((x>748)&(x<775)&(row>715)&(row<752))|((x>780)&(x<802)&(row>728)&(row<755)&(row<740+.55*(x-780)))),'leather'); setl((M==I['red'])&(row>470)&(row<585)&(np.abs(x-750)<95),'hair')
M=H.argmax(1); r_=M==I['red']; setl(r_&(z>0)&(((x>720)&(x<728.5)&(row>721)&(row<735))|((x>747)&(x<758)&(row>734)&(row<746))),'leather')
import cv2; ear=np.float32([(735.6,511.7),(739.5,516),(746.6,517),(753.2,513.2),(757.6,509.6),(763.8,498.4),(766.3,484),(765.3,475.4),(761,470.6),(753.7,469.2),(746.6,472.4),(741,480.7),(737.7,500)]); q=np.c_[750-z,row].astype(np.float32); cand=np.where((np.abs(x-750)>np.interp(row,[470,500,508],[65,59,54]))&(row>468)&(row<518)&(z>-20)&(z<20))[0]; ins=np.array([cv2.pointPolygonTest(ear,(float(a),float(b_)),False)>=0 for a,b_ in q[cand]]); setl(cand[ins],'skin'); print('ear',ins.sum())
cc=np.interp(z,[-25,-10,10,30,50,80,95],[447,445.5,442.5,436.5,429.5,415.8,414.8]); v=row-cc; up=b&(v<-6.6); lo=b&(v>6.4); setl(up,'hair'); setl(lo&(z>42),'skin'); setl(lo&(z<=42),'hair'); ext=(np.abs(v)<5.8)&(z<14)&(z>-22)&(np.abs(x-750)>np.interp(z,[-22,14],[80,78]))&(M==I['hair']); setl(ext,'band'); print('band',b.sum(),up.sum(),lo.sum(),ext.sum())
away=(np.abs(row-cc)>7.2); H[away,I['band']]=0; H/=np.maximum(H.sum(1,keepdims=True),1e-6)
setl(H.argmax(1)==I['brow'],'skin'); H[:,I['brow']]=0; H/=np.maximum(H.sum(1,keepdims=True),1e-6)
if __name__=='__main__':
    for it in range(4):
        M=H.argmax(1); s=M[E[:,0]]==M[E[:,1]]; nc,cl=connected_components(coo_matrix((np.ones(s.sum()),(E[s,0],E[s,1])),shape=(len(V),)*2),directed=False); ar=np.bincount(cl,va); lb=np.zeros(nc,int); lb[cl]=M; sm=ar<np.where(np.isin(lb,[I['red'],I['blue'],I['skin'],I['leather'],I['khaki']]),220.,60.); e=E[~s]; e=np.vstack([e,e[:,::-1]]); e=e[sm[cl[e[:,0]]]]
        if not len(e): break
        key=cl[e[:,0]].astype(np.int64)*32+M[e[:,1]]; u,ct=np.unique(key,return_counts=True); o=np.argsort(ct); best=np.full(nc,-1); best[u[o]//32]=u[o]%32; k=best[cl]>=0; print(it,'small islands',(best>=0).sum(),'points',k.sum()); H[k]=0; H[np.where(k)[0],best[cl[k]]]=1
    np.savez('pt/label3.npz',H=H,L=H.argmax(1),names=l['names'])
