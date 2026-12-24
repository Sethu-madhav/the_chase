"""stroke direction per point: along folds, strands and limbs (the direction in which the surface does not bend)"""
import numpy as np,scipy.sparse as sp,sys
def run(n,it):
    d=dict(np.load(f'pt/vd_{n}.npz')); V,F,N=d['V'],d['F'],d['N'].astype(np.float32); m=len(V); E=np.unique(np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),1),axis=0); A=(sp.coo_matrix((np.ones(2*len(E),np.float32),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(m,m))+sp.identity(m,dtype=np.float32)).tocsr(); P=sp.diags(1/np.asarray(A.sum(1)).ravel()).astype(np.float32)@A
    T=np.stack([N[:,i]*N[:,j] for i,j in((0,0),(0,1),(0,2),(1,1),(1,2),(2,2))],1); o=np.c_[d['ao'],d['near'],d['sky'],d['cur']].astype(np.float32); s=o.copy()
    for i in range(it): T=P@T
    for i in range(6): s=P@s
    M=np.empty((m,3,3),np.float32); M[:,0,0]=T[:,0];M[:,0,1]=M[:,1,0]=T[:,1];M[:,0,2]=M[:,2,0]=T[:,2];M[:,1,1]=T[:,3];M[:,1,2]=M[:,2,1]=T[:,4];M[:,2,2]=T[:,5]
    w,U=np.linalg.eigh(M); D=U[:,:,0]; st=(w[:,1]-w[:,0]); D=D-(D*N).sum(1,keepdims=True)*N; D/=np.maximum(np.linalg.norm(D,axis=1),1e-6)[:,None]; np.savez(f'pt/fd_{n}.npz',D=D.astype(np.float32),st=st.astype(np.float32),s=s); print(n,np.percentile(st,[10,50,90]).round(4))
if __name__=="__main__":
    for n in sys.argv[1:]: run(n,25)
