"""how much the skin of her neck stretches and how evenly the neck moves. python rig/neckskin.py [folder with moves] [weights] [names]"""
import sys; sys.path.insert(0,'rig'); from moves import *
import glob
mv=sys.argv[1] if len(sys.argv)>1 else 'rig/moves_out'; wf=sys.argv[2] if len(sys.argv)>2 else 'rig/w_light.npz'; only=sys.argv[3:]
w=np.load(wf); d=np.load('rig/light.npz'); V,F=d['V_Girl'],d['F_Girl']; I,Wt=w['i_Girl'],w['w_Girl']; q=np.load('light/new.npz'); L=np.load('rig/lab.npz'); sk=q['L']==[str(x) for x in L['names']].index('skin')
k=sk&(np.abs(V[:,0])<.075)&(V[:,2]>1.245)&(V[:,2]<1.345)&(V[:,1]>-.055)&(V[:,1]<.085)
E=np.unique(np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),1),axis=0); E=E[k[E].all(1)]; ids=np.flatnonzero(k); mp=np.full(len(V),-1); mp[ids]=np.arange(len(ids)); E=mp[E]; v,i,wt=V[ids],I[ids],Wt[ids]; l0=np.linalg.norm(v[E[:,0]]-v[E[:,1]],axis=1); ok=l0>.0008; E,l0=E[ok],l0[ok]
U=BI['UpperChest']; H=BI['Head']; eu=lambda R:Ro.from_matrix(R).as_euler('ZXY',degrees=True); rel=lambda X,a,b:np.swapaxes(X[:,a],-1,-2)@X[:,b]
print(len(ids),'points on the neck'); print('%-17s stretch of the skin 95%% / 99%% / worst 0.5%%    squeeze 1%%    head against chest: turn, nod, tilt          biggest change of speed per picture: chest, head-chest (deg)'%'')
for f in sorted(glob.glob(mv+'/*.npz')):
    n=f.split('/')[-1][:-4]
    if only and n not in only: continue
    m=np.load(f); G,P=m['G'],m['P']; X=G@np.swapaxes(RR,-1,-2); r=[]
    for t in range(len(G)):
        x=np.zeros_like(v)
        for c in range(4): b=i[:,c]; x+=wt[:,c,None]*(P[t,b]+np.einsum('kij,kj->ki',X[t,b],v-RP[b]))
        r.append(np.linalg.norm(x[E[:,0]]-x[E[:,1]],axis=1)/l0)
    r=ar(r); e=eu(rel(X,U,H)); J=lambda A:np.linalg.norm(Ro.from_matrix((np.swapaxes(A[1:-1],-1,-2)@A[2:])@np.swapaxes(np.swapaxes(A[:-2],-1,-2)@A[1:-1],-1,-2)).as_rotvec(degrees=True),axis=1).max()
    wt_=np.percentile(r,99,axis=1); print('%-17s %.2f / %.2f / %.2f (picture %d)   %.2f    '%(n,np.percentile(r,95),np.percentile(r,99),np.percentile(r,99.5),wt_.argmax()+1,np.percentile(r,1)),' '.join('%4.0f..%-4.0f'%(e[:,a].min(),e[:,a].max()) for a in(0,1,2)),'   %.1f  %.1f'%(J(X[:,U]),J(rel(X,U,H))))
