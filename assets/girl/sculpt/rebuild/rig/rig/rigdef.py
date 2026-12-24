"""adds the bones for loose parts and works out the skin weights of every part -> rig/rig.json, rig/w_light.npz (and w_full.npz with 'full')"""
import json,sys,numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix,diags
from scipy.sparse.csgraph import connected_components
J=json.load(open('rig/skel.json')); d=np.load('rig/light.npz'); ss=lambda a,b,x:(lambda q:q*q*(3-2*q))(np.clip((x-a)/(b-a),0,1)); ar=np.array
def B(n,h,t,p): J[n]=([float(x) for x in h],[float(x) for x in t],p)
mid=lambda a,b,q:list(ar(a)*(1-q)+ar(b)*q)
for s,sg in(('L',1),('R',-1)):
    h,t,_=J['UpperArm.'+s]; B('UpperArmSwing.'+s,h,t,'Shoulder.'+s); h,t,_=J['ForeArm.'+s]; B('ForeArmTwist.'+s,mid(h,t,.5),t,'ForeArm.'+s)
h,t,_=J['UpperArm.R']; h0=ar((-.118,.027,1.243)); B('Pauldron.R',h0,h0+(ar(t)-ar(h))*.5,'Shoulder.R')
B('Bag',(-.175,-.022,.895),(-.185,-.022,.785),'Hips')
FANG=[((.172,.030,.880),(.180,.030,.770)),((.160,-.055,.880),(.185,-.052,.775)),((.123,-.108,.872),(.143,-.118,.768)),((.072,-.138,.862),(.074,-.190,.755))]
for i,(h,t) in enumerate(FANG): B(f'Fang{i+1}',h,t,'Hips')
# hair at the back: 4 columns of 3, following the locks
new=np.load('light/new.npz'); hv=d['V_Hair_Back']; HX=[-.072,-.026,.026,.072]; HZ=[z+new['D'][2] for z in(1.378,1.325,1.268,1.212)]; HC=np.zeros((4,4,3))
for c,x in enumerate(HX):
    for k,z in enumerate(HZ): q=hv[(np.abs(hv[:,2]-z)<.014)&(np.abs(hv[:,0]-x*(.8 if k==3 else 1))<.026)]; HC[c,k]=[x*(.62 if k==3 else .9 if k==2 else 1),np.median(q[:,1]) if len(q) else HC[c,k-1,1]+.008,z]
    for k in range(3): B(f'Hair{c+1}_{k+1}',HC[c,k],HC[c,k+1],'Head' if k==0 else f'Hair{c+1}_{k}')
BR={}
for n in('L_Front','L_Side','R_Front','R_Side'):
    v=d['V_Braid_'+n]; z1,z0=v[:,2].max()-.004,v[:,2].min(); Z=np.linspace(z1,z0,4); P=[]
    for z in Z: q=v[np.abs(v[:,2]-z)<.008]; P.append([(q[:,0].min()+q[:,0].max())/2,(q[:,1].min()+q[:,1].max())/2,z])
    BR[n]=ar(P)
    for k in range(3): B(f'Braid_{n}_{k+1}',P[k],P[k+1],'Head' if k==0 else f'Braid_{n}_{k}')
# skirt: 16 columns of 4 round the hips
NS=16; SZ_=[.815,.725,.635,.545,.455]; sv=d['V_Skirt']; O=ar([0,-.005]); A=np.arange(NS)*2*np.pi/NS; az=np.arctan2(sv[:,0]-O[0],-(sv[:,1]-O[1])); r=np.hypot(sv[:,0]-O[0],sv[:,1]-O[1]); SK=np.zeros((NS,5,3)); RR=np.zeros((NS,5))
for c in range(NS):
    for k,z in enumerate(SZ_):
        for dz,da in((.02,.2),(.04,.3),(.08,.4)):
            q=(np.abs(sv[:,2]-z)<dz)&(np.abs((az-A[c]+np.pi)%(2*np.pi)-np.pi)<da)
            if q.sum()>25: RR[c,k]=np.percentile(r[q],70); break
    k=RR[c]>0; RR[c]=np.interp(SZ_[::-1],ar(SZ_)[k][::-1],RR[c][k][::-1])[::-1]
    for k in range(1,5): RR[c,k]=max(RR[c,k],RR[c,k-1]+.004)
RR=(np.roll(RR,1,0)+2*RR+np.roll(RR,-1,0))/4
for c in range(NS):
    for k in range(5): SK[c,k]=[O[0]+RR[c,k]*np.sin(A[c]),O[1]-RR[c,k]*np.cos(A[c]),SZ_[k]]
    for k in range(4): B(f'Skirt{c+1:02d}_{k+1}',SK[c,k],SK[c,k+1],'Hips' if k==0 else f'Skirt{c+1:02d}_{k}')
B('Spear',(-.932,0,.85),(-.932,0,1.10),'Root')
json.dump(J,open('rig/rig.json','w')); np.savez('rig/chains.npz',HC=HC,SK=SK,RR=RR,A=A,**{'BR_'+k:v for k,v in BR.items()}); BN=list(J); BI={n:i for i,n in enumerate(BN)}; print(len(BN),'bones')
# ---------- weights
heat=np.load('rig/heat.npz'); HT=cKDTree(heat['V']); hn=[str(x) for x in heat['names']]; lab=np.load('rig/lab.npz'); names=[str(x) for x in lab['names']]
def girl(V,F,L,V0):                              # V0 = the same points before the neck was shortened: the rules below are written for that shape
    is_=lambda *a:np.isin(L,[names.index(k) for k in a]); dd,j=HT.query(V,k=4,workers=8); w=1/(dd+5e-4); w/=w.sum(1,keepdims=True); W=np.zeros((len(V),len(BN)),np.float32); hw=(heat['W'][j]*w[...,None]).sum(1)
    for i,n in enumerate(hn): W[:,BI[n]]=hw[:,i]
    x,y,z=V0.T; bi=lambda *a:[BI[n] for n in a]
    def move(k,src,dst,amt=1.):                       # hand part of one bone's share to another
        m=W[:,src].sum(1)*amt*k; W[:,src]*=(1-(amt*k))[:,None]; W[:,dst]+=m
    legs=bi('Thigh.L','Thigh.R','Shin.L','Shin.R'); move(ss(.845,.90,z)*(z>.7),legs,BI['Hips']); 
    belt=(is_('leather','metal','khaki','stud')&(z>.78)&(z<1.02)).astype(float); move(belt*ss(.79,.83,z),legs,BI['Hips'])
    # neck: collar bones pull on the shoulders only, never on the neck; along the neck one long even change chest -> neck -> head (front ends at the chin, back at the skull)
    X_,Y_,Z_=V.T; r=np.hypot(X_,Y_-.012); s_=Z_+.5*np.clip(-Y_,-.06,.06); sh=bi('Shoulder.L','Shoulder.R','UpperArm.L','UpperArm.R'); move((1-ss(.04,.11,np.abs(X_)))*ss(1.08,1.16,Z_),sh,BI['UpperChest'])
    c=((1-ss(.052,.092,r))*ss(1.20,1.225,Z_)*(Z_<1.42))[:,None]; a_,b_=ss(1.235,1.285,s_),ss(1.27,1.325,s_); N=np.zeros_like(W); N[:,BI['UpperChest']]=1-a_; N[:,BI['Neck']]=a_*(1-b_); N[:,BI['Head']]=a_*b_; W=(W*(1-c)+N*c).astype(np.float32)
    move(ss(1.30,1.325,s_)*(r<.11),[i for i in range(len(BN)) if i!=BI['Head']],BI['Head'])
    E=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]); E=np.vstack([E,E[:,::-1]]); Ad=coo_matrix((np.ones(len(E),np.float32),(E[:,0],E[:,1])),shape=(len(V),)*2).tocsr(); Ad.data[:]=1; Ad=diags((1/np.maximum(ar(Ad.sum(1)).ravel(),1)).astype(np.float32))@Ad
    n_=max(4,int(6*(len(V)/85811)**.5)); 
    fing=np.abs(x)>.60
    for _ in range(n_): W=np.where(fing[:,None],W,.5*W+.5*(Ad@W)).astype(np.float32)
    # upper arm: the part near the shoulder only swings, the roll comes in further down; lower arm: the half near the wrist follows the hand's roll
    for s,sg in(('L',1),('R',-1)):
        X=x*sg; k=1-ss(.17,.33,X); move(k,[BI['UpperArm.'+s]],BI['UpperArmSwing.'+s]); k=ss(.43,.55,X); move(k,[BI['ForeArm.'+s]],BI['ForeArmTwist.'+s])
    # head and everything hard on it
    hd=np.maximum(ss(1.345,1.375,z),is_('hair','band','bead','brow')&(z>1.25)&(np.abs(x)<.12)); hd=np.where(is_('hair')&(z<1.30),ss(1.24,1.30,z)*hd,hd); move(hd,[i for i in range(len(BN)) if i!=BI['Head']],BI['Head'])
    def only(k,b): W[k]=0; W[k,BI[b]]=1
    pm=is_('brass')&(z>1.2)&(x<-.05)&(z<1.4); q=pm.astype(np.float32); near=(z>1.15)&(z<1.42)&(x<-.03)&(x>-.36)   # smooth edge for the plate, then a short soft strip
    for _ in range(int(8*(len(V)/85811)**.5)): q=np.where(near,.4*q+.6*(Ad@q),q)
    pm=q>.42; only(pm,'Pauldron.R'); W0=W.copy()
    for _ in range(int(5*(len(V)/85811)**.5)): W=np.where((near&~pm)[:,None],.5*W+.5*(Ad@W),W).astype(np.float32)
    bg=(is_('bag')|(is_('stud','metal')&(x<-.180)))&(z<.92)&(z>.75)&(x<-.12); only(bg,'Bag')
    nc,c=connected_components(coo_matrix((np.ones(len(E)),(E[:,0],E[:,1])),shape=(len(V),)*2),directed=False); sz=np.bincount(c); main=np.argmax(sz)
    for q in range(nc):
        if q!=main and sz[q]>40: m=V[c==q].mean(0); b=min(range(4),key=lambda i:np.linalg.norm(m[:2]-ar(FANG[i]).mean(0)[:2])); only(c==q,f'Fang{b+1}')
    k=(c==main)&(x>.045)&(x<.10)&(y<-.112)&(z<.885)&(z>.74); f4=k&(is_('bone')|(y<-.150)); only(f4,'Fang4'); 
    return W
def chain(W,V,cols,Z,name,head):                      # cols: (column index a, b, mix); share along the chain by height
    a,b,m=cols; z=V[:,2]; n=len(Z)-1; mids=[(Z[k]+Z[k+1])/2 for k in range(n)]; lev=np.interp(-z,[-(Z[0]+.018)]+[-q for q in mids],[-1]+list(range(n))); lo=np.floor(lev).astype(int); fr=lev-lo; r=np.arange(len(V))
    for k,wk in((lo,1-fr),(np.minimum(lo+1,n-1),fr)):
        for c,wc in((a,1-m),(b,m)): idx=ar([[BI[head]]+[BI[name(c_,q)] for q in range(n)] for c_ in range(max(a.max(),b.max())+1)]); np.add.at(W,(r,idx[c,k+1]),wk*wc)
def loose(o,V):
    W=np.zeros((len(V),len(BN)),np.float32); x,y,z=V.T
    if o=='Skirt':
        az=np.arctan2(x-O[0],-(y-O[1]))%(2*np.pi); q=az/(2*np.pi/NS); a=np.floor(q).astype(int)%NS; chain(W,V,(a,(a+1)%NS,ss(0,1,q-np.floor(q))),SZ_,lambda c,k:f'Skirt{c+1:02d}_{k+1}','Hips')
    elif o=='Hair_Back': q=np.interp(x,HX,range(4)); a=np.minimum(np.floor(q).astype(int),2); chain(W,V,(a,a+1,q-a),HZ,lambda c,k:f'Hair{c+1}_{k+1}','Head')
    elif o.startswith('Braid'): n=o[6:]; a=np.zeros(len(V),int); chain(W,V,(a,a,np.zeros(len(V))),list(BR[n][:,2]),lambda c,k:f'Braid_{n}_{k+1}','Head')
    elif o.startswith('Eye'): W[:,BI['Eye.'+o[-1]]]=1
    elif o=='Spear': W[:,BI['Spear']]=1
    return W
def top(W,k=4):
    i=np.argsort(-W,1)[:,:k]; w=np.take_along_axis(W,i,1); w[w<.004]=0; w/=np.maximum(w.sum(1,keepdims=True),1e-9); return i.astype(np.int16),w.astype(np.float32)
if __name__=='__main__':
    for ver in sys.argv[1:] or ['light']:
        out={'bones':BN}; D=np.load(f'rig/{ver}.npz')
        for k in D.files:
            if not k.startswith('V_'): continue
            o=k[2:]; V,F=D[k],D['F_'+o]
            if o=='Girl': q=np.load(f'{ver}/new.npz'); assert len(q['V0'])==len(V) and np.abs(q['V']-V).max()<1e-5; W=girl(V,F,q['L'],q['V0'])
            else: W=loose(o,V)
            e=(W.sum(1)<=1e-6).sum(); i,w=top(W); out['i_'+o],out['w_'+o]=i,w; print(ver,o,len(V),'empty',e)
        np.savez(f'rig/w_{ver}.npz',**out)
