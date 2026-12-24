"""all moves. python rig/make.py [names]"""
import sys; sys.path.insert(0,'rig'); from moves import *
def tile(G,hip,ank,st,fix):                        # clean the feet on three cycles in a row, keep the middle one
    L=len(G); st=ar(st,float); GG=np.concatenate([G]*3); HH=np.concatenate([hip+st*i for i in range(3)]); AA={s:np.concatenate([v+st*i for i in range(3)]) for s,v in ank.items()}; GG,HH,inf=feet(GG,HH,AA,**fix); return GG[L:2*L],HH[L:2*L]-st,{s:dict(iv=[(max(i-L,0),min(j-L,L)) for i,j in inf[s]['iv'] if j>L and i<2*L]) for s in'LR'}
RUN=dict(swing=.4,body=.72)                        # running: the head goes with the body
def loopmove(name,G,hip,ank,st,fix={},nk={}):
    d=np.arctan2(st[0],-st[1]) if np.linalg.norm(st)>.05 else 0; o=ar([hip[0,0],hip[0,1],0]); G,hip,ank=rotall(G,hip,ank,Rz(-d),o); st=Rz(-d)@ar([st[0],st[1],0]); G=neck(G,True,**nk); hip=even(hip,st,True); G,hip,inf=tile(G,hip,ank,st,fix); GG,H,P=finish(name,G,hip,loop=len(G),meta=dict(step=st)); report(name,GG,H,P,inf); print('      speed %.2f m/s'%(np.linalg.norm(st)*30/len(G)))
def oneshot(name,G,hip,ank,fix={},meta={},nk={}):
    G=neck(G,**nk); G,hip,inf=feet(G,hip,ank,**fix); GG,H,P=finish(name,G,hip,meta=meta); report(name,GG,H,P,inf)
def m_idle():
    G,hip,ank=start('idle',214,318,face=None); G,hip,ank=G,hip,ank; n=len(G); spread(G,7,9)
    for s in'LR':                                  # both feet stand still
        ank[s]=np.tile(np.median(ank[s],0),(n,1))
        for b in('Foot.','Toe.'): G[:,BI[b+s]]=Ro.from_matrix(G[:,BI[b+s]]).mean().as_matrix()
    g,h,k,st=cyc(G,hip,ank,14,n-15,14); loopmove('Idle',g,h,k,[0,0,0])
def m_walk():
    G,hip,ank=start('35_01',8*4,smooth=.5); P=fk(G,hip); fingers(G,.28); spread(G,9,12)
    c,a,L=best_cycle(G,6,len(G),26,42); print('walk cycle',round(c,2),a,L); g,h,k,st=cyc(G,hip,widen(ank,.028,.028),a,L,6); loopmove('Walk',g,h,k,st)
def m_run():
    G,hip,ank=start('run'); st=(hip[16]-hip[0])*[1,1,0]; G,hip,ank=G[:16],hip[:16],{s:v[:16] for s,v in ank.items()}; spread(G,3,6); loopmove('Run',G,hip,ank,st,nk=RUN)
def m_look():
    G,hip,ank=start('lookback'); st=(hip[67]-hip[0])*[1,1,0]; G,hip,ank=G[:67],hip[:67],{s:v[:67] for s,v in ank.items()}; spread(G,3,6); loopmove('Run_LookBack',G,hip,ank,st,nk=RUN)
def m_turnback():                                  # two run cycles in, skid and turn round, two cycles out
    g0,h0,a0=start('change'); r,hr,ar_=start('run'); st=(hr[16]-hr[0])*[1,1,0]; print('change ends at',hip_dir(g0,h0)); spread(g0,3,6); oneshot('Skid_TurnAround',*join_run(g0,h0,a0),nk=dict(RUN,body=1))
def hip_dir(G,h): return np.degrees(heading(G)[[0,-1]]).round(),(h[-1]-h[0]).round(2)
def join_run(G,hip,ank,before=1,after=1):
    """run cycles added in front and behind, melted together over a few pictures"""
    r,hr,ak=start('run'); L=16; st=(hr[16]-hr[0])*[1,1,0]; r,hr,ak=r[:16],hr[:16],{s:v[:16] for s,v in ak.items()}
    LEG=[BI[x] for x in('Thigh.L','Thigh.R','Shin.L','Shin.R')]; diff=lambda A,B:np.linalg.norm(Ro.from_matrix(np.swapaxes(A[LEG],-1,-2)@B[LEG]).as_rotvec(),axis=-1).sum()
    def add(G,hip,ank,end):
        j=-1 if end else 0; vel=(hip[-1]-hip[-4])/3 if end else (hip[3]-hip[0])/3; d=np.arctan2(vel[0],-vel[1]); R=Rz(d); c=[diff(G[j],R@r[i]) for i in range(L)]; i0=int(np.argmin(c)); m=(before,after)[end]*L+3; idx=np.arange(1,m+1)+i0 if end else np.arange(-m,0)+i0; cyc_=np.floor_divide(idx,L); X=R@r[idx%L]; hx=(hr[idx%L]+st*cyc_[:,None]-(hr[i0])*[1,1,0])@R.T+hip[j]*[1,1,0]; ax={s:(ak[s][idx%L]+st*cyc_[:,None]-(hr[i0])*[1,1,0])@R.T+hip[j]*[1,1,0] for s in ak}
        dz=hip[j,2]-hr[i0,2]; w=np.clip(1-(np.arange(len(idx)) if end else np.arange(len(idx))[::-1])/6.,0,1); w=w*w*(3-2*w); e=Ro.from_matrix(np.swapaxes(R@r[i0],-1,-2)@G[j]).as_rotvec(); X=np.stack([X[t]@Ro.from_rotvec(e*w[t]).as_matrix() for t in range(len(X))]); hx=hx+np.outer(w,[0,0,dz])
        for s in ax: q=ank[s][j]-((ak[s][i0]-hr[i0]*[1,1,0])@R.T+hip[j]*[1,1,0]); ax[s]=ax[s]+np.outer(w,q)
        return (np.concatenate([G,X]),np.concatenate([hip,hx]),{s:np.concatenate([ank[s],ax[s]]) for s in ank}) if end else (np.concatenate([X,G]),np.concatenate([hx,hip]),{s:np.concatenate([ax[s],ank[s]]) for s in ank})
    if before: G,hip,ank=add(G,hip,ank,0)
    if after: G,hip,ank=add(G,hip,ank,1)
    return G,hip,ank
def cmu(name,t,a,b,curl=.45,sp=(6,10),smooth=.6,**k):
    G,hip,ank=start(t,a*4,b*4 if b else None,smooth=smooth); fingers(G,curl); spread(G,*sp); return G,hip,ank
def m_left(): G,h,a=cmu('','127_15',2,None); oneshot('Run_TurnLeft',G,h,a,nk=RUN)
def m_right(): G,h,a=mirror(*cmu('','127_15',2,None)); oneshot('Run_TurnRight',G,h,a,nk=RUN)
def m_leap(): G,h,a=cmu('','49_04',4,None); oneshot('Run_Leap',G,h,a,nk=RUN)
def m_duck(): G,h,a=cmu('','127_29',2,None); oneshot('Run_Duck',G,h,a,nk=RUN)
def m_stop(): G,h,a=cmu('','127_05',2,None); oneshot('Run_Stop',G,h,a,nk=RUN)
def m_stalk():
    G,h,a=cmu('','77_29',10,None,curl=.3); c,i,L=best_cycle(G,330,len(G),28,75); print('stalk cycle',round(c,2),i,L); d=h[i+L]-h[i]; an=-np.arctan2(d[0],-d[1]); G,h,a=rotall(G,h,a,Rz(an),ar([h[i,0],h[i,1],0])); g,h,k,st=cyc(G,h-[0,0,.085],a,i,L,8); axis(g,'Spine',(1,0,0),6); axis(g,'Neck',(1,0,0),-14); axis(g,'Head',(1,0,0),-16); axis(g,'UpperArm.L',(1,0,0),-14); axis(g,'UpperArm.R',(1,0,0),-14); axis(g,'ForeArm.L',(1,0,0),-28); axis(g,'ForeArm.R',(1,0,0),-28); loopmove('Sneak',g,h,k,st)
def m_sneak():
    G,h,a=cmu('','77_15',10,None,curl=.3); c,i,L=best_cycle(G,40,125,28,75); axis(G,'Head',(1,0,0),-10); print('sneak cycle',round(c,2),i,L); d=h[i+L]-h[i]; an=-np.arctan2(d[0],-d[1]); G,h,a=rotall(G,h,a,Rz(an),ar([h[i,0],h[i,1],0])); g,h,k,st=cyc(G,h,a,i,L,8); loopmove('Sneak_Sideways',g,h,k,st)
def m_listen(): G,h,a=cmu('','77_04',14,None,curl=.25); oneshot('Look_Around',G,h,a)
ALL=dict(Idle=m_idle,Walk=m_walk,Run=m_run,Run_LookBack=m_look,Skid_TurnAround=m_turnback,Run_TurnLeft=m_left,Run_TurnRight=m_right,Run_Leap=m_leap,Run_Duck=m_duck,Run_Stop=m_stop,Sneak=m_stalk,Sneak_Sideways=m_sneak,Look_Around=m_listen)
if __name__=='__main__':
    for n in sys.argv[1:] or ALL: ALL[n]()
