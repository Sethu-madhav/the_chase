"""where every joint sits (metres, Blender axes: x = her left, y = back, z = up). Measured from the sculpt -> rig/skel.json"""
import json,numpy as np
from meas import *
D=np.load('light/new.npz')['D']                       # how far the head slid down when the neck was shortened
J={}                                             # bone: (head, tail, parent)
def B(n,h,t,p): J[n]=(list(map(float,h)),list(map(float,t)),p)
B('Root',(0,0,0),(0,-.25,0),None)
sp=[('Hips',(0,.012,.815)),('Spine',(0,.016,.895)),('Chest',(0,.020,.985)),('UpperChest',(0,.024,1.085)),('Neck',(0,.024,1.262)),('Head',(0,.012+D[1],1.345+D[2])),(None,(0,.012+D[1],1.56+D[2]))]
for i in range(6): B(sp[i][0],sp[i][1],sp[i+1][1],'Root' if i==0 else sp[i-1][0])
# fingers: follow the middle of each finger through slices across x
def finger(sg,y0,x0=.672,x1=.74,z0=1.206):
    c=[]; y,z=y0,z0
    for x in np.arange(x0,x1,.004):
        r=[o for o in loops(0,sg*x,(V[:,2]>1.12)&(V[:,2]<1.28)) if o['s'].max()<.03]; 
        if not r: break
        o=min(r,key=lambda o:np.hypot(o['m'][1]-y,o['m'][2]-z)); 
        if np.hypot(o['m'][1]-y,o['m'][2]-z)>.009: break
        c.append(o['m']); y,z=o['m'][1:]
    return np.array(c)
FING=[('Index',-.015),('Middle',.013),('Ring',.034),('Pinky',.053)]
for s,sg in(('L',1),('R',-1)):
    m=lambda p:(sg*p[0],p[1],p[2])
    B('Shoulder.'+s,m((.022,.016,1.232)),m((.150,.027,1.226)),'UpperChest'); B('UpperArm.'+s,m((.150,.027,1.226)),m((.378,.030,1.207)),'Shoulder.'+s); B('ForeArm.'+s,m((.378,.030,1.207)),m((.585,.010,1.205)),'UpperArm.'+s); B('Hand.'+s,m((.585,.010,1.205)),m((.645,.012,1.211)),'ForeArm.'+s)
    th=[(.600,-.016,1.196),(.622,-.032,1.183),(.637,-.044,1.173),(.651,-.058,1.162)]
    for i in range(3): B(f'Thumb{i+1}.{s}',m(th[i]),m(th[i+1]),'Hand.'+s if i==0 else f'Thumb{i}.{s}')
    for n,y in FING:
        c=finger(sg,y); d=(c[-1]-c[0])/np.linalg.norm(c[-1]-c[0]); tip=c[-1]+d*.005
        knuckle=dict(Index=.645,Middle=.648,Ring=.645,Pinky=.638)[n]; d0=(c[min(4,len(c)-1)]-c[0]); d0/=np.linalg.norm(d0); base=c[0]+d0*((knuckle-abs(c[0][0]))/abs(d0[0]))*1.; base[2]=max(base[2],c[0][2]-.001)
        P=np.vstack([base,c,tip]); L_=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; at=lambda q:np.array([np.interp(q*L_[-1],L_,P[:,k]) for k in range(3)]); q=[at(0),at(.46),at(.75),at(1)]
        for i in range(3): B(f'{n}{i+1}.{s}',q[i],q[i+1],'Hand.'+s if i==0 else f'{n}{i}.{s}')
        print(s,n,'length %.1f mm'%(L_[-1]*1000),f3(q[0]),f3(q[3]))
    B('Thigh.'+s,m((.084,.002,.800)),m((.117,.000,.440)),'Hips'); B('Shin.'+s,m((.117,.000,.440)),m((.148,.040,.088)),'Thigh.'+s); B('Foot.'+s,m((.148,.040,.088)),m((.176,-.080,.026)),'Shin.'+s); B('Toe.'+s,m((.176,-.080,.026)),m((.188,-.140,.022)),'Foot.'+s)
    B('Eye.'+s,m((.0327,-.066+D[1],1.429+D[2])),m((.0327,-.096+D[1],1.429+D[2])),'Head')
json.dump(J,open('rig/skel.json','w'),indent=0); print(len(J),'bones')
