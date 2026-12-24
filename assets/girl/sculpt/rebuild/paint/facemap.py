"""outlines traced on the SCULPT's own face (front view pixels). No drawing is used: only where a colour starts and stops."""
import numpy as np,cv2
from scipy.interpolate import splprep,splev
X0,Y0,X1,Y1,S=660,400,840,640,12
LASH={-1:([(730.8,472.6),(728.5,470),(726,468.2),(723,466.8),(720,466.1),(716,465.8),(712,465.9),(709,466.3),(706.5,466.8),(705.1,467),(703.8,468.6),(703.2,470),(702.2,471.2),(700.4,472.4),(702.6,471.9),(704,471.5),(705.7,471.7)],[(708,469.5),(711,468),(714,467.2),(718,467.1),(722,467.8),(725,468.5),(727.5,470.4),(729.7,472.7)]),
       1:([(770,472.4),(772,470.2),(774.5,468),(777,466.8),(780,466),(784,465.8),(787,465.7),(790,466.2),(793,466.7),(795,467),(796.2,468.5),(796.8,470.3),(797.6,471.6),(799,473),(797,471.6),(796.3,471.2),(794.8,471.9)],[(793,470.3),(790,468.6),(786,467.3),(782,466.9),(778,467.4),(775,468.7),(773,470.3),(770.7,472.7)])}
LOW={-1:[(705.7,471.7),(708,473.2),(711,474.4),(714,475),(717,475.1),(720,474.8),(724,474),(729.7,472.7)],1:[(794.8,471.9),(792,473.3),(789,474.4),(785.5,475.2),(782,475.2),(778,474.5),(774,473.6),(770.7,472.7)]}      # lower edge of the opening, outer corner first
LID={-1:[(730.8,473),(728.5,475.5),(725,477.7),(722,479.1),(718,480.1),(713.5,480.4),(709.5,479.1),(705.3,477),(704.4,474.5),(704.5,472)],1:[(770,473),(772,475.3),(775,477.5),(778,478.8),(781.5,479.4),(786,479.6),(789.5,479.5),(793,478),(795.2,476.7),(796.2,474.6),(796,472)]}
BROW={-1:([(699.3,451.2),(701,449.4),(704,448.3),(707,447.6),(710,447.4),(714,447.8),(719,448.3),(724,449.6),(729,451.2),(734,453.4),(738.3,455.3),(739.2,457)],[(737.5,458.9),(734,458.8),(731,457.2),(727,456.1),(722,455.2),(716,454.3),(711.5,453.9),(709,453),(706,452.3),(703,452.8),(701,452.9)]),
       1:([(801.4,451.2),(800,449.6),(798.5,448.8),(795,447.9),(791,447.4),(787.5,447.6),(783,448.3),(778,449.1),(774,450.2),(770,451.7),(765,453.8),(762.3,455.2),(761.7,456.4)],[(763.2,458.6),(766,458.7),(769,457.2),(773,456.2),(778,455.1),(783,454.6),(787.5,454.6),(790,453.5),(795,452.3),(797,452.9),(799.4,453.1)])}
UP=[(730,531.8),(731.4,528),(732.8,525.4),(735,522.7),(738,520.2),(741,518.1),(743.5,517),(747,517),(750,517.6)]; MOUTH=[(730,531.8),(733,529.5),(736,527.4),(739,525.8),(742,525.1),(746,525.1),(748,525.6),(750,526.5)]; DOWN=[(730,531.8),(732,533.6),(734.5,535.3),(737.5,536.8),(741,538.2),(745,539),(750,539.2)]
def curve(p,n=160):
    q=np.float64(p); t,_=splprep(q.T,s=0,k=min(3,len(q)-1)); return np.array(splev(np.linspace(0,1,n),t)).T
mir=lambda p:[(1500-x,y) for x,y in p]; full=lambda p:np.vstack([curve(list(p)+mir(p[:-1])[::-1],320)])
W,H=(X1-X0)*S,(Y1-Y0)*S; px=lambda q:np.int32((np.float64(q)-[X0,Y0])*S*16)
def area(*q): m=np.zeros((H,W),'u1'); [cv2.fillPoly(m,[px(a)],1,cv2.LINE_8,4) for a in q]; return m
def sd(m): return ((cv2.distanceTransform(1-m,cv2.DIST_L2,5)-cv2.distanceTransform(m,cv2.DIST_L2,5))/S).astype(np.float32)       # picture pixels, minus = inside
def line(q): m=np.ones((H,W),'u1'); [cv2.polylines(m,[px(a)],False,0,1,cv2.LINE_8,4) for a in q]; return (cv2.distanceTransform(m,cv2.DIST_L2,5)/S).astype(np.float32)
def maps():
    up,mo,do=full(UP),full(MOUTH),full(DOWN); g={}
    g['uplip']=sd(area(np.vstack([up,mo[::-1]]))); g['lolip']=sd(area(np.vstack([mo,do[::-1]]))); g['mouth']=line([mo[8:-8]]); g['lash']=sd(area(*[np.float64(a+b) for a,b in LASH.values()])); g['open']=sd(area(*[np.vstack([LASH[s][1],LOW[s][::-1]]) for s in(-1,1)])); g['lid']=sd(area(*[np.vstack([np.float64(LID[s]),LOW[s]]) for s in(-1,1)])); g['low']=line([curve(LOW[s]) for s in(-1,1)]); g['brow']=sd(area(*[np.vstack([curve(a),curve(b)]) for a,b in BROW.values()]))
    return g
if __name__=='__main__':                 # check: the outlines drawn over the plain lit sculpt
    from vw import *; V,F,Q=load(['Girl']); out=[]
    for box in((692,440,808,486),(720,508,780,552)):
        sc=16; fid,bc,_=view(V,F,0,sc,box); f=F[np.maximum(fid,0)]; w=np.dstack([1-bc.sum(2),bc])[...,None]; n=(Q[f][...,:3]*w).sum(2); n/=np.linalg.norm(n,axis=2,keepdims=True)+1e-9; L=np.array([0,.8,.6]); im=np.dstack([(np.clip(n@L,0,1)*.8+.15)*255]*3).astype('u1'); P=lambda q:np.int32((np.float64(q)-box[:2])*sc)
        for q in [np.vstack([curve(a),curve(b)]) for a,b in BROW.values()]+[a+b for a,b in LASH.values()]+list(LOW.values())+list(LID.values())+[full(UP),full(MOUTH),full(DOWN)]: cv2.polylines(im,[P(q)],False,(40,60,255),1,cv2.LINE_AA)
        out.append(im)
    h=max(o.shape[0] for o in out); cv2.imwrite('pt/trace.png',np.vstack([np.pad(o,((0,0),(0,max(q.shape[1] for q in out)-o.shape[1]),(0,0))) for o in out]))
