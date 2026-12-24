"""lines her drawn face up with the sculpted one -> pt/face.npz : colour without gold, gold mask, both on the sculpt's front view (x 660..840, y 400..640, 8 per pixel)"""
import cv2,numpy as np
from scipy.interpolate import RBFInterpolator
half=[((750,430.5),(1027,722)),((720,422.5),(845,684)),((700,430.5),(708,712)),((684,443),(622,748)),
((700,451.5),(662,888)),((710,447.6),(752,834)),((727,450),(860,868)),((738,455),(948,888)),((741,458),(966,926)),((738.5,459.8),(956,947)),((718,453),(800,880)),
((702.5,472),(690,975)),((706.5,471.5),(728,990)),((729.6,472.6),(926,1036)),((717,467),(812,955)),((717,475.4),(822,1032)),((715,480.5),(810,1068)),((712,465.4),(775,938)),((750,470),(1027,960)),
((750,500),(1027,1212)),((735,503),(919,1232)),((738,496.5),(935,1168)),((740,509.5),(955,1277)),((750,512.5),(1027,1298)),
((731,531.5),(880,1386)),((743,515.5),(990,1333)),((750,517.5),(1027,1346)),((750,527),(1027,1393)),((739,526),(950,1386)),((750,539.5),(1027,1456)),((736,536.5),(915,1425)),((750,545),(1027,1482)),
((750,565),(1027,1592)),((730,560.5),(900,1566)),((720,555),(835,1522)),((710,548.5),(772,1460)),((700,541),(724,1388)),((692.5,520),(684,1300)),((687.5,500),(640,1180)),((685.5,476),(618,1000)),((687,455),(628,860)),
((711,580),(787,1640)),((711,600),(787,1745)),((750,600),(1027,1770)),((750,628),(1027,1935)),((715,625),(800,1900))]
A=[];B=[]
for (a,b),(c,d) in half:
    A.append((a,b));B.append((c,d))
    if a!=750: A.append((1500-a,b)); B.append((2054-c,d))
S=8; X0,Y0,X1,Y1=660,400,840,640; gx,gy=np.meshgrid(np.arange(X0,X1+.01,1.),np.arange(Y0,Y1+.01,1.)); f=RBFInterpolator(np.float64(A),np.float64(B),kernel='thin_plate_spline',smoothing=2.)(np.c_[gx.ravel(),gy.ravel()]).reshape(gx.shape+(2,)).astype(np.float32)
W,H=(X1-X0)*S,(Y1-Y0)*S; yy,xx=np.mgrid[0:H,0:W].astype(np.float32); m=cv2.remap(f,(xx+.5)/S,(yy+.5)/S,cv2.INTER_CUBIC)
im=cv2.imread('in/head.png',-1); I=im[...,:3]; lab=cv2.cvtColor(np.float32(I)/255,cv2.COLOR_BGR2LAB)
reg=np.zeros(I.shape[:2],'u1'); P=lambda *p:cv2.fillPoly(reg,[np.int32(p)],1)
F=[(690,720),(760,700),(960,672),(1027,740),(1094,672),(1294,700),(1364,720),(1350,790),(1250,828),(1130,858),(1078,850),(1050,960),(1027,975),(1004,960),(976,850),(924,858),(804,828),(704,790)]; P(*F)
C=[(642,1010),(690,1020),(720,1100),(790,1180),(772,1275),(735,1262),(650,1120)]; P(*C); P(*[(2054-a,b) for a,b in C]); N=[(800,1540),(900,1580),(1027,1640),(1154,1580),(1254,1540),(1262,1700),(1200,1950),(854,1950),(792,1700)]; P(*N)
med=np.dstack([cv2.medianBlur((lab[...,i]+(128 if i else 0)).clip(0,255).astype('u1'),121).astype(np.float32)-(128 if i else 0) for i in range(3)]); dL,db=lab[...,0]-med[...,0],lab[...,2]-med[...,2]; dark=cv2.dilate((lab[...,0]<30).astype('u1'),np.ones((9,9)))
rough=cv2.GaussianBlur((np.clip((dL-2)/9,0,1)*np.clip((db-1)/9,0,1)*reg*(1-dark)).astype(np.float32),(0,0),1.2)
from goldmarks import *; gold=draw(mirror(L1),4096,4096,2.); g2=cv2.resize(gold,(2048,2048),interpolation=cv2.INTER_AREA)
hole=cv2.dilate(((g2>.08)|(rough>.10)|((db>3.)&(reg>0)&(dark==0))).astype('u1'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(33,33)))&reg&(1-cv2.dilate((lab[...,0]<26).astype('u1'),np.ones((5,5))))
sm=cv2.resize(I,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA); hs=(cv2.resize(hole.astype(np.float32),(512,512),interpolation=cv2.INTER_AREA)>.02).astype('u1'); fill=cv2.resize(cv2.GaussianBlur(cv2.inpaint(sm,hs,5,cv2.INPAINT_TELEA),(0,0),4),(2048,2048),interpolation=cv2.INTER_CUBIC).astype(np.float32); w=cv2.GaussianBlur(hole.astype(np.float32),(0,0),5)[...,None]; J=I*(1-w)+fill*w
sh=J+(J-cv2.GaussianBlur(J,(0,0),3))*.08; col=cv2.remap(sh.clip(0,255).astype(np.float32),m[...,0],m[...,1],cv2.INTER_CUBIC).clip(0,255); g=cv2.remap(gold,m[...,0]*2,m[...,1]*2,cv2.INTER_LINEAR); al=cv2.remap(im[...,3],m[...,0],m[...,1],cv2.INTER_LINEAR)
np.savez('pt/face.npz',hole=cv2.remap(w[...,0],m[...,0],m[...,1],cv2.INTER_LINEAR),col=col[...,::-1].astype('u1'),gold=(g*255).astype('u1'),a=al)
v=cv2.resize(np.hstack([col,col*(1-g[...,None])+np.float32([110,200,245])*g[...,None]]).clip(0,255).astype('u1'),None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA); s=cv2.imread('pt/sg.png'); cv2.imwrite('pt/face.png',v)
