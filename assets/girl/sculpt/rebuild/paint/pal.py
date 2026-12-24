import cv2,numpy as np,json
U=cv2.imread('tpose_user.png')[...,:3]; B=cv2.imread('board.png')[...,:3]
R=dict(skin=[(380,645,480,705),(720,640,800,680),(885,630,960,690)],red=[(650,735,745,870)],blue=[(720,680,790,715),(790,715,868,770),(505,665,600,705)],leather=[(770,735,850,790),(640,660,690,700)],belt=[(720,925,765,955),(700,985,790,1010)],khaki=[(640,888,700,905),(760,890,850,905)],tan=[(770,1040,880,1200)],bag=[(560,985,600,1080)],brass=[(545,585,650,640)],bone=[(807,1035,825,1085),(858,1035,890,1110)],trouser=[(595,1220,690,1340)],patch=[(620,1360,690,1410)],wrap=[(592,1480,665,1660)],armwrap=[(225,660,350,705)],sandal=[(560,1745,640,1780)],hair=[(690,335,815,385)],band=[(690,398,730,412)],skred=[(590,1050,625,1180)],skmid=[(690,1080,750,1290)],lip=[(735,525,768,545)])
P={}; o=[]
for n,rs in R.items():
    px=np.vstack([U[y0:y1,x0:x1].reshape(-1,3) for x0,y0,x1,y1 in rs]).astype(float); l=px@[.114,.587,.299]; q=np.percentile(l,[10,25,50,75,92]); c=[np.median(px[np.abs(l-v)<4],0)[::-1].round().tolist() for v in q]; P[n]=c; o.append(np.hstack([np.full((40,80,3),k[::-1],'u1') for k in c])); print(n,[tuple(int(v) for v in k) for k in c])
json.dump(P,open('pt/pal.json','w')); cv2.imwrite('pt/pal.png',np.vstack(o))
