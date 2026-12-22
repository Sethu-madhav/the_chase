"""python stage_0_water.py <out.npz> : reads where the painting's water is bright, blue or brown (pads, girl and grass filled in), as a soft map for the water surface"""
import cv2,sys,os,numpy as np
im=cv2.imread(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../assets/reference/reference.png')).astype(np.float32)/255; hs=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); h,w=im.shape[:2]
bad=((hs[...,0]>42)&(hs[...,0]<175)&(hs[...,1]>.16)).astype(np.uint8); bad[:600]=1; cv2.rectangle(bad,(362,540),(560,905),1,-1); cv2.rectangle(bad,(632,840),(858,1100),1,-1); cv2.rectangle(bad,(0,900),(60,1184),1,-1); cv2.rectangle(bad,(390,930),(490,1016),1,-1); bad=cv2.dilate(bad,np.ones((9,9)))
k=1.-bad; blur=lambda a,sx,sy:cv2.GaussianBlur(a,(0,0),sx,sigmaY=sy); num=0; den=0
for sx,sy,q in ((9,2.2,1.),(34,9,.05),(120,40,.002)): num=num+q*blur(im*k[...,None],sx,sy); den=den+q*blur(k.astype(np.float32),sx,sy)
c=num/np.maximum(den,1e-6)[...,None]; Y,X=np.mgrid[0:h,0:w].astype(np.float32); e=lambda v,a,b,s:1/(1+np.exp(-(v-a)/s))/(1+np.exp((v-b)/s)); bx=lambda x0,x1,y0,y1,s=16:e(X,x0,x1,s)*e(Y,y0,y1,s*.7)
c=c*(1-.46*bx(-60,210,596,690)-.46*bx(620,900,625,800)-.45*bx(815,900,815,905)-.25*bx(200,640,592,650)-.62*bx(676,960,1000,1100)-.60*bx(458,486,874,930,5)-.30*bx(440,500,868,900,8))[...,None]*(1+np.array([-.10,.0,.10])*bx(600,900,620,860)[...,None]); np.savez(sys.argv[1],col=c[::2,::2,::-1].astype(np.float32)); cv2.imwrite(sys.argv[1]+'.png',(np.clip(c,0,1)*255).astype(np.uint8))
