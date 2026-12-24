"""Puts a film shot together in the look of the portrait: sunny painted swamp out of focus, the girl painted by heropaint.py, one last grade.
python shotpaint.py <plates folder> <folder of heroshot.py | -> <out folder> <frame names>"""
import sys,os,time,numpy as np,cv2; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import heropaint as HP; from heropaint import c8,blur,lum,film,disc,clouds,ss,lerp,F; from looks import LOOK
# sun = where the light pours in (part of the picture), haze = how soon the air swallows things (cm), focus/lens blur at her distance and how strong
SET=dict(s11=dict(sun=(.30,-.02),haze=(1000,4200),soft=2.0),s12=dict(sun=(.12,.0),haze=(500,2600),soft=7.),s13=dict(sun=(.08,.05),haze=(300,2600),soft=9.,matte=('s14_028',560,1300.)),s14=dict(sun=(.80,-.02),haze=(1000,4600),soft=2.6),s15=dict(sun=(.10,-.02),haze=(500,2000),soft=7.),s16=dict(sun=(.08,-.02),haze=(500,2000),soft=8.))
def swamp(Z,k,f0):
    """linear light of the background: ivory lights, lavender shades, bright air far away"""
    p=np.clip(Z['rgb'].astype(F),0,None); d=Z['d']; cl=Z['c']; q=np.isin(cl,[26,28,29,30])[...,None]; p=np.where(q,cv2.medianBlur(p,5),p); h,w=d.shape; y,x=np.mgrid[:h,:w].astype(F); x/=w; y/=h; l=lum(p); lo,hi=np.percentile(l,[1,98.5]); t=np.clip((l-lo)/(hi-lo),0,1.5); gm=np.isin(cl,[22,23,24]); lg=l[gm] if gm.sum()>500 else l; a_,b_=np.percentile(lg,[3,95]); tg=np.clip((l-a_)/(b_-a_),0,1.35); hue=p/np.maximum(l[...,None],1e-3); hue=lerp(np.ones(3,F),hue,.98); gr=np.isin(cl,[22,23,24])[...,None]; hue=lerp(hue,np.where(gr,np.array([.86,1.08,.84],F),np.array([1.,.98,1.07],F)),ss(.55,.08,t)[...,None]*.80); hue=np.where(gr&(t[...,None]>.2),hue*np.array([.93,1.02,.96],F),hue)
    tone=lerp(c8(84,78,94)**2.2,c8(255,240,208)**2.2,(t**1.12)[...,None]); tgr=lerp(lerp(c8(66,98,84)**2.2,c8(146,176,96)**2.2,ss(.0,.55,tg)[...,None]),c8(240,238,168)**2.2,ss(.35,1.2,tg)[...,None]); c=np.where(gr,lerp(tone*hue,tgr,.62),tone*hue); c=c*lerp(c8(226,226,255),c8(255,246,220),ss(.20,.75,t)[...,None]); pe=(cl==27)[...,None]; c=np.where(pe,lerp(c8(172,92,128)**2.2,c8(255,190,208)**2.2,ss(.02,.7,t)[...,None]),c); wa=(cl==21)[...,None]; c=np.where(wa,lerp(c,(l/np.percentile(l[cl==21],60))[...,None]*c8(112,148,176)**2.2*1.0+c8(255,240,214)**2.2*ss(1.3,2.6,l/np.percentile(l[cl==21],60))[...,None]*.35 if (cl==21).any() else c,.80),c)
    wl=Z.get('waterline'); c=c if wl is None else lerp(c,c8(226,218,222)**2.2,(np.exp(-((np.arange(h)-wl)/16.)**2)[:,None,None]*np.isin(cl,[0,21,23,24,29,30])[...,None]*(d>900)[...,None]*.55).astype(F)); sx,sy=k['sun']; far=ss(k['haze'][0],k['haze'][1],d+120*clouds(h,w,1.,5))[...,None]; hz=lerp(c8(178,174,208)**2.2,c8(255,238,208)**2.2,np.clip(ss(.80,.0,np.hypot(x-sx,(y-sy)*.8))*.95+.22*clouds(h,w,1.,11),0,1)[...,None]); c=lerp(c,hz,far*.62+.02)
    c=c+(np.exp(-((x-sx)/.36)**2-((y-sy)/.60)**2)*np.clip(.25+.75*far[...,0],0,1)*.55)[...,None]*c8(255,228,178)**2.2; c=c*(1-.22*ss(.62,1.03,y))[...,None]
    co=np.clip(np.abs(1-f0/np.maximum(d,1.)),0,1)*np.where(d<f0,1.,1.)*k['soft']*w/1920; O=c.copy(); last=0.                                          # further from her = softer
    for s in(k['soft']*.25,k['soft']*.5,k['soft']*.75,k['soft']): s*=w/1920; m=blur(ss(last,s,co),max(s*.7,.8)); O=lerp(O,disc(np.minimum(c,2.2),max(s,.6)),m[...,None]); last=s*.6
    return np.clip(O,0,None)
def matte(Z,k,pl):
    """a painted tree line from another picture of the same swamp stands where this view has nothing but haze"""
    n,row,dist=k['matte']; M=np.load(f'{pl}/{n}_b.npz'); d,cl=Z['d'],Z['c']; far=(cl==0)|((cl==21)&(d>2600))|(d>5000); hz=int(np.flatnonzero(((cl==21)&(d<2600)).mean(1)>.25)[0]); q=np.zeros_like(Z['rgb'],F); src=M['rgb'].astype(F)[max(0,row-hz):row]; q[hz-len(src):hz]=src; c2=np.zeros_like(cl); c2[hz-len(src):hz]=M['c'][max(0,row-hz):row]; m=far&(np.arange(len(d))[:,None]<hz)
    Z['waterline']=hz
    Z['rgb']=np.where(m[...,None],q[:,::-1],Z['rgb'].astype(F)); Z['d']=np.where(m,dist,d).astype(F); Z['c']=np.where(m,c2[:,::-1],cl)
def finish(B,O,A,k,seed=0,grain=True,gl=None):
    """painting O (as seen) with cover A over the light B, then lens and grade"""
    h,w=B.shape[:2]; SC=w/1920; y,x=np.mgrid[:h,:w].astype(F); y/=h; x/=w; B=film(B)**(1/2.2); C=B
    if O is not None: a=A[...,None]; C=lerp(B,O,a); wrap=blur(B,26*SC); C=C+(wrap-C)*(a*(1-blur(A,7*SC)[...,None])*.42)
    if gl is not None: C=1-(1-C)*(1-(gl*.34*(1-.7*(0 if A is None else blur(A,1.))))[...,None]*c8(255,206,222))
    C=1-(1-C)*(1-.10*np.clip(blur(np.clip(C-.62,0,1)*1.9,34*SC),0,1)); sx,sy=k['sun']; mist=np.exp(-((x-sx)/.50)**2-((y-sy)/.8)**2)[...,None]; C=1-(1-C)*(1-mist*.12*c8(255,236,206)); C=lerp(C,c8(196,186,196),.03)
    q=lum(C)[...,None]; C=C+(ss(.55,.0,q)*.020)*c8(150,90,170); C=C*(1-.14*(((x-.5)/.72)**2+((y-.5)/.80)**2)[...,None]**1.3); C=np.clip(C,0,1)**1.05; C=C-.030*np.sin(2*np.pi*C); s=C.mean(-1,keepdims=True); C=s+(C-s)*1.09; C=C+(C-blur(C,1.4))*.22
    if grain:                                                  # pollen in the light, then the grain of the film
        r=np.random.default_rng(seed+5); X,Y=x*w,y*h
        for i in range(38):
            a,b,q,o=r.uniform(0,w),r.uniform(0,h),SC*r.choice([1.2,1.7,2.4,4.6,8.],p=[.35,.3,.2,.1,.05]),r.uniform(.25,.7); o*=min(1,2.4*SC/q); u0,u1,v0,v1=[int(max(0,e)) for e in(a-3*q-2,a+3*q+2,b-3*q-2,b+3*q+2)]; m=ss(1.25,.7,np.hypot(X[v0:v1,u0:u1]-a,Y[v0:v1,u0:u1]-b)/q)*o*(0. if A is not None and A[min(int(b),h-1),min(int(a),w-1)]>.1 else 1.); C[v0:v1,u0:u1]=1-(1-C[v0:v1,u0:u1])*(1-m[...,None]*c8(255,240,205))
        C=C+blur(np.random.default_rng(seed).normal(0,1,C.shape[:2]).astype(F),.7)[...,None]*.011
    return np.clip(C,0,1)
def girl(f,Z,W=1920,H=804):
    """paints her and lays her into the wide frame; whatever stands nearer than she does covers her"""
    O,A,di,cl,f0=HP.main(f,None,None,shot=True); q=np.load(f); x0,y0,x1,y1=q['box']; k=int(q['k']); s=(x1-x0,y1-y0); sm=lambda a:cv2.resize(a,(int(s[0]),int(s[1])),interpolation=cv2.INTER_AREA); m=(cl>0).astype(F); a=sm(A); o=sm(O.astype(F)*A[...,None])/np.maximum(a,1e-3)[...,None]; dd=sm(np.where(m>0,di,0).astype(F))/np.maximum(sm(m),1e-3); d=Z['d'][y0:y1,x0:x1]; rk=cv2.dilate((Z['c'][y0:y1,x0:x1]==26).astype(np.uint8),np.ones((3,3),np.uint8))>0; free=np.where(sm(m)>.02,np.where(rk,ss(-14.,-10.,d-dd),ss(-3.5,-1.,d-dd)),1.).astype(F); a=a*np.minimum(blur(free,.6),1)
    OO,AA=np.zeros((H,W,3),F),np.zeros((H,W),F); OO[y0:y1,x0:x1],AA[y0:y1,x0:x1]=o,a; ly=sm((cl==HP.LILY).astype(F))*a; q=np.zeros((H,W),F); q[y0:y1,x0:x1]=ly; n=ly.sum(); gl=None
    if n>30: y,x=np.mgrid[:H,:W].astype(F); cx,cy=(q*x).sum()/n,(q*y).sum()/n; r=1.9*np.sqrt(n)+10; gl=np.exp(-(((x-cx)/(1.5*r))**2+((y-cy)/r)**2))*float(np.clip(1.25-n/9000,.25,1))      # the flower shines a little, more so when it is small and far
    return OO,AA,f0,gl
def main(pl,gi,out,names):
    os.makedirs(out,exist_ok=True)
    for n in names:
        t=time.time(); Z=dict(np.load(f'{pl}/{n}_b.npz')); k=SET[n[:3]]; 'matte' in k and matte(Z,k,pl); f0=k.get('f0',300.); O=A=gl=None
        if gi!='-': O,A,f0,gl=girl(f'{gi}/{n}.npz',Z)
        C=finish(swamp(Z,k,f0),O,A,k,int(n[-3:]),True,gl); cv2.imwrite(f'{out}/{n}.png',(C[...,::-1]*255+.5).astype(np.uint8)); print('shot',n,C.mean().round(3),round(time.time()-t,1),flush=True)
if __name__=='__main__': main(*sys.argv[1:4],sys.argv[4:])
