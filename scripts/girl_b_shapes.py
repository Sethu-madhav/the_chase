# shared shapes: the skirt's ring at each height, and where the hair chains hang (run inside girl_b_build.py)
def ell(phi,a,bf,bb): z=np.cos(phi); return a*np.sin(phi),np.where(z>0,bf,bb)*z
HZ=lambda y:np.interp(y,[56,80,100,125],[4.4,4.6,3.4,5.4])                      # middle of the body, front to back
_t=V0[np.unique(F0[G0=='helper-tights'])]; _t=_t[np.abs(_t[:,0])<28]; _yy=np.array([98.,103.,108.,113.,118.]); _m=[]          # follow her own waist
for q in _yy: k=np.abs(_t[:,1]-q)<2.5; p=_t[k]; _m.append((np.abs(p[:,0]).max()+1.0,p[:,2].max()-HZ(q)+1.0,HZ(q)-p[:,2].min()+1.0))
_m=np.array(_m); _Y=np.r_[[42.,60.,80.],_yy]; _S=np.array([[24.6,18.6,18.6],[23.0,17.8,17.8],[20.6,16.4,16.6]]); _S=np.r_[_S,_m]; print('waist',_m.round(1).tolist())
def skr(y): return tuple(np.interp(y,_Y,_S[:,j]) for j in range(3))
hx,hy,hz=HEAD; TY=TOPY
HAIRB={}; ex_=EL[0]                                                       # chains start behind the ears / at the temples
for k,x in enumerate((-1.75,-.9,0.,.9,1.75)): HAIRB[f'HairB{k}']=[(x*ex_*s,EYEY+y,hz-z+abs(x)*3.0) for y,z,s in ((-3.,13.0,1.),(-15.,14.5,1.06),(-28.,15.5,1.10),(-42.,16.0,1.10),(-57.,16.,1.0))]
for k,s in enumerate((-1,1)): HAIRB[f'HairF{k}']=[(s*x,EYEY+y,z) for x,y,z in ((ex_*1.98,1.5,11.),(ex_*2.02,-9.,13.5),(ex_*1.94,-19.5,17.),(ex_*1.9,-30.,19.))]
