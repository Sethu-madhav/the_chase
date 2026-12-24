"""Light and colour of every shot. key/rim/bounce = where the lamps stand (seen from the subject); glow = compass direction (degrees, 90 = +y) and height of the bright mist; fog = how fast things fade (cm), clear = where fading starts;
blur = strength of the soft focus (picture points at 1920); girl = how bright she is painted, air = mist in front of her; mean = brightness the grade aims for (approved style picture: .338), cool = above 1 bluer, below 1 warmer; expo = the fixed exposure of the shot (None: find it)."""
import numpy as np
def cam_dirs(az,key=(-.80,.55,.62),rim=(.45,-.80,.55),bounce=(.95,.20,.05)):
    """az = where the camera looks (degrees). Directions are given as (right, towards the camera, up)"""
    a=np.radians(az); f=np.array([np.cos(a),np.sin(a),0]); r=np.array([np.sin(a),-np.cos(a),0]); u=np.array([0,0,1.]); return dict(zip(('key','rim','bounce'),[tuple(r*v[0]-f*v[1]+u*v[2]) for v in(key,rim,bounce)]))
M=(196,202,222)
LOOK=dict(s11=dict(**cam_dirs(39,key=(-.76,-.30,.58),rim=(.60,-.65,.55)),glow=(47,10),mist=M,fog=3600,clear=700,blur=2.2,girl=1.25,air=.05,mean=.53,cool=1.,expo=None),
 s12=dict(**cam_dirs(123,key=(-.80,.05,.60),rim=(.65,-.70,.50)),glow=(112,12),mist=M,fog=2600,clear=500,blur=5.,girl=1.12,air=.02,mean=.53,cool=1.,expo=None),
 s13=dict(**cam_dirs(219,key=(-.80,-.42,.56),rim=(.88,-.40,.36)),glow=(209,8),mist=M,fog=2200,clear=300,blur=6.5,girl=1.12,air=.0,mean=.53,cool=1.,expo=None),
 s14=dict(**cam_dirs(128,key=(.78,-.22,.60),rim=(-.70,-.60,.45),bounce=(-.95,.20,.05)),glow=(118,14),mist=M,fog=3600,clear=700,blur=2.2,girl=1.30,air=.05,mean=.53,cool=1.,expo=None),
 s15=dict(**cam_dirs(58,key=(-.80,-.20,.58),rim=(.80,-.50,.40)),glow=(74,16),mist=M,light=dict(lily=(np.array([1.,.34,.56]),.36),lily_skin=np.array([1.,.62,.60])*1.5),fog=2400,clear=400,blur=6.,girl=1.10,air=.02,mean=.50,cool=1.,expo=None),
 s16=dict(**cam_dirs(57,key=(-.86,-.08,.52),rim=(.80,-.50,.40)),glow=(70,14),mist=M,fog=2400,clear=400,blur=7.,girl=1.10,air=.02,mean=.50,cool=1.,expo=None))
