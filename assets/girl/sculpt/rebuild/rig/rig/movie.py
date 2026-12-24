"""pictures -> videos with a small name label. python rig/movie.py frames_dir out_dir"""
import sys,glob,os,re,subprocess,cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
fr,out=sys.argv[1:3]; os.makedirs(out,exist_ok=True); FF='/opt/homebrew/bin/ffmpeg'
T=[('Idle','Idle'),('Walk','Walk'),('Run','Run'),('Run_TurnLeft','Run, turn left'),('Run_TurnRight','Run, turn right'),('Run_LookBack','Run, look back'),('Skid_TurnAround','Skid and turn around'),('Run_Leap','Leap'),('Run_Duck','Duck under'),('Run_Stop','Run to stop'),('Sneak','Sneak'),('Sneak_Sideways','Sneak sideways'),('Look_Around','Look around')]
fo=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf',34)
def lab(t):
    w=int(fo.getlength(t))+40; im=Image.new('L',(w,60),0); d=ImageDraw.Draw(im); d.rounded_rectangle((0,0,w-1,59),12,fill=110); tx=Image.new('L',(w,60),0); ImageDraw.Draw(tx).text((20,29),t,font=fo,fill=255,anchor='lm'); return np.array(im,np.float32)[...,None]/255,np.array(tx,np.float32)[...,None]/255
def enc(p): return subprocess.Popen([FF,'-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','1280x720','-r','30','-i','-','-c:v','libx264','-crf','18','-preset','medium','-pix_fmt','yuv420p','-movflags','+faststart',p],stdin=subprocess.PIPE)
reel=enc(f'{out}/all_moves.mp4')
for n,t in T:
    f=[x for x in sorted(glob.glob(f'{fr}/{n}_*.jpg')) if re.fullmatch(re.escape(n)+r'_\d_\d{4}\.jpg',os.path.basename(x))]; b,x=lab(t); h,w=b.shape[:2]; e=enc(f'{out}/{n}.mp4')
    for p in f:
        I=cv2.imread(p).astype(np.float32); R=I[632:632+h,28:28+w]; R[:]=R*(1-b)+20*b; R[:]=R*(1-x)+250*x; o=I.clip(0,255).astype(np.uint8).tobytes(); e.stdin.write(o); reel.stdin.write(o)
    e.stdin.close(); e.wait(); print(n,len(f),'pictures %.1f s'%(len(f)/30),flush=True)
reel.stdin.close(); reel.wait()
