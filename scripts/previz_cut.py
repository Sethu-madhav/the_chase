"""Puts the captions under the rough film and makes the videos: the whole film and one per clip.
python scripts/previz_cut.py <folder with the pictures of previz.py> <outdir>      (needs pillow and ffmpeg)"""
import sys,os,json,subprocess
from concurrent.futures import ThreadPoolExecutor
from PIL import Image,ImageDraw,ImageFont
SRC,OUT=sys.argv[1:3]; os.makedirs(OUT,exist_ok=True); J=json.load(open(SRC+'/shots.json')); FPS=J['fps']; W,H,BAR=1280,720,56
def font(size,bold=False):
    for p,i in (('/System/Library/Fonts/Avenir Next.ttc',0 if bold else 7),('/System/Library/Fonts/Helvetica.ttc',1 if bold else 0)):
        try: return ImageFont.truetype(p,size,index=i)
        except OSError: pass
    return ImageFont.load_default(size)
F1,F2,F3=font(21,True),font(21),font(64,True); total=sum(s[1] for s in J['shots'])
start=[]; n=0
for sid,k,cap in J['shots']: start.append(n); n+=k
def strip(i,k):
    sid,cnt,cap=J['shots'][i]; c=int(sid[0]); g=start[i]+k; im=Image.new('RGB',(W,BAR),(22,26,24)); d=ImageDraw.Draw(im); a=f'{c}  {J["clips"][c-1]}'
    d.text((22,BAR/2),a,font=F1,fill=(244,150,186),anchor='lm'); d.text((22+d.textlength(a,font=F1)+22,BAR/2),cap,font=F2,fill=(238,240,232),anchor='lm'); d.text((W-22,BAR/2),f'shot {sid}    {g/FPS:4.1f} s',font=F2,fill=(150,160,152),anchor='rm')
    d.rectangle((0,0,W*g/total,3),fill=(244,150,186)); return im
def picture(g):
    i=max(j for j,s in enumerate(start) if s<=g); im=Image.new('RGB',(W,H+BAR)); im.paste(Image.open(f'{SRC}/{g:05d}.jpg'),(0,0)); im.paste(strip(i,g-start[i]),(0,H)); return im.tobytes()
def end(k):
    im=Image.new('RGB',(W,H+BAR)); v=max(0,min(1,(k-14)/16)); ImageDraw.Draw(im).text((W/2,(H+BAR)/2),'The Last Lily',font=F3,fill=tuple(int(c*v) for c in (244,170,198)),anchor='mm'); return im.tobytes()
def encode(name,a,b,tail=0):
    p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H+BAR}','-r',str(FPS),'-i','-','-c:v','libx264','-crf','20','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',f'{OUT}/{name}.mp4'],stdin=subprocess.PIPE)
    with ThreadPoolExecutor(6) as ex:
        for q in range(a,b,48):
            for f in ex.map(picture,range(q,min(q+48,b))): p.stdin.write(f)
    for k in range(tail): p.stdin.write(end(k))
    p.stdin.close(); assert p.wait()==0; print(name,round((b-a+tail)/FPS,1),'s')
encode('the_last_lily_previz',0,total,60)
for c in range(1,8):
    I=[i for i,s in enumerate(J['shots']) if s[0][0]==str(c)]; encode(f'clip_{c}_'+J['clips'][c-1].lower().replace(' ','_'),start[I[0]],start[I[-1]]+J['shots'][I[-1]][1])
