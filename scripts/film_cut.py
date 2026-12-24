"""Puts the painted pictures of a clip together into a video.
python scripts/film_cut.py <folder with s11_001.png ...> <out.mp4> s11:72 s12:60 ...      (needs ffmpeg); stops if a picture is missing"""
import sys,os,subprocess
src,out=sys.argv[1:3]; F=[f'{src}/{n}_{i:03d}.png' for n,k in (q.split(':') for q in sys.argv[3:]) for i in range(1,int(k)+1)]; miss=[f for f in F if not os.path.exists(f)]; assert not miss,('missing',len(miss),miss[:5])
os.makedirs(os.path.dirname(out),exist_ok=True); p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','image2pipe','-c:v','png','-r','24','-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv','-c:v','libx264','-crf','17','-preset','medium','-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',out],stdin=subprocess.PIPE)
for f in F: p.stdin.write(open(f,'rb').read())
p.stdin.close(); assert p.wait()==0; print(out,len(F),'pictures',round(len(F)/24,1),'s',round(os.path.getsize(out)/1e6,1),'MB')
