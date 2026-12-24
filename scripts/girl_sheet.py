"""python girl_sheet.py <folder with front/back/side/face/face34/ready/spear/waist/feet .png (see-through)> <out.png> : lays the renders out like the character design board"""
import sys,os,numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageFilter
D,OUT=sys.argv[1:3]; W,H=2880,2160; r=np.random.default_rng(2); n=np.zeros((H,W),np.float32)
for s,k in ((8,1.),(60,2.2),(300,3.)): q=Image.fromarray(r.normal(0,1,(H//s+2,W//s+2)).astype(np.float32)).resize((W,H),Image.BICUBIC); n+=k*np.asarray(q)
n=np.clip(n,-7,7); pg=np.stack([244+n*.9,238+n*1.0,224+n*1.3],-1); pg=Image.fromarray(np.clip(pg,0,255).astype(np.uint8)).convert('RGBA'); d=ImageDraw.Draw(pg); ink=(52,44,38,255); soft=(150,138,120,255)
F=lambda s,b=True:ImageFont.truetype('/System/Library/Fonts/Supplemental/'+('Arial Narrow Bold.ttf' if b else 'Arial Narrow.ttf'),s)
for o in (46,58): d.rectangle((o,o,W-o,H-o),outline=soft,width=3)
def text(x,y,t,s): d.text((x,y),t,font=F(s),fill=ink,anchor='mm')
def cut(n):
    im=Image.open(f'{D}/{n}.png').convert('RGBA')
    if n in ('front','back','side','ready','feet'):                 # keep the floor shadow only near her
        a=np.asarray(im).astype(np.float32); al=a[...,3]; b=solid(im,235); h,w=al.shape; y,x=np.mgrid[0:h,0:w]; low=np.clip((y-(b[3]-.30*(b[3]-b[1])))/40,0,1) if n!='feet' else 1; cx,rx,ry=((b[0]+b[2])/2,(b[2]-b[0])*.62,(b[3]-b[1])*.10); m=np.clip(1.5-1.5*np.hypot((x-cx)/rx,(y-b[3]+ry*.25)/ry),0,1) if n!='feet' else .55; sh=(al<235)&(a[...,:3].max(2)<70); a[...,3]=np.where(sh,al*(1-low+low*m*.8),al); im=Image.fromarray(a.astype(np.uint8))
    return im
def solid(im,th=150): a=np.asarray(im)[...,3]>th; ys,xs=np.where(a); return xs.min(),ys.min(),xs.max()+1,ys.max()+1
def put(im,box,k,cx,y): c=im.crop(box); c=c.resize((int(c.width*k),int(c.height*k)),Image.LANCZOS); pg.alpha_composite(c,(int(cx-c.width/2),int(y))); return c.size
text(W/2,145,'CHARACTER DESIGN BOARD: YOUNG SWAMP HUNTER',74); d.line((520,205,W-520,205),fill=soft,width=3)
y0,yb=300,1560
for i in range(5): y=y0+90+i*(yb-y0-90)/4; d.line((230,y,1810,y),fill=(214,204,186,255),width=2)
for nme,cx,t in (('front',470,'FRONT VIEW'),('back',1040,'BACK VIEW'),('side',1560,'SIDE VIEW')):
    im=cut(nme); b=solid(im,200); k=(yb-y0-20)/(b[3]-b[1]); x0,x1=max(0,b[0]-40),min(im.width,b[2]+int(200*im.width/1200)); c=im.crop((x0,b[1],x1,min(im.height,b[3]+30))); c=c.resize((int(c.width*k),int(c.height*k)),Image.LANCZOS); pg.alpha_composite(c,(int(cx-((b[0]+b[2])/2-x0)*k),y0+20)); text(cx+(30 if nme=='front' else 0),yb+70,t,46)
def bust(nme,cx,y,h,fade=.80,crop=(.06,.10,.94,1.)):
    im=cut(nme); w_,h_=im.size; c=im.crop((int(crop[0]*w_),int(crop[1]*h_),int(crop[2]*w_),int(crop[3]*h_))); k=h/c.height; c=c.resize((int(c.width*k),h),Image.LANCZOS); a=np.asarray(c).astype(np.float32); v=np.linspace(0,1,c.height)[:,None]; w=np.linspace(-1,1,c.width)[None]; m=np.clip((1-v)/(1-fade),0,1)*np.clip((1-np.abs(w))/.10,0,1); a[...,3]*=m; pg.alpha_composite(Image.fromarray(a.astype(np.uint8)),(int(cx-c.width/2),y))
bust('face',2090,250,660); bust('face34',2570,440,520,crop=(.02,.12,.90,1.)); text(2300,985,'EXPRESSION STUDIES',46)
im=cut('ready'); b=solid(im,200); k=880/(b[2]-b[0]); c=im.crop((b[0]-10,b[1]-10,min(im.width,b[2]+120),min(im.height,b[3]+30))); c=c.resize((int(c.width*k),int(c.height*k)),Image.LANCZOS); pg.alpha_composite(c,(1880,1050)); text(2330,2030,'ACTION / READY STANCE',46)
im=cut('spear'); b=solid(im,200); w_,h_=im.size; c=im.crop((0,b[1]-10,int(w_*.62),int(h_*.86))).rotate(-58,expand=True,resample=Image.BICUBIC); q=solid(c,60); c=c.crop(q); k=520/c.width; c=c.resize((int(c.width*k),int(c.height*k)),Image.LANCZOS); a=np.asarray(c).astype(np.float32); v=np.linspace(0,1,c.width)[None]; a[...,3]*=np.clip(v/.10,0,1); pg.alpha_composite(Image.fromarray(a.astype(np.uint8)),(120,1690)); text(400,2030,'HUNTING SPEAR',46)
def card(nme,x,y,w,h,crop):
    im=cut(nme); w_,h_=im.size; c=im.crop((int(crop[0]*w_),int(crop[1]*h_),int(crop[2]*w_),int(crop[3]*h_))).resize((w,h),Image.LANCZOS); a=np.asarray(c).astype(np.float32); v=np.linspace(-1,1,h)[:,None]; q=np.linspace(-1,1,w)[None]; a[...,3]*=np.clip((1-np.abs(v))/.14,0,1)*np.clip((1-np.abs(q))/.10,0,1); pg.alpha_composite(Image.fromarray(a.astype(np.uint8)),(x,y))
card('waist',760,1690,470,300,(.10,.16,.98,.86)); card('feet',1240,1690,390,290,(.08,.0,.98,.96)); text(1190,2030,'GEAR & DETAILS',46)
for i,c in enumerate(((180,68,58),(112,68,42),(190,120,60),(84,62,45),(98,74,60),(150,122,88),(222,198,156),(192,131,93))): x,y=1670+(i%2)*74,1690+(i//2)*74; d.rounded_rectangle((x,y,x+58,y+58),9,fill=c+(255,),outline=(120,104,86,255),width=2)
pg.convert('RGB').save(OUT); print('saved',OUT)
