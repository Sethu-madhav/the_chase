// Lays brush strokes on a canvas. c++ -O3 -ffast-math -shared -fPIC -std=c++17 strokes.cpp -o strokes.dylib   (used by painter.py)
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>
#include <algorithm>
using std::vector; typedef uint8_t u8; typedef float f;
struct S{f x,y,c,s,l0,l1,w,r,g,b,a,k; int t,cl;};
static inline int I(f v,int m){int i=(int)v; return i<0?0:i>=m?m-1:i;}
extern "C" {
// how far a stroke may run before it leaves its object or the colour changes; out: l0,l1,w for each stroke
void reach(int n,const f*xy,const f*dir,const u8*cls,const f*L,const f*W,const f*img,const u8*idx,int w,int h,f tau,f*out){
  int T=std::max(1u,std::min(4u,std::thread::hardware_concurrency())); vector<std::thread> th;
  for(int q=0;q<T;q++) th.emplace_back([=]{ for(int i=q;i<n;i+=T){
    f x=xy[2*i],y=xy[2*i+1],c=dir[2*i],s=dir[2*i+1]; int cx=I(x,w),cy=I(y,h); const f*p=img+3*(cy*w+cx); f r[2];
    for(int k=0;k<2;k++){ f sg=k?1.f:-1.f,d=0,st=std::max(1.f,W[i]*.35f),m=L[i]*.5f; while(d<m){ f e=d+st; f X=x+sg*c*e,Y=y+sg*s*e; if(X<-4||Y<-4||X>w+4||Y>h+4){d=m;break;} int j=I(Y,h)*w+I(X,w); if(idx[j]!=cls[i])break; const f*o=img+3*j; f dd=std::fabs(o[0]-p[0])+std::fabs(o[1]-p[1])+std::fabs(o[2]-p[2]); if(dd>tau*3.f)break; d=e;} r[k]=std::max(std::min(d,m),W[i]*.45f);}
    f wd=W[i]*.5f,lim=wd; for(int k=0;k<2;k++){ f sg=k?1.f:-1.f; for(f e=1;e<=wd;e+=1){ int j=I(y+sg*c*e,h)*w+I(x-sg*s*e,w); if(idx[j]!=cls[i]){lim=std::min(lim,std::max(e,.35f*wd)); break;} } }
    out[3*i]=r[0]; out[3*i+1]=r[1]; out[3*i+2]=lim*2; } });
  for(auto&t:th)t.join(); }
// strokes in order; can = canvas (3), hgt = paint thickness; tex = brushes: nt x th x tw (cover, bristle); hold[cl] = how much of a stroke may spill onto another object
void lay(int n,const f*P,const int*Q,f*can,f*hgt,const u8*idx,int w,int h,const f*tex,int nt,int th_,int tw,const f*hold,int T){
  vector<std::thread> th; int bh=(h+T-1)/T;
  for(int q=0;q<T;q++) th.emplace_back([=]{ int Y0=q*bh,Y1=std::min(h,Y0+bh);
    for(int i=0;i<n;i++){ const f*p=P+12*i; f x=p[0],y=p[1],c=p[2],s=p[3],l0=p[4],l1=p[5],hw=p[6]*.5f,a=p[10],k=p[11]; if(a<.02f)continue; int t=Q[2*i],cl=Q[2*i+1]; f L=l0+l1,m=std::max(l0,l1)+hw+2; f sag=std::fabs(k)*m*m; int y0=std::max(Y0,(int)std::floor(y-std::fabs(s)*m-std::fabs(c)*(hw+sag)-1)),y1=std::min(Y1-1,(int)std::ceil(y+std::fabs(s)*m+std::fabs(c)*(hw+sag)+1)); if(y0>y1)continue; int x0=std::max(0,(int)std::floor(x-std::fabs(c)*m-std::fabs(s)*(hw+sag)-1)),x1=std::min(w-1,(int)std::ceil(x+std::fabs(c)*m+std::fabs(s)*(hw+sag)+1)); const f*tx=tex+(size_t)t*th_*tw*2; f hd=hold[cl],iL=(tw-1)/L,iW=(th_-1)/(2*hw);
      for(int Y=y0;Y<=y1;Y++){ f dy=Y-y; for(int X=x0;X<=x1;X++){ f dx=X-x,u=dx*c+dy*s,v=-dx*s+dy*c-k*u*u; if(u<=-l0||u>=l1||v<=-hw||v>=hw)continue; f fu=(u+l0)*iL,fv=(v+hw)*iW; int iu=(int)fu,iv=(int)fv; f au=fu-iu,av=fv-iv; int iu1=std::min(iu+1,tw-1),iv1=std::min(iv+1,th_-1); const f*A=tx+2*(iv*tw+iu),*B=tx+2*(iv*tw+iu1),*C=tx+2*(iv1*tw+iu),*D=tx+2*(iv1*tw+iu1); f w0=(1-au)*(1-av),w1=au*(1-av),w2=(1-au)*av,w3=au*av; f al=(A[0]*w0+B[0]*w1+C[0]*w2+D[0]*w3)*a; if(al<.004f)continue; size_t j=(size_t)Y*w+X; if(idx[j]!=cl)al*=hd; if(al<.004f)continue; f br=A[1]*w0+B[1]*w1+C[1]*w2+D[1]*w3; f*o=can+3*j; f g=1+.13f*br; o[0]+=(p[7]*g-o[0])*al; o[1]+=(p[8]*g-o[1])*al; o[2]+=(p[9]*g-o[2])*al; hgt[j]+=((.5f+br)-hgt[j])*al; } } } });
  for(auto&t:th)t.join(); }
}
