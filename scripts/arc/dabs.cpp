// Brush dabs that lie on a surface: for every pixel (given by its place on the resting body) finds the topmost dab that covers it.
#include <cmath>
#include <cstdint>
#include <vector>
#include <thread>
#include <unordered_map>
#include <algorithm>
typedef float f; static inline f fr(f x){return x-floorf(x);} static inline f h1(f n){return fr(sinf(n*12.9898f)*43758.547f);}
static inline f n1(f x,f s){f i=floorf(x),t=x-i;t=t*t*(3-2*t);return h1(i+s*57.f)*(1-t)+h1(i+1+s*57.f)*t;}
static inline int64_t key(int x,int y,int z){return ((int64_t)(x&0xFFFFF)<<40)|((int64_t)(y&0xFFFFF)<<20)|(z&0xFFFFF);}
extern "C" void dabs(int np,const f*P,int ns,const f*C,const f*N,const f*D,const f*LW,const f*pri,f rag,int*idx,f*al,f*uu,f*vv){
  f R=0;for(int i=0;i<ns;i++)R=std::max(R,LW[2*i]*.5f*1.05f);f cs=std::max(R,1e-3f);std::unordered_map<int64_t,std::vector<int>>g;g.reserve(ns);
  auto ce=[&](f v){return (int)floorf(v/cs);};for(int i=0;i<ns;i++)g[key(ce(C[3*i]),ce(C[3*i+1]),ce(C[3*i+2]))].push_back(i);
  int nt=std::max(1u,std::thread::hardware_concurrency());std::vector<std::thread>T;
  for(int t=0;t<nt;t++)T.emplace_back([&,t]{int64_t last=INT64_MIN;std::vector<int>cand;
    for(int64_t p=(int64_t)np*t/nt;p<(int64_t)np*(t+1)/nt;p++){const f*q=P+3*p;int cx=ce(q[0]),cy=ce(q[1]),cz=ce(q[2]);int64_t k=key(cx,cy,cz);
      if(k!=last){cand.clear();for(int a=-1;a<2;a++)for(int b=-1;b<2;b++)for(int c=-1;c<2;c++){auto it=g.find(key(cx+a,cy+b,cz+c));if(it!=g.end())cand.insert(cand.end(),it->second.begin(),it->second.end());}
        std::sort(cand.begin(),cand.end(),[&](int a,int b){return pri[a]>pri[b];});last=k;}
      idx[p]=-1;al[p]=0;uu[p]=vv[p]=0;
      for(int s:cand){f dx=q[0]-C[3*s],dy=q[1]-C[3*s+1],dz=q[2]-C[3*s+2];const f*d=D+3*s,*n=N+3*s;f L=LW[2*s]*.5f,W=LW[2*s+1]*.5f;f u=(dx*d[0]+dy*d[1]+dz*d[2])/L;if(u>1||u<-1)continue;
        f w=dx*n[0]+dy*n[1]+dz*n[2];if(fabsf(w)>W*1.3f)continue;f bx=n[1]*d[2]-n[2]*d[1],by=n[2]*d[0]-n[0]*d[2],bz=n[0]*d[1]-n[1]*d[0];f v=(dx*bx+dy*by+dz*bz)/W;if(v>1||v<-1)continue;
        f sd=(f)(s%9973);f e=1-rag*(.25f+.75f*n1(v*7.f+31.f,sd))*(u>0?1.f:.45f);f ew=1-rag*.30f*n1(u*5.f+17.f,sd+3)-.18f*u*u;f a=std::min((e-fabsf(u))/.10f,(ew-fabsf(v))/.16f);
        if(a>.35f&&rag>.2f){f br=n1(v*13.f+u*1.2f,sd+7);if(br>.86f&&u>.15f)a=.2f;}
        if(a<.5f)continue;idx[p]=s;al[p]=a<1?a:1;uu[p]=u;vv[p]=v;break;}
    }});for(auto&t:T)t.join();}
// Brush strokes on the canvas, laid one over the other (background painting). img: h*w*3; per stroke x,y,angle,length,width,seed and colour; dry = how much the hairs leave gaps
extern "C" void lay(int h,int w,f*img,int n,const f*s,const f*col,f dry,f opa){
  int nt=std::max(1u,std::thread::hardware_concurrency());std::vector<std::thread>T;
  for(int t=0;t<nt;t++)T.emplace_back([&,t]{int y0=(int64_t)h*t/nt,y1=(int64_t)h*(t+1)/nt;
    for(int i=0;i<n;i++){const f*q=s+6*i;f L=q[3]*.5f,W=q[4]*.5f,r=sqrtf(L*L+W*W)+2;int a=std::max(y0,(int)(q[1]-r)),b=std::min(y1,(int)(q[1]+r)+1);if(a>=b)continue;int c=std::max(0,(int)(q[0]-r)),e=std::min(w,(int)(q[0]+r)+1);f cs=cosf(q[2]),sn=sinf(q[2]),sd=q[5];const f*k=col+3*i;
      for(int y=a;y<b;y++)for(int x=c;x<e;x++){f dx=x-q[0],dy=y-q[1],u=(dx*cs+dy*sn)/L,v=(-dx*sn+dy*cs)/W;v+=.22f*(n1(u*1.7f+9,sd+11)-.5f);if(u<-1||u>1||v<-1||v>1)continue;
        f en=1-.55f*n1(v*6.f+31.f,sd)*(u>0?1.f:.35f),ew=1-.28f*n1(u*4.f+17.f,sd+3)-.15f*u*u;f al=std::min((en-fabsf(u))*L/2.2f,(ew-fabsf(v))*W/1.6f);if(al<=0)continue;if(al>1)al=1;
        f br=n1(v*W*.55f+u*.8f,sd+7),g=dry*(.5f+.5f*u);al*=1-g*(br>.55f?(br-.55f)/.45f:0);al*=opa;f sh=1+.10f*(n1(v*W*.45f,sd+5)-.5f)+.05f*(v>.55f?1.f:(v<-.55f?-1.f:0.f));f*o=img+3*((int64_t)y*w+x);for(int j=0;j<3;j++)o[j]+=(k[j]*sh-o[j])*al;}
    }});for(auto&t:T)t.join();}
