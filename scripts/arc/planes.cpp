// Cuts a smooth mesh into flat facets: km() groups triangles by direction and place, chisel() moves the points onto the facet planes.
#include <vector>
#include <cmath>
#include <thread>
#include <algorithm>
extern "C" {
void km(int n,int d,const float*X,const float*w,int k,float*C,int it,int*L){
  int T=8; for(int t=0;t<=it;t++){ std::vector<std::vector<double>> S(T,std::vector<double>(k*(d+1),0.)); std::vector<std::thread> th;
    for(int q=0;q<T;q++) th.emplace_back([&,q]{ for(int i=(long)n*q/T;i<(long)n*(q+1)/T;i++){ float b=1e30; int j=0; const float*x=X+i*d; for(int c=0;c<k;c++){ float s=0; const float*y=C+c*d; for(int e=0;e<d&&s<b;e++){ float u=x[e]-y[e]; s+=u*u; } if(s<b){b=s;j=c;} } L[i]=j; double*z=&S[q][j*(d+1)]; for(int e=0;e<d;e++) z[e]+=w[i]*x[e]; z[d]+=w[i]; } });
    for(auto&x:th) x.join(); if(t==it) break;
    for(int c=0;c<k;c++){ std::vector<double> s(d+1,0.); for(auto&q:S) for(int e=0;e<=d;e++) s[e]+=q[c*(d+1)+e]; if(s[d]>0){ for(int e=0;e<d;e++) C[c*d+e]=s[e]/s[d]; double l=std::sqrt(C[c*d]*C[c*d]+C[c*d+1]*C[c*d+1]+C[c*d+2]*C[c*d+2]); if(l>1e-6) for(int e=0;e<3;e++) C[c*d+e]/=l; } } } }
// smooths the borders between groups: a triangle takes the label most of its neighbours have
void tidy(int nf,const int*nb,int*L,int it){ std::vector<int> M(L,L+nf); for(int t=0;t<it;t++){ for(int f=0;f<nf;f++){ int a=nb[f*3],b=nb[f*3+1],c=nb[f*3+2]; int la=a<0?-1:L[a],lb=b<0?-2:L[b],lc=c<0?-3:L[c]; M[f]=la==lb||la==lc?la:lb==lc?lb:L[f]; } std::copy(M.begin(),M.end(),L); } }
// turns every triangle towards its wanted direction Nt while the surface stays in one piece; eps = pull back to the old place
void fit(int nv,const float*V0,float*V,int nf,const int*F,const float*Nt,const float*eps,int it){
  std::vector<int> st(nv+1,0),in(nf*3); for(int i=0;i<nf*3;i++) st[F[i]+1]++; for(int i=0;i<nv;i++) st[i+1]+=st[i]; { std::vector<int> q(st.begin(),st.end()-1); for(int i=0;i<nf*3;i++) in[q[F[i]]++]=i/3; }
  std::vector<float> C(nf*3),A(nf),U(nv*3); int T=8;
  for(int f=0;f<nf;f++){ const float*a=V0+3*F[f*3],*b=V0+3*F[f*3+1],*c=V0+3*F[f*3+2]; float u[3],v[3]; for(int e=0;e<3;e++){u[e]=b[e]-a[e];v[e]=c[e]-a[e];} float x=u[1]*v[2]-u[2]*v[1],y=u[2]*v[0]-u[0]*v[2],z=u[0]*v[1]-u[1]*v[0]; A[f]=std::sqrt(x*x+y*y+z*z)+1e-9f; }
  auto par=[&](int n,auto g){ std::vector<std::thread> th; for(int q=0;q<T;q++) th.emplace_back([&,q]{ g((long)n*q/T,(long)n*(q+1)/T); }); for(auto&x:th) x.join(); };
  for(int t=0;t<it;t++){
    par(nf,[&](int a,int b){ for(int f=a;f<b;f++) for(int e=0;e<3;e++) C[f*3+e]=(V[3*F[f*3]+e]+V[3*F[f*3+1]+e]+V[3*F[f*3+2]+e])/3; });
    par(nv,[&](int a,int b){ for(int i=a;i<b;i++){ float d[3]={0,0,0},w=0; const float*v=V+i*3; if(eps[i]>=1){ for(int e=0;e<3;e++) U[i*3+e]=V0[i*3+e]; continue; } for(int j=st[i];j<st[i+1];j++){ int f=in[j]; const float*n=Nt+f*3; float h=A[f]*(n[0]*(C[f*3]-v[0])+n[1]*(C[f*3+1]-v[1])+n[2]*(C[f*3+2]-v[2])); for(int e=0;e<3;e++) d[e]+=h*n[e]; w+=A[f]; } for(int e=0;e<3;e++) U[i*3+e]=v[e]+(w>0?d[e]/w:0)*.95f+eps[i]*(V0[i*3+e]-v[e]); } });
    std::copy(U.begin(),U.end(),V); } }
}
