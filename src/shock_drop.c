/* Planar shock on a dense drop, 2D Euler, Peng-Robinson N2 (schemes HLLC, DF = HLLC with double flux, WENO5).
   x: zero gradient at both ends; y: periodic. Drop 120 K, gas 230 K, 10 MPa. PR: pressure ratio of the shock.
   usage: shock_drop N scheme PR field_file [radius; negative = no drop]
   Do not compile with -ffast-math: the detection of divergence needs isfinite(). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define G 3
static const double R=296.787,Tc=126.19,pc=3.3958e6,wa=.0372,r2=1.4142135623730951;
static double ac,b,k_,cv0,m_;
static inline double Lf(double r){return log((1+(1-r2)*b*r)/(1+(1+r2)*b*r))/(2*r2*b);}
static inline void af(double T,double*A,double*A1,double*A2){double q=sqrt(T/Tc),s=1+k_*(1-q),z=sqrt(T*Tc);*A=ac*s*s;*A1=-ac*k_*s/z;*A2=ac*k_*(1+k_)/(2*T*z);}
static inline double Dn(double r){return 1+2*b*r-b*b*r*r;}
static inline double Pf(double r,double T){double A,B,C;af(T,&A,&B,&C);return r*R*T/(1-b*r)-A*r*r/Dn(r);}
static inline double ef(double r,double T){double A,B,C;af(T,&A,&B,&C);return cv0*T+(A-T*B)*Lf(r);}
static inline double Tpf(double r,double p){double D=r*r/Dn(r),A=r*R/(1-b*r)-ac*D*m_*m_,B=2*ac*D*(1+k_)*m_,C=-ac*D*(1+k_)*(1+k_)-p,z=(-B+sqrt(B*B-4*A*C))/(2*A);return z*z;}
static inline double Tef(double r,double e,double T){double L=Lf(r),A,B,C;for(int n=0;n<30;n++){af(T,&A,&B,&C);double d=(cv0*T+(A-T*B)*L-e)/(cv0-T*C*L);T-=d;if(T<20)T=20;if(T>3000)T=3000;if(!(fabs(d)>1e-9))break;}return T;}
static inline void c2e(double r,double T,double*c2,double*e){double A,B,C,L=Lf(r),D=Dn(r);af(T,&A,&B,&C);double cv=cv0-T*C*L,pt=r*R/(1-b*r)-B*r*r/D,pr=R*T/((1-b*r)*(1-b*r))-A*(2*r*D-r*r*(2*b-2*b*b*r))/(D*D);*c2=pr+T*pt*pt/(r*r*cv);*e=cv0*T+(A-T*B)*L;}
static inline double epsf(double r,double T){double A,B,C,L=Lf(r),D=Dn(r);af(T,&A,&B,&C);double cv=cv0-T*C*L,pt=r*R/(1-b*r)-B*r*r/D,pr=R*T/((1-b*r)*(1-b*r))-A*(2*r*D-r*r*(2*b-2*b*b*r))/(D*D);return cv0*T+(A-T*B)*L-r*(A-T*B)/D-r*cv*pr/pt;}
static inline double lim(double a,double c){return a*c>0?2*a*c/(a+c):0;}
typedef struct{double r,u,v,p,E,c;}St;
static inline void hllc(const St*l,const St*q,double*F){
  double Sl=fmin(l->u-l->c,q->u-q->c),Sr=fmax(l->u+l->c,q->u+q->c),Ss=(q->p-l->p+l->r*l->u*(Sl-l->u)-q->r*q->u*(Sr-q->u))/(l->r*(Sl-l->u)-q->r*(Sr-q->u));
  const St*s=Ss>=0?l:q;double S=Ss>=0?Sl:Sr;int st=(Ss>=0)?(Sl<0):(Sr>0);
  if(Sl>=0){s=l;st=0;}
  F[0]=s->r*s->u;F[1]=s->r*s->u*s->u+s->p;F[3]=(s->E+s->p)*s->u;
  if(st){double f=s->r*(S-s->u)/(S-Ss);F[1]+=S*(f*Ss-s->r*s->u);F[3]+=S*(f*(s->E/s->r+(Ss-s->u)*(Ss+s->p/(s->r*(S-s->u))))-s->E);F[0]+=S*(f-s->r);}
  F[2]=F[0]*(F[0]>0?l->v:q->v);}
static inline double w5(double a,double B_,double c,double d,double e,double ep){
  double q0=(2*a-7*B_+11*c)/6,q1=(-B_+5*c+2*d)/6,q2=(2*c+5*d-e)/6,x=a-2*B_+c,y=a-4*B_+3*c,b0=13./12*x*x+.25*y*y;x=B_-2*c+d;y=B_-d;double b1=13./12*x*x+.25*y*y;x=c-2*d+e;y=3*c-4*d+e;double b2=13./12*x*x+.25*y*y;
  double a0=.1/((ep+b0)*(ep+b0)),a1=.6/((ep+b1)*(ep+b1)),a2=.3/((ep+b2)*(ep+b2));return(a0*q0+a1*q1+a2*q2)/(a0+a1+a2);}
enum{HLLC,DF,WENO,APEC};static int N,sc;static double mu=0,la=0,bord[4];
static double*U[4],*V[4],*K[4],*q[5],*fg,*fe; /* q : r,u,v,p,T */
#define AT(j,i) ((size_t)(j)*N+(i))
static void prims(double**W,int frozen){
  #pragma omp parallel for schedule(static)
  for(size_t i=0;i<(size_t)N*N;i++){double r=W[0][i],u=W[1][i]/r,v=W[2][i]/r,I=W[3][i]-r*(u*u+v*v)/2;q[0][i]=r;q[1][i]=u;q[2][i]=v;
    if(frozen)q[3][i]=(fg[i]-1)*(I-r*fe[i]);else{q[4][i]=Tef(r,I/r,q[4][i]);q[3][i]=Pf(r,q[4][i]);}}}
static void sweep(double**W,int dir){
  double lam=0,ep[2][4]={{0}};
  if(sc==WENO){
    #pragma omp parallel for reduction(max:lam)
    for(size_t i=0;i<(size_t)N*N;i++){double c2,e;c2e(q[0][i],q[4][i],&c2,&e);double z=fabs(q[1+dir][i])+sqrt(c2);if(z>lam)lam=z;}
    #pragma omp parallel for reduction(max:ep)
    for(size_t i=0;i<(size_t)N*N;i++){double un=q[1+dir][i],ut=q[2-dir][i],r=q[0][i],p=q[3][i],u4[4]={r,r*un,r*ut,W[3][i]},f[4]={r*un,r*un*un+p,r*un*ut,(W[3][i]+p)*un};
      for(int k=0;k<4;k++){double x=fabs(f[k]+lam*u4[k])/2,y=fabs(f[k]-lam*u4[k])/2;if(x>ep[0][k])ep[0][k]=x;if(y>ep[1][k])ep[1][k]=y;}}
    for(int s=0;s<2;s++)for(int k=0;k<4;k++)ep[s][k]=1e-6*ep[s][k]*ep[s][k]+1e-30;}
  #pragma omp parallel
  {double*bf=malloc(sizeof(double)*(size_t)(N+2*G)*24);double*a[24];for(int k=0;k<24;k++)a[k]=bf+(size_t)k*(N+2*G)+G;
   #pragma omp for schedule(static)
   for(int j=0;j<N;j++){
    for(int i=-G;i<N+G;i++){int w=dir?(i+N)%N:(i<0?0:i>=N?N-1:i);size_t c=dir?AT(w,j):AT(j,w);a[0][i]=q[0][c];a[1][i]=q[1+dir][c];a[2][i]=q[2-dir][c];a[3][i]=q[3][c];a[4][i]=q[4][c];a[5][i]=W[3][c];if(sc==DF){a[6][i]=fg[c];a[7][i]=fe[c];}
      if(sc==APEC){a[6][i]=ef(a[0][i],a[4][i])*a[0][i];a[7][i]=epsf(a[0][i],a[4][i]);}
      if(sc==WENO){double r=a[0][i],u=a[1][i],v=a[2][i],p=a[3][i],E=a[5][i],u4[4]={r,r*u,r*v,E},f[4]={r*u,r*u*u+p,r*u*v,(E+p)*u};for(int k=0;k<4;k++){a[8+k][i]=(f[k]+lam*u4[k])/2;a[12+k][i]=(f[k]-lam*u4[k])/2;}}}
    /* a[16..19]: flux seen by the left cell, a[20..23]: by the right cell */
    for(int i=-1;i<N;i++){double F[4],H[4];
      if(sc==HLLC||sc==DF){St l,s;double z[2][4];for(int k=0;k<4;k++){double*x=a[k];z[0][k]=x[i]+lim(x[i]-x[i-1],x[i+1]-x[i])/2;z[1][k]=x[i+1]-lim(x[i+1]-x[i],x[i+2]-x[i+1])/2;}
        l=(St){z[0][0],z[0][1],z[0][2],z[0][3],0,0};s=(St){z[1][0],z[1][1],z[1][2],z[1][3],0,0};double kl=(l.u*l.u+l.v*l.v)/2,kr=(s.u*s.u+s.v*s.v)/2;
        if(sc==HLLC){double c2,e;c2e(l.r,Tpf(l.r,l.p),&c2,&e);l.c=sqrt(c2);l.E=l.r*(e+kl);c2e(s.r,Tpf(s.r,s.p),&c2,&e);s.c=sqrt(c2);s.E=s.r*(e+kr);hllc(&l,&s,F);memcpy(H,F,sizeof F);}
        else{double g0=a[6][i],g1=a[6][i+1],e0=a[7][i],e1=a[7][i+1];l.c=sqrt(g0*l.p/l.r);s.c=sqrt(g1*s.p/s.r);l.E=l.p/(g0-1)+l.r*(e0+kl);s.E=s.p/(g0-1)+s.r*(e0+kr);hllc(&l,&s,F);l.E=l.p/(g1-1)+l.r*(e1+kl);s.E=s.p/(g1-1)+s.r*(e1+kr);hllc(&l,&s,H);}}
      else if(sc==WENO){for(int k=0;k<4;k++){double*x=a[8+k],*y=a[12+k];F[k]=H[k]=w5(x[i-2],x[i-1],x[i],x[i+1],x[i+2],ep[0][k])+w5(y[i+3],y[i+2],y[i+1],y[i],y[i-1],ep[1][k]);}}
      else{double*r=a[0],*u=a[1],*v=a[2],*p=a[3],*I=a[6],*E=a[7];double Ie=(I[i]+I[i+1])/2-(E[i+1]-E[i])*(r[i+1]-r[i])/4,ua=(u[i]+u[i+1])/2,M=(r[i]+r[i+1])/2*ua;
        F[0]=M;F[1]=M*ua+(p[i]+p[i+1])/2;F[2]=M*(v[i]+v[i+1])/2;F[3]=M*(u[i]*u[i+1]+v[i]*v[i+1])/2+Ie*ua+(p[i]*u[i+1]+p[i+1]*u[i])/2;memcpy(H,F,sizeof F);}
      for(int k=0;k<4;k++){a[16+k][i]=F[k];a[20+k][i]=H[k];}}
    for(int i=0;i<N;i++){size_t c=dir?AT(i,j):AT(j,i);K[0][c]-=N*(a[16][i]-a[20][i-1]);K[1+dir][c]-=N*(a[17][i]-a[21][i-1]);K[2-dir][c]-=N*(a[18][i]-a[22][i-1]);K[3][c]-=N*(a[19][i]-a[23][i-1]);}
    if(!dir)for(int k=0;k<4;k++){double z=a[20+k][-1]-a[16+k][N-1];
      #pragma omp atomic
      bord[k]+=z*N;}}
   free(bf);}}
static void visq(void){ /* second-order central viscous fluxes, conservative form */
  static double*F[2][3];if(!F[0][0])for(int d=0;d<2;d++)for(int k=0;k<3;k++)F[d][k]=malloc(sizeof(double)*N*N);
  double*u=q[1],*v=q[2],*T=q[4];
  #pragma omp parallel for
  for(int j=0;j<N;j++)for(int i=0;i<N;i++){int ip=(i+1)%N,im=(i+N-1)%N,jp=(j+1)%N,jm=(j+N-1)%N;size_t c=AT(j,i),e=AT(j,ip),n=AT(jp,i);
    double ux=(u[e]-u[c])*N,vx=(v[e]-v[c])*N,uy=(u[n]-u[AT(jm,i)]+u[AT(jp,ip)]-u[AT(jm,ip)])*N/4,vy=(v[n]-v[AT(jm,i)]+v[AT(jp,ip)]-v[AT(jm,ip)])*N/4;
    double a=mu*(4*ux-2*vy)/3,t=mu*(uy+vx);F[0][0][c]=a;F[0][1][c]=t;F[0][2][c]=(u[c]+u[e])/2*a+(v[c]+v[e])/2*t+la*(T[e]-T[c])*N;
    uy=(u[n]-u[c])*N;vy=(v[n]-v[c])*N;ux=(u[e]-u[AT(j,im)]+u[AT(jp,ip)]-u[AT(jp,im)])*N/4;vx=(v[e]-v[AT(j,im)]+v[AT(jp,ip)]-v[AT(jp,im)])*N/4;
    a=mu*(4*vy-2*ux)/3;t=mu*(uy+vx);F[1][0][c]=t;F[1][1][c]=a;F[1][2][c]=(u[c]+u[n])/2*t+(v[c]+v[n])/2*a+la*(T[n]-T[c])*N;}
  #pragma omp parallel for
  for(int j=0;j<N;j++)for(int i=0;i<N;i++){size_t c=AT(j,i),w=AT(j,(i+N-1)%N),s=AT((j+N-1)%N,i);for(int k=0;k<3;k++)K[1+k][c]+=N*(F[0][k][c]-F[0][k][w]+F[1][k][c]-F[1][k][s]);}}
static void rhs(double**W,int fr){prims(W,fr);for(int k=0;k<4;k++)memset(K[k],0,sizeof(double)*N*N);sweep(W,0);sweep(W,1);if((mu>0||la>0)&&!fr)visq();}
static double rhoT(double T,double p){double lo=1,hi=1100;for(int i=0;i<200;i++){double m=(lo+hi)/2;if(Pf(m,T)<p)lo=m;else hi=m;}return(lo+hi)/2;}

static double hug(double p1,double r1,double e1,double p2){ /* density behind the shock: e2-e1=(p1+p2)(1/r1-1/r2)/2 */
  double lo=r1*1.0001,hi=r1*3.5;for(int i=0;i<200;i++){double m=(lo+hi)/2,f=ef(m,Tpf(m,p2))-e1-(p1+p2)/2*(1/r1-1/m);if(f>0)lo=m;else hi=m;}return(lo+hi)/2;}
int main(int na,char**av){
  if(na<5)return 1;N=atoi(av[1]);sc=!strcmp(av[2],"HLLC")?HLLC:!strcmp(av[2],"DF")?DF:!strcmp(av[2],"WENO5")?WENO:APEC;double PR=atof(av[3]);
  ac=.457236*(R*Tc)*(R*Tc)/pc;b=.077796*R*Tc/pc;k_=.37464+1.54226*wa-.26992*wa*wa;cv0=2.5*R;m_=k_/sqrt(Tc);
  size_t M=(size_t)N*N;for(int k=0;k<4;k++){U[k]=malloc(8*M);V[k]=malloc(8*M);K[k]=malloc(8*M);}for(int k=0;k<5;k++)q[k]=malloc(8*M);fg=malloc(8*M);fe=malloc(8*M);
  double p0=1e7,rA=rhoT(120,p0),rB=rhoT(230,p0),eB=ef(rB,230),p2=PR*p0,r2_=hug(p0,rB,eB,p2),us=sqrt((p2-p0)/rB/(1-rB/r2_)),u2=us*(1-rB/r2_),T2=Tpf(r2_,p2),c2,e2;c2e(rB,230,&c2,&e2);
  double xs=.12,xg=.35,rg=na>5?atof(av[5]):.15,te=1.0/us,d=1./128; /* te: time for the incident shock to cross the domain */
  printf("# shock p2/p0 %.2f Mach %.4f us %.2f u2 %.2f r2 %.3f T2 %.2f | rA %.3f rB %.3f\n",PR,us/sqrt(c2),us,u2,r2_,T2,rA,rB);
  for(int j=0;j<N;j++)for(int i=0;i<N;i++){double x=(i+.5)/N,y=(j+.5)/N,s=.5*(1-tanh((hypot(x-xg,y-.5)-rg)/d)),r=rB+(rA-rB)*s,u=0,p=p0;if(x<xs){r=r2_;u=u2;p=p2;}
    size_t c=AT(j,i);double T=Tpf(r,p);U[0][c]=r;U[1][c]=r*u;U[2][c]=0;U[3][c]=r*(ef(r,T)+u*u/2);q[4][c]=T;}
  double t=0,nx=0,S0[4]={0},Fb[4]={0};long n=0;
  printf("# t/te cold_mass(r>rA/2) pmin/p0 pmax/p0 rmin rmax defectE/(p0 V) defectM Xcg_cold\n");
  for(;;){
    int fin=t>=te*(1-1e-12);prims(U,0);double cm=0,rx=0,rn=1e9,pn=1e30,pm=-1e30;int bad=0;
    #pragma omp parallel for reduction(max:cm,rx,pm,bad) reduction(min:rn,pn)
    for(size_t i=0;i<M;i++){double c2,e,r=q[0][i];c2e(r,q[4][i],&c2,&e);double z=fabs(q[1][i])+fabs(q[2][i])+2*sqrt(c2);if(!isfinite(z)||!isfinite(U[3][i])||!(r>0)||!isfinite(q[3][i])||!(q[3][i]>0))bad=1;if(z>cm)cm=z;if(r>rx)rx=r;if(r<rn)rn=r;if(q[3][i]<pn)pn=q[3][i];if(q[3][i]>pm)pm=q[3][i];
      if(sc==DF){double g=r*c2/q[3][i];fg[i]=g;fe[i]=e-q[3][i]/(r*(g-1));}}
    if(bad){printf("# DIVERGENCE t/te %.4f pmin %.3f\n",t/te,pn/p0);return 0;}
    if(t>=nx||fin){double S[4]={0},mc=0,xc=0;for(size_t i=0;i<M;i++){for(int k=0;k<4;k++)S[k]+=U[k][i];if(q[0][i]>rA/2){mc+=q[0][i];xc+=q[0][i]*((i%N)+.5)/N;}}
      if(!n)memcpy(S0,S,sizeof S);
      printf("%.5f %.6e %.5f %.5f %.4f %.4f %.6e %.2e %.6f\n",t/te,mc/M,pn/p0,pm/p0,rn,rx,(S[3]-S0[3]-Fb[3])/M/p0,(S[0]-S0[0]-Fb[0])/S0[0],xc/mc);fflush(stdout);nx+=te/40;}
    if(fin)break;
    double dt=fmin(.4/(cm*N),te-t);int fr=sc==DF;double Z[4]={0};
    for(int s=0;s<3;s++){double**A=s?V:U;memset(bord,0,sizeof bord);rhs(A,fr);double al=s==0?0:s==1?.75:1./3,be=1-al;for(int k=0;k<4;k++)Z[k]=be*(Z[k]+dt*bord[k]);
      #pragma omp parallel for
      for(size_t i=0;i<M;i++)for(int k=0;k<4;k++)V[k][i]=al*U[k][i]+be*(A[k][i]+dt*K[k][i]);}
    for(int k=0;k<4;k++){Fb[k]+=Z[k];double*z=U[k];U[k]=V[k];V[k]=z;}
    if(fr){
      #pragma omp parallel for
      for(size_t i=0;i<M;i++){double r=U[0][i],ke=(U[1][i]*U[1][i]+U[2][i]*U[2][i])/(2*r),p=(fg[i]-1)*(U[3][i]-ke-r*fe[i]),T=Tpf(r,p);q[4][i]=T;U[3][i]=r*ef(r,T)+ke;}}
    t+=dt;n++;}
  printf("# FIN pas %ld\n",n);
  FILE*f=fopen(av[4],"wb");for(int k=0;k<5;k++)fwrite(q[k],8,M,f);fclose(f);return 0;}
