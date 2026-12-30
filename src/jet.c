/* Transcritical nitrogen jet, 2D Euler, Peng-Robinson (case of Chan et al., arXiv:2608.14506, sec. 6.5, adapted from Ma et al. 2017).
   Domain 32h x 16h, h=2.2 mm; left: imposed state (jet 500 kg/m3, 100 m/s if |y|<h/2; gas 45 kg/m3 at rest otherwise); right: slip wall; y periodic.
   Difference: the jet is set exactly at the gas pressure. Schemes: HLLC DF WENO5 APEC APECH (upwind APEC, HLLC mass and momentum fluxes).
   usage: jet cells_per_h scheme field_prefix */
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
enum{HLLC,DF,WENO,APEC,APECH};static int NX,NY,sc;static double IH;static double gs[2][8];static int jb0,jb1;static double mu=0,la=0,bord[4];
static double*U[4],*V[4],*K[4],*q[5],*fg,*fe; /* q : r,u,v,p,T */
#define AT(j,i) ((size_t)(j)*NX+(i))
static void prims(double**W,int frozen){
  #pragma omp parallel for schedule(static)
  for(size_t i=0;i<(size_t)NX*NY;i++){double r=W[0][i],u=W[1][i]/r,v=W[2][i]/r,I=W[3][i]-r*(u*u+v*v)/2;q[0][i]=r;q[1][i]=u;q[2][i]=v;
    if(frozen)q[3][i]=(fg[i]-1)*(I-r*fe[i]);else{q[4][i]=Tef(r,I/r,q[4][i]);q[3][i]=Pf(r,q[4][i]);}}}
static void sweep(double**W,int dir){
  double lam=0,ep[2][4]={{0}};const int n=dir?NY:NX,nl=dir?NX:NY;
  if(sc==WENO){
    #pragma omp parallel for reduction(max:lam)
    for(size_t i=0;i<(size_t)NX*NY;i++){double c2,e;c2e(q[0][i],q[4][i],&c2,&e);double z=fabs(q[1+dir][i])+sqrt(c2);if(z>lam)lam=z;}
    #pragma omp parallel for reduction(max:ep)
    for(size_t i=0;i<(size_t)NX*NY;i++){double un=q[1+dir][i],ut=q[2-dir][i],r=q[0][i],p=q[3][i],u4[4]={r,r*un,r*ut,W[3][i]},f[4]={r*un,r*un*un+p,r*un*ut,(W[3][i]+p)*un};
      for(int k=0;k<4;k++){double x=fabs(f[k]+lam*u4[k])/2,y=fabs(f[k]-lam*u4[k])/2;if(x>ep[0][k])ep[0][k]=x;if(y>ep[1][k])ep[1][k]=y;}}
    for(int s=0;s<2;s++)for(int k=0;k<4;k++)ep[s][k]=1e-6*ep[s][k]*ep[s][k]+1e-30;}
  #pragma omp parallel
  {double*bf=malloc(sizeof(double)*(size_t)(n+2*G)*24);double*a[24];for(int k=0;k<24;k++)a[k]=bf+(size_t)k*(n+2*G)+G;
   #pragma omp for schedule(static)
   for(int j=0;j<nl;j++){
    for(int i=-G;i<n+G;i++){int w=dir?(i+n)%n:(i<0?0:i>=n?2*n-1-i:i);size_t c=dir?AT(w,j):AT(j,w);a[0][i]=q[0][c];a[1][i]=q[1+dir][c];a[2][i]=q[2-dir][c];a[3][i]=q[3][c];a[4][i]=q[4][c];a[5][i]=W[3][c];if(sc==DF){a[6][i]=fg[c];a[7][i]=fe[c];}
      if(!dir&&i>=n)a[1][i]=-a[1][i];
      if(!dir&&i<0){const double*g=gs[j>=jb0&&j<jb1];for(int k=0;k<6;k++)a[k][i]=g[k];if(sc==DF){a[6][i]=g[6];a[7][i]=g[7];}}
      if(sc==APEC||sc==APECH){a[6][i]=ef(a[0][i],a[4][i])*a[0][i];a[7][i]=epsf(a[0][i],a[4][i]);}
      if(sc==WENO){double r=a[0][i],u=a[1][i],v=a[2][i],p=a[3][i],E=a[5][i],u4[4]={r,r*u,r*v,E},f[4]={r*u,r*u*u+p,r*u*v,(E+p)*u};for(int k=0;k<4;k++){a[8+k][i]=(f[k]+lam*u4[k])/2;a[12+k][i]=(f[k]-lam*u4[k])/2;}}}
    /* a[16..19]: flux seen by the left cell, a[20..23]: by the right cell */
    for(int i=-1;i<n;i++){double F[4],H[4];
      if(sc==HLLC||sc==DF||sc==APECH){St l,s;double z[2][4];for(int k=0;k<4;k++){double*x=a[k];z[0][k]=x[i]+lim(x[i]-x[i-1],x[i+1]-x[i])/2;z[1][k]=x[i+1]-lim(x[i+1]-x[i],x[i+2]-x[i+1])/2;}
        l=(St){z[0][0],z[0][1],z[0][2],z[0][3],0,0};s=(St){z[1][0],z[1][1],z[1][2],z[1][3],0,0};double kl=(l.u*l.u+l.v*l.v)/2,kr=(s.u*s.u+s.v*s.v)/2;
        if(sc!=DF){double c2,e;c2e(l.r,Tpf(l.r,l.p),&c2,&e);l.c=sqrt(c2);l.E=l.r*(e+kl);c2e(s.r,Tpf(s.r,s.p),&c2,&e);s.c=sqrt(c2);s.E=s.r*(e+kr);hllc(&l,&s,F);
          if(sc==APECH){double e_=0;for(int m=0;m<2;m++){int c=i+m;double r=a[0][c],u=a[1][c],v=a[2][c],p=a[3][c],z=a[7][c]-(u*u+v*v)/2;e_+=.5*((a[5][c]+p)*u+z*(F[0]-r*u)+u*(F[1]-r*u*u-p)+v*(F[2]-r*u*v));}F[3]=e_;}
          memcpy(H,F,sizeof F);}
        else{double g0=a[6][i],g1=a[6][i+1],e0=a[7][i],e1=a[7][i+1];l.c=sqrt(g0*l.p/l.r);s.c=sqrt(g1*s.p/s.r);l.E=l.p/(g0-1)+l.r*(e0+kl);s.E=s.p/(g0-1)+s.r*(e0+kr);hllc(&l,&s,F);l.E=l.p/(g1-1)+l.r*(e1+kl);s.E=s.p/(g1-1)+s.r*(e1+kr);hllc(&l,&s,H);}}
      else if(sc==WENO){for(int k=0;k<4;k++){double*x=a[8+k],*y=a[12+k];F[k]=H[k]=w5(x[i-2],x[i-1],x[i],x[i+1],x[i+2],ep[0][k])+w5(y[i+3],y[i+2],y[i+1],y[i],y[i-1],ep[1][k]);}}
      else{double*r=a[0],*u=a[1],*v=a[2],*p=a[3],*I=a[6],*E=a[7];double Ie=(I[i]+I[i+1])/2-(E[i+1]-E[i])*(r[i+1]-r[i])/4,ua=(u[i]+u[i+1])/2,M=(r[i]+r[i+1])/2*ua;
        F[0]=M;F[1]=M*ua+(p[i]+p[i+1])/2;F[2]=M*(v[i]+v[i+1])/2;F[3]=M*(u[i]*u[i+1]+v[i]*v[i+1])/2+Ie*ua+(p[i]*u[i+1]+p[i+1]*u[i])/2;memcpy(H,F,sizeof F);}
      for(int k=0;k<4;k++){a[16+k][i]=F[k];a[20+k][i]=H[k];}}
    for(int i=0;i<n;i++){size_t c=dir?AT(i,j):AT(j,i);K[0][c]-=IH*(a[16][i]-a[20][i-1]);K[1+dir][c]-=IH*(a[17][i]-a[21][i-1]);K[2-dir][c]-=IH*(a[18][i]-a[22][i-1]);K[3][c]-=IH*(a[19][i]-a[23][i-1]);}
    if(!dir)for(int k=0;k<4;k++){double z=a[20+k][-1]-a[16+k][n-1];
      #pragma omp atomic
      bord[k]+=z*IH;}}
   free(bf);}}
static void rhs(double**W,int fr){prims(W,fr);for(int k=0;k<4;k++)memset(K[k],0,sizeof(double)*NX*NY);sweep(W,0);sweep(W,1);}
static double rhoT(double T,double p){double lo=1,hi=1100;for(int i=0;i<200;i++){double m=(lo+hi)/2;if(Pf(m,T)<p)lo=m;else hi=m;}return(lo+hi)/2;}
int main(int na,char**av){
  if(na<4)return 1;int nh=atoi(av[1]);sc=!strcmp(av[2],"HLLC")?HLLC:!strcmp(av[2],"DF")?DF:!strcmp(av[2],"WENO5")?WENO:!strcmp(av[2],"APEC")?APEC:APECH;
  ac=.457236*(R*Tc)*(R*Tc)/pc;b=.077796*R*Tc/pc;k_=.37464+1.54226*wa-.26992*wa*wa;cv0=2.5*R;m_=k_/sqrt(Tc);
  NX=32*nh;NY=16*nh;double h=2.2e-3;IH=nh/h;jb0=NY/2-nh/2;jb1=jb0+nh;size_t M=(size_t)NX*NY;
  for(int k=0;k<4;k++){U[k]=malloc(8*M);V[k]=malloc(8*M);K[k]=malloc(8*M);}for(int k=0;k<5;k++)q[k]=malloc(8*M);fg=malloc(8*M);fe=malloc(8*M);
  double rB=45,TB=290.2,p0=Pf(rB,TB),rA=500,TA=Tpf(rA,p0),fA=rA*ef(rA,TA),fB=rB*ef(rB,TB),sl=(fA-fB)/(rA-rB),te=1e-3;
  for(int m=0;m<2;m++){double r=m?rA:rB,T=m?TA:TB,u=m?100:0,v=m?1e-4:0,c2,e;c2e(r,T,&c2,&e);double g=r*c2/p0;double z[8]={r,u,v,p0,T,r*(e+(u*u+v*v)/2),g,e-p0/(r*(g-1))};memcpy(gs[m],z,sizeof z);printf("# state %d r %.3f T %.3f u %.1f p %.5e c %.2f\n",m,r,T,u,p0,sqrt(c2));}
  for(size_t c=0;c<M;c++){U[0][c]=rB;U[1][c]=U[2][c]=0;U[3][c]=gs[0][5];q[4][c]=TB;}
  double t=0,nx=0,S0[4]={0},Fb[4]={0};long n=0;int snap=0;
  printf("# t/te pmean/p0 pmin/p0 pmax/p0 rmin rmax mixing_cost/(p0V) defectE/(p0V) kinetic/(p0V) residual defectM p_std\n");
  for(;;){
    int fin=t>=te*(1-1e-12);prims(U,0);double cm=0,rx=0,rn=1e9,pn=1e30,pm=-1e30;int bad=0;
    #pragma omp parallel for reduction(max:cm,rx,pm,bad) reduction(min:rn,pn)
    for(size_t i=0;i<M;i++){double c2,e,r=q[0][i];c2e(r,q[4][i],&c2,&e);double z=fabs(q[1][i])+fabs(q[2][i])+2*sqrt(c2);int k=(!isfinite(z)||!isfinite(U[3][i])||!(r>0)||!isfinite(q[3][i])||!(q[3][i]>0));if(k)bad=1;if(z>cm)cm=z;if(r>rx)rx=r;if(r<rn)rn=r;if(q[3][i]<pn)pn=q[3][i];if(q[3][i]>pm)pm=q[3][i];
      if(sc==DF){double g=r*c2/q[3][i];fg[i]=g;fe[i]=e-q[3][i]/(r*(g-1));}}
    if(bad){for(size_t i=0;i<M;i++){double c2,e;c2e(q[0][i],q[4][i],&c2,&e);if(!(c2>0)||!(q[3][i]>0)||!isfinite(q[3][i])){printf("# DIVERGENCE t/te %.5f cell x/h %.2f y/h %.2f : r %.3f T %.2f p/p0 %.4f c2 %.3g\n",t/te,(i%NX+.5)/nh,(i/NX+.5)/nh-8,q[0][i],q[4][i],q[3][i]/p0,c2);break;}}return 0;}
    if(cm>0&&(t>=nx||fin)){double S[4]={0},D=0,X=0,Kc=0,m1=0,m2=0;
      #pragma omp parallel for reduction(+:D,X,Kc,m1,m2)
      for(size_t i=0;i<M;i++){double r=q[0][i],f=r*ef(r,Tpf(r,p0)),k=(U[1][i]*U[1][i]+U[2][i]*U[2][i])/(2*r);D+=fB+sl*(r-rB)-f;X+=U[3][i]-k-f;Kc+=k;m1+=q[3][i]/p0;m2+=(q[3][i]/p0)*(q[3][i]/p0);}
      for(size_t i=0;i<M;i++)for(int k=0;k<4;k++)S[k]+=U[k][i];
      if(!n)memcpy(S0,S,sizeof S);
      double dE=S[3]-S0[3]-Fb[3],W=Fb[3]-sl*Fb[0];m1/=M;
      printf("%.5f %.6f %.5f %.5f %.4f %.4f %.6e %.6e %.6e %.1e %.1e %.4e\n",t/te,m1,pn/p0,pm/p0,rn,rx,D/M/p0,dE/M/p0,Kc/M/p0,(X-D-W-dE+Kc+(0))/M/p0,(S[0]-S0[0]-Fb[0])/S0[0],sqrt(fmax(0,m2/M-m1*m1)));fflush(stdout);nx+=te/50;}
    if((!snap&&t>=te/2)||fin){char z[600];snprintf(z,600,"%s_%s.bin",av[3],fin?"fin":"mi");FILE*f=fopen(z,"wb");for(int k=0;k<5;k++)fwrite(q[k],8,M,f);fclose(f);snap=1;}
    if(fin)break;
    double dt=fmin(.4/(cm*IH),te-t);int fr=sc==DF;double Z[4]={0};
    for(int s=0;s<3;s++){double**A=s?V:U;memset(bord,0,sizeof bord);rhs(A,fr);double al=s==0?0:s==1?.75:1./3,be=1-al;for(int k=0;k<4;k++)Z[k]=be*(Z[k]+dt*bord[k]);
      #pragma omp parallel for
      for(size_t i=0;i<M;i++)for(int k=0;k<4;k++)V[k][i]=al*U[k][i]+be*(A[k][i]+dt*K[k][i]);}
    for(int k=0;k<4;k++){Fb[k]+=Z[k];double*z=U[k];U[k]=V[k];V[k]=z;}
    if(fr){
      #pragma omp parallel for
      for(size_t i=0;i<M;i++){double r=U[0][i],ke=(U[1][i]*U[1][i]+U[2][i]*U[2][i])/(2*r),p=(fg[i]-1)*(U[3][i]-ke-r*fe[i]),T=Tpf(r,p);q[4][i]=T;U[3][i]=r*ef(r,T)+ke;}}
    t+=dt;n++;}
  printf("# FIN pas %ld\n",n);return 0;}
