#include "io.h"
#include "xqmac8.h"
#include "xrequant.h"
#define RD(csr) ({ uint64_t v_; __asm__ volatile("csrr %0, " #csr : "=r"(v_)); v_; })
typedef struct { uint64_t c,n,l,m,d; } T;
static inline T now(void){ T t; t.l=RD(mhpmcounter11); t.m=RD(mhpmcounter14); t.d=RD(mhpmcounter15); t.n=RD(minstret); t.c=RD(mcycle); return t; }
static void rep(const char*n,T a,T b,unsigned elems){ ps("BENCH "); ps(n); ps(" elems="); pu(elems); ps(" cycles="); pu(b.c-a.c); ps(" instret="); pu(b.n-a.n);
  ps(" load_stall="); pu(b.l-a.l); ps(" dmiss="); pu(b.m-a.m); ps(" dstall="); pu(b.d-a.d); ps("\n"); }
#define N 4096
static int8_t A[N] __attribute__((aligned(64))), W[N] __attribute__((aligned(64)));
static int32_t acc_in[1024]; static int8_t o1[1024],o2[1024];
__attribute__((noinline)) static int32_t dot_scalar(const int8_t*a,const int8_t*w,int n){ int32_t s=0; for(int i=0;i<n;i++){ s+=(int32_t)a[i]*w[i]; __asm__ volatile("":"+r"(s)); } return s; }
__attribute__((noinline)) static int32_t dot_scalar_u8(const int8_t*a,const int8_t*w,int n){ int32_t s=0; const int8_t*e=a+n;
  while(a!=e){ int x0=a[0],y0=w[0],x1=a[1],y1=w[1],x2=a[2],y2=w[2],x3=a[3],y3=w[3]; int p0=x0*y0,p1=x1*y1,p2=x2*y2,p3=x3*y3;
    __asm__ volatile("":"+r"(p0),"+r"(p1),"+r"(p2),"+r"(p3)); s+=p0; s+=p1; s+=p2; s+=p3; a+=4; w+=4; } return s; }
__attribute__((noinline)) static int32_t dot_xq(const int8_t*a,const int8_t*w,int n){ int32_t s=0; for(int i=0;i<n;i+=8) s=xqmac8(s,xqmac8_load8(a+i),xqmac8_load8(w+i)); return s; }
__attribute__((noinline)) static int32_t dot_xq_u8(const int8_t*a0,const int8_t*w0,int n){ const uint64_t*a=(const void*)a0,*w=(const void*)w0,*e=a+n/8; int64_t s=0;
#define X(x,y) __asm__ volatile(".insn r 0x0b,0,0,%0,%1,%2":"+r"(s):"r"(x),"r"(y))
  do{ uint64_t x0=a[0],y0=w[0],x1=a[1],y1=w[1]; X(x0,y0); X(x1,y1); uint64_t x2=a[2],y2=w[2],x3=a[3],y3=w[3]; X(x2,y2); X(x3,y3);
      uint64_t x4=a[4],y4=w[4],x5=a[5],y5=w[5]; X(x4,y4); X(x5,y5); uint64_t x6=a[6],y6=w[6],x7=a[7],y7=w[7]; X(x6,y6); X(x7,y7); a+=8; w+=8; }while(a!=e);
  return (int32_t)s; }
/* xqldmac: acc += dot8(mem64[w+off], x);  xqacc: d = acc, acc = s */
#define XL(x,off) ".insn s 0x0b, 3, " x ", " off "(%[w])\n\t"
__attribute__((noinline)) static int32_t dot_fused(const int8_t*a,const int8_t*w,int n){ const int8_t*e=a+n; int64_t p,q,r,t,s;
  __asm__ volatile(".insn r 0x0b, 2, 0, x0, x0, x0");
  do{ __asm__ volatile(
      "ld %[p],0(%[a])\n\tld %[q],8(%[a])\n\tld %[r],16(%[a])\n\tld %[t],24(%[a])\n\t" XL("%[p]","0") XL("%[q]","8") XL("%[r]","16") XL("%[t]","24")
      "ld %[p],32(%[a])\n\tld %[q],40(%[a])\n\tld %[r],48(%[a])\n\tld %[t],56(%[a])\n\t" XL("%[p]","32") XL("%[q]","40") XL("%[r]","48") XL("%[t]","56")
      : [p]"=&r"(p),[q]"=&r"(q),[r]"=&r"(r),[t]"=&r"(t) : [a]"r"(a),[w]"r"(w) : "memory"); a+=64; w+=64; }while(a!=e);
  __asm__ volatile(".insn r 0x0b, 2, 0, %0, x0, x0":"=r"(s)); return (int32_t)s; }
static inline int32_t rq(int32_t x,int32_t mult,int32_t shift){ int left=shift>0?shift:0,right=shift<0?-shift:0; int64_t e=(int64_t)x*(INT64_C(1)<<left); int64_t p=e*(int64_t)mult;
  int64_t g=p>=0?(INT64_C(1)<<30):1-(INT64_C(1)<<30); int32_t h=(int32_t)((p+g)/(INT64_C(1)<<31)); if(right==0) return h; int64_t m=h<0?-(int64_t)h:(int64_t)h; m=(m+(INT64_C(1)<<(right-1)))>>right; return (int32_t)(h<0?-m:m); }
__attribute__((noinline)) static void req_sw(const int32_t*x,int8_t*o,int n,int32_t m,int32_t s,int32_t z){ for(int i=0;i<n;i++){ int64_t v=(int64_t)rq(x[i],m,s)+z; if(v<-128)v=-128; if(v>127)v=127; o[i]=(int8_t)v; } }
__attribute__((noinline)) static void req_hw(const int32_t*x,int8_t*o,int n,uint64_t p){ for(int i=0;i<n;i++) o[i]=xrequant_apply(x[i],p); }
int main(void){
  uint32_t s=12345; for(int i=0;i<N;i++){ s=s*1103515245u+12345u; A[i]=(int8_t)(s>>16); W[i]=(int8_t)(s>>24); }
  for(int i=0;i<1024;i++){ s=s*1103515245u+12345u; acc_in[i]=(int32_t)s>>12; }
  T a,b; int32_t r0,r1,r2,r3,r4;
  r0=dot_scalar(A,W,N); /* warm */
  a=now(); r0=dot_scalar(A,W,N);    b=now(); rep("dot_scalar",a,b,N);
  a=now(); r1=dot_scalar_u8(A,W,N); b=now(); rep("dot_scalar_unroll4",a,b,N);
  a=now(); r2=dot_xq(A,W,N);        b=now(); rep("dot_xqmac8",a,b,N);
  a=now(); r3=dot_xq_u8(A,W,N);     b=now(); rep("dot_xqmac8_unroll8",a,b,N);
  a=now(); r4=dot_fused(A,W,N);     b=now(); rep("dot_xqldmac_unroll8",a,b,N);
  if(r0!=r1||r0!=r2||r0!=r3||r0!=r4){ ps("dot mismatch\n"); return 1; }
  volatile int32_t mv=1518500250, sv=-9, zv=-14; int32_t m=mv,sh=sv,z=zv; uint64_t p=xrequant_pack_params(m,sh,z,-128,127);
  req_sw(acc_in,o1,64,m,sh,z);
  a=now(); req_sw(acc_in,o1,1024,m,sh,z); b=now(); rep("requant_software",a,b,1024);
  a=now(); req_hw(acc_in,o2,1024,p);      b=now(); rep("requant_xrequant",a,b,1024);
  for(int i=0;i<1024;i++) if(o1[i]!=o2[i]){ ps("requant mismatch\n"); return 2; }
  ps("BENCH PASS\n"); return 0;
}
