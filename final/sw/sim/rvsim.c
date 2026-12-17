// Minimal RV64IMC + Zicsr functional simulator with xqmac8 / xrequant (semantics copied from the Spike patch).
// rvsim prog.bin tohost_hex [-nox1] [-nox2] [-nox3] [-dump addr_hex nbytes file] [-mix file.csv]
// -mix: instruction mix between each pair of minstret reads (one pair per ResNet operator)
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
typedef uint64_t u64; typedef int64_t s64; typedef uint32_t u32; typedef int32_t s32; typedef __int128 s128; typedef unsigned __int128 u128;
#define BASE 0x80000000ull
#define SZ (128u<<20)
static uint8_t *M; static u64 x[32],pc=BASE,csr[4096],n; static int nox1,nox2,nox3; static s32 xacc;
static void die(const char*m,u64 a){fprintf(stderr,"rvsim: %s %llx pc=%llx n=%llu\n",m,(unsigned long long)a,(unsigned long long)pc,(unsigned long long)n);exit(99);}
static u64 rd(u64 a,int b){if(a>=0x2000000&&a<0x2010000)return n;if(a<BASE||a+b>BASE+SZ)die("load",a);u64 v=0;memcpy(&v,M+a-BASE,b);return v;}
static void wr(u64 a,u64 v,int b){if(a>=0x2000000&&a<0x2010000)return;if(a<BASE||a+b>BASE+SZ)die("store",a);memcpy(M+a-BASE,&v,b);}
static s64 sx(u64 v,int b){return (s64)(v<<(64-b))>>(64-b);}
#define B(v,h,l) (((v)>>(l))&((1u<<((h)-(l)+1))-1))
static u32 R(u32 f7,u32 r2,u32 r1,u32 f3,u32 d,u32 o){return f7<<25|r2<<20|r1<<15|f3<<12|d<<7|o;}
static u32 I(s32 im,u32 r1,u32 f3,u32 d,u32 o){return (u32)im<<20|r1<<15|f3<<12|d<<7|o;}
static u32 S(s32 im,u32 r2,u32 r1,u32 f3,u32 o){u32 i=im;return B(i,11,5)<<25|r2<<20|r1<<15|f3<<12|B(i,4,0)<<7|o;}
static u32 BR(s32 im,u32 r2,u32 r1,u32 f3){u32 i=im;return B(i,12,12)<<31|B(i,10,5)<<25|r2<<20|r1<<15|f3<<12|B(i,4,1)<<8|B(i,11,11)<<7|0x63;}
static u32 J(s32 im,u32 d){u32 i=im;return B(i,20,20)<<31|B(i,10,1)<<21|B(i,11,11)<<20|B(i,19,12)<<12|d<<7|0x6f;}
static u32 expand(u32 c){u32 f=B(c,15,13),q=c&3,d=B(c,11,7),r2=B(c,6,2),p1=8+B(c,9,7),p2=8+B(c,4,2);
 s32 i6=sx(B(c,12,12)<<5|r2,6);
 if(q==0){u32 ld=B(c,12,10)<<3|B(c,6,5)<<6,lw=B(c,12,10)<<3|B(c,6,6)<<2|B(c,5,5)<<6;
  if(f==0){u32 im=B(c,12,11)<<4|B(c,10,7)<<6|B(c,6,6)<<2|B(c,5,5)<<3;return im?I(im,2,0,p2,0x13):0;}
  if(f==2)return I(lw,p1,2,p2,3); if(f==3)return I(ld,p1,3,p2,3); if(f==6)return S(lw,p2,p1,2,0x23); if(f==7)return S(ld,p2,p1,3,0x23); return 0;}
 if(q==1){switch(f){case 0:return I(i6,d,0,d,0x13);case 1:return d?I(i6,d,0,d,0x1b):0;case 2:return I(i6,0,0,d,0x13);
  case 3:if(d==2){s32 im=sx(B(c,12,12)<<9|B(c,6,6)<<4|B(c,5,5)<<6|B(c,4,3)<<7|B(c,2,2)<<5,10);return im?I(im,2,0,2,0x13):0;}return i6?((u32)i6<<12)|d<<7|0x37:0;
  case 4:{u32 k=B(c,11,10),sh=B(c,12,12)<<5|r2;if(k==0)return I(sh,p1,5,p1,0x13);if(k==1)return I(sh|0x400,p1,5,p1,0x13);if(k==2)return I(i6,p1,7,p1,0x13);
   u32 g=B(c,6,5);if(!B(c,12,12)){if(g==0)return R(0x20,p2,p1,0,p1,0x33);if(g==1)return R(0,p2,p1,4,p1,0x33);if(g==2)return R(0,p2,p1,6,p1,0x33);return R(0,p2,p1,7,p1,0x33);}
   if(g==0)return R(0x20,p2,p1,0,p1,0x3b);if(g==1)return R(0,p2,p1,0,p1,0x3b);return 0;}
  case 5:{s32 im=sx(B(c,12,12)<<11|B(c,11,11)<<4|B(c,10,9)<<8|B(c,8,8)<<10|B(c,7,7)<<6|B(c,6,6)<<7|B(c,5,3)<<1|B(c,2,2)<<5,12);return J(im,0);}
  default:{s32 im=sx(B(c,12,12)<<8|B(c,11,10)<<3|B(c,6,5)<<6|B(c,4,3)<<1|B(c,2,2)<<5,9);return BR(im,0,p1,f&1);}}}
 switch(f){case 0:return I(B(c,12,12)<<5|r2,d,1,d,0x13);
  case 2:return I(B(c,12,12)<<5|B(c,6,4)<<2|B(c,3,2)<<6,2,2,d,3);case 3:return I(B(c,12,12)<<5|B(c,6,5)<<3|B(c,4,2)<<6,2,3,d,3);
  case 4:if(!B(c,12,12))return r2?R(0,r2,0,0,d,0x33):I(0,d,0,0,0x67);return r2?R(0,r2,d,0,d,0x33):(d?I(0,d,0,1,0x67):0x100073);
  case 6:return S(B(c,12,9)<<2|B(c,8,7)<<6,r2,2,2,0x23);case 7:return S(B(c,12,10)<<3|B(c,9,7)<<6,r2,2,3,0x23);}return 0;}
static s64 requant(u64 rs1,u64 p){s32 xx=(s32)rs1,m=(s32)p,sh=(int8_t)(p>>32),zp=(int8_t)(p>>40),lo=(int8_t)(p>>48),hi=(int8_t)(p>>56);
 int l=sh>0?sh:0,r=sh<0?-sh:0;s64 e=(s64)xx*(1ll<<l);s64 pr=e*(s64)m;s64 nu=pr>=0?(1ll<<30):1-(1ll<<30);s32 h=(s32)((pr+nu)/(1ll<<31));s32 s=h;
 if(r){s64 g=h<0?-(s64)h:(s64)h;g=(g+(1ll<<(r-1)))>>r;s=(s32)(h<0?-g:g);}s64 o=(s64)s+zp;if(o<lo)o=lo;if(o>hi)o=hi;return (int8_t)o;}
enum{K_LD,K_ST,K_ALU,K_MUL,K_DIV,K_BR,K_J,K_XQMAC,K_XREQ,K_XLD,K_XACC,K_OTH,K_N}; static u64 K[K_N],K0[K_N]; static int inreg; static FILE*mf;
int main(int ac,char**av){M=calloc(SZ,1);FILE*f=fopen(av[1],"rb");if(!f)return 98;if(!fread(M,1,SZ,f))return 98;fclose(f);u64 th=strtoull(av[2],0,16),da=0,dn=0;char*df=0;
 for(int i=3;i<ac;i++){if(!strcmp(av[i],"-nox1"))nox1=1;else if(!strcmp(av[i],"-nox2"))nox2=1;else if(!strcmp(av[i],"-nox3"))nox3=1;else if(!strcmp(av[i],"-mix")){mf=fopen(av[++i],"w");if(!mf)return 98;fprintf(mf,"op,load,store,alu,mul,div,branch,jump,xqmac8,xrequant,xqldmac,xqacc,other\n");}else if(!strcmp(av[i],"-dump")){da=strtoull(av[i+1],0,16);dn=atoi(av[i+2]);df=av[i+3];i+=3;}}
 for(;;n++){ if(n>20000000000ull)die("limit",0);
  u32 raw=rd(pc,2),ins;int len=2;if((raw&3)==3){ins=rd(pc,4);len=4;}else ins=expand(raw);
  u64 nx=pc+len;u32 o=ins&127,d=B(ins,11,7),f3=B(ins,14,12),f7=ins>>25;u64 a=x[B(ins,19,15)],b=x[B(ins,24,20)],v=0;s64 im=(s32)ins>>20;int w=1,ill=0;
  if(mf){int k=K_OTH;switch(o){case 3:k=K_LD;break;case 0x23:k=K_ST;break;case 0x13:case 0x1b:case 0x37:case 0x17:k=K_ALU;break;case 0x33:case 0x3b:k=f7==1?(f3<4?K_MUL:K_DIV):K_ALU;break;case 0x63:k=K_BR;break;case 0x6f:case 0x67:k=K_J;break;case 0x0b:k=f3==0?K_XQMAC:f3==1?K_XREQ:f3==2?K_XACC:K_XLD;}
    if(o==0x73&&(ins>>20)==0xb02){static int ops;if(!inreg)memcpy(K0,K,sizeof K);else{fprintf(mf,"%d",ops++);for(int q=0;q<K_N;q++)fprintf(mf,",%llu",(unsigned long long)(K[q]-K0[q]));fprintf(mf,"\n");}inreg=!inreg;}
    K[k]++;}
  switch(o){case 0x37:v=(s64)(s32)(ins&~0xfffu);break;case 0x17:v=pc+(s64)(s32)(ins&~0xfffu);break;
   case 0x6f:{s64 j=sx(B(ins,31,31)<<20|B(ins,19,12)<<12|B(ins,20,20)<<11|B(ins,30,21)<<1,21);v=nx;nx=pc+j;if(nx==pc)die("spin",pc);break;}
   case 0x67:v=nx;nx=(a+im)&~1ull;break;
   case 0x63:{w=0;s64 j=sx(B(ins,31,31)<<12|B(ins,7,7)<<11|B(ins,30,25)<<5|B(ins,11,8)<<1,13);int t=f3==0?a==b:f3==1?a!=b:f3==4?(s64)a<(s64)b:f3==5?(s64)a>=(s64)b:f3==6?a<b:f3==7?a>=b:0;if(f3==2||f3==3)ill=1;if(t)nx=pc+j;break;}
   case 3:{u64 ad=a+im;int sz=1<<(f3&3);v=rd(ad,sz);if(f3<4)v=sx(v,8*sz);if(f3==7)ill=1;break;}
   case 0x23:{w=0;s64 si=sx(f7<<5|d,12);u64 ad=a+si;wr(ad,b,1<<f3);if(ad==th&&b){if((b>>48)==0x0101){putchar((int)(b&255));wr(th,0,8);}else{fflush(stdout);
      if(df){FILE*g=fopen(df,"wb");fwrite(M+da-BASE,1,dn,g);fclose(g);}
      if(mf)fclose(mf);fprintf(stderr,"tohost=%llu instret=%llu\n",(unsigned long long)b,(unsigned long long)n);return b==1?0:1;}}break;}
   case 0x13:{u32 s=im&63;switch(f3){case 0:v=a+im;break;case 1:v=a<<s;break;case 2:v=(s64)a<im;break;case 3:v=a<(u64)im;break;case 4:v=a^im;break;case 5:v=(ins>>30&1)?(u64)((s64)a>>s):a>>s;break;case 6:v=a|im;break;case 7:v=a&im;}break;}
   case 0x1b:{u32 s=im&31;v=f3==0?(s32)(a+im):f3==1?(s32)((u32)a<<s):(ins>>30&1)?(s32)a>>s:(s32)((u32)a>>s);v=(s64)(s32)v;break;}
   case 0x33:if(f7==1){s64 A=a,C=b;switch(f3){case 0:v=a*b;break;case 1:v=((s128)A*C)>>64;break;case 2:v=((s128)A*(u128)b)>>64;break;case 3:v=((u128)a*b)>>64;break;
      case 4:v=!b?-1:(A==INT64_MIN&&C==-1)?A:A/C;break;case 5:v=!b?-1:a/b;break;case 6:v=!b?a:(A==INT64_MIN&&C==-1)?0:A%C;break;case 7:v=!b?a:a%b;}}
     else{u32 s=b&63;int k=f7==0x20;if(f7&&!k)ill=1;switch(f3){case 0:v=k?a-b:a+b;break;case 1:v=a<<s;break;case 2:v=(s64)a<(s64)b;break;case 3:v=a<b;break;case 4:v=a^b;break;case 5:v=k?(u64)((s64)a>>s):a>>s;break;case 6:v=a|b;break;case 7:v=a&b;}}break;
   case 0x3b:if(f7==1){s32 A=a,C=b;u32 ua=a,ub=b;s32 q;switch(f3){case 0:q=ua*ub;break;case 4:q=!C?-1:(A==INT32_MIN&&C==-1)?A:A/C;break;case 5:q=!ub?-1:(s32)(ua/ub);break;case 6:q=!C?A:(A==INT32_MIN&&C==-1)?0:A%C;break;case 7:q=!ub?A:(s32)(ua%ub);break;default:q=0;ill=1;}v=(s64)q;}
     else{u32 s=b&31;int k=f7==0x20;s32 q=f3==0?(s32)(k?a-b:a+b):f3==1?(s32)((u32)a<<s):k?(s32)a>>s:(s32)((u32)a>>s);v=(s64)q;}break;
   case 0x0f:w=0;break;
   case 0x73:{u32 c=ins>>20;if(ins==0x30200073){w=0;nx=csr[0x341];break;}if(f3==0){ill=1;break;}v=csr[c];if((c&0xfff)==0xb00||c==0xb02||c==0xc00||c==0xc02)v=n;u64 s=(f3&4)?B(ins,19,15):a;if((f3&3)==1)csr[c]=s;else if(B(ins,19,15)){if((f3&3)==2)csr[c]|=s;else csr[c]&=~s;}break;}
   case 0x0b:if(f3==0&&f7==0&&!nox1){s64 acc=x[d];for(int i=0;i<8;i++)acc+=(s64)(int8_t)(a>>(8*i))*(int8_t)(b>>(8*i));v=acc;}else if(f3==1&&f7==0&&!nox2)v=requant(a,b);
    else if(f3==2&&f7==0&&B(ins,24,20)==0&&!nox3){v=(s64)xacc;xacc=(s32)a;}
    else if(f3==3&&!nox3){w=0;u64 ad=a+sx(f7<<5|d,12);if(ad&7||ad<BASE||ad+8>BASE+SZ){csr[0x342]=(ad&7)?4:5;csr[0x341]=pc;nx=csr[0x305];}
      else{u64 m=rd(ad,8);s64 t=0;for(int i=0;i<8;i++)t+=(s64)(int8_t)(m>>(8*i))*(int8_t)(b>>(8*i));xacc=(s32)((u32)xacc+(u32)t);}}
    else ill=1;break;
   default:ill=1;}
  if(ill){csr[0x342]=2;csr[0x341]=pc;nx=csr[0x305];if(!nx)die("illegal",ins);w=0;}
  if(w&&d)x[d]=v; pc=nx;}
}
