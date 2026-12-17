/* Directed tests of xqldmac / xqacc: results, pipeline hazards, traps, and interrupts in the middle of a dot product. */
#include "io.h"
#define XL(b,off,p) ".insn s 0x0b, 3, " #b ", " #off "(" #p ")\n"
#define XA(d,a)     ".insn r 0x0b, 2, 0, " #d ", " #a ", x0\n"
#define XQ(d,a,b)   ".insn r 0x0b, 0, 0, " #d ", " #a ", " #b "\n"
extern volatile uint64_t trap_cause,timer_count; void timer_on(void); void timer_off(void);
static int32_t mac(int32_t acc,uint64_t a,uint64_t b){ for(int i=0;i<8;i++) acc+=(int32_t)(int8_t)(a>>(8*i))*(int8_t)(b>>(8*i)); return acc; }
static uint64_t mem[16] __attribute__((aligned(64)));
static uint64_t big[8192] __attribute__((aligned(64)));
static int bad;
static void ck(const char*n,uint64_t got,uint64_t want){ if(got!=want){ bad++; ps("FUSED FAIL "); ps(n); ps(" got="); px(got); ps(" want="); px(want); ps("\n"); } }
/* t0=a t1=b t2=accumulator in/out a4=mem */
#define RUN(body) ({ register uint64_t A __asm__("t0")=a; register uint64_t B __asm__("t1")=b; register int64_t C __asm__("t2")=c; register uint64_t*Q __asm__("a4")=mem; \
  __asm__ volatile(body : "+r"(A),"+r"(B),"+r"(C),"+r"(Q) :: "t3","t4","t5","memory"); (uint64_t)C; })
#define S(x) ((uint64_t)(int64_t)(int32_t)(x))
int main(void){
  uint64_t s=0x9e3779b97f4a7c15ull;
  for(int it=0; it<40; it++){
    s^=s<<13; s^=s>>7; s^=s<<17; uint64_t a=s; s^=s<<13; s^=s>>7; s^=s<<17; uint64_t b=s; s^=s<<13; s^=s>>7; s^=s<<17;
    int32_t c=(int32_t)(s>>40); int32_t m1=mac(c,a,b),m2=mac(m1,a,b);
    for(int i=0;i<16;i++) mem[i]=0x1111111111111111ull*(uint64_t)i; 
    mem[1]=a; mem[2]=b;
    ck("swap",               RUN(XA(x0,t2) "li t2,0\n" XA(t2,x0)), S(c));
    ck("swap twice",         RUN(XA(x0,t2) XA(t3,t0) XA(t4,x0) "add t2,t3,x0\n"), S(c));
    ck("swap new value",     RUN(XA(x0,t2) XA(t3,t0) XA(t2,x0)), S(a));
    ck("one",                RUN(XA(x0,t2) XL(t1,8,a4) XA(t2,x0)), S(m1));
    ck("one gap1",           RUN(XA(x0,t2) XL(t1,8,a4) "nop\n" XA(t2,x0)), S(m1));
    ck("one gap2",           RUN(XA(x0,t2) XL(t1,8,a4) "nop\nnop\n" XA(t2,x0)), S(m1));
    ck("init gap1",          RUN(XA(x0,t2) "nop\n" XL(t1,8,a4) XA(t2,x0)), S(m1));
    ck("two",                RUN(XA(x0,t2) XL(t1,8,a4) XL(t0,16,a4) XA(t2,x0)), S(m2));
    ck("eight",              RUN(XA(x0,t2) XL(t1,8,a4) XL(t0,16,a4) XL(t1,8,a4) XL(t0,16,a4) XL(t1,8,a4) XL(t0,16,a4) XL(t1,8,a4) XL(t0,16,a4) XA(t2,x0)), S(c+8*(m1-c)));
    ck("negative offset",    RUN("addi a4,a4,64\n" XA(x0,t2) XL(t1,-56,a4) "addi a4,a4,-64\n" XA(t2,x0)), S(m1));
    ck("load then use",      RUN(XA(x0,t2) "li t1,0\nld t1,16(a4)\n" XL(t1,8,a4) XA(t2,x0)), S(m1));
    ck("load gap1 use",      RUN(XA(x0,t2) "li t1,0\nld t1,16(a4)\nnop\n" XL(t1,8,a4) XA(t2,x0)), S(m1));
    ck("load address",       RUN(XA(x0,t2) "sd a4,24(a4)\nld t3,24(a4)\n" XL(t1,8,t3) XA(t2,x0)), S(m1));
    ck("alu address",        RUN(XA(x0,t2) "addi t3,a4,8\n" XL(t1,0,t3) XA(t2,x0)), S(m1));
    ck("alu data",           RUN(XA(x0,t2) "mv t3,t1\nli t1,0\nmv t1,t3\n" XL(t1,8,a4) XA(t2,x0)), S(m1));
    ck("store then fused",   RUN(XA(x0,t2) "sd x0,8(a4)\nsd t0,8(a4)\n" XL(t1,8,a4) XA(t2,x0)), S(m1));
    ck("fused then store",   RUN(XA(x0,t2) XL(t1,8,a4) "sd x0,8(a4)\n" XA(t2,x0) "sd t0,8(a4)\n"), S(m1));
    ck("xqacc then use",     RUN(XA(x0,t2) XL(t1,8,a4) XA(t2,x0) "addi t2,t2,5\n"), S(m1)+5);
    ck("xqacc source fwd",   RUN("mv t3,t2\nli t2,0\nmv t2,t3\n" XA(x0,t2) XL(t1,8,a4) XA(t2,x0)), S(m1));
    ck("xqacc source load",  RUN("sd t2,32(a4)\nli t2,0\nld t2,32(a4)\n" XA(x0,t2) XL(t1,8,a4) XA(t2,x0)), S(m1));
    ck("rd field not written", RUN(XA(x0,t2) "li t2,77\n" ".insn s 0x0b, 3, t1, 8(a4)\n" "li t3,0\n" XA(t2,x0)), S(m1));
    ck("imm looks like t2",  RUN("addi t3,a4,-24\n" XA(x0,t2) "li t2,9\nli t4,9\n" ".insn s 0x0b, 3, t1, 32(t3)\n" "bne t2,t4,1f\n" XA(t2,x0) "1:\n"), S(m1));
    ck("flushed fused",      RUN(XA(x0,t2) "beq x0,x0,1f\n" XL(t1,8,a4) XL(t1,8,a4) "1:\n" XA(t2,x0)), S(c));
    ck("flushed xqacc",      RUN(XA(x0,t2) "beq x0,x0,1f\n" XA(t3,t0) XA(t3,t0) "1:\n" XA(t2,x0)), S(c));
    ck("mixed with xqmac8",  RUN(XA(x0,t2) "li t3,0\n" XL(t1,8,a4) XQ(t3,t0,t1) XL(t1,8,a4) XQ(t3,t0,t1) XA(t2,x0) "add t2,t2,t3\n"), S(c)+4*(uint64_t)(int64_t)(m1-c));
    ck("mixed with mul",     RUN(XA(x0,t2) XL(t1,8,a4) "mul t3,t0,x0\n" XL(t1,8,a4) XA(t2,t3) "add t2,t2,t3\n"), S(m2));
    ck("mixed with div",     RUN(XA(x0,t2) XL(t1,8,a4) "div t3,x0,t0\n" XL(t1,8,a4) XA(t2,t3)), S(m2));
    ck("csr around",         RUN(XA(x0,t2) XL(t1,8,a4) "csrr t3,mcycle\n" XL(t1,8,a4) "csrw mscratch,t3\n" XA(t2,x0)), S(m2));
    /* a trapping xqldmac leaves the accumulator alone */
    trap_cause=0; ck("misaligned",   RUN(XA(x0,t2) XL(t1,8,a4) XL(t1,9,a4) XL(t1,8,a4) XA(t2,x0)), S(m2)); ck("misaligned cause",trap_cause,4);
    trap_cause=0; ck("access fault", RUN(XA(x0,t2) XL(t1,8,a4) "li t3,0x40000000\n" XL(t1,0,t3) XL(t1,8,a4) XA(t2,x0)), S(m2)); ck("access fault cause",trap_cause,5);
  }
  /* long dot products: cache misses (a 64 KB array in a 16 KB cache), then the same with timer interrupts */
  for(int i=0;i<8192;i++){ s^=s<<13; s^=s>>7; s^=s<<17; big[i]=s; }
  int32_t ref=0; for(int i=0;i<4096;i++) ref=mac(ref,big[i],big[8191-i]);
  for(int pass=0;pass<3;pass++){
    if(pass) timer_on();
    uint64_t*p=big,*q=&big[8191],*e=&big[4096]; int64_t r=0,r2=0;
    __asm__ volatile(XA(x0,x0) "mv t2,x0\n1: ld t0,0(%1)\n ld t3,0(%2)\n" XL(t0,0,%2) XQ(t2,t0,t3) "addi %1,%1,8\n addi %2,%2,-8\n bne %1,%3,1b\n" XA(%0,x0) "mv %4,t2\n"
      : "=&r"(r),"+r"(p),"+r"(q),"+r"(e),"=r"(r2) :: "t0","t2","t3","memory");
    if(pass) timer_off();
    ck(pass?"long with interrupts":"long",(uint64_t)r,S(ref)); ck(pass?"xqmac8 with interrupts":"xqmac8 long",S(r2),S(ref));
  }
  ps("fused: timer interrupts taken="); pu(timer_count); ps("\n");
  if(bad) return 1;
  ps("fused: all cases pass\n");
  return 0;
}
