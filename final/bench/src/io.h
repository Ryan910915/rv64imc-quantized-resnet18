#include <stdint.h>
extern volatile uint64_t tohost;
/* Wally's testbench prints each such store; unlike Spike it never clears tohost, so do not wait on it. */
static inline void pc_(char c){ tohost=(1ull<<56)|(1ull<<48)|(uint8_t)c; }
static void __attribute__((noinline,unused)) ps(const char*s){ while(*s) pc_(*s++); }
static void __attribute__((noinline,unused)) pu(uint64_t v){ char b[21]; int n=0; do{ b[n++]=(char)('0'+v%10); v/=10; }while(v); while(n) pc_(b[--n]); }
static void __attribute__((noinline,unused)) px(uint64_t v){ for(int i=60;i>=0;i-=4) pc_("0123456789abcdef"[(v>>i)&15]); }
