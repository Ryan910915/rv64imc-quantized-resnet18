/* Complete ResNet-18 inference on CV-Wally RTL: cycles and hardware counters per operator, every operator output
 * compared with the LiteRT reference (outside the measured region). */
#include "nn.h"
#include "model_data.h"
#include "io.h"
#define RD(csr) ({ uint64_t v_; __asm__ volatile("csrr %0, " #csr : "=r"(v_)); v_; })
typedef struct { uint64_t c,n,b,l,m,d,i; } T;
static inline T now(void){ T t; t.b=RD(mhpmcounter6); t.l=RD(mhpmcounter11); t.m=RD(mhpmcounter14); t.d=RD(mhpmcounter15); t.i=RD(mhpmcounter18); t.n=RD(minstret); t.c=RD(mcycle); return t; }
static void kv(const char*k,uint64_t v){ ps(k); pu(v); }
static T sum; static uint64_t macs;
static uint32_t differ(const int8_t*a,const int8_t*b,uint32_t n){ uint32_t w=0,i=0;
  if(!(((uintptr_t)a|(uintptr_t)b)&7)) for(;i+8<=n;i+=8) w+=*(const uint64_t*)(const void*)(a+i)!=*(const uint64_t*)(const void*)(b+i);
  for(;i<n;i++) w+=a[i]!=b[i]; return w; }
int main(void){
  uint32_t bad=0;
  ps("FULL start\n");
  for(int k=0;k<MODEL_OP_COUNT;k++){
    const Op*p=&nn_ops[k]; T a=now(); int st=nn_execute(p); T z=now();
    uint32_t n=nn_tensors[p->out].count,w=differ(nn_tensor_input(p->out),(const int8_t*)nn_reference_blob+p->ref_offset,n);
    ps("OP "); pu((uint64_t)k); pc_('_'); ps(nn_kind_name(p->kind)); kv(" outputs=",n); kv(" wrong=",w); kv(" macs=",p->dense_macs); kv(" cycles=",z.c-a.c); kv(" instret=",z.n-a.n);
    kv(" load_stall=",z.l-a.l); kv(" dmiss=",z.m-a.m); kv(" dstall=",z.d-a.d); kv(" istall=",z.i-a.i); kv(" brmiss=",z.b-a.b); ps("\n");
    if(st||w) { bad++; break; }
    sum.c+=z.c-a.c; sum.n+=z.n-a.n; sum.l+=z.l-a.l; sum.m+=z.m-a.m; sum.d+=z.d-a.d; sum.i+=z.i-a.i; sum.b+=z.b-a.b; macs+=p->dense_macs;
  }
  if(bad) { ps("FULL FAIL\n"); return 1; }
  ps("OP total outputs=1000 wrong=0"); kv(" macs=",macs); kv(" cycles=",sum.c); kv(" instret=",sum.n); kv(" load_stall=",sum.l); kv(" dmiss=",sum.m); kv(" dstall=",sum.d); kv(" istall=",sum.i); kv(" brmiss=",sum.b); ps("\n");
  ps("FULL PASS\n"); return 0;
}
