#include "nn.h"
#include "block.h"
#include "io.h"
#define RD(csr) ({ uint64_t v_; __asm__ volatile("csrr %0, " #csr : "=r"(v_)); v_; })
typedef struct { uint64_t c,n,b,l,m,d,i; } T;
static inline T now(void){ T t; t.b=RD(mhpmcounter6); t.l=RD(mhpmcounter11); t.m=RD(mhpmcounter14); t.d=RD(mhpmcounter15); t.i=RD(mhpmcounter18); t.n=RD(minstret); t.c=RD(mcycle); return t; }
static void kv(const char*k,uint64_t v){ ps(k); pu(v); }
int main(void){
  int bad=0; T sum={0,0,0,0,0,0,0}; uint64_t macs=0;
  for(int k=0;k<block_ops;k++){
    const Op*p=&nn_ops[k]; T a=now(); int st=nn_execute(p); T z=now();
    const int8_t*g=(const int8_t*)nn_model_blob+p->ref_offset,*o=nn_tensor_input(p->out); uint32_t n=nn_tensors[p->out].count,w=0;
    for(uint32_t j=0;j<n;j++) w+=o[j]!=g[j];
    T q={z.c-a.c,z.n-a.n,z.b-a.b,z.l-a.l,z.m-a.m,z.d-a.d,z.i-a.i};
    ps("OP "); ps(block_names[k]); kv(" outputs=",n); kv(" wrong=",w); kv(" macs=",p->valid_macs); kv(" cycles=",q.c); kv(" instret=",q.n);
    kv(" load_stall=",q.l); kv(" dmiss=",q.m); kv(" dstall=",q.d); kv(" istall=",q.i); kv(" brmiss=",q.b); ps("\n");
    if(st||w) bad++;
    if(k<3){ sum.c+=q.c; sum.n+=q.n; sum.m+=q.m; sum.d+=q.d; sum.l+=q.l; sum.i+=q.i; sum.b+=q.b; macs+=p->valid_macs; }
  }
  ps("OP block outputs=0 wrong=0"); kv(" macs=",macs); kv(" cycles=",sum.c); kv(" instret=",sum.n); kv(" load_stall=",sum.l); kv(" dmiss=",sum.m); kv(" dstall=",sum.d); kv(" istall=",sum.i); kv(" brmiss=",sum.b); ps("\n");
  if(bad) return 1;
  ps("BLOCK PASS\n"); return 0;
}
