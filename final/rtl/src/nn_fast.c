/* Optimized ResNet-18 W8A8 kernels: a drop-in replacement for nn.c, one source for B1, X1 and X2.
 *   (nothing)                        B1  plain RV64IMC, software optimization only
 *   -DUSE_XQMAC8                     X1  + xqmac8
 *   -DUSE_XQMAC8 -DUSE_XREQUANT      X2  + xrequant
 *   -DUSE_XQMAC8 -DUSE_XREQUANT -DUSE_XQLDMAC   X3  + xqldmac (fused load and MAC)
 *   -DNN_BATCH_BYTES=n               Conv computes several output pixels per weight row so that the weights are
 *                                    reused while still in the data cache; n = bytes of gathered input kept at once.
 *                                    0 = one pixel at a time (the original loop order).  Default 9216.
 * Results are bit-exact with nn.c.
 * Conv: the kernel window of each pixel is gathered once into a contiguous aligned buffer (out-of-bounds positions
 * hold the input zero point, which contributes zero), shared by all output channels, so that the inner loop is one
 * long dot product.  sum((a-zp)*w) = sum(a*w) - zp*sum(w); the second term is folded into the bias once per Conv. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize ("no-tree-loop-distribute-patterns")
#endif
#include "nn.h"
#include "xqmac8.h"
#include "xrequant.h"
#include <limits.h>
#ifndef NN_BATCH_BYTES
#define NN_BATCH_BYTES 9216
#endif
#define NN_MAX_KERNEL 4608            /* 3*3*512 bytes: largest kernel window */
#define NN_MAX_BATCH 16
#define NN_MAX_CHANNELS 1000
#define NN_WPACK_BYTES (64*152)       /* first Conv: 64 kernels of 147 bytes padded to 152 */

const int8_t *nn_tensor_input(int32_t id) {
    const Tensor *t=&nn_tensors[id];
    return (const int8_t *)(t->is_const ? nn_model_blob+t->offset : nn_arena+t->offset);
}
int8_t *nn_tensor_output(int32_t id) {
    return (int8_t *)(nn_arena+nn_tensors[id].offset);
}
static size_t nhwc(const Tensor *t,int n,int h,int w,int c) {
    return (((size_t)n*(size_t)t->dims[1]+(size_t)h)*(size_t)t->dims[2]+(size_t)w)*(size_t)t->dims[3]+(size_t)c;
}
static int8_t clamp(int64_t value,const Op *p) {
    if(value<p->act_min) value=p->act_min;
    if(value>p->act_max) value=p->act_max;
    return (int8_t)value;
}
/* Integer equivalent of the positive Q31 multiplier, TWO-stage rounding path.
 * The exporter proves INT32 accumulator and pre-left-shift bounds for MAC ops.
 * ADD uses a fixed safe 20-bit pre-shift. Do not substitute float arithmetic.
 * Division of signed integers follows C11 truncation toward zero. */
int32_t nn_requantize(int32_t x,int32_t multiplier,int32_t shift) {
    int left=shift>0?shift:0, right=shift<0?-shift:0;
    int64_t expanded=(int64_t)x*(INT64_C(1)<<left);
    int64_t product=expanded*(int64_t)multiplier;
    int64_t nudge=product>=0?(INT64_C(1)<<30):1-(INT64_C(1)<<30);
    int32_t high=(int32_t)((product+nudge)/(INT64_C(1)<<31));
    if(right==0) return high;
    int64_t magnitude=high<0?-(int64_t)high:(int64_t)high;
    magnitude=(magnitude+(INT64_C(1)<<(right-1)))>>right;
    return (int32_t)(high<0?-magnitude:magnitude);
}
/* Return the bit length without compiler runtime helpers or ISA extensions. */
static unsigned fc_bit_length(uint64_t x) {
    unsigned n=0;
    if(x>>32) { x>>=32; n+=32; }
    if(x>>16) { x>>=16; n+=16; }
    if(x>>8)  { x>>=8;  n+=8; }
    if(x>>4)  { x>>=4;  n+=4; }
    if(x>>2)  { x>>=2;  n+=2; }
    if(x>>1)  { x>>=1;  n+=1; }
    return n+(unsigned)x;
}
/* Match the LiteRT BUILTIN_REF INT8 FC expression
 * round(double(acc) * effective_output_scale), entirely with integers.
 *
 * The HOST exports a positive normal binary64 scale exactly as
 * significand * 2^exponent, with a 53-bit significand. This function forms the
 * exact (at most 84-bit) product using two 64-bit limbs. It first rounds the
 * product to binary64 precision (nearest, ties-to-even), then rounds to an
 * integer (ties-away-from-zero), as the reference kernel does.
 *
 * This is NOT Q31 single-rounding, nor a switch of golden/reference data.
 * No float/double, __int128, dynamic allocation, or FP runtime is used here.
 * The exporter limits supported FC scaled accumulators to the INT32 range;
 * saturation below is defensive and also makes this helper safe in tests. */
int32_t nn_requantize_fc_reference(int32_t x,uint64_t significand,int32_t exponent) {
    if(x==0 || significand==0) return 0;
    const int negative=x<0;
    const uint64_t a=negative?(uint64_t)(-(int64_t)x):(uint64_t)x;
    const uint64_t low_part=(significand & UINT64_C(0xffffffff))*a;
    const uint64_t high_part=(significand>>32)*a;
    const uint64_t lo=low_part+(high_part<<32);
    const uint64_t hi=(high_part>>32)+(lo<low_part);
    const unsigned bits=hi?64+fc_bit_length(hi):fc_bit_length(lo);
    const unsigned discard=bits>53?bits-53:0; /* 0..31 for these operand widths. */
    uint64_t rounded=lo;
    if(discard) {
        rounded=(lo>>discard)|(hi<<(64-discard));
        const uint64_t remainder=lo & ((UINT64_C(1)<<discard)-1);
        const uint64_t halfway=UINT64_C(1)<<(discard-1);
        if(remainder>halfway || (remainder==halfway && (rounded&1))) ++rounded;
    }
    /* rounded * 2^power is exactly the rounded binary64 product. */
    const int32_t power=exponent+(int32_t)discard;
    const uint64_t limit=negative?UINT64_C(2147483648):UINT64_C(2147483647);
    uint64_t magnitude;
    if(power>=0) {
        if(power>=31 || rounded>(limit>>(unsigned)power))
            return negative?INT32_MIN:INT32_MAX;
        magnitude=rounded<<(unsigned)power;
    } else {
        const unsigned right=(unsigned)(-(int64_t)power);
        /* rounded <= 2^53, including a possible carry from ties-to-even. */
        if(right>54) return 0;
        magnitude=(rounded+(UINT64_C(1)<<(right-1)))>>right;
    }
    if(magnitude>=limit) return negative?INT32_MIN:INT32_MAX;
    return negative?-(int32_t)magnitude:(int32_t)magnitude;
}
/* ---------- building blocks ---------- */
/* Same result as nn_requantize(), without the sign-dependent nudge, division and absolute value. */
static inline int32_t rq(int32_t x,int32_t m,int32_t shift) {
    int left=shift>0?shift:0,right=shift<0?-shift:0;
    int64_t product=(int64_t)x*(INT64_C(1)<<left)*(int64_t)m;
    int32_t h=(int32_t)((product+(INT64_C(1)<<30))>>31);
    if(!right) return h;
    return (int32_t)(((int64_t)h+(INT64_C(1)<<(right-1))-(h<0))>>right);
}
static inline int8_t out_requant(int32_t acc,int32_t m,int32_t s,int32_t zp,int32_t lo,int32_t hi,uint64_t packed) {
#ifdef USE_XREQUANT
    (void)m;(void)s;(void)zp;(void)lo;(void)hi;
    return xrequant_apply(acc,packed);
#else
    (void)packed;
    int32_t v=rq(acc,m,s)+zp;
    if(v<lo) v=lo;
    if(v>hi) v=hi;
    return (int8_t)v;
#endif
}
#if defined(USE_XQMAC8) && defined(__riscv)
#define XQ(x,y) ".insn r 0x0b, 0, 0, %[acc], " x ", " y "\n\t"
#define XL(x,off) ".insn s 0x0b, 3, " x ", " off "(%[w])\n\t"          /* xqldmac: acc += dot(x, mem64[w+off]) */
#define XACC(d,a) ".insn r 0x0b, 2, 0, " d ", " a ", x0\n\t"           /* xqacc: d = acc, acc = a */
#endif
/* acc + sum a[i]*w[i]; bytes is a multiple of 8 and both pointers are 8-byte aligned. */
static inline int32_t dot(int32_t acc0,const int8_t *a,const int8_t *w,size_t bytes) {
#ifdef USE_XQMAC8
#ifdef __riscv
#ifdef USE_XQLDMAC
    int64_t acc=acc0; uint64_t t0,t1; const int8_t *e=a+(bytes&~(size_t)63),*z=a+bytes;
    __asm__ volatile(
        XACC("x0","%[acc]")
        "beq %[a],%[e],2f\n\t"
        "1:\n\t"                                        /* 64 MACs in 19 instructions, none waiting on the one before */
        "ld %[t0],0(%[a])\n\t"  "ld %[t1],8(%[a])\n\t"  XL("%[t0]","0")
        "ld %[t0],16(%[a])\n\t" XL("%[t1]","8")  "ld %[t1],24(%[a])\n\t" XL("%[t0]","16")
        "ld %[t0],32(%[a])\n\t" XL("%[t1]","24") "ld %[t1],40(%[a])\n\t" XL("%[t0]","32")
        "ld %[t0],48(%[a])\n\t" XL("%[t1]","40") "ld %[t1],56(%[a])\n\t" XL("%[t0]","48")
        "addi %[a],%[a],64\n\t" XL("%[t1]","56") "addi %[w],%[w],64\n\t"
        "bne %[a],%[e],1b\n\t"
        "2: beq %[a],%[z],4f\n\t"
        "3: ld %[t0],0(%[a])\n\t" "addi %[a],%[a],8\n\t" XL("%[t0]","0") "addi %[w],%[w],8\n\t"
        "bne %[a],%[z],3b\n\t"
        "4:\n\t" XACC("%[acc]","x0")
        : [acc]"+r"(acc),[a]"+r"(a),[w]"+r"(w),[t0]"=&r"(t0),[t1]"=&r"(t1) : [e]"r"(e),[z]"r"(z) : "memory");
#else
    int64_t acc=acc0; uint64_t t0,t1,t2,t3; const int8_t *e=a+(bytes&~(size_t)63);
    if(a!=e) __asm__ volatile(
        /* 64 MACs per pass.  Loads run one step ahead, so no instruction waits on the one before it. */
        "1:\n\t"
        "ld %[t0],0(%[a])\n\t"  "ld %[t1],0(%[w])\n\t"
        "ld %[t2],8(%[a])\n\t"  "ld %[t3],8(%[w])\n\t"  XQ("%[t0]","%[t1]")
        "ld %[t0],16(%[a])\n\t" "ld %[t1],16(%[w])\n\t" XQ("%[t2]","%[t3]")
        "ld %[t2],24(%[a])\n\t" "ld %[t3],24(%[w])\n\t" XQ("%[t0]","%[t1]")
        "ld %[t0],32(%[a])\n\t" "ld %[t1],32(%[w])\n\t" XQ("%[t2]","%[t3]")
        "ld %[t2],40(%[a])\n\t" "ld %[t3],40(%[w])\n\t" XQ("%[t0]","%[t1]")
        "ld %[t0],48(%[a])\n\t" "ld %[t1],48(%[w])\n\t" XQ("%[t2]","%[t3]")
        "ld %[t2],56(%[a])\n\t" "ld %[t3],56(%[w])\n\t" XQ("%[t0]","%[t1]")
        "addi %[a],%[a],64\n\t"                         XQ("%[t2]","%[t3]")
        "addi %[w],%[w],64\n\t"
        "bne %[a],%[e],1b\n\t"
        : [acc]"+r"(acc),[a]"+r"(a),[w]"+r"(w),[t0]"=&r"(t0),[t1]"=&r"(t1),[t2]"=&r"(t2),[t3]"=&r"(t3)
        : [e]"r"(e) : "memory");
    e=a+(bytes&63);
    if(a!=e) __asm__ volatile(
        "1:\n\t"
        "ld %[t0],0(%[a])\n\t" "ld %[t1],0(%[w])\n\t" "addi %[a],%[a],8\n\t" "addi %[w],%[w],8\n\t"
        XQ("%[t0]","%[t1]") "bne %[a],%[e],1b\n\t"
        : [acc]"+r"(acc),[a]"+r"(a),[w]"+r"(w),[t0]"=&r"(t0),[t1]"=&r"(t1) : [e]"r"(e) : "memory");
#endif
    return (int32_t)acc;
#else
    for(size_t i=0;i<bytes;i+=8) acc0=xqmac8(acc0,xqmac8_load8(a+i),xqmac8_load8(w+i));
    return acc0;
#endif
#else
    const int8_t *e=a+bytes; int32_t acc=acc0;
    while(a!=e) {
        int32_t p0=a[0]*w[0],p1=a[1]*w[1],p2=a[2]*w[2],p3=a[3]*w[3];
        acc+=p0; acc+=p1; acc+=p2; acc+=p3; a+=4; w+=4;
    }
    return acc;
#endif
}
static int32_t sum_bytes(const int8_t *w,size_t bytes) {      /* bytes is a multiple of 8, w aligned */
    int32_t s=0;
#ifdef USE_XQMAC8
    for(size_t i=0;i<bytes;i+=8) s=xqmac8(s,UINT64_C(0x0101010101010101),xqmac8_load8(w+i));
#else
    for(size_t i=0;i<bytes;i+=4) { s+=w[i]; s+=w[i+1]; s+=w[i+2]; s+=w[i+3]; }
#endif
    return s;
}
typedef uint64_t __attribute__((may_alias)) u64a;
static inline void copy_bytes(int8_t *d,const int8_t *s,size_t n) {
    if((((uintptr_t)d|(uintptr_t)s|n)&7)==0) {
        u64a *q=(u64a *)(void *)d; const u64a *r=(const u64a *)(const void *)s; size_t k=n>>3;
        for(;k>=4;k-=4) { uint64_t a=r[0],b=r[1],c=r[2],e=r[3]; q[0]=a;q[1]=b;q[2]=c;q[3]=e; q+=4; r+=4; }
        for(;k;--k) *q++=*r++;
    } else for(size_t i=0;i<n;++i) d[i]=s[i];
}
static inline void fill_bytes(int8_t *d,int8_t v,size_t n) {
    if((((uintptr_t)d|n)&7)==0) {
        u64a *q=(u64a *)(void *)d; uint64_t x=(uint8_t)v*UINT64_C(0x0101010101010101);
        for(size_t k=n>>3;k;--k) *q++=x;
    } else for(size_t i=0;i<n;++i) d[i]=v;
}

/* ---------- operators ---------- */
static int8_t nn_window[(NN_BATCH_BYTES>NN_MAX_KERNEL?NN_BATCH_BYTES:NN_MAX_KERNEL)+8] __attribute__((aligned(64)));
static int8_t nn_wpack[NN_WPACK_BYTES] __attribute__((aligned(64)));
static int32_t nn_base[NN_MAX_CHANNELS];
static uint64_t nn_params[NN_MAX_CHANNELS];

static int conv(const Op *p) {
    const Tensor *x=&nn_tensors[p->in[0]], *wt=&nn_tensors[p->in[1]], *y=&nn_tensors[p->out];
    const int8_t *in=nn_tensor_input(p->in[0]), *w=nn_tensor_input(p->in[1]);
    const int32_t *bias=p->in[2]<0?NULL:(const int32_t *)(const void *)nn_tensor_input(p->in[2]);
    const int32_t *q=(const int32_t *)(const void *)(nn_model_blob+p->q_offset), *sh=q+p->q_count;
    int8_t *out=nn_tensor_output(p->out);
    const int ih=x->dims[1],iw=x->dims[2],ci=x->dims[3],oh=y->dims[1],ow=y->dims[2],co=y->dims[3];
    const int kh=wt->dims[1],kw=wt->dims[2],zp=x->zero_point,yzp=y->zero_point,lo=p->act_min,hi=p->act_max;
    const size_t klen=(size_t)kh*(size_t)kw*(size_t)ci, k8=(klen+7)&~(size_t)7, row=(size_t)kw*(size_t)ci;
    if(x->dims[0]!=1||k8>NN_MAX_KERNEL||co>NN_MAX_CHANNELS||p->dilation[0]!=1||p->dilation[1]!=1) return 10;

    /* Kernels must start on 8-byte boundaries: pad them with zero weights when their length is not a multiple of 8. */
    if(k8!=klen) {
        if((size_t)co*k8>sizeof nn_wpack) return 11;
        for(int oc=0;oc<co;++oc) {
            copy_bytes(nn_wpack+(size_t)oc*k8,w+(size_t)oc*klen,klen);
            fill_bytes(nn_wpack+(size_t)oc*k8+klen,0,k8-klen);
        }
        w=nn_wpack;
    }
    for(int oc=0;oc<co;++oc) {
        nn_base[oc]=(bias?bias[oc]:0)-(zp?zp*sum_bytes(w+(size_t)oc*k8,k8):0);
        nn_params[oc]=xrequant_pack_params(q[oc],sh[oc],yzp,lo,hi);
    }
    const int direct=kh==1&&kw==1&&k8==klen&&!(p->pad[0]|p->pad[1]|p->pad[2]|p->pad[3]);
    int batch=(int)(NN_BATCH_BYTES/k8);
    if(batch<1) batch=1;
    if(batch>NN_MAX_BATCH) batch=NN_MAX_BATCH;

    int oy=0,ox=0;
    while(oy<oh) {
        const int8_t *px[NN_MAX_BATCH]; int n=0;
        for(;n<batch&&oy<oh;++n) {
            const int y0=oy*p->stride[0]-p->pad[0], x0=ox*p->stride[1]-p->pad[2];
            if(direct) px[n]=in+((size_t)y0*(size_t)iw+(size_t)x0)*(size_t)ci;
            else {
                int8_t *d=nn_window+(size_t)n*k8;
                const int skip=x0<0?-x0:0, over=x0+kw>iw?x0+kw-iw:0;
                const size_t l=(size_t)skip*(size_t)ci, r=(size_t)over*(size_t)ci, mid=row-l-r;
                px[n]=d;
                for(int ky=0;ky<kh;++ky,d+=row) {
                    const int iy=y0+ky;
                    if(iy<0||iy>=ih) { fill_bytes(d,(int8_t)zp,row); continue; }
                    if(l) fill_bytes(d,(int8_t)zp,l);
                    copy_bytes(d+l,in+((size_t)iy*(size_t)iw+(size_t)(x0+skip))*(size_t)ci,mid);
                    if(r) fill_bytes(d+l+mid,(int8_t)zp,r);
                }
            }
            if(++ox==ow) { ox=0; ++oy; }
        }
        const int8_t *wo=w;
        for(int oc=0;oc<co;++oc,wo+=k8) {
            const int32_t base=nn_base[oc],m=q[oc],s=sh[oc]; const uint64_t packed=nn_params[oc];
            int8_t *o=out+oc;
            for(int j=0;j<n;++j,o+=co) *o=out_requant(dot(base,px[j],wo,k8),m,s,yzp,lo,hi,packed);
        }
        out+=(size_t)n*(size_t)co;
    }
    return 0;
}
static int fc(const Op *p) {
    const Tensor *x=&nn_tensors[p->in[0]], *wt=&nn_tensors[p->in[1]], *y=&nn_tensors[p->out];
    const int8_t *a=nn_tensor_input(p->in[0]), *b=nn_tensor_input(p->in[1]);
    const int32_t *bias=p->in[2]<0?NULL:(const int32_t *)(const void *)nn_tensor_input(p->in[2]);
    const int32_t *q=(const int32_t *)(const void *)(nn_model_blob+p->q_offset), *sh=q+p->q_count;
    const uint64_t *sig=p->fc_reference?(const uint64_t *)(const void *)(nn_model_blob+p->fc_scale_offset):NULL;
    const int32_t *exp=p->fc_reference?(const int32_t *)(const void *)(sig+p->q_count):NULL;
    int8_t *out=nn_tensor_output(p->out);
    const int co=wt->dims[0],ci=wt->dims[1];
    const uint32_t batches=y->count/(uint32_t)co;
    if(ci&7) return 12;
    for(uint32_t n=0;n<batches;++n,a+=ci) for(int oc=0;oc<co;++oc) {
        const int8_t *w=b+(size_t)oc*(size_t)ci;
        int32_t acc=(bias?bias[oc]:0)-(x->zero_point?x->zero_point*sum_bytes(w,(size_t)ci):0);
        acc=dot(acc,a,w,(size_t)ci);
        const int32_t scaled=p->fc_reference?nn_requantize_fc_reference(acc,sig[oc],exp[oc]):rq(acc,q[oc],sh[oc]);
        out[(size_t)n*(size_t)co+(size_t)oc]=clamp((int64_t)scaled+y->zero_point,p);
    }
    return 0;
}
static int add(const Op *p) {
    const Tensor *x=&nn_tensors[p->in[0]], *z=&nn_tensors[p->in[1]], *y=&nn_tensors[p->out];
    const uint8_t *a=(const uint8_t *)nn_tensor_input(p->in[0]), *b=(const uint8_t *)nn_tensor_input(p->in[1]);
    int8_t *out=nn_tensor_output(p->out);
    static int32_t la[256],lb[256];
    /* An INT8 input has 256 values, so its rescaling becomes a table lookup. */
    for(int i=0;i<256;++i) {
        la[i]=rq(((int32_t)(int8_t)i-x->zero_point)*(INT32_C(1)<<p->add[6]),p->add[0],p->add[1]);
        lb[i]=rq(((int32_t)(int8_t)i-z->zero_point)*(INT32_C(1)<<p->add[6]),p->add[2],p->add[3]);
    }
    const int32_t m=p->add[4],s=p->add[5],zp=y->zero_point,lo=p->act_min,hi=p->act_max;
    const uint64_t packed=xrequant_pack_params(m,s,zp,lo,hi);
    const uint8_t *e=a+y->count;
    while(a!=e) *out++=out_requant(la[*a++]+lb[*b++],m,s,zp,lo,hi,packed);
    return 0;
}
static int maxpool(const Op *p) {
    const Tensor *x=&nn_tensors[p->in[0]], *y=&nn_tensors[p->out];
    const int8_t *in=nn_tensor_input(p->in[0]); int8_t *out=nn_tensor_output(p->out);
    const int c=y->dims[3],iw=x->dims[2];
    for(int oy=0;oy<y->dims[1];++oy) for(int ox=0;ox<y->dims[2];++ox,out+=c) {
        const int8_t *base=in+((size_t)(oy*p->stride[0])*(size_t)iw+(size_t)(ox*p->stride[1]))*(size_t)c;
        copy_bytes(out,base,(size_t)c);
        for(int ky=0;ky<p->kernel[0];++ky) for(int kx=ky==0;kx<p->kernel[1];++kx) {
            const int8_t *s=base+((size_t)ky*(size_t)iw+(size_t)kx)*(size_t)c; int8_t *d=out,*e=out+c;
            while(d!=e) { int8_t v=*s++; if(v>*d) *d=v; ++d; }
        }
    }
    return 0;
}
static int pool(const Op *p) {
    if(p->kind==NN_MAXPOOL&&p->act_min==-128&&p->act_max==127&&!(p->pad[0]|p->pad[1]|p->pad[2]|p->pad[3])
       &&(nn_tensors[p->out].dims[1]-1)*p->stride[0]+p->kernel[0]<=nn_tensors[p->in[0]].dims[1]
       &&(nn_tensors[p->out].dims[2]-1)*p->stride[1]+p->kernel[1]<=nn_tensors[p->in[0]].dims[2]) return maxpool(p);
    const Tensor *x=&nn_tensors[p->in[0]], *y=&nn_tensors[p->out];
    const int8_t *a=nn_tensor_input(p->in[0]); int8_t *out=nn_tensor_output(p->out);
    for(int n=0;n<y->dims[0];++n) for(int oy=0;oy<y->dims[1];++oy)
    for(int ox=0;ox<y->dims[2];++ox) for(int c=0;c<y->dims[3];++c) {
        int32_t sum=0, maximum=-128, count=0;
        for(int ky=0;ky<p->kernel[0];++ky) {
            int iy=oy*p->stride[0]-p->pad[0]+ky;
            if(iy<0||iy>=x->dims[1]) continue;
            for(int kx=0;kx<p->kernel[1];++kx) {
                int ix=ox*p->stride[1]-p->pad[2]+kx;
                if(ix<0||ix>=x->dims[2]) continue;
                int32_t v=a[nhwc(x,n,iy,ix,c)];
                sum+=v; if(v>maximum) maximum=v; ++count;
            }
        }
        if(!count) return 20;
        /* Average excludes out-of-bounds elements; ties round away from zero. */
        int32_t v=p->kind==NN_MAXPOOL?maximum:(sum>0?(sum+count/2)/count:(sum-count/2)/count);
        out[nhwc(y,n,oy,ox,c)]=clamp(v,p);
    }
    return 0;
}
static int transpose(const Op *p) {
    const Tensor *x=&nn_tensors[p->in[0]], *y=&nn_tensors[p->out];
    const int8_t *a=nn_tensor_input(p->in[0]); int8_t *out=nn_tensor_output(p->out);
    if(x->rank==4&&x->dims[0]==1&&p->perm[0]==0&&p->perm[1]==2&&p->perm[2]==3&&p->perm[3]==1) { /* NCHW to NHWC */
        const size_t plane=(size_t)x->dims[2]*(size_t)x->dims[3]; const int c=x->dims[1];
        for(size_t i=0;i<plane;++i) { const int8_t *s=a+i; for(int j=0;j<c;++j,s+=plane) *out++=*s; }
        return 0;
    }
    uint32_t strides[4]={1,1,1,1};
    for(int j=(int)x->rank-2;j>=0;--j) strides[j]=strides[j+1]*(uint32_t)x->dims[j+1];
    for(uint32_t i=0;i<y->count;++i) {
        uint32_t remain=i, source=0;
        for(int j=(int)y->rank-1;j>=0;--j) {
            uint32_t coord=remain%(uint32_t)y->dims[j]; remain/=(uint32_t)y->dims[j];
            source+=coord*strides[p->perm[j]];
        }
        out[i]=a[source];
    }
    return 0;
}
static int pad(const Op *p) {
    const Tensor *x=&nn_tensors[p->in[0]], *y=&nn_tensors[p->out];
    const int8_t *a=nn_tensor_input(p->in[0]); int8_t *out=nn_tensor_output(p->out);
    if(x->rank==4&&x->dims[0]==1&&y->dims[0]==1&&x->dims[3]==y->dims[3]) {                     /* spatial padding only */
        const size_t c=(size_t)x->dims[3], row=(size_t)x->dims[2]*c, left=(size_t)p->pads[4]*c, yrow=(size_t)y->dims[2]*c;
        for(int oy=0;oy<y->dims[1];++oy,out+=yrow) {
            const int iy=oy-p->pads[2];
            if(iy<0||iy>=x->dims[1]) { fill_bytes(out,(int8_t)p->fill,yrow); continue; }
            fill_bytes(out,(int8_t)p->fill,left);
            copy_bytes(out+left,a+(size_t)iy*row,row);
            fill_bytes(out+left+row,(int8_t)p->fill,yrow-left-row);
        }
        return 0;
    }
    uint32_t strides[4]={1,1,1,1};
    for(int j=(int)x->rank-2;j>=0;--j) strides[j]=strides[j+1]*(uint32_t)x->dims[j+1];
    for(uint32_t i=0;i<y->count;++i) {
        uint32_t remain=i, source=0; int inside=1;
        for(int j=(int)y->rank-1;j>=0;--j) {
            int coord=(int)(remain%(uint32_t)y->dims[j])-p->pads[2*j];
            remain/=(uint32_t)y->dims[j];
            if(coord<0||coord>=x->dims[j]) inside=0;
            else source+=(uint32_t)coord*strides[j];
        }
        /* PAD's real zero is the quantized zero point, NOT necessarily integer 0. */
        out[i]=inside?a[source]:(int8_t)p->fill;
    }
    return 0;
}
__attribute__((noinline)) int nn_execute(const Op *p) {
    switch(p->kind) {
        case NN_CONV: return conv(p);
        case NN_FC: return fc(p);
        case NN_ADD: return add(p);
        case NN_AVGPOOL: case NN_MAXPOOL: return pool(p);
        case NN_TRANSPOSE: return transpose(p);
        case NN_PAD: case NN_PADV2: return pad(p);
        case NN_RESHAPE: case NN_RELU: case NN_RELU1: case NN_RELU6: {
            const int8_t *a=nn_tensor_input(p->in[0]); int8_t *out=nn_tensor_output(p->out);
            for(uint32_t i=0;i<nn_tensors[p->out].count;++i) out[i]=clamp(a[i],p);
            return 0;
        }
        default: return 99;
    }
}
const char *nn_kind_name(int32_t k) {
    switch(k) {
        case NN_CONV:return "CONV_2D"; case NN_FC:return "FULLY_CONNECTED";
        case NN_ADD:return "ADD"; case NN_AVGPOOL:return "AVERAGE_POOL_2D";
        case NN_MAXPOOL:return "MAX_POOL_2D"; case NN_TRANSPOSE:return "TRANSPOSE";
        case NN_PAD:return "PAD"; case NN_PADV2:return "PADV2";
        case NN_RESHAPE:return "RESHAPE"; case NN_RELU:return "RELU";
        case NN_RELU1:return "RELU_N1_TO_1"; case NN_RELU6:return "RELU6";
        default:return "UNSUPPORTED";
    }
}
