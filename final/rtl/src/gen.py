import random,sys
seed,expf,out=int(sys.argv[1]),sys.argv[2],sys.argv[3]
r=random.Random(seed); NB,NI=110,90
D=['x5','x6','x7','x10','x11','x12','x13','x14','x15','x16','x17','x28','x29','x30','x31']   # data registers
PR=['x18','x19','x20','x21','x22','x23']          # valid xrequant parameters, read-only
o=[];lab=[0]
def param():
    mult=r.choice([r.getrandbits(32),0x40000000+r.getrandbits(30),0x7fffffff,0x40000000,0x80000000,0]) 
    sh=r.choice([0,0]+list(range(-31,1))); zp=r.randrange(-128,128); lo=r.randrange(-128,20); hi=r.randrange(lo,128)
    return (mult&0xffffffff)|(sh&255)<<32|(zp&255)<<40|(lo&255)<<48|(hi&255)<<56
def xq(d,a,b):o.append(f'.insn r 0x0b,0,0,{d},{a},{b}')
def xr(d,a,b):o.append(f'.insn r 0x0b,1,0,{d},{a},{b}')
recent=[]
def xld(b,off,p):o.append(f'.insn s 0x0b, 3, {b}, {off}({p})')
def xacc(d,a):o.append(f'.insn r 0x0b,2,0,{d},{a},x0')
def src():   # favour recently written registers so that forwarding and stalls are exercised
    return r.choice(recent[-3:]) if recent and r.random()<.6 else r.choice(D)
def dst():
    d=r.choice(recent[-2:]) if recent and r.random()<.35 else r.choice(D); recent.append(d); return d
def one():
    k=r.random()
    if r.random()<.25:          # fused load + MAC and its accumulator
        j=r.random(); p=r.choice(['x8','x9'])
        if j<.6: xld(src(),8*r.randrange(-64,250),p)
        elif j<.7:
            t=dst(); o.append(f'ld {t},{8*r.randrange(250)}({p})')
            for _ in range(r.randrange(3)): o.append('nop')
            xld(t,8*r.randrange(250),p)
        elif j<.75: t=src(); o.append(f'sd {t},{8*r.randrange(250)}({p})'); xld(src(),8*r.randrange(250),p)
        elif j<.95: a=src(); xacc(dst(),a)
        else: a=src(); xacc('x0',a)
        return
    if k<.34:
        a,b=src(),src(); d='x0' if r.random()<.03 else dst(); xq(d,a,b)
    elif k<.44: a=src(); xr(dst(),a,r.choice(PR))
    elif k<.48:
        a=src(); t=dst(); o.append(f'ld {t},{8*r.randrange(64)}(x26)')
        for _ in range(r.randrange(3)): o.append('nop')
        xr(dst(),a,t)
    elif k<.62:
        op=r.choice(['ld','ld','ld','lw','lb','lhu']); al={'ld':8,'lw':4,'lb':1,'lhu':2}[op]; o.append(f'{op} {dst()},{r.randrange(0,2040//al)*al}({r.choice(["x8","x9"])})')
    elif k<.70: op,al=r.choice([('sd',8),('sd',8),('sw',4),('sb',1)]); o.append(f'{op} {src()},{r.randrange(0,2040//al)*al}({r.choice(["x8","x9"])})')
    elif k<.84:
        a,b=src(),src(); o.append(f'{r.choice(["add","sub","xor","and","or","mul","mulh","addw","sll","sra","sltu","mulw"])} {dst()},{a},{b}')
    elif k<.90: a=src(); o.append(f'addi {dst()},{a},{r.randrange(-2048,2048)}')
    elif k<.91: a,b=src(),src(); o.append(f'{r.choice(["div","remu","divw"])} {dst()},{a},{b}')
    elif k<.94: x=r.choice(['x8','x9']); o.append(f'li x24,{8*r.randrange(0,3800)}'); o.append(f'add {x},x25,x24')
    else:
        lab[0]+=1; L=f'L{lab[0]}'; a,b=src(),src()
        o.append(f'{r.choice(["beq","bne","blt","bgeu"])} {a},{r.choice([a,b,b])},{L}')
        for _ in range(r.randrange(1,4)): one_simple()
        o.append(L+':')
def one_simple():
    k=r.random(); a,b=src(),src()
    if r.random()<.35: (xld(a,8*r.randrange(250),'x8') if r.random()<.6 else xacc(dst(),a)); return
    if k<.5: xq(dst(),a,b)
    elif k<.7: xr(dst(),a,r.choice(PR))
    elif k<.85: o.append(f'ld {dst()},{8*r.randrange(250)}(x8)')
    else: o.append(f'add {dst()},{a},{b}')
o+=['.text','.globl body','body:','addi sp,sp,-16','sd ra,0(sp)']
for blk in range(NB):
    for _ in range(NI): one()
    xacc(D[blk%len(D)],D[(blk+3)%len(D)])
    for i,d in enumerate(D): o.append(f'sd {d},{8*i}(x27)')
    o.append(f'addi x27,x27,{8*len(D)}')
o+=['ld ra,0(sp)','addi sp,sp,16','ret']
pre=['.section .text','.globl run','run:','addi sp,sp,-128']
sv=['ra','x8','x9']+[f'x{i}' for i in range(18,28)]
pre+=[f'sd {x},{8*i}(sp)' for i,x in enumerate(sv)]
pre+=['mv x27,a0','la x25,mem+512','mv x8,x25','addi x9,x25,1024','la x26,params']
pre+=[f'li {p},{param()}' for p in PR]
pre+=[f'li {d},{r.getrandbits(64) if r.random()<.6 else r.randrange(-100000,100000)}' for d in D]
pre+=['call body','call body']     # second pass: warm caches and branch predictor
pre+=[f'ld {x},{8*i}(sp)' for i,x in enumerate(sv)]+['addi sp,sp,128','ret']
data=['.data','.balign 64','.globl mem','mem:']+[f'.dword {r.getrandbits(64)}' for _ in range(4096+512)]+['.section .rodata','.balign 8','params:']+[f'.dword {param()}' for _ in range(64)]
nsig=2*NB*len(D)
if expf=='-': exp=[0]*nsig
else:
    import struct; exp=struct.unpack(f'<{nsig}Q',open(expf,'rb').read())
data+=['.globl expected','.balign 8','expected:']+[f'.dword {v}' for v in exp]
open(out,'w').write('\n'.join(pre+o+data)+'\n'); print(nsig)
