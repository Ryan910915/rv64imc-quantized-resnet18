    .section .text.init,"ax",@progbits
    .globl _start
_start:
    la sp, __stack_top
    la t0, trap_entry
    csrw mtvec, t0
    csrw mcountinhibit, zero
    li t0, 1
    csrw mhpmevent6, t0       # branch mispredictions
    csrw mhpmevent11, t0      # load-use stall cycles
    csrw mhpmevent14, t0      # D$ misses
    csrw mhpmevent15, t0      # D$ stall cycles
    csrw mhpmevent18, t0      # I$ stall cycles
    la t0, __bss_start
    la t1, __bss_end
1:  bgeu t0, t1, 2f
    sd zero, 0(t0)
    addi t0, t0, 8
    j 1b
2:  call main
    slli a0, a0, 1
    ori a0, a0, 1             # tohost: 1 = pass, (code<<1)|1 = fail
finish:
    la t0, tohost
    sd a0, 0(t0)
    .option push
    .option norvc
1:  j 1b
    .option pop
    .balign 4
trap_entry:
#ifdef EXPECT_ILLEGAL
    csrr a0, mcause           # pass only for an illegal instruction trap at the probe
    li t0, 2
    bne a0, t0, 1f
    csrr a0, mepc
    la t0, probe
    bne a0, t0, 1f
    li a0, 1
    j finish
1:
#endif
    csrr a0, mcause
    slli a0, a0, 1
    ori a0, a0, 0x201         # trap: never reported as a pass
    j finish
    .section .tohost,"aw",@progbits
    .balign 64
    .globl tohost
tohost: .dword 0
    .balign 64
    .globl fromhost
fromhost: .dword 0
