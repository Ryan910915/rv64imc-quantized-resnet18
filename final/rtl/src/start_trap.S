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
    addi sp, sp, -32
    sd t0, 0(sp)
    sd t1, 8(sp)
    csrr t0, mcause
    bltz t0, timer
    la t1, trap_cause         # exception: record it and skip the (4-byte) instruction
    sd t0, 0(t1)
    csrr t0, mepc
    addi t0, t0, 4
    csrw mepc, t0
    j 9f
timer:                        # machine timer interrupt: count it, program the next one
    la t1, timer_count
    ld t0, 0(t1)
    addi t0, t0, 1
    sd t0, 0(t1)
    andi t0, t0, 31
    addi t0, t0, 160          # 160..191 cycles ahead
    li t1, 0x200bff8
    ld t1, 0(t1)
    add t0, t0, t1
    li t1, 0x2004000
    sd t0, 0(t1)
9:  ld t0, 0(sp)
    ld t1, 8(sp)
    addi sp, sp, 32
    mret
    .globl timer_on, timer_off
timer_on:
    li t1, 0x200bff8
    ld t0, 0(t1)
    addi t0, t0, 100
    li t1, 0x2004000
    sd t0, 0(t1)
    li t0, 0x80
    csrs mie, t0
    csrsi mstatus, 8
    ret
timer_off:
    csrci mstatus, 8
    ret
    .section .bss
    .balign 8
    .globl trap_cause, timer_count
trap_cause: .skip 8
timer_count: .skip 8
    .section .tohost,"aw",@progbits
    .balign 64
    .globl tohost
tohost: .dword 0
