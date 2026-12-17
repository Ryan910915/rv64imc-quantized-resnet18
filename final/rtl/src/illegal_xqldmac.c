int main(void){ __asm__ volatile(".globl probe\nprobe: .insn s 0x0b, 3, a1, 0(a2)" ::: "memory"); return 1; }
