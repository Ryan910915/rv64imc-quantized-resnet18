ENTRY(_start)
SECTIONS {
  . = 0x80000000;
  .text : { KEEP(*(.text.init)) *(.text .text.*) }
  .rodata : ALIGN(16) { *(.rodata .rodata.* .srodata .srodata.*) }
  .data : ALIGN(16) { *(.data .data.* .sdata .sdata.*) }
  .tohost : ALIGN(64) { KEEP(*(.tohost)) . = ALIGN(64); }
  .bss (NOLOAD) : ALIGN(16) { __bss_start = .; *(.bss .bss.* .sbss .sbss.*) *(COMMON) . = ALIGN(16); __bss_end = .; }
  . = ALIGN(16); . += 0x4000; __stack_top = .;
  /DISCARD/ : { *(.comment .note .note.* .eh_frame .eh_frame.* .riscv.attributes) }
}
