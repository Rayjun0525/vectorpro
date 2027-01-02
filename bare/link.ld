ENTRY(start)
PHDRS { all PT_LOAD FLAGS(7); note PT_NOTE FLAGS(4); }
SECTIONS {
  . = 0x100000;
  .note : { KEEP(*(.note.pvh)) } :all :note
  .text : { *(.text .text.*) } :all
  .rodata : { *(.rodata .rodata.*) } :all
  .data : { *(.data .data.* .got .got.*) } :all
  .bss : { *(.bss .bss.* COMMON) } :all
  /DISCARD/ : { *(.eh_frame .eh_frame.* .comment) }
}
