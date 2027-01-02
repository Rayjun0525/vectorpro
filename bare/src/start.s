# The machine starts here in 32-bit mode. This only switches the CPU to 64-bit mode.
.section .note.pvh, "a"
.long 4, 4, 18
.asciz "Xen"
.long start

.section .text
.code32
.global start
start:
    cli
    mov esp, offset stack_end
    # Map the first 4 GiB onto itself with 2 MiB pages.
    mov eax, offset level3
    or eax, 3
    mov [level4], eax
    mov eax, offset level2
    or eax, 3
    mov edi, offset level3
    mov ecx, 4
1:  mov [edi], eax
    add eax, 4096
    add edi, 8
    loop 1b
    mov eax, 0x83
    mov edi, offset level2
    mov ecx, 2048
2:  mov [edi], eax
    add eax, 0x200000
    add edi, 8
    loop 2b
    mov eax, offset level4
    mov cr3, eax
    mov eax, 0x20
    mov cr4, eax
    mov ecx, 0xC0000080
    rdmsr
    or eax, 0x100
    wrmsr
    mov eax, 0x80000011
    mov cr0, eax
    lgdt [gdt_pointer]
    push 8
    mov eax, offset long
    push eax
    retf
.code64
long:
    mov ax, 16
    mov ds, ax
    mov es, ax
    mov ss, ax
    mov rsp, offset stack_end
    call kernel
3:  hlt
    jmp 3b

# Exception 7: the CPU refused an instruction for the unit that fpu_off closed.
# It is noted, and the two bytes of that instruction are skipped.
.global refused
refused:
    mov byte ptr [REFUSED], 1
    add qword ptr [rsp], 2
    iretq

# Exception 14: the access was not allowed by the page table. Its two-byte instruction is skipped too.
.global protected
protected:
    mov byte ptr [PROTECTED], 1
    add rsp, 8
    add qword ptr [rsp], 2
    iretq

# Signals from devices are only noted here; learned programs answer them.
.global timer
timer:
    mov byte ptr [TIMER], 1
    iretq
.global key
key:
    mov byte ptr [KEY], 1
    iretq

.global broken
broken:
    mov al, 33
    out 0xE9, al
    cli
4:  hlt
    jmp 4b

.section .rodata
.align 8
gdt: .quad 0, 0x00AF9A000000FFFF, 0x00CF92000000FFFF
gdt_pointer: .short 23
    .long gdt

.section .bss
.align 4096
level4: .skip 4096
level3: .skip 4096
.global level2
level2: .skip 16384
stack: .skip 1048576
stack_end:
