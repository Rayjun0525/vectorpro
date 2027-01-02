//! Runs learned programs on a machine without an operating system.
//!
//! Written by hand: starting the CPU, memory for values, and one machine instruction for each of
//! the six hardware operations. Which ports, addresses, registers and values are used, in which
//! order, comes only from the .tp files. Everything printed here goes through serial_put.tp.
#![no_std]
#![no_main]
extern crate alloc;

use alloc::{format, string::String, sync::Arc, vec, vec::Vec};
use core::alloc::{GlobalAlloc, Layout};
use core::arch::{asm, global_asm};
use core::ptr::{addr_of, addr_of_mut, null_mut};
use tensorpro::{file, ops::Value, program::Module, world::World, Res};

global_asm!(include_str!("start.s"));
extern "C" { fn refused(); fn broken(); }

#[no_mangle]
static mut REFUSED: u8 = 0;

/// Free blocks by size, each a power of two.
struct Heap;
const HEAP: usize = 64 << 20;
static mut MEMORY: [u128; HEAP / 16] = [0; HEAP / 16];
static mut USED: usize = 0;
static mut FREE: [*mut u8; 32] = [null_mut(); 32];
fn class(l: Layout) -> usize { l.size().max(l.align()).max(16).next_power_of_two().trailing_zeros() as usize }
// There is one CPU and no interrupt uses memory, so nothing runs at the same time.
unsafe impl GlobalAlloc for Heap {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let c = class(l);
        if c >= 32 { return null_mut(); }
        let free = FREE[c];
        if !free.is_null() { FREE[c] = *(free as *mut *mut u8); return free; }
        let at = USED.next_multiple_of((1usize << c).min(4096));
        if l.align() > 16 || at + (1 << c) > HEAP { return null_mut(); }
        USED = at + (1 << c);
        (addr_of_mut!(MEMORY) as *mut u8).add(at)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) { let c = class(l); *(p as *mut *mut u8) = FREE[c]; FREE[c] = p; }
}
#[global_allocator]
static ALLOCATOR: Heap = Heap;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! { unsafe { broken() }; loop {} }

/// The six operations. Nothing here knows what they are used for.
struct Machine;
impl World for Machine {
    fn outside(&mut self, op: &str, args: &[&[u8]]) -> Res<Vec<u8>> {
        let n = |i: usize| core::str::from_utf8(args[i]).ok().and_then(|t| t.parse::<i64>().ok()).ok_or("expected a number");
        let port = |v: i64| u16::try_from(v).map_err(|_| "no such port");
        let byte = |v: i64| u8::try_from(v).map_err(|_| "a byte must be in 0..255");
        let place = |v: i64| if (0..1i64 << 32).contains(&v) { Ok(v as *mut u8) } else { Err("no such address") };
        let result: i64 = unsafe { match op {
            "port.read" => { let v: u8; asm!("in al, dx", in("dx") port(n(0)?)?, out("al") v); v as i64 }
            "port.write" => { asm!("out dx, al", in("dx") port(n(0)?)?, in("al") byte(n(1)?)?); 1 }
            "memory.read" => place(n(0)?)?.read_volatile() as i64,
            "memory.write" => { place(n(0)?)?.write_volatile(byte(n(1)?)?); 1 }
            "cpu.read" => { let v: i64; match args[0] {
                b"cr0" => asm!("mov {}, cr0", out(reg) v), b"cr2" => asm!("mov {}, cr2", out(reg) v),
                b"cr3" => asm!("mov {}, cr3", out(reg) v), b"cr4" => asm!("mov {}, cr4", out(reg) v),
                _ => return Err("no such register".into()) }; v }
            "cpu.write" => { let v = n(1)?; match args[0] {
                b"cr0" => asm!("mov cr0, {}", in(reg) v), b"cr3" => asm!("mov cr3, {}", in(reg) v), b"cr4" => asm!("mov cr4, {}", in(reg) v),
                _ => return Err("no such register".into()) }; 1 }
            _ => return Err("needs an operating system".into()),
        } };
        Ok(format!("{result}").into_bytes())
    }
    fn read(&mut self, _: &str) -> Res<Arc<Vec<u8>>> { Err("there are no files".into()) }
    fn write(&mut self, _: &str, _: &Arc<Vec<u8>>) -> Res<()> { Err("there are no files".into()) }
    fn exists(&mut self, _: &str) -> Res<bool> { Err("there are no files".into()) }
    fn directory(&mut self, _: &str) -> Res<bool> { Err("there are no files".into()) }
    fn remove(&mut self, _: &str) -> Res<()> { Err("there are no files".into()) }
    fn rename(&mut self, _: &str, _: &str) -> Res<()> { Err("there are no files".into()) }
    fn create(&mut self, _: &str) -> Res<()> { Err("there are no files".into()) }
    fn remove_directory(&mut self, _: &str) -> Res<()> { Err("there are no files".into()) }
    fn list(&mut self, _: &str) -> Res<Vec<String>> { Err("there are no files".into()) }
}

macro_rules! programs { ($($name:ident)*) => { struct Programs { $($name: Module),* } impl Programs { fn load() -> Programs { Programs { $($name: file::decode(include_bytes!(concat!("../lessons/", stringify!($name), ".tp"))).unwrap()),* } } } } }
programs! { multiply serial_put clock_read fpu_off fpu_on screen_put reset }

fn run(m: &Module, x: &[i64]) -> i64 {
    let x = x.iter().map(|v| Value::Int(*v)).collect();
    match m.run(m.functions.len() - 1, x, &mut Machine, &mut 1_000_000).unwrap() { Some(v) => v.int().unwrap(), None => 0 }
}

/// Uses the floating-point unit once. True if the CPU refused.
fn fpu_refused() -> bool {
    unsafe {
        addr_of_mut!(REFUSED).write_volatile(0);
        asm!("fnop");
        addr_of!(REFUSED).read_volatile() == 1
    }
}

fn exceptions() {
    static mut TABLE: [[u64; 2]; 32] = [[0; 2]; 32];
    unsafe {
        for i in 0..32 {
            let to = if i == 7 { refused as *const () as u64 } else { broken as *const () as u64 };
            TABLE[i] = [to & 0xFFFF | 8 << 16 | 0x8E00 << 32 | (to >> 16 & 0xFFFF) << 48, to >> 32];
        }
        let mut pointer = [0u8; 10];
        pointer[..2].copy_from_slice(&511u16.to_le_bytes());
        pointer[2..].copy_from_slice(&(addr_of!(TABLE) as u64).to_le_bytes());
        asm!("lidt [{}]", in(reg) &pointer);
    }
}

#[no_mangle]
extern "C" fn kernel() -> ! {
    exceptions();
    let p = Programs::load();
    let say = |t: String| for b in t.bytes().chain(vec![b'\n']) { run(&p.serial_put, &[b as i64]); };
    let state = |v| if v { "CPU refuses it" } else { "works" };
    say(format!("No operating system. 123456789 x 987654321 = {}", run(&p.multiply, &[123456789, 987654321])));
    // The clock chip writes decimal digits as hexadecimal ones.
    let clock = |what| run(&p.clock_read, &[what]);
    say(format!("Clock chip: 20{:02x}-{:02x}-{:02x} {:02x}:{:02x}", clock(9), clock(8), clock(7), clock(4), clock(2)));
    say(format!("Floating-point unit at first: {}", state(fpu_refused())));
    run(&p.fpu_off, &[]);
    say(format!("After fpu_off: {}", state(fpu_refused())));
    run(&p.fpu_on, &[]);
    say(format!("After fpu_on: {}", state(fpu_refused())));
    let text = " tensorpro: no OS here ";
    for (i, b) in text.bytes().enumerate() { run(&p.screen_put, &[0xB8000, 12 * 80 + 28 + i as i64, b as i64]); }
    let shown = text.bytes().enumerate().all(|(i, b)| unsafe { ((0xB8000 + 2 * (12 * 80 + 28 + i)) as *const u8).read_volatile() } == b);
    say(format!("Screen memory holds the text: {shown}"));
    // Two seconds on the clock chip, for whoever looks at the screen.
    for _ in 0..2 { let now = clock(0); while clock(0) == now {} }
    say("Resetting the CPU".into());
    run(&p.reset, &[]);
    for _ in 0..1_000_000 { unsafe { asm!("pause") } }
    say("The reset did not happen".into());
    loop { unsafe { asm!("hlt") } }
}
