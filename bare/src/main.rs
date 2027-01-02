//! Learned programs control the CPU and devices directly.
//!
//! Which ports, addresses, registers and values are used, in which order, comes only from the .tp
//! files. Everything printed here goes through serial_put.tp.
#![no_std]
#![no_main]
extern crate alloc;
#[macro_use]
mod machine;

use alloc::{format, string::String, vec};
use core::arch::asm;
use machine::{exceptions, run, signal, Signal};
use tensorpro::program::Module;

programs! { multiply serial_put clock_read fpu_off fpu_on screen_put reset }

/// Uses the floating-point unit once. True if the CPU refused.
fn fpu_refused() -> bool {
    unsafe { asm!("fnop"); }
    signal(Signal::Refused)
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
