//! Learned programs do small versions of what an operating system does: wait for a device, answer
//! signals, let tasks take turns, lock memory, and keep something on a disk.
//!
//! Written by hand here: asking for a turn after each signal, and moving 256 words per disk sector.
#![no_std]
#![no_main]
extern crate alloc;
#[macro_use]
mod machine;

use alloc::{format, string::String, vec, vec::Vec};
use core::arch::asm;
use core::ptr::addr_of;
use machine::{exceptions, run, signal, Signal, CALLS};
use tensorpro::program::Module;

programs! { serial_put wait_key signals_on timer_start on_timer on_key next_turn lock_memory unlock_memory disk_read disk_write disk_get disk_put disk_finish reset }
extern "C" { static level2: u8; }

/// Sleeps until a device gives a signal.
fn sleep() { unsafe { asm!("sti", "hlt", "cli") } }

#[no_mangle]
extern "C" fn kernel() -> ! {
    exceptions();
    let p = Programs::load();
    let put = |b: u8| { run(&p.serial_put, &[b as i64]); };
    let say = |t: String| for b in t.bytes().chain(vec![b'\n']) { put(b); };

    // 1. A key number with 128 added means that the key was let go.
    say("1. Waiting: press a key".into());
    let before = unsafe { addr_of!(CALLS).read() };
    let key = run(&p.wait_key, &[]);
    say(format!("   key {key}, after asking more than 100 times: {}", unsafe { addr_of!(CALLS).read() } - before > 100));
    while run(&p.wait_key, &[]) < 128 {}

    run(&p.signals_on, &[]);
    run(&p.timer_start, &[]);
    say("2. Signals: press a key".into());
    let mut ticks = 0;
    let key = loop {
        sleep();
        if signal(Signal::Timer) { run(&p.on_timer, &[]); ticks += 1; }
        if signal(Signal::Key) { break run(&p.on_key, &[]); }
    };
    say(format!("   key {key} came as a signal; the timer gave signals meanwhile: {}", ticks > 0));

    say("3. Turns: three tasks, a new turn at every timer signal".into());
    let (mut now, mut turns) = (0, 0);
    " ".repeat(3).bytes().for_each(put);
    while turns < 12 {
        sleep();
        if signal(Signal::Key) { run(&p.on_key, &[]); }
        if !signal(Signal::Timer) { continue; }
        run(&p.on_timer, &[]);
        // Each task is serial_put with its own letter.
        put(b"ABC"[now as usize]);
        turns += 1;
        now = run(&p.next_turn, &[now, 3]);
    }
    put(b'\n');

    // Page 100 is the 2 MiB from address 200 Mi; nothing else uses it.
    let place = (100usize << 21) as *mut u8;
    let write = |v: u8| { unsafe { asm!("mov [rdi], al", in("rdi") place, in("al") v); } signal(Signal::Protected) };
    let table = addr_of!(level2) as i64;
    let answer = |refused| if refused { "CPU refuses it" } else { "works" };
    say(format!("4. Memory: writing {}", answer(write(7))));
    run(&p.lock_memory, &[table, 100]);
    say(format!("   after lock_memory: writing {}", answer(write(9))));
    run(&p.unlock_memory, &[table, 100]);
    say(format!("   after unlock_memory: still holds {}, writing {}", unsafe { place.read_volatile() }, answer(write(9))));

    run(&p.disk_read, &[5]);
    let mut sector: Vec<u8> = (0..256).flat_map(|_| (run(&p.disk_get, &[]) as u16).to_le_bytes()).collect();
    if sector[0] == 0 {
        let note = b"written before the restart";
        sector[..note.len()].copy_from_slice(note);
        run(&p.disk_write, &[5]);
        for w in sector.chunks(2) { run(&p.disk_put, &[u16::from_le_bytes([w[0], w[1]]) as i64]); }
        run(&p.disk_finish, &[]);
        say("5. Disk: was empty, a note was written".into());
    } else {
        let end = sector.iter().position(|b| *b == 0).unwrap_or(512);
        say(format!("5. Disk: holds \"{}\"", core::str::from_utf8(&sector[..end]).unwrap_or("?")));
    }
    run(&p.reset, &[]);
    loop { unsafe { asm!("hlt") } }
}
