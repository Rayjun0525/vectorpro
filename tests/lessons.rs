//! The lessons in lessons/, including functions that are learned from other learned functions.
mod common;
use common::learned;
use tensorpro::{file, lesson::Lesson, ops::Value, program::{Module, MAX_STEPS}, world::Memory};

fn learn(name: &str, uses: &[&Module]) -> Module {
    let text = std::fs::read_to_string(format!("{}/lessons/{name}.json", env!("CARGO_MANIFEST_DIR"))).unwrap();
    let mut library = Module::default();
    for m in uses { file::link(&mut library, m, m.functions.len() - 1); }
    learned(&Lesson::parse(&text).unwrap(), &library, 240).unwrap_or_else(|e| panic!("{name}: {e}"))
}
fn run(m: &Module, x: &[i64]) -> i64 {
    let x = x.iter().map(|v| Value::Int(*v)).collect();
    m.run(m.functions.len() - 1, x, &mut Memory::new(Default::default(), vec![]), &mut MAX_STEPS.clone()).unwrap().unwrap().int().unwrap()
}

#[test]
fn multiplication_from_four_small_functions() {
    let m = learn("multiply", &[&learn("add", &[]), &learn("double", &[]), &learn("half", &[]), &learn("odd", &[])]);
    for (a, b) in [(123456789, 987654321), (-5, 7), (-300, -400), (0, 9), (i32::MAX as i64, i32::MAX as i64)] { assert_eq!(run(&m, &[a, b]), a * b, "{a} * {b}"); }
}

#[test]
fn greatest_common_divisor_from_remainder_from_subtraction() {
    let remainder = learn("remainder", &[&learn("subtract", &[]), &learn("less", &[])]);
    assert_eq!(run(&remainder, &[1_000_000, 7]), 1);
    let m = learn("gcd", &[&remainder]);
    for (a, b, d) in [(1071, 462, 21), (100_000, 75_000, 25_000), (17, 13, 1)] { assert_eq!(run(&m, &[a, b]), d); }
    // A file carries everything it needs.
    assert_eq!(m.functions.iter().map(|f| &f.name[..]).collect::<Vec<_>>(), ["less", "subtract", "remainder", "gcd"]);
}

#[test]
fn hardware_lessons() {
    let set = learn("../bare/lessons/set_bit_3", &[]);
    assert_eq!(run(&set, &[0x8000_0011]), 0x8000_0019);
    learn("../bare/lessons/fpu_off", &[&set]);
    learn("../bare/lessons/fpu_on", &[&learn("../bare/lessons/clear_bit_3", &[])]);
    learn("../bare/lessons/screen_put", &[&learn("add", &[]), &learn("double", &[])]);
    for n in ["serial_put", "clock_read", "reset"] { learn(&format!("../bare/lessons/{n}"), &[]); }
}

#[test]
fn file_lessons() { for n in ["backup", "move_missing", "add_memo", "list_files"] { learn(n, &[]); } }
