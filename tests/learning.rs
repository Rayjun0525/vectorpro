//! Learns every stored problem, then judges the saved programs on unseen cases, in memory and on real files.
mod common;
use common::{learned, native, problems};
use std::sync::Mutex;
use tensorpro::{lesson::Lesson, program::Module};

/// Learns all problems and returns those without a program, with the reason. A wrong program fails the test.
fn solve(text: &str) -> Vec<(String, String)> {
    let all = problems(text);
    let (next, missing) = (Mutex::new(all.iter()), Mutex::new(vec![]));
    std::thread::scope(|s| for _ in 0..4 {
        std::thread::Builder::new().stack_size(64 << 20).spawn_scoped(s, || loop {
            let Some(p) = next.lock().unwrap().next() else { return };
            match learned(&p.lesson, &Module::default(), 20) {
                Err(e) => missing.lock().unwrap().push((p.lesson.name.clone(), e)),
                Ok(m) => for (i, c) in p.unseen.iter().enumerate() {
                    assert_eq!(c.verdict(&m, 1_000_000), Ok(()), "{} case {i}\n{}", p.lesson.name, m.show(m.functions.len() - 1));
                    if c.observed.is_empty() { assert!(native(&m, c), "{} case {i} differs on real files", p.lesson.name); }
                },
            }
        }).unwrap();
    });
    let mut missing = missing.into_inner().unwrap();
    missing.sort();
    missing
}

#[test]
fn file_tasks() {
    // These four need a file to exist before its final contents can be known.
    let missing = solve(include_str!("problems/files.json"));
    assert_eq!(missing.iter().map(|m| &m.0[..]).collect::<Vec<_>>(), ["hard_34", "hard_36", "test_171", "test_197"]);
}

#[test]
fn file_tasks_never_used_while_building_the_learner() {
    let missing = solve(include_str!("problems/fresh.json"));
    assert!(missing.len() <= 3, "{missing:?}");
}

#[test]
fn conditional_tasks() { assert!(solve(include_str!("problems/conditions.json")).is_empty()); }

#[test]
fn numbers_lists_text_and_processes() {
    // The examples of these leave more than one answer open, so learning asks instead of guessing.
    let missing = solve(include_str!("problems/more.json"));
    assert!(missing.len() <= 6, "{missing:?}");
    for (name, e) in missing { assert!(e.contains("fit more than one calculation; add an example with x0 = "), "{name}: {e}"); }
}

fn refuse(lesson: &str) -> String { learned(&Lesson::parse(lesson).unwrap(), &Module::default(), 5).unwrap_err() }

#[test]
fn contradictions_and_noise_teach_nothing() {
    // Equal situations with different results.
    let e = refuse(r#"{"name":"n","inputs":{"a":"path","v":"int"},"examples":[
        {"inputs":{"a":"p","v":1},"before":{"p":"x"},"after":{}},{"inputs":{"a":"q","v":1},"before":{"q":"y"},"after":{"q":"y"}},
        {"inputs":{"a":"r","v":1},"before":{"r":"z"},"after":{}}],"checks":[{"inputs":{"a":"s","v":1},"before":{"s":"x"},"after":{"s":"x"}}]}"#);
    assert!(e.contains("no program"), "{e}");
    // Contents that come from nowhere.
    let e = refuse(r#"{"name":"n","inputs":{"a":"path"},"examples":[{"inputs":{"a":"p"},"after":{"p":"kdjw"}},{"inputs":{"a":"q"},"after":{"q":"zmvb"}}],
        "checks":[{"inputs":{"a":"r"},"after":{"r":"ppqa"}}]}"#);
    assert!(e.contains("no program"), "{e}");
}

#[test]
fn a_failed_check_becomes_an_example_and_one_must_remain() {
    // Both examples also fit "always write"; the checks show the condition.
    let case = |flag: i32, name: &str| format!(r#"{{"inputs":{{"a":"{name}","v":{flag}}},"after":{}}}"#, if flag == 0 { "{}".into() } else { format!(r#"{{"{name}":"on"}}"#) });
    let lesson = |checks: &[String]| format!(r#"{{"name":"n","inputs":{{"a":"path","v":"int"}},"examples":[{},{}],"checks":[{}]}}"#, case(1, "p"), case(2, "q"), checks.join(","));
    let l = Lesson::parse(&lesson(&[case(0, "r"), case(3, "s"), case(0, "t")])).unwrap();
    let m = learned(&l, &Module::default(), 5).unwrap();
    assert_eq!((m.main().examples, m.main().checks), (3, 2));
    assert!(refuse(&lesson(&[case(0, "r")])).contains("add more cases"));
}

#[test]
fn trying_again_until_it_succeeds() {
    let case = |name: &str, tries: usize| {
        let call = |n: usize| format!(r#"{{"op":"process.run","args":["{name}",""],"result":{{"stdout":"{name}{n}","code":{}}}}}"#, if n + 1 == tries { 0 } else { n + 1 });
        format!(r#"{{"inputs":{{"request":"{name}"}},"after":{{"out":"{name}{}"}},"calls":[{}]}}"#, tries - 1, (0..tries).map(call).collect::<Vec<_>>().join(","))
    };
    let l = Lesson::parse(&format!(r#"{{"name":"retry","inputs":{{"request":"bytes"}},"examples":[{},{},{}],"checks":[{},{}]}}"#, case("a", 1), case("bc", 3), case("d", 2), case("ef", 6), case("g", 1))).unwrap();
    let m = learned(&l, &Module::default(), 5).unwrap();
    assert!(l.checks.iter().all(|c| c.verdict(&m, 1000) == Ok(())));
}

#[test]
fn a_learned_function_that_changes_files_is_used_by_another() {
    let names = ["ab", "cdef", "ghi", "jk", "lmnop"];
    let bak = |n: &str| format!(r#"{{"inputs":{{"f":"{n}"}},"before":{{"{n}":"{n}{n}"}},"after":{{"{n}":"{n}{n}","{n}.bak":"{n}{n}"}}}}"#);
    let both = |a: &str, b: &str| format!(r#"{{"inputs":{{"a":"{a}","b":"{b}"}},"before":{{"{a}":"1{a}","{b}":"2{b}"}},"after":{{"{a}":"1{a}","{b}":"2{b}","{a}.bak":"1{a}","{b}.bak":"2{b}"}}}}"#);
    let l = Lesson::parse(&format!(r#"{{"name":"backup","inputs":{{"f":"path"}},"examples":[{},{}],"checks":[{}]}}"#, bak(names[0]), bak(names[1]), bak(names[2]))).unwrap();
    let library = learned(&l, &Module::default(), 5).unwrap();
    let l = Lesson::parse(&format!(r#"{{"name":"two","inputs":{{"a":"path","b":"path"}},"examples":[{},{}],"checks":[{}]}}"#, both(names[0], names[1]), both(names[2], names[3]), both(names[4], names[0]))).unwrap();
    let m = learned(&l, &library, 5).unwrap();
    assert_eq!(m.functions.len(), 2, "{}", m.show(m.functions.len() - 1));
    assert!(l.checks.iter().all(|c| native(&m, c)));
}
