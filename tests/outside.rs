//! Real processes and a real HTTP server.
#![cfg(unix)]
mod common;
use std::io::{Read, Write};
use std::time::{Duration, Instant};
use tensorpro::{json::{hex, obj, s, Json}, native::Native, ops::{self, Value}, program::Module};

fn call(op: &str, x: Vec<Value>, w: &mut Native) -> Result<Value, String> { ops::call(ops::find(op).unwrap(), x, w) }
fn request(argv: &[&str], timeout: Json) -> Json { obj([("argv", Json::Arr(argv.iter().map(|a| s(*a)).collect())), ("timeout", timeout)]) }
fn bytes(j: &Json) -> Value { Value::bytes(j.dump(false).unwrap()) }

#[test]
fn processes_keep_streams_and_codes_and_end_in_time() {
    let d = tempfile::tempdir().unwrap();
    let w = &mut Native::new(Some(d.path())).unwrap();
    let run = |argv: &[&str], input: &str, w: &mut Native| call("process.run", vec![bytes(&request(argv, Json::Int(5))), Value::bytes(input)], w);
    let r = run(&["sh", "-c", "cat; echo err >&2; exit 3"], "안녕", w).unwrap();
    assert_eq!(call("process.stdout", vec![r.clone()], w), Ok(Value::bytes("안녕")));
    assert_eq!(call("process.stderr", vec![r.clone()], w), Ok(Value::bytes("err\n")));
    assert_eq!(call("process.code", vec![r], w), Ok(Value::Int(3)));
    let r = run(&["sh", "-c", "kill -9 $$"], "", w).unwrap();
    assert_eq!(call("process.code", vec![r], w), Ok(Value::Int(137)));
    // Arguments are never a shell command, and unread input does not block.
    let r = run(&["echo", "$(id); *"], &"x".repeat(1 << 20), w).unwrap();
    assert_eq!(call("process.stdout", vec![r], w), Ok(Value::bytes("$(id); *\n")));
    let begin = Instant::now();
    let slow = bytes(&request(&["sh", "-c", "sleep 20 & sleep 20"], Json::Float(0.3)));
    assert!(call("process.run", vec![slow, Value::bytes("")], w).unwrap_err().contains("timeout"));
    assert!(begin.elapsed() < Duration::from_secs(5));
    let stages = obj([("stages", Json::Arr(vec![request(&["cat"], Json::Int(5)), request(&["tr", "a-z", "A-Z"], Json::Int(5))]))]);
    let r = call("process.pipeline", vec![bytes(&stages), Value::bytes("loud")], w).unwrap();
    assert_eq!(call("process.stdout", vec![r], w), Ok(Value::bytes("LOUD")));
    assert!(call("process.run", vec![bytes(&request(&["true"], Json::Int(5))), Value::bytes("")], &mut Native::new(None).unwrap()).unwrap_err().contains("--root"));
}

/// Answers every request with its path as the body; paths with "missing" get a 404.
fn server() -> String {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let at = format!("http://{}", l.local_addr().unwrap());
    std::thread::spawn(move || for c in l.incoming() {
        let mut c = c.unwrap();
        let (mut seen, mut buffer) = (vec![], [0; 4096]);
        while !seen.windows(4).any(|w| w == b"\r\n\r\n") { let n = c.read(&mut buffer).unwrap(); if n == 0 { break; } seen.extend(&buffer[..n]); }
        let line = String::from_utf8_lossy(&seen).into_owned();
        let path = line.split(' ').nth(1).unwrap_or("");
        let status = if path.contains("missing") { "404 Not Found" } else { "200 OK" };
        let _ = write!(c, "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{path}", path.len());
    });
    at
}

#[test]
fn a_program_learned_from_recorded_calls_works_on_real_ones() {
    let more = common::problems(include_str!("problems/more.json"));
    let teach = |name: &str| common::learned(&more.iter().find(|p| p.lesson.name == name).unwrap().lesson, &Module::default(), 20).unwrap();
    let d = tempfile::tempdir().unwrap();
    let w = &mut Native::new(Some(d.path())).unwrap();
    let run = |m: &Module, x: Vec<Value>, w: &mut Native| m.run(m.functions.len() - 1, x, w, &mut 1000);
    let m = teach("capture_if_ok");
    for (script, out) in [("cat; exit 0", "good"), ("cat; exit 1", "bad")] {
        run(&m, vec![bytes(&request(&["sh", "-c", script], Json::Int(5))), Value::bytes("data"), Value::bytes(out)], w).unwrap();
    }
    assert_eq!(std::fs::read(d.path().join("good")).unwrap(), b"data");
    assert!(!d.path().join("bad").exists());
    let (m, at) = (teach("download_or_log"), server());
    for path in ["/page", "/missing"] { run(&m, vec![bytes(&obj([("url", s(format!("{at}{path}")))])), Value::bytes("page")], w).unwrap(); }
    assert_eq!(std::fs::read(d.path().join("page")).unwrap(), b"/page", "{}", hex(b""));
    assert_eq!(std::fs::read(d.path().join("error.log")).unwrap(), b"/missing");
}
