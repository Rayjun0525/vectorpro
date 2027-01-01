use std::io::{BufRead, Read, Write};
use std::path::PathBuf;
use vectorpro_run::{json::{obj, s, Json}, Executor, Reply, Res};

const USAGE: &str = "Runs functions stored in a vectorpro program file. It never learns or changes the file.

vectorpro-run --program FILE [--host-root DIR] --request FILE   one JSON request (- reads stdin)
vectorpro-run --program FILE [--host-root DIR] --serve          one JSON request per input line
vectorpro-run --program FILE --list                             stored functions and contract IDs

Requests: {\"action\":\"call_contract\",\"contract_id\":ID,\"arguments\":{...},\"width\":1..64}
          {\"action\":\"contracts\"|\"list\",\"name\":optional}
          {\"name\":NAME,\"operands\":[[...]],\"width\":W}
--host-root is required for file, process and network functions; paths stay inside it.";

enum Mode { Request(String), Serve, List }

fn error(message: String) -> Reply { Reply { body: obj([("status", s("error")), ("message", s(message))]), code: 1 } }

fn print(reply: &Reply) -> Res<()> {
    let text = reply.body.dump(false).unwrap_or_else(|e| format!(r#"{{"status":"error","message":"response: {e}"}}"#));
    let mut out = std::io::stdout().lock();
    writeln!(out, "{text}").and_then(|_| out.flush()).map_err(|e| e.to_string())
}

fn run(program: PathBuf, root: Option<PathBuf>, mode: Mode) -> Res<i32> {
    let executor = Executor::open(&program, root.as_deref())?;
    let answer = |text: Res<String>| match text.and_then(|t| Json::parse(&t)) { Ok(r) => executor.handle(&r), Err(e) => error(e) };
    let reply = match mode {
        Mode::List => executor.handle(&obj([("action", s("list"))])),
        Mode::Request(path) => {
            let mut text = String::new();
            if path == "-" { std::io::stdin().read_to_string(&mut text) } else { std::fs::File::open(&path).and_then(|mut f| f.read_to_string(&mut text)) }
                .map_err(|e| format!("request {path}: {e}"))?;
            answer(Ok(text))
        }
        Mode::Serve => {
            for line in std::io::stdin().lock().split(b'\n') {
                let line = line.map_err(|e| e.to_string())?;
                if line.iter().all(u8::is_ascii_whitespace) { continue; }
                print(&answer(String::from_utf8(line).map_err(|_| "request is not valid UTF-8".into())))?;
            }
            return Ok(0);
        }
    };
    print(&reply)?;
    Ok(reply.code)
}

fn main() {
    let (mut program, mut root, mut mode) = (None, None, None);
    let mut args = std::env::args_os().skip(1);
    let usage = |message: &str| -> ! { eprintln!("{message}\n\n{USAGE}"); std::process::exit(2) };
    while let Some(a) = args.next() {
        let mut value = || args.next().unwrap_or_else(|| usage("missing option value"));
        match a.to_str() {
            Some("--program") => program = Some(PathBuf::from(value())),
            Some("--host-root") => root = Some(PathBuf::from(value())),
            Some("--request") => mode = Some(Mode::Request(value().to_string_lossy().into_owned())),
            Some("--serve") => mode = Some(Mode::Serve),
            Some("--list") => mode = Some(Mode::List),
            Some("--help" | "-h") => { println!("{USAGE}"); return; }
            Some("--version") => { println!("vectorpro-run {}", env!("CARGO_PKG_VERSION")); return; }
            _ => usage(&format!("unknown option {a:?}")),
        }
    }
    let (Some(program), Some(mode)) = (program, mode) else { usage("--program and one of --request, --serve, --list are required") };
    // Nested programs and JSON recurse; both have explicit depth limits that fit this stack.
    let worker = std::thread::Builder::new().stack_size(64 << 20).spawn(move || run(program, root, mode)).expect("thread");
    let code = match worker.join() {
        Ok(Ok(code)) => code,
        Ok(Err(e)) => { let _ = print(&error(e)); 1 }
        Err(_) => 101,
    };
    std::process::exit(code);
}
