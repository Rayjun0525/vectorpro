mod mcp;

use std::path::{Path, PathBuf};
use std::time::Duration;
use tensorpro::{file, json::{hex, obj, s, utf8, Json}, learn::{self, Learned}, lesson::{value, Lesson}, native::Native, ops::{Type, Value, OPS}, program::{Callee, Module, MAX_STEPS}, Res};

const USAGE: &str = "tp learns programs from examples and runs them. A .tp file holds only 1, 0 and -1 plus names.

  tp learn LESSON.json [-o FILE.tp] [--use FILE.tp]... [--seconds N]
      Find a program that explains every example, and passes checks it did not learn from.
      --use makes another learned function available to it.
  tp run FILE.tp [--root DIRECTORY] [name=value]... [--json]
      name=@FILE takes the value from a file. Paths are relative to the root and stay inside it.
      Programs that touch files, processes or the network need --root.
  tp check FILE.tp LESSON.json    Test a program on every case of a lesson, in memory.
  tp show FILE.tp [--json]        What it does, its inputs, and its steps.
  tp operations                   The provided operations.
  tp mcp LIBRARY [--root DIRECTORY] [--outside]
      Serve the programs of the directory LIBRARY to an LLM as MCP tools, over standard input and output.
      Programs can change files under --root. Only with --outside can they start processes or use the network.

A lesson:
  {\"name\": \"backup\", \"description\": \"copy a file next to itself\", \"inputs\": {\"file\": \"path\"},
   \"examples\": [{\"inputs\": {\"file\": \"a\"}, \"before\": {\"a\": \"x\"}, \"after\": {\"a\": \"x\", \"a.bak\": \"x\"}}, ...],
   \"checks\": [...]}
  Types: int, path, bytes, list. \"output\" names a result type; cases then have \"output\" too.
  \"uses\": [\"add\"] lets it call add.tp, which lies next to the lesson.
  before/after list every file; \"dir/\": null is a directory. Binary data is {\"hex\": \"00ff\"}.
  \"calls\" in a case records process, network and system calls: {\"op\", \"args\", \"result\", \"after\"}.";

/// Exit codes: 1 for a failure, 2 for wrong usage.
enum Stop { Failed(String), Usage(String) }
impl From<String> for Stop { fn from(e: String) -> Stop { Stop::Failed(e) } }
fn usage<T>(e: impl Into<String>) -> Result<T, Stop> { Err(Stop::Usage(e.into())) }

fn read(path: &str) -> Res<Vec<u8>> {
    if path != "-" { return std::fs::read(path).map_err(|e| format!("{path}: {e}")); }
    let mut data = vec![];
    std::io::Read::read_to_end(&mut std::io::stdin(), &mut data).map_err(|e| e.to_string())?;
    Ok(data)
}
fn lesson(path: &str) -> Res<Lesson> { Lesson::parse(utf8(&read(path)?)?).map_err(|e| format!("{path}: {e}")) }

fn print(data: &[u8]) -> Res<()> {
    let mut out = std::io::stdout().lock();
    std::io::Write::write_all(&mut out, data).and_then(|_| std::io::Write::flush(&mut out)).map_err(|e| e.to_string())
}

/// Text as it is, other bytes as {"hex": ...}, lists as lists.
fn json(v: &Value, t: Type) -> Json {
    let text = |b: &[u8]| utf8(b).map_or_else(|_| obj([("hex", s(hex(b)))]), s);
    match v {
        Value::Int(v) => Json::Int(*v as i128),
        Value::Bytes(b) => match (t, tensorpro::ops::items(b)) { (Type::List, Ok(l)) => Json::Arr(l.into_iter().map(text).collect()), _ => text(b) },
    }
}

fn summary(l: &Learned) -> String {
    let f = l.module.main();
    let mut text = format!("learned {} from {} examples; it passed {} unused checks.\n", f.name, f.examples, f.checks);
    if l.absorbed > 0 { text += &format!("{} of the examples were checks that an earlier attempt failed.\n", l.absorbed); }
    if let Some(x) = &l.gap {
        let x = f.inputs.iter().zip(x).map(|((n, _), v)| format!("{n} = {v}")).collect::<Vec<_>>().join(", ");
        text += &format!("It refuses inputs its examples do not cover, such as {x}. Add that example if it should work.\n");
    }
    text
}

fn steps(m: &Module) -> String { (0..m.functions.len()).rev().map(|f| m.show(f)).collect::<Vec<_>>().join("\n") }

fn about(m: &Module) -> Json {
    let f = m.main();
    obj([("name", s(&f.name)), ("description", s(&f.description)),
        ("inputs", Json::Obj(f.inputs.iter().map(|(n, t)| (n.clone().into_bytes(), s(t.name()))).collect())),
        ("output", f.output.map_or(Json::Null, |t| s(t.name()))),
        ("touches", s(format!("{:?}", m.touch(Callee::Function(m.functions.len() - 1))).to_lowercase())),
        ("examples", Json::Int(f.examples as i128)), ("checks", Json::Int(f.checks as i128))])
}

/// Adds the program of a file to those a lesson may call.
fn add(library: &mut Module, path: &Path) -> Res<()> {
    let m = file::load(path)?;
    file::link(library, &m, m.functions.len() - 1);
    Ok(())
}

fn learn_command(mut args: Vec<String>) -> Result<(), Stop> {
    let (mut out, mut library, mut seconds, mut source) = (None, Module::default(), 60.0, None);
    args.reverse();
    while let Some(a) = args.pop() {
        let mut next = || args.pop().ok_or(Stop::Usage(format!("{a} needs a value")));
        match &a[..] {
            "-o" => out = Some(PathBuf::from(next()?)),
            "--use" => add(&mut library, Path::new(&next()?))?,
            "--seconds" => seconds = next()?.parse::<f64>().ok().filter(|v| (0.0..=86400.0).contains(v)).ok_or(Stop::Usage("--seconds needs a number".into()))?,
            _ if a.starts_with("--") || source.is_some() => return usage(format!("unexpected {a:?}")),
            _ => source = Some(a),
        }
    }
    let Some(source) = source else { return usage("learn needs a lesson file") };
    let lesson = lesson(&source)?;
    for name in &lesson.uses { add(&mut library, &Path::new(&source).with_file_name(format!("{name}.tp")))?; }
    let learned = learn::learn(&lesson, &library, Duration::from_secs_f64(seconds))?;
    let out = out.unwrap_or_else(|| PathBuf::from(format!("{}.tp", lesson.name)));
    file::save(&learned.module, &out)?;
    Ok(print(format!("{}: {}", out.display(), summary(&learned)).as_bytes())?)
}

fn run_command(args: Vec<String>) -> Result<(), Stop> {
    let (mut root, mut as_json, mut given, mut source) = (None, false, vec![], None);
    let mut args = args.into_iter();
    while let Some(a) = args.next() {
        match &a[..] {
            "--root" => root = Some(PathBuf::from(args.next().ok_or(Stop::Usage("--root needs a directory".into()))?)),
            "--json" => as_json = true,
            _ if source.is_none() => source = Some(a),
            _ => match a.split_once('=') { Some((n, v)) => given.push((n.to_string(), v.to_string())), None => return usage(format!("expected name=value, got {a:?}")) },
        }
    }
    let Some(source) = source else { return usage("run needs a .tp file") };
    let m = file::load(Path::new(&source))?;
    let f = m.main();
    let names = || f.inputs.iter().map(|(n, t)| format!("{n}={}", t.name().to_uppercase())).collect::<Vec<_>>().join(" ");
    if given.len() != f.inputs.len() || (0..given.len()).any(|i| given[..i].iter().any(|g| g.0 == given[i].0)) { return usage(format!("{} needs exactly: {}", f.name, names())); }
    let inputs = f.inputs.iter().map(|(n, t)| {
        let Some((_, v)) = given.iter().find(|g| g.0 == *n) else { return usage(format!("{} needs exactly: {}", f.name, names())) };
        let data = match v.strip_prefix('@') { Some(p) => read(p)?, None => v.clone().into_bytes() };
        let parsed = match t {
            Type::Int => utf8(&data)?.trim().parse().map(Value::Int).map_err(|_| "not a whole number".to_string()),
            Type::List if data.first() == Some(&b'[') => Json::parse(utf8(&data)?).and_then(|j| value(&j, *t)),
            Type::List => tensorpro::ops::items(&data).map(|_| Value::bytes(data.clone())).map_err(|_| "a list is written as [\"a\", \"b\"]".to_string()),
            Type::Path => value(&s(utf8(&data)?), *t),
            _ => Ok(Value::bytes(data)),
        };
        parsed.map_err(|e| Stop::Failed(format!("input {n}: {e}")))
    }).collect::<Result<Vec<_>, _>>()?;
    let output = m.run(m.functions.len() - 1, inputs, &mut Native::new(root.as_deref())?, &mut MAX_STEPS.clone())?;
    let text = match (&output, f.output) {
        (Some(v), Some(t)) if as_json => json(v, t).dump(false)?.into_bytes(),
        (Some(Value::Int(v)), _) => v.to_string().into_bytes(),
        // Plain bytes stay exactly as they are, so that they can be piped.
        (Some(Value::Bytes(b)), Some(t)) => { if t != Type::List { return Ok(print(b)?); } tensorpro::ops::items(b)?.join(&b'\n') }
        _ if as_json => b"null".to_vec(),
        _ => return Ok(()),
    };
    if !text.is_empty() { print(&[&text[..], b"\n"].concat())?; }
    Ok(())
}

fn main_command(mut args: Vec<String>) -> Result<(), Stop> {
    if args.is_empty() { return usage(""); }
    let command = args.remove(0);
    match (&command[..], &args[..]) {
        ("learn", _) => learn_command(args),
        ("run", _) => run_command(args),
        ("check", [program, cases]) => {
            let (m, l) = (file::load(Path::new(program))?, lesson(cases)?);
            if m.main().inputs != l.inputs || m.main().output != l.output { return Err("the program and the lesson have different inputs or outputs".to_string().into()); }
            let mut failed = 0;
            for (kind, cases) in [("example", &l.examples), ("check", &l.checks)] {
                for (i, c) in cases.iter().enumerate() {
                    if let Err(e) = c.verdict(&m, MAX_STEPS) { failed += 1; print(format!("{kind} {}: {e}\n", i + 1).as_bytes())?; }
                }
            }
            print(format!("{} of {} cases passed\n", l.examples.len() + l.checks.len() - failed, l.examples.len() + l.checks.len()).as_bytes())?;
            if failed > 0 { Err(format!("{failed} cases failed").into()) } else { Ok(()) }
        }
        ("show", [program]) => {
            let m = file::load(Path::new(program))?;
            Ok(print(steps(&m).as_bytes())?)
        }
        ("show", [program, flag]) if flag == "--json" => {
            let text = about(&file::load(Path::new(program))?).dump(false)?;
            Ok(print(format!("{text}\n").as_bytes())?)
        }
        ("operations", []) => {
            let list = |o: &tensorpro::ops::Op| o.inputs.iter().map(|t| t.name()).collect::<Vec<_>>().join(", ");
            Ok(print(OPS.iter().map(|o| format!("{}({}) -> {}: {}\n", o.name, list(o), o.output.name(), o.about)).collect::<String>().as_bytes())?)
        }
        ("mcp", _) => {
            let (mut library, mut root, mut outside, mut rest) = (None, None, false, args.into_iter());
            while let Some(a) = rest.next() {
                match &a[..] {
                    "--root" => root = Some(PathBuf::from(rest.next().ok_or(Stop::Usage("--root needs a directory".into()))?)),
                    "--outside" => outside = true,
                    _ if library.is_none() && !a.starts_with("--") => library = Some(PathBuf::from(a)),
                    _ => return usage(format!("unexpected {a:?}")),
                }
            }
            let Some(library) = library else { return usage("mcp needs a directory for the programs") };
            Ok(mcp::Server::new(&library, root, outside)?.serve()?)
        }
        ("help" | "--help" | "-h", _) => Ok(print(format!("{USAGE}\n").as_bytes())?),
        ("version" | "--version", _) => Ok(print(concat!("tp ", env!("CARGO_PKG_VERSION"), "\n").as_bytes())?),
        _ => usage(format!("unknown or incomplete command {command:?}")),
    }
}

fn main() {
    let args = std::env::args_os().skip(1).map(|a| a.into_string()).collect::<Result<Vec<_>, _>>();
    let Ok(args) = args else { eprintln!("arguments must be valid Unicode"); std::process::exit(2) };
    // Searches and nested calls recurse; this stack fits their limits.
    let worker = std::thread::Builder::new().stack_size(256 << 20).spawn(move || main_command(args)).expect("thread");
    std::process::exit(match worker.join() {
        Ok(Ok(())) => 0,
        Ok(Err(Stop::Failed(e))) => { eprintln!("tp: {e}"); 1 }
        Ok(Err(Stop::Usage(e))) => { eprintln!("{e}{}{USAGE}", if e.is_empty() { "" } else { "\n\n" }); 2 }
        Err(_) => 101,
    });
}
