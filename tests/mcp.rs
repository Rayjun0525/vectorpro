//! `tp mcp` as an MCP client sees it.
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use tensorpro::json::{obj, s, Json};

struct Client { child: Child, to: Option<ChildStdin>, from: BufReader<ChildStdout> }
impl Client {
    fn new(dir: &Path, more: &[&str]) -> Client {
        let mut child = Command::new(env!("CARGO_BIN_EXE_tp")).args(["mcp", "programs"]).args(more).current_dir(dir)
            .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        Client { to: child.stdin.take(), from: BufReader::new(child.stdout.take().unwrap()), child }
    }
    fn send(&mut self, line: &str) { writeln!(self.to.as_mut().unwrap(), "{line}").unwrap(); }
    fn ask(&mut self, line: &str) -> Json {
        self.send(line);
        let mut reply = String::new();
        self.from.read_line(&mut reply).unwrap();
        Json::parse(&reply).unwrap()
    }
    /// The text of a tool result, as an error if the tool says so.
    fn call(&mut self, tool: &str, arguments: &str) -> Result<String, String> {
        let r = self.ask(&format!(r#"{{"jsonrpc":"2.0","id":"x","method":"tools/call","params":{{"name":"{tool}","arguments":{arguments}}}}}"#));
        assert_eq!(r.get("id"), Some(&s("x")));
        let r = r.req("result").unwrap();
        let text = r.req("content").unwrap().arr().unwrap()[0].req("text").unwrap().str().unwrap().to_string();
        if r.req("isError").unwrap() == &Json::Bool(true) { Err(text) } else { Ok(text) }
    }
}
impl Drop for Client { fn drop(&mut self) { drop(self.to.take()); assert!(self.child.wait().unwrap().success()); } }

const BACKUP: &str = r#"{"name":"backup","description":"copy a file","inputs":{"file":"path"},
"examples":[{"inputs":{"file":"a"},"before":{"a":"x"},"after":{"a":"x","a.bak":"x"}},{"inputs":{"file":"bc"},"before":{"bc":"yy","k":""},"after":{"bc":"yy","bc.bak":"yy","k":""}}],
"checks":[{"inputs":{"file":"def"},"before":{"def":"z"},"after":{"def":"z","def.bak":"z"}}]}"#;
fn line(text: &str) -> String { text.replace('\n', " ") }

#[test]
fn the_protocol() {
    let d = tempfile::tempdir().unwrap();
    let c = &mut Client::new(d.path(), &[]);
    let hello = |v: &str| format!(r#"{{"jsonrpc":"2.0","id":0,"method":"initialize","params":{{"protocolVersion":"{v}","capabilities":{{}},"clientInfo":{{"name":"t","version":"1"}}}}}}"#);
    let version = |r: &Json| r.req("result").unwrap().req("protocolVersion").unwrap().str().unwrap().to_string();
    assert_eq!(version(&c.ask(&hello("2024-11-05"))), "2024-11-05");
    assert_eq!(version(&c.ask(&hello("1999-01-01"))), "2025-11-25");
    // Notifications and stray replies get no answer, so the next answer belongs to the ping.
    c.send(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#);
    c.send(r#"{"jsonrpc":"2.0","id":7,"result":{}}"#);
    c.send("");
    assert_eq!(c.ask(r#"{"jsonrpc":"2.0","id":5,"method":"ping"}"#), obj([("jsonrpc", s("2.0")), ("id", Json::Int(5)), ("result", obj([]))]));
    for (line, code) in [("{oops", -32700), ("[]", -32600), (r#"{"jsonrpc":"2.0","id":1}"#, -32600), (r#"{"jsonrpc":"2.0","id":1,"method":"dance"}"#, -32601),
        (r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"dance"}}"#, -32602)] {
        assert_eq!(c.ask(line).req("error").unwrap().req("code"), Ok(&Json::Int(code)), "{line}");
    }
    let r = c.ask(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#);
    let tools = r.req("result").unwrap().req("tools").unwrap().arr().unwrap();
    assert_eq!(tools.iter().map(|t| t.req("name").unwrap().str().unwrap()).collect::<Vec<_>>(), ["programs", "show", "run", "learn", "add_examples"]);
}

#[test]
fn learn_find_and_run() {
    let d = tempfile::tempdir().unwrap();
    std::fs::create_dir(d.path().join("files")).unwrap();
    std::fs::write(d.path().join("files/메모"), "내용").unwrap();
    let c = &mut Client::new(d.path(), &["--root", "files"]);
    assert!(c.call("programs", "{}").unwrap().contains("No program"));
    let learned = c.call("learn", &line(BACKUP)).unwrap();
    assert!(learned.contains("passed 1 unused checks") && learned.contains("file.write"), "{learned}");
    assert!(c.call("learn", &line(BACKUP)).unwrap_err().contains("exists already"));
    assert!(c.call("learn", &line(&BACKUP.replacen('{', r#"{"replace":true,"#, 1))).is_ok());
    drop(Client::new(d.path(), &[]));
    let c = &mut Client::new(d.path(), &["--root", "files"]);
    assert!(c.call("programs", "{}").unwrap().contains(r#""name":"backup","description":"copy a file","inputs":{"file":"path"},"output":null,"touches":"writes""#));
    assert_eq!(c.call("run", r#"{"name":"backup","inputs":{"file":"메모"}}"#), Ok("Changes made:\n- created 메모.bak (6 bytes)".into()));
    assert_eq!(std::fs::read_to_string(d.path().join("files/메모.bak")).unwrap(), "내용");
    for (inputs, part) in [(r#"{"file":"none"}"#, "It stopped there. Nothing was changed."), (r#"{"file":"../programs/backup.tp"}"#, "file"), ("{}", "needs exactly these inputs: file (path)"), (r#"{"file":1}"#, "input file")] {
        let e = c.call("run", &format!(r#"{{"name":"backup","inputs":{inputs}}}"#)).unwrap_err();
        assert!(e.contains(part), "{inputs}: {e}");
    }
    assert!(!d.path().join("programs/backup.tp.bak").exists());
    for name in ["../files/x", "..", "", "a/b", "nope"] { assert!(c.call("show", &format!(r#"{{"name":"{name}"}}"#)).is_err()); }
    assert!(Client::new(d.path(), &[]).call("run", r#"{"name":"backup","inputs":{"file":"메모"}}"#).unwrap_err().contains("--root"));
}

#[test]
fn questions_are_answered_with_add_examples() {
    let d = tempfile::tempdir().unwrap();
    let c = &mut Client::new(d.path(), &[]);
    let case = |a: i64, b: i64| format!(r#"{{"inputs":{{"a":{a},"b":{b}}},"output":{}}}"#, a + b);
    let all = |l: &[(i64, i64)]| l.iter().map(|(a, b)| case(*a, *b)).collect::<Vec<_>>().join(",");
    let mut r = c.call("learn", &format!(r#"{{"name":"add","description":"sum","inputs":{{"a":"int","b":"int"}},"output":"int","examples":[{}],"checks":[{}]}}"#,
        all(&[(1, 1), (2, 3), (0, 5), (7, 1), (4, 4)]), all(&[(50, 60), (-3, 9), (1000, 24)])));
    let mut questions = 0;
    while let Err(e) = &r {
        let x = e.lines().next().unwrap().split_once("add an example with a = ").unwrap_or_else(|| panic!("{e}")).1.split_once(", b = ").unwrap();
        let (a, b) = (x.0.parse::<i64>().unwrap(), x.1.parse::<i64>().unwrap());
        questions += 1;
        assert!(questions < 40);
        r = c.call("add_examples", &format!(r#"{{"name":"add","examples":[{}]}}"#, case(a, b)));
    }
    assert!(questions > 0);
    assert_eq!(c.call("run", r#"{"name":"add","inputs":{"a":123456789,"b":-987654321}}"#), Ok("-864197532".into()));
    // A program can use another one; a wrong example later does not replace what works.
    let sum = |a: i64, b: i64, c: i64| format!(r#"{{"inputs":{{"a":{a},"b":{b},"c":{c}}},"output":{}}}"#, a + b + c);
    c.call("learn", &format!(r#"{{"name":"add3","description":"","inputs":{{"a":"int","b":"int","c":"int"}},"output":"int","uses":["add"],"examples":[{},{},{}],"checks":[{}]}}"#, sum(1, 2, 3), sum(10, 0, 5), sum(-4, 9, 9), sum(70, 80, 90))).unwrap();
    assert!(c.call("add_examples", r#"{"name":"add3","seconds":2,"examples":[{"inputs":{"a":1,"b":1,"c":1},"output":77}]}"#).is_err());
    assert_eq!(c.call("run", r#"{"name":"add3","inputs":{"a":1,"b":1,"c":1}}"#), Ok("3".into()));
}

#[test]
fn processes_need_permission() {
    let d = tempfile::tempdir().unwrap();
    let case = |x: &str| format!(r#"{{"inputs":{{"request":"{{\"argv\":[\"{x}\"]}}"}},"output":"{x}!","calls":[{{"op":"process.run","args":["{{\"argv\":[\"{x}\"]}}",""],"result":{{"stdout":"{x}!","code":0}}}}]}}"#);
    let lesson = format!(r#"{{"name":"out","description":"","inputs":{{"request":"bytes"}},"output":"bytes","examples":[{},{}],"checks":[{}]}}"#, case("a"), case("bcd"), case("ef"));
    let run = r#"{"name":"out","inputs":{"request":"{\"argv\":[\"echo\",\"hi\"]}"}}"#;
    let c = &mut Client::new(d.path(), &["--root", "."]);
    c.call("learn", &lesson).unwrap();
    assert!(c.call("run", run).unwrap_err().contains("--outside"));
    if cfg!(unix) { assert_eq!(Client::new(d.path(), &["--root", ".", "--outside"]).call("run", run), Ok("\"hi\\n\"\nChanges made:\n- called process.run; what it changed is not known".into())); }
}
