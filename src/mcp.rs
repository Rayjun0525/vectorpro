//! An MCP server: JSON-RPC, one message per line, on standard input and output.
use crate::{about, add, json, print, steps, summary};
use std::io::BufRead;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tensorpro::json::{obj, s, utf8, Json};
use tensorpro::{file, learn, lesson::{named, value, Lesson}, native::{inside, Native}, ops::Touch, program::{Callee, Module, MAX_STEPS}, world::World, Res};

const VERSIONS: [&str; 4] = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
/// Many clients give up on a call after a minute, so learning never takes that long.
const SECONDS: f64 = 45.0;
const MAX_SECONDS: f64 = 55.0;
const MAX_TEXT: usize = 100_000;
const MAX_CHANGES: usize = 50;

/// The real world, with a record of what was changed.
struct Journal { world: Native, changes: Vec<String>, more: usize }
impl Journal {
    fn note<T>(&mut self, r: Res<T>, text: impl FnOnce() -> String) -> Res<T> {
        if r.is_ok() { if self.changes.len() < MAX_CHANGES { self.changes.push(text()); } else { self.more += 1; } }
        r
    }
    fn report(&self) -> String {
        if self.changes.is_empty() { return "Nothing was changed.".into(); }
        let more = if self.more > 0 { format!("\n- and {} more", self.more) } else { String::new() };
        format!("Changes made:\n- {}{more}", self.changes.join("\n- "))
    }
}
impl World for Journal {
    fn read(&mut self, path: &str) -> Res<Arc<Vec<u8>>> { self.world.read(path) }
    fn exists(&mut self, path: &str) -> Res<bool> { self.world.exists(path) }
    fn directory(&mut self, path: &str) -> Res<bool> { self.world.directory(path) }
    fn list(&mut self, path: &str) -> Res<Vec<String>> { self.world.list(path) }
    fn write(&mut self, path: &str, data: &Arc<Vec<u8>>) -> Res<()> {
        let old = self.world.exists(path)?;
        let r = self.world.write(path, data);
        self.note(r, || format!("{} {path} ({} bytes)", if old { "overwrote" } else { "created" }, data.len()))
    }
    fn remove(&mut self, path: &str) -> Res<()> { let r = self.world.remove(path); self.note(r, || format!("deleted {path}")) }
    fn rename(&mut self, from: &str, to: &str) -> Res<()> {
        let old = self.world.exists(to)?;
        let r = self.world.rename(from, to);
        self.note(r, || format!("moved {from} to {to}{}", if old { ", replacing it" } else { "" }))
    }
    fn create(&mut self, path: &str) -> Res<()> { let r = self.world.create(path); self.note(r, || format!("created directory {path}")) }
    fn remove_directory(&mut self, path: &str) -> Res<()> { let r = self.world.remove_directory(path); self.note(r, || format!("deleted directory {path}")) }
    fn outside(&mut self, op: &str, args: &[&[u8]]) -> Res<Vec<u8>> {
        let r = self.world.outside(op, args);
        // A failed or timed out call may have done something too.
        self.note(Ok(()), || format!("called {op}{}; what it changed is not known", if r.is_err() { ", which failed" } else { "" }))?;
        r
    }
}

pub struct Server { library: PathBuf, root: Option<PathBuf>, outside: bool }

fn field(v: &mut Json, key: &str) -> Option<Json> {
    let Json::Obj(f) = v else { return None };
    f.iter().position(|(k, _)| k == key.as_bytes()).map(|i| f.remove(i).1)
}

fn seconds(v: Option<Json>) -> Res<Duration> {
    let t = v.map_or(Ok(SECONDS), |v| v.num())?;
    if (0.0..=MAX_SECONDS).contains(&t) { Ok(Duration::from_secs_f64(t)) } else { Err(format!("seconds must be between 0 and {MAX_SECONDS}; for more, the person can run tp learn on the lesson file")) }
}

fn tools() -> Json {
    let case = include_str!("mcp_case.json");
    Json::parse(&include_str!("mcp_tools.json").replace("\"CASE\"", case)).expect("the tool list is valid")
}

impl Server {
    pub fn new(library: &Path, root: Option<PathBuf>, outside: bool) -> Res<Server> {
        std::fs::create_dir_all(library).map_err(|e| format!("{}: {e}", library.display()))?;
        let library = library.canonicalize().map_err(|e| e.to_string())?;
        Native::new(root.as_deref())?;
        Ok(Server { library, root, outside })
    }

    pub fn serve(&self) -> Res<()> {
        for line in std::io::stdin().lock().split(b'\n') {
            let line = line.map_err(|e| e.to_string())?;
            if line.iter().all(u8::is_ascii_whitespace) { continue; }
            if let Some(reply) = self.answer(&line) { print(format!("{}\n", reply.dump(false)?).as_bytes())?; }
        }
        Ok(())
    }

    /// Requests get a reply; notifications do not.
    fn answer(&self, line: &[u8]) -> Option<Json> {
        let reply = |id: Json, key: &str, v: Json| Some(obj([("jsonrpc", s("2.0")), ("id", id), (key, v)]));
        let error = |id: Json, code: i128, text: String| reply(id, "error", obj([("code", Json::Int(code)), ("message", s(text))]));
        let message = match utf8(line).and_then(Json::parse) { Ok(m) => m, Err(e) => return error(Json::Null, -32700, e) };
        let id = message.get("id").filter(|i| matches!(i, Json::Int(_) | Json::Str(_))).cloned();
        let Some(method) = message.get("method").and_then(|m| m.str().ok()) else {
            // Replies to requests that this server never makes are dropped.
            if message.get("result").or(message.get("error")).is_some() { return None; }
            return error(id.unwrap_or(Json::Null), -32600, "expected a request".into());
        };
        let id = id?;
        let none = obj([]);
        let params = message.get("params").unwrap_or(&none);
        match method {
            "initialize" => {
                let asked = params.get("protocolVersion").and_then(|v| v.str().ok()).unwrap_or("");
                let version = VERSIONS.iter().find(|v| **v == asked).unwrap_or(&VERSIONS[0]);
                reply(id, "result", obj([("protocolVersion", s(*version)), ("capabilities", obj([("tools", obj([]))])),
                    ("serverInfo", obj([("name", s("tensorpro")), ("version", s(env!("CARGO_PKG_VERSION")))])), ("instructions", s(include_str!("mcp_instructions.txt")))]))
            }
            "ping" => reply(id, "result", none),
            "tools/list" => reply(id, "result", obj([("tools", tools())])),
            "tools/call" => {
                let name = params.get("name").and_then(|n| n.str().ok()).unwrap_or("");
                let args = params.get("arguments").filter(|a| **a != Json::Null).cloned().unwrap_or(obj([]));
                let Some(tool) = self.tool(name) else { return error(id, -32602, format!("unknown tool {name:?}")) };
                let done = catch_unwind(AssertUnwindSafe(|| tool(self, args))).unwrap_or_else(|_| Err("internal error".into()));
                let failed = done.is_err();
                let mut text = done.unwrap_or_else(|e| e);
                if text.len() > MAX_TEXT {
                    let all = text.len();
                    text.truncate((0..=MAX_TEXT).rev().find(|i| text.is_char_boundary(*i)).unwrap_or(0));
                    text += &format!("\n... cut; the whole text has {all} bytes");
                }
                reply(id, "result", obj([("content", Json::Arr(vec![obj([("type", s("text")), ("text", s(text))])])), ("isError", Json::Bool(failed))]))
            }
            _ => error(id, -32601, format!("unknown method {method:?}")),
        }
    }

    fn tool(&self, name: &str) -> Option<fn(&Server, Json) -> Res<String>> {
        Some(match name {
            "programs" => |s, a| { a.only(&[])?; s.programs() },
            "show" => |s, a| { a.only(&["name"])?; Ok(steps(&s.load(a.req("name")?.str()?)?)) },
            "run" => Server::run,
            "learn" => Server::learn,
            "add_examples" => Server::add_examples,
            _ => return None,
        })
    }

    fn path(&self, name: &str, kind: &str) -> Res<PathBuf> { named(name)?; inside(&self.library, &format!("{name}.{kind}")) }

    fn load(&self, name: &str) -> Res<Module> {
        let path = self.path(name, "tp")?;
        if !path.exists() { return Err(format!("there is no program {name:?}; call programs for the list")); }
        file::load(&path)
    }

    fn programs(&self) -> Res<String> {
        let mut names: Vec<String> = std::fs::read_dir(&self.library).map_err(|e| e.to_string())?
            .filter_map(|e| e.ok()?.file_name().into_string().ok()?.strip_suffix(".tp").map(String::from)).filter(|n| named(n).is_ok()).collect();
        names.sort_unstable();
        if names.is_empty() { return Ok("No program has been learned yet.".into()); }
        let line = |n: &String| match self.load(n) {
            Ok(m) => { let mut a = about(&m); field(&mut a, "name"); let Json::Obj(mut f) = a else { unreachable!() }; f.insert(0, (b"name".to_vec(), s(n))); Json::Obj(f) }
            Err(e) => obj([("name", s(n)), ("error", s(e))]),
        }.dump(false);
        Ok(names.iter().map(line).collect::<Res<Vec<_>>>()?.join("\n"))
    }

    fn run(&self, a: Json) -> Res<String> {
        a.only(&["name", "inputs"])?;
        let name = a.req("name")?.str()?;
        let m = self.load(name)?;
        let f = m.main();
        let touch = m.touch(Callee::Function(m.functions.len() - 1));
        if touch == Touch::Outside && !self.outside { return Err("this program starts processes or uses the network, which the person who set up this server has not allowed (tp mcp --outside)".into()); }
        if touch != Touch::Nothing && self.root.is_none() { return Err("this program uses files, but this server was set up without a directory for them (tp mcp --root)".into()); }
        let given = a.req("inputs")?.fields()?;
        let needs = || format!("{name} needs exactly these inputs: {}", f.inputs.iter().map(|(n, t)| format!("{n} ({})", t.name())).collect::<Vec<_>>().join(", "));
        if given.len() != f.inputs.len() { return Err(needs()); }
        let inputs = f.inputs.iter().map(|(n, t)| {
            let v = &given.iter().find(|g| g.0 == n.as_bytes()).ok_or_else(needs)?.1;
            value(v, *t).map_err(|e| format!("input {n}: {e}"))
        }).collect::<Res<Vec<_>>>()?;
        let mut world = Journal { world: Native::new(self.root.as_deref())?, changes: vec![], more: 0 };
        let output = m.run(m.functions.len() - 1, inputs, &mut world, &mut MAX_STEPS.clone()).map_err(|e| format!("{e}\nIt stopped there. {}", world.report()))?;
        Ok(match (output, f.output) {
            (Some(v), Some(t)) if matches!(touch, Touch::Writes | Touch::Outside) => format!("{}\n{}", json(&v, t).dump(false)?, world.report()),
            (Some(v), Some(t)) => json(&v, t).dump(false)?,
            _ => world.report(),
        })
    }

    fn learn(&self, mut a: Json) -> Res<String> {
        let replace = match field(&mut a, "replace") { None => false, Some(Json::Bool(b)) => b, _ => return Err("replace must be true or false".into()) };
        let limit = seconds(field(&mut a, "seconds"))?;
        let name = a.req("name")?.str()?;
        if self.path(name, "tp")?.exists() && !replace { return Err(format!("{name} exists already. Use it, choose another name, or set replace.")); }
        self.teach(a, limit)
    }

    fn add_examples(&self, mut a: Json) -> Res<String> {
        a.only(&["name", "examples", "checks", "seconds"])?;
        let limit = seconds(field(&mut a, "seconds"))?;
        let name = a.req("name")?.str()?.to_string();
        let path = self.path(&name, "json")?;
        if !path.exists() { return Err(format!("there is no lesson {name:?}; call learn first")); }
        let mut lesson = Json::parse(utf8(&std::fs::read(path).map_err(|e| e.to_string())?)?)?;
        let Json::Obj(fields) = &mut lesson else { return Err("the stored lesson is not an object".into()) };
        let mut added = 0;
        for key in ["examples", "checks"] {
            let Some(Json::Arr(new)) = field(&mut a, key) else { continue };
            added += new.len();
            if let Some((_, Json::Arr(old))) = fields.iter_mut().find(|f| f.0 == key.as_bytes()) { old.extend(new); }
        }
        if added == 0 { return Err("give examples or checks".into()); }
        self.teach(lesson, limit)
    }

    /// Keeps the lesson even if nothing is found, so that examples can be added to it.
    fn teach(&self, source: Json, limit: Duration) -> Res<String> {
        let text = source.dump(false)?;
        let lesson = Lesson::parse(&text)?;
        let mut library = Module::default();
        for u in &lesson.uses { self.load(u)?; add(&mut library, &self.path(u, "tp")?)?; }
        file::replace(&self.path(&lesson.name, "json")?, text.as_bytes())?;
        let learned = learn::learn(&lesson, &library, limit).map_err(|e| format!("{e}\nThe lesson is kept: answer with add_examples, or call learn again with a corrected lesson."))?;
        file::save(&learned.module, &self.path(&lesson.name, "tp")?)?;
        Ok(format!("{}\n{}", summary(&learned), steps(&learned.module)))
    }
}
