//! Standalone executor for program files learned by vectorpro. It executes stored functions; it
//! does not learn, search or interpret natural language, and never modifies the program file.
pub mod contract;
pub mod host;
mod http;
pub mod json;
pub mod load;
pub mod machine;
mod operations;
mod process;

use host::{normalize, word, Host};
use json::{obj, s, unhex, Json};
use machine::{mask, Registry};
use std::path::{Path, PathBuf};

pub type Res<T> = Result<T, String>;

pub struct Executor { registry: Registry, contracts: Vec<Json>, root: Option<PathBuf> }

/// A response and the process exit code the command line reports for it.
pub struct Reply { pub body: Json, pub code: i32 }

impl Executor {
    /// Loads and verifies a program. `root` confines all file and process working directories.
    pub fn open(program: &Path, root: Option<&Path>) -> Res<Executor> {
        let data = load::read(program)?;
        if data.get("format").and_then(|f| f.str().ok()) != Some("vectorpro-runtime") || !matches!(data.get("version"), Some(Json::Int(1 | 2))) {
            return Err("unsupported vector runtime file".into());
        }
        let registry = Registry::load(data.req("registry")?)?;
        // Version 2 marks condition rules, so that older executors refuse instead of ignoring them.
        let ruled = registry.caps.iter().any(|c| c.provenance.get("program").is_some_and(|p| p.get("rules").is_some()));
        if data.get("version") != Some(&Json::Int(1 + ruled as i128)) {
            return Err("runtime file version does not match its condition rules".into());
        }
        let mut builder = contract::Builder::new(&registry);
        let contracts = (0..registry.caps.len()).map(|i| builder.build(i)).collect::<Res<Vec<_>>>()?;
        if let Some(saved) = data.get("contracts") {
            if saved.dump(true)? != Json::Arr(contracts.clone()).dump(true)? {
                return Err("saved contracts do not match the stored implementations".into());
            }
        }
        let root = match root { Some(r) => Some(Host::new(r)?.root), None => None };
        Ok(Executor { registry, contracts, root })
    }

    pub fn contracts(&self) -> &[Json] { &self.contracts }

    /// Handles one request object. Every request gets a fresh host context.
    pub fn handle(&self, request: &Json) -> Reply {
        let mut host = self.root.clone().map(|root| Host::new(&root)).transpose();
        let result = match &mut host {
            Err(e) => Err(e.clone()),
            Ok(host) => match request.get("action").map(Json::str) {
                None => self.request(request, host),
                Some(Ok("contracts")) => self.list(request, false),
                Some(Ok("list")) => self.list(request, true),
                Some(Ok("call_contract")) => self.call(request, host),
                Some(_) => Err("unknown action; this executor supports list, contracts and call_contract".into()),
            },
        };
        result.unwrap_or_else(|e| {
            let mut body = obj([("status", s("error")), ("message", s(e))]);
            // Completed operations are not rolled back, so a failure reports what already happened.
            if let (Ok(Some(h)), Json::Obj(f)) = (&host, &mut body) { f.push((b"effects".to_vec(), h.effects())); }
            Reply { body, code: 1 }
        })
    }

    fn list(&self, request: &Json, brief: bool) -> Res<Reply> {
        request.only(&["action", "name"])?;
        let chosen: Vec<&Json> = match request.get("name") {
            None => self.contracts.iter().collect(),
            Some(n) => vec![&self.contracts[*self.registry.names.get(n.str()?).ok_or("unknown function")?]],
        };
        let body = if brief {
            let short = |c: &Json| -> Res<Json> {
                let parameters = c.req("parameters")?.arr()?.iter().map(|p| Ok(obj([
                    ("name", p.req("name")?.clone()), ("type", p.req("type")?.clone()), ("role", p.req("role")?.clone())]))).collect::<Res<_>>()?;
                Ok(obj([("id", c.req("id")?.clone()), ("name", c.req("name")?.clone()), ("description", c.req("description")?.clone()),
                        ("parameters", Json::Arr(parameters)), ("output", c.req("output")?.clone()),
                        ("operations", c.req("execution")?.req("operations")?.clone())]))
            };
            obj([("status", s("list")), ("functions", Json::Arr(chosen.into_iter().map(short).collect::<Res<_>>()?))])
        } else {
            obj([("status", s("contracts")), ("contracts", Json::Arr(chosen.into_iter().cloned().collect()))])
        };
        Ok(Reply { body, code: 0 })
    }

    /// Strict named, typed call of one exact contract ID. Inputs are checked before anything runs.
    fn call(&self, request: &Json, host: &mut Option<Host>) -> Res<Reply> {
        request.only(&["action", "contract_id", "arguments", "width", "version"])?;
        if request.get("version").is_some_and(|v| v != &Json::Int(1)) { return Err("unsupported contract version".into()); }
        let wanted = request.req("contract_id")?.str()?;
        let id = self.contracts.iter().position(|c| c.get("id").and_then(|i| i.str().ok()) == Some(wanted))
            .ok_or("unknown or stale contract ID; query contracts again")?;
        let contract = &self.contracts[id];
        let width = request.req("width")?.int().ok().filter(|w| (1..=64).contains(w)).ok_or("contract width must be an integer in 1..64")? as u32;
        let output = contract.req("output")?.req("type")?.str()?;
        if !["value", "path", "buffer"].contains(&output) { return Err("legacy capability has no portable output type; use a name/operands request".into()); }
        let (arguments, parameters) = (request.req("arguments")?, contract.req("parameters")?.arr()?);
        if arguments.fields()?.len() != parameters.len() { return Err("arguments must provide exactly the contract's named inputs".into()); }
        enum Input { Number(u128), Bytes(Vec<u8>) }
        let mut inputs = vec![];
        for p in parameters {
            let value = arguments.get(p.req("name")?.str()?).ok_or("arguments must provide exactly the contract's named inputs")?;
            let kind = p.req("type")?.str()?;
            if kind == "value" {
                let v = value.int().ok().and_then(|v| u128::try_from(v).ok()).filter(|v| *v <= mask(width));
                inputs.push(Input::Number(v.ok_or("numeric arguments must be unsigned integers fitting the register width")?));
                continue;
            }
            let text = value.str().map_err(|_| "path/buffer inputs must be portable strings, never raw handles")?;
            let root = &host.as_ref().ok_or("path/buffer inputs require --host-root")?.root;
            let bytes = if kind == "path" { normalize(text)?; host::inside(root, text)?; text.as_bytes().to_vec() } else { unhex(text)? };
            if bytes.len() > host::MAX_BUFFER { return Err("portable input exceeds the host byte limit".into()); }
            inputs.push(Input::Bytes(bytes));
        }
        if self.registry.caps[id].effects && host.is_none() { return Err("effectful contracts require --host-root".into()); }
        if inputs.iter().filter(|i| matches!(i, Input::Bytes(_))).count() as u128 > mask(width) { return Err("register width cannot represent portable input handles".into()); }
        let row = inputs.into_iter().map(|i| match i {
            Input::Number(n) => Ok(n),
            Input::Bytes(b) => host.as_mut().unwrap().put(b),
        }).collect::<Res<Vec<_>>>()?;
        let result = self.registry.run(id, &row, width, host)?;
        let value = match (output, &*host) {
            ("buffer", Some(h)) => obj([("hex", h.hex(result)?)]),
            ("path", Some(h)) => obj([("utf8", s(json::utf8(h.buffer(result)?)?))]),
            _ => word(result),
        };
        Ok(Reply { code: 0, body: obj([
            ("status", s("executed")), ("contract_id", s(wanted)), ("contract_version", Json::Int(1)),
            ("capability", s(&self.registry.caps[id].name[..])), ("outputs", Json::Arr(vec![value])),
            ("effects", host.as_ref().map_or(Json::Arr(vec![]), Host::effects)),
        ]) })
    }

    /// The older positional form: {name, operands, width, output_format}. Execution only.
    fn request(&self, request: &Json, host: &mut Option<Host>) -> Res<Reply> {
        request.only(&["name", "operands", "width", "output_format"]).map_err(|e| format!("{e}; this executor does not learn"))?;
        let name = request.req("name")?.str()?;
        let width = request.req("width")?.int().ok().filter(|w| (1..=64).contains(w)).ok_or("width must be an integer in 1..64")? as u32;
        let mut rows = vec![];
        for row in request.req("operands")?.arr()? {
            rows.push(row.arr()?.iter().map(|v| {
                if let Json::Obj(f) = v {
                    let h = host.as_mut().ok_or("buffer inputs require --host-root")?;
                    return match &f[..] {
                        [(k, t)] if k == b"utf8" => h.put(t.str()?.as_bytes().to_vec()),
                        [(k, t)] if k == b"hex" => h.put(unhex(t.str()?)?),
                        _ => Err("buffer inputs must specify utf8 or hex".into()),
                    };
                }
                u128::try_from(v.int()?).ok().filter(|v| *v <= mask(width)).ok_or_else(|| "operands must be unsigned integers fitting the width".into())
            }).collect::<Res<Vec<_>>>()?);
        }
        if rows.iter().flatten().any(|v| *v > mask(width)) { return Err("register width cannot represent the input handles".into()); }
        let Some(&id) = self.registry.names.get(name) else {
            return Ok(Reply { code: 2, body: self.result("needs_learning_examples", Json::Null, Json::Null, host) });
        };
        let cap = &self.registry.caps[id];
        if rows.is_empty() || rows.iter().any(|r| r.len() != cap.arity) { return Err("request shape does not match the stored capability".into()); }
        if cap.effects && host.is_none() { return Err("effectful requests require --host-root".into()); }
        if cap.effects && rows.len() != 1 { return Err("effectful requests require a single execution lane".into()); }
        let results = rows.iter().map(|r| self.registry.run(id, r, width, host)).collect::<Res<Vec<_>>>()?;
        let mut body = self.result("executed", Json::Arr(results.iter().map(|r| word(*r)).collect()), s(name), host);
        if let (Some(h), Json::Obj(f), Some("hex")) = (&*host, &mut body, request.get("output_format").and_then(|v| v.str().ok())) {
            f.push((b"output_buffers_hex".to_vec(), Json::Arr(results.iter().map(|r| h.hex(*r)).collect::<Res<_>>()?)));
        }
        Ok(Reply { body, code: 0 })
    }

    fn result(&self, status: &str, outputs: Json, capability: Json, host: &Option<Host>) -> Json {
        let mut body = obj([("status", s(status)), ("outputs", outputs), ("capability", capability), ("history", Json::Arr(vec![]))]);
        if let (Some(h), Json::Obj(f)) = (host, &mut body) { f.push((b"effects".to_vec(), h.effects())); }
        body
    }
}
