//! What a program should do, as JSON: inputs, and the state before and after in several examples.
use crate::json::{unhex, Json};
use crate::ops::{self, Touch, Type, Value};
use crate::program::{Module, MAX_STEPS};
use crate::world::{complete, Files, Memory, Observed};
use crate::{http, process, Res};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct Case { pub inputs: Vec<Value>, pub before: Files, pub after: Files, pub output: Option<Value>, pub observed: Vec<Observed> }

#[derive(Clone, Debug)]
pub struct Lesson {
    pub name: String,
    pub description: String,
    pub inputs: Vec<(String, Type)>,
    pub output: Option<Type>,
    /// Learned programs, next to the lesson, that the new one may call.
    pub uses: Vec<String>,
    pub examples: Vec<Case>,
    /// Never used for learning unless one fails; then it becomes an example.
    pub checks: Vec<Case>,
}

/// Text, or {"hex": "..."} for other bytes; lists may be JSON lists of text.
pub fn value(v: &Json, t: Type) -> Res<Value> {
    Ok(match (t, v) {
        (Type::Int, _) => Value::Int(i64::try_from(v.int()?).map_err(|_| "number out of range")?),
        (Type::List, Json::Arr(_)) => {
            let items = v.strs()?;
            if items.iter().any(|i| i.contains('\0')) { return Err("list items cannot contain a zero byte".into()); }
            Value::bytes(items.iter().flat_map(|i| i.bytes().chain([0])).collect::<Vec<_>>())
        }
        (_, Json::Obj(_)) => { v.only(&["hex"])?; Value::bytes(unhex(v.req("hex")?.str()?)?) }
        (Type::Path, _) => Value::bytes(ops::normalize(v.str()?)?),
        _ => Value::bytes(v.str()?),
    })
}

fn files(v: &Json) -> Res<Files> {
    let mut out = Files::new();
    for (path, content) in v.fields()? {
        let path = crate::json::utf8(path)?;
        let (path, content) = match content {
            Json::Null => (path.trim_end_matches('/'), None),
            c => (path, Some(value(c, Type::Bytes)?.data()?.clone())),
        };
        out.insert(path.to_string(), content);
    }
    complete(&mut out)?;
    Ok(out)
}

fn observed(v: &Json) -> Res<Observed> {
    v.only(&["op", "args", "result", "after"])?;
    let op = v.req("op")?.str()?;
    let o = ops::find(op).map(|i| &ops::OPS[i]).filter(|o| o.touch == Touch::Outside).ok_or_else(|| format!("{op:?} is not an observable operation"))?;
    let args = v.req("args")?.arr()?.iter().map(|a| Ok(match a { Json::Int(n) => n.to_string().into_bytes(), _ => value(a, Type::Bytes)?.data()?.to_vec() })).collect::<Res<Vec<_>>>()?;
    if args.len() != o.inputs.len() { return Err(format!("{op} needs {} args", o.inputs.len())); }
    let r = v.req("result")?;
    let bytes = |k: &str| -> Res<Vec<u8>> { Ok(r.get(k).map_or(Ok(Value::bytes("")), |v| value(v, Type::Bytes))?.data()?.to_vec()) };
    let result = match o.output {
        Type::Process => { r.only(&["stdout", "stderr", "code"])?; process::encode(&bytes("stdout")?, &bytes("stderr")?, r.get("code").map_or(Ok(0), Json::int)?, None)? }
        Type::Http => { r.only(&["status", "body"])?; http::encode(r.req("status")?.int()?, &bytes("body")?)? }
        Type::Int => r.int()?.to_string().into_bytes(),
        _ => value(r, Type::Bytes)?.data()?.to_vec(),
    };
    Ok(Observed { op: op.into(), args, result, after: v.get("after").map(files).transpose()? })
}

/// Program names become file names, so they never hold a path.
pub fn named(name: &str) -> Res<()> {
    if !name.is_empty() && name.len() <= 100 && !name.starts_with('.') && name.chars().all(|c| c.is_alphanumeric() || "_-.".contains(c)) { return Ok(()); }
    Err(format!("{name:?}: a name may use letters, digits, _ - and ."))
}

impl Lesson {
    pub fn parse(text: &str) -> Res<Lesson> {
        let v = Json::parse(text)?;
        v.only(&["name", "description", "inputs", "output", "uses", "examples", "checks"])?;
        let name = v.req("name")?.str()?;
        named(name)?;
        let uses = match v.get("uses") { Some(u) => u.strs()?.into_iter().map(|u| named(u).map(|_| u.to_string())).collect::<Res<_>>()?, None => vec![] };
        let inputs = v.req("inputs")?.fields()?.iter().map(|(n, t)| Ok((crate::json::utf8(n)?.to_string(), Type::parse(t.str()?)?))).collect::<Res<Vec<_>>>()?;
        let output = v.get("output").filter(|o| **o != Json::Null).map(|t| Type::parse(t.str()?)).transpose()?;
        let case = |c: &Json| -> Res<Case> {
            c.only(&["inputs", "before", "after", "output", "calls"])?;
            let given = match c.get("inputs") { Some(i) => i.fields()?, None => &[] };
            if given.len() != inputs.len() { return Err("inputs do not match the lesson".into()); }
            let values = inputs.iter().map(|(n, t)| given.iter().find(|(k, _)| k == n.as_bytes()).ok_or_else(|| format!("missing input {n:?}"))
                .and_then(|(_, v)| value(v, *t).map_err(|e| format!("input {n:?}: {e}")))).collect::<Res<Vec<_>>>()?;
            let before = c.get("before").map_or(Ok(Files::new()), files).map_err(|e| format!("before: {e}"))?;
            let after = c.get("after").map_or(Ok(before.clone()), files).map_err(|e| format!("after: {e}"))?;
            let result = match (output, c.get("output")) {
                (None, None) => None,
                (Some(t), Some(v)) => Some(value(v, t).map_err(|e| format!("output: {e}"))?),
                _ => return Err("output must be given exactly when the lesson has one".into()),
            };
            let observed = match c.get("calls") { Some(c) => c.arr()?.iter().map(observed).collect::<Res<_>>().map_err(|e| format!("calls: {e}"))?, None => vec![] };
            Ok(Case { inputs: values, before, after, output: result, observed })
        };
        let cases = |key: &str| v.req(key)?.arr()?.iter().enumerate().map(|(i, c)| case(c).map_err(|e| format!("{key} {}: {e}", i + 1))).collect::<Res<Vec<_>>>();
        let l = Lesson { name: name.into(), description: v.get("description").map_or(Ok(""), Json::str)?.into(), output, uses, examples: cases("examples")?, checks: cases("checks")?, inputs };
        if l.examples.is_empty() || l.checks.is_empty() { return Err("a lesson needs examples, and checks that are not among them".into()); }
        if let Some(i) = l.checks.iter().position(|c| l.examples.iter().any(|e| (&e.inputs, &e.before, &e.observed) == (&c.inputs, &c.before, &c.observed))) {
            return Err(format!("check {} repeats an example", i + 1));
        }
        Ok(l)
    }
}

impl Case {
    pub fn world(&self) -> Memory { Memory { files: self.before.clone(), observed: Arc::new(self.observed.clone()), used: 0 } }

    /// Whether the whole final state, the output and every observed call match.
    pub fn passes(&self, m: &Module, fuel: u64) -> bool { self.verdict(m, fuel).is_ok() }

    pub fn verdict(&self, m: &Module, fuel: u64) -> Res<()> {
        let (mut world, mut fuel) = (self.world(), fuel.min(MAX_STEPS));
        let output = m.run(m.functions.len() - 1, self.inputs.clone(), &mut world, &mut fuel)?;
        if output != self.output { return Err("the output differs".into()); }
        if world.used != self.observed.len() { return Err("an observed call was not made".into()); }
        if world.files != self.after { return Err("the files differ".into()); }
        Ok(())
    }
}
