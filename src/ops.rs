//! The provided operations. Everything a program does is built from these and from learned functions.
#[cfg(not(feature = "std"))]
use crate::base::*;
use crate::json::{utf8, Json};
use crate::world::World;
use crate::Res;
#[cfg(feature = "std")]
use crate::{http, process};
use std::sync::Arc;

pub const MAX_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Type { Int, Path, Bytes, List, Process, Http, Record }

impl Type {
    pub const ALL: [(Type, &'static str); 7] = [(Type::Int, "int"), (Type::Path, "path"), (Type::Bytes, "bytes"), (Type::List, "list"),
        (Type::Process, "process result"), (Type::Http, "http result"), (Type::Record, "record")];
    pub fn name(self) -> &'static str { Type::ALL.iter().find(|t| t.0 == self).unwrap().1 }
    pub fn parse(name: &str) -> Res<Type> {
        Type::ALL.iter().find(|t| t.1 == name).map(|t| t.0).ok_or_else(|| format!("unknown type {name:?}"))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Value { Int(i64), Bytes(Arc<Vec<u8>>) }

impl Value {
    pub fn bytes(data: impl Into<Vec<u8>>) -> Value { Value::Bytes(Arc::new(data.into())) }
    pub fn int(&self) -> Res<i64> { if let Value::Int(v) = self { Ok(*v) } else { Err("expected a number".into()) } }
    pub fn data(&self) -> Res<&Arc<Vec<u8>>> { if let Value::Bytes(b) = self { Ok(b) } else { Err("expected bytes".into()) } }
    pub fn text(&self) -> Res<&str> { utf8(self.data()?) }
}

/// What an operation touches besides its inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Touch { Nothing, Reads, Writes, Outside }

pub struct Op { pub name: &'static str, pub inputs: &'static [Type], pub output: Type, pub touch: Touch, pub about: &'static str }

use Touch::*;
use Type::*;
const fn op(name: &'static str, inputs: &'static [Type], output: Type, touch: Touch, about: &'static str) -> Op { Op { name, inputs, output, touch, about } }

pub static OPS: [Op; 46] = [
    op("buffer.new", &[Int], Bytes, Nothing, "zero bytes of the given length"),
    op("buffer.length", &[Bytes], Int, Nothing, "number of bytes"),
    op("buffer.get", &[Bytes, Int], Int, Nothing, "one byte by position"),
    op("buffer.has", &[Bytes, Int], Int, Nothing, "1 if the position exists"),
    op("buffer.set", &[Bytes, Int, Int], Bytes, Nothing, "the bytes with one position replaced"),
    op("file.read", &[Path], Bytes, Reads, "contents of a file"),
    op("file.write", &[Path, Bytes], Int, Writes, "replace or create a file; returns its size"),
    op("path.exists", &[Path], Int, Reads, "1 if a file or directory exists"),
    op("path.is_directory", &[Path], Int, Reads, "1 if a directory exists"),
    op("file.remove", &[Path], Int, Writes, "delete one file"),
    op("file.move", &[Path, Path], Int, Writes, "move a file, replacing a destination file"),
    op("directory.create", &[Path], Int, Writes, "create one directory"),
    op("directory.remove", &[Path], Int, Writes, "delete one empty directory"),
    op("directory.list", &[Path], List, Reads, "sorted names in a directory"),
    op("list.length", &[List], Int, Nothing, "number of items"),
    op("list.has", &[List, Int], Int, Nothing, "1 if the position exists"),
    op("list.get", &[List, Int], Bytes, Nothing, "one item by position"),
    op("list.append", &[List, Bytes], List, Nothing, "the list with one more item"),
    op("number.next", &[Int], Int, Nothing, "the number plus one"),
    op("path.join", &[Path, Bytes], Path, Nothing, "a path inside a directory"),
    op("text.concat", &[Bytes, Bytes], Bytes, Nothing, "two texts joined"),
    op("text.ends_with", &[Bytes, Bytes], Int, Nothing, "1 if the text has the ending"),
    op("json.get", &[Bytes, Bytes], Bytes, Nothing, "a JSON field or element, as JSON"),
    op("json.text", &[Bytes], Bytes, Nothing, "the text of a JSON string"),
    op("process.run", &[Bytes, Bytes], Process, Outside, "run a program: JSON request, standard input"),
    op("process.pipeline", &[Bytes, Bytes], Process, Outside, "run programs joined by pipes"),
    op("process.stdout", &[Process], Bytes, Nothing, "standard output"),
    op("process.stderr", &[Process], Bytes, Nothing, "standard error"),
    op("process.code", &[Process], Int, Nothing, "exit code"),
    op("network.http", &[Bytes], Http, Outside, "send an HTTP request given as JSON"),
    op("network.status", &[Http], Int, Nothing, "HTTP status"),
    op("network.ok", &[Http], Int, Nothing, "1 for a successful HTTP status"),
    op("network.body", &[Http], Bytes, Nothing, "HTTP body"),
    op("network.require_body", &[Http], Bytes, Nothing, "HTTP body, failing on an error status"),
    op("system.info", &[Bytes], Bytes, Outside, "platform, machine, cpu_count, cwd or pid, as JSON"),
    op("port.read", &[Int], Int, Outside, "one byte from a device port; only without an operating system"),
    op("port.write", &[Int, Int], Int, Outside, "send one byte to a device port; only without an operating system"),
    op("port.read_word", &[Int], Int, Outside, "two bytes from a device port; only without an operating system"),
    op("port.write_word", &[Int, Int], Int, Outside, "send two bytes to a device port; only without an operating system"),
    op("memory.read", &[Int], Int, Outside, "one byte of physical memory; only without an operating system"),
    op("memory.write", &[Int, Int], Int, Outside, "set one byte of physical memory; only without an operating system"),
    op("cpu.read", &[Bytes], Int, Outside, "a control register of the CPU; only without an operating system"),
    op("cpu.write", &[Bytes, Int], Int, Outside, "set a control register of the CPU; only without an operating system"),
    op("record.pack", &[Bytes, Int], Record, Nothing, "bytes and a number in one value"),
    op("record.buffer", &[Record], Bytes, Nothing, "the bytes of a record"),
    op("record.value", &[Record], Int, Nothing, "the number of a record"),
];

pub fn find(name: &str) -> Option<usize> { OPS.iter().position(|o| o.name == name) }

/// A portable relative path, with repeated separators and "." removed.
pub fn normalize(name: &str) -> Res<String> {
    let parts: Vec<&str> = name.split('/').filter(|p| !p.is_empty() && *p != ".").collect();
    if name.starts_with('/') || name.contains(['\0', '\\', ':']) || parts.contains(&"..") {
        return Err("paths must be relative, inside the root and use /".into());
    }
    if parts.is_empty() { return Err("path must name a file".into()); }
    Ok(parts.join("/"))
}

pub fn items(data: &[u8]) -> Res<Vec<&[u8]>> {
    match data.split_last() {
        None => Ok(vec![]),
        Some((0, body)) => Ok(body.split(|b| *b == 0).collect()),
        _ => Err("a list needs a zero byte after every item".into()),
    }
}

/// One item, without building the whole list.
fn item(data: &[u8], i: i64) -> Res<Option<&[u8]>> {
    let Some((last, body)) = data.split_last() else { return Ok(None) };
    if *last != 0 { return Err("a list needs a zero byte after every item".into()); }
    Ok(usize::try_from(i).ok().and_then(|i| body.split(|b| *b == 0).nth(i)))
}

fn record(data: &[u8]) -> Res<(&[u8], i64)> {
    if data.len() < 12 || data[..4] != *b"TPR1" { return Err("invalid record".into()); }
    Ok((&data[12..], i64::from_le_bytes(data[4..12].try_into().unwrap())))
}

fn bounded(data: Vec<u8>) -> Res<Value> {
    if data.len() > MAX_BYTES { Err("value exceeds 16 MiB".into()) } else { Ok(Value::bytes(data)) }
}

/// Runs one operation. Arguments are taken by value so that an unshared buffer is changed in place.
pub fn call(op: usize, x: Vec<Value>, world: &mut dyn World) -> Res<Value> {
    let o = &OPS[op];
    if x.len() != o.inputs.len() { return Err(format!("{}: wrong number of inputs", o.name)); }
    perform(o.name, x, world).map_err(|e| format!("{}: {e}", o.name))
}

fn perform(op: &str, mut x: Vec<Value>, world: &mut dyn World) -> Res<Value> {
    let at = |i: i64, n: usize| usize::try_from(i).ok().filter(|i| *i < n).ok_or("position out of range".to_string());
    let path = |v: &Value| normalize(v.text()?);
    let int = |v: i64| Ok(Value::Int(v));
    let data = match op {
        "buffer.new" => vec![0; at(x[0].int()?, MAX_BYTES + 1)?],
        "buffer.length" => return int(x[0].data()?.len() as i64),
        "buffer.get" => { let b = x[0].data()?; return int(b[at(x[1].int()?, b.len())?] as i64); }
        "buffer.has" => return int((0..x[0].data()?.len() as i64).contains(&x[1].int()?) as i64),
        "buffer.set" => {
            let (v, i) = (u8::try_from(x[2].int()?).map_err(|_| "a byte must be in 0..255")?, x[1].int()?);
            let Value::Bytes(mut b) = x.swap_remove(0) else { return Err("expected bytes".into()) };
            let i = at(i, b.len())?;
            Arc::make_mut(&mut b)[i] = v;
            return Ok(Value::Bytes(b));
        }
        "file.read" => return Ok(Value::Bytes(world.read(&path(&x[0])?)?)),
        "file.write" => { let b = x[1].data()?; world.write(&path(&x[0])?, b)?; return int(b.len() as i64); }
        "path.exists" => return int(world.exists(&path(&x[0])?)? as i64),
        "path.is_directory" => return int(world.directory(&path(&x[0])?)? as i64),
        "file.remove" => { world.remove(&path(&x[0])?)?; return int(1); }
        "file.move" => { world.rename(&path(&x[0])?, &path(&x[1])?)?; return int(1); }
        "directory.create" => { world.create(&path(&x[0])?)?; return int(1); }
        "directory.remove" => { world.remove_directory(&path(&x[0])?)?; return int(1); }
        "directory.list" => world.list(&path(&x[0])?)?.iter().flat_map(|n| n.bytes().chain([0])).collect(),
        "list.length" => return int(items(x[0].data()?)?.len() as i64),
        "list.has" => return int(item(x[0].data()?, x[1].int()?)?.is_some() as i64),
        "list.get" => item(x[0].data()?, x[1].int()?)?.ok_or("position out of range")?.to_vec(),
        "list.append" => {
            let item = x.pop().unwrap();
            let Value::Bytes(mut list) = x.pop().unwrap() else { return Err("expected a list".into()) };
            if list.last().is_some_and(|b| *b != 0) || item.data()?.contains(&0) { return Err("items cannot contain a zero byte".into()); }
            if list.len() + item.data()?.len() >= MAX_BYTES { return Err("value exceeds 16 MiB".into()); }
            let l = Arc::make_mut(&mut list);
            l.extend_from_slice(item.data()?);
            l.push(0);
            return Ok(Value::Bytes(list));
        }
        "number.next" => return int(x[0].int()?.checked_add(1).ok_or("number too large")?),
        "path.join" => format!("{}/{}", path(&x[0])?, path(&x[1])?).into_bytes(),
        "text.concat" => {
            let (a, b) = (x.remove(0), x.pop().unwrap());
            a.text()?;
            b.text()?;
            let Value::Bytes(mut a) = a else { unreachable!() };
            if a.len() + b.data()?.len() > MAX_BYTES { return Err("value exceeds 16 MiB".into()); }
            Arc::make_mut(&mut a).extend_from_slice(b.data()?);
            return Ok(Value::Bytes(a));
        }
        "text.ends_with" => return int(x[0].text()?.ends_with(x[1].text()?) as i64),
        "json.get" => {
            let (value, key) = (Json::parse_strict(x[0].text()?)?, x[1].text()?);
            let found = match &value {
                Json::Obj(_) => value.get(key),
                Json::Arr(a) if !key.is_empty() && key.bytes().all(|c| c.is_ascii_digit()) => key.parse::<usize>().ok().and_then(|i| a.get(i)),
                _ => return Err("needs an object and a field, or a list and a position".into()),
            };
            found.ok_or("no such field or position")?.dump(false)?.into_bytes()
        }
        "json.text" => Json::parse_strict(x[0].text()?)?.str()?.as_bytes().to_vec(),
        "process.run" | "process.pipeline" | "network.http" | "system.info" => {
            let args = x.iter().map(|v| v.data().map(|d| &d[..])).collect::<Res<Vec<_>>>()?;
            world.outside(op, &args)?
        }
        "port.read" | "port.write" | "port.read_word" | "port.write_word" | "memory.read" | "memory.write" | "cpu.read" | "cpu.write" => {
            // Numbers travel as decimal text, like every other observed value.
            let args = x.iter().map(|v| match v { Value::Int(v) => v.to_string().into_bytes(), Value::Bytes(b) => b.to_vec() }).collect::<Vec<_>>();
            let result = world.outside(op, &args.iter().map(|a| &a[..]).collect::<Vec<_>>())?;
            return int(utf8(&result)?.parse().map_err(|_| "expected a number")?);
        }
        #[cfg(not(feature = "std"))]
        _ if op.starts_with("process.") || op.starts_with("network.") => return Err("needs an operating system".into()),
        #[cfg(feature = "std")]
        "process.stdout" | "process.stderr" => process::decode(x[0].data()?)?.stream(&op[8..])?,
        #[cfg(feature = "std")]
        "process.code" => {
            // A signal is reported as 128 plus its number.
            let code = process::decode(x[0].data()?)?.code;
            return i64::try_from(if code >= 0 { code } else { 128 - code }).map(Value::Int).map_err(|_| "exit code is out of range".into());
        }
        #[cfg(feature = "std")]
        "network.status" | "network.ok" | "network.body" | "network.require_body" => {
            let (status, body) = http::decode(x[0].data()?)?;
            let ok = (200..300).contains(&status);
            match op {
                "network.status" => return int(status as i64),
                "network.ok" => return int(ok as i64),
                "network.require_body" if !ok => return Err(format!("HTTP status {status}")),
                _ => body,
            }
        }
        "record.pack" => [&b"TPR1"[..], &x[1].int()?.to_le_bytes(), x[0].data()?].concat(),
        "record.buffer" => record(x[0].data()?)?.0.to_vec(),
        "record.value" => return int(record(x[0].data()?)?.1),
        _ => unreachable!("{op}"),
    };
    bounded(data)
}
