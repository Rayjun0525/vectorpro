//! Native byte/handle interface. Handles are transient and never stored in program files.
use crate::json::{hex, utf8, Json};
use crate::machine::{mask, Word};
use crate::operations::OPERATIONS;
use crate::{http, process, Res};
use std::collections::VecDeque;
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

pub const MAX_BUFFER: usize = 16 * 1024 * 1024;

pub fn signature(op: &str) -> Option<(&'static str, &'static [&'static str], &'static str)> {
    OPERATIONS.iter().find(|r| r.0 == op).map(|r| (r.0, r.1, r.2))
}

pub struct Event { pub operation: &'static str, pub arguments: Vec<Word>, pub result: Word }

pub struct Host { pub root: PathBuf, buffers: Vec<Vec<u8>>, pub events: Vec<Event> }

fn io(e: std::io::Error) -> String { e.to_string() }

/// A portable relative path, with repeated separators and "." removed.
pub fn normalize(name: &str) -> Res<String> {
    let parts: Vec<&str> = name.split('/').filter(|p| !p.is_empty() && *p != ".").collect();
    if name.starts_with('/') || name.contains(['\0', '\\', ':']) || parts.contains(&"..") {
        return Err("paths must be portable relative paths inside the host root".into());
    }
    if parts.is_empty() { return Err("path must name a file".into()); }
    Ok(parts.join("/"))
}

/// Follows every existing symlink, like Path.resolve(); missing components are kept.
fn resolve(root: &Path, relative: &str) -> Res<PathBuf> {
    let (mut at, mut links) = (root.to_path_buf(), 0);
    let mut todo: VecDeque<std::ffi::OsString> = relative.split('/').map(Into::into).collect();
    while let Some(part) = todo.pop_front() {
        if part == ".." { at.pop(); continue; }
        let next = at.join(&part);
        if !next.symlink_metadata().is_ok_and(|m| m.file_type().is_symlink()) { at = next; continue; }
        links += 1;
        if links > 40 { return Err("too many symbolic links".into()); }
        let target = fs::read_link(&next).map_err(io)?;
        let mut parts = vec![];
        for c in target.components() {
            match c {
                Component::Prefix(p) => at = PathBuf::from(p.as_os_str()),
                Component::RootDir => at.push(Component::RootDir),
                Component::CurDir => {}
                Component::ParentDir | Component::Normal(_) => parts.push(c.as_os_str().to_owned()),
            }
        }
        for p in parts.into_iter().rev() { todo.push_front(p); }
    }
    Ok(at)
}

pub fn inside(root: &Path, name: &str) -> Res<PathBuf> {
    let path = resolve(root, &normalize(name)?)?;
    if path.starts_with(root) { Ok(path) } else { Err("path escapes the host root".into()) }
}

fn list_items(data: &[u8]) -> Res<Vec<&[u8]>> {
    match data.split_last() {
        None => Ok(vec![]),
        Some((0, body)) => Ok(body.split(|b| *b == 0).collect()),
        _ => Err("lists require NUL-terminated items".into()),
    }
}

fn record(data: &[u8]) -> Res<(&[u8], u64)> {
    let word = |at: usize| u64::from_le_bytes(data[at..at + 8].try_into().unwrap());
    if data.len() < 20 || data[..4] != *b"VPR1" || word(4) != data.len() as u64 - 20 { return Err("invalid record encoding".into()); }
    Ok((&data[20..], word(12)))
}

impl Host {
    pub fn new(root: &Path) -> Res<Host> {
        let root = root.canonicalize().map_err(|e| format!("host root {}: {e}", root.display()))?;
        // Windows returns \\?\C:\dir, which many child programs reject as a working directory.
        #[cfg(windows)]
        let root = match root.to_str().and_then(|r| r.strip_prefix(r"\\?\")) {
            Some(r) if !r.starts_with("UNC") => PathBuf::from(r),
            _ => root,
        };
        if !root.is_dir() { return Err("host root must be a directory".into()); }
        Ok(Host { root, buffers: vec![], events: vec![] })
    }
    pub fn put(&mut self, data: Vec<u8>) -> Res<Word> {
        if data.len() > MAX_BUFFER { return Err("buffer exceeds configured byte limit".into()); }
        self.buffers.push(data);
        Ok(self.buffers.len() as Word)
    }
    pub fn handles(&self) -> usize { self.buffers.len() }
    fn slot(&self, handle: Word) -> Res<usize> {
        match usize::try_from(handle) {
            Ok(h) if h >= 1 && h <= self.buffers.len() => Ok(h - 1),
            _ => Err(format!("unknown buffer handle {handle}")),
        }
    }
    pub fn buffer(&self, handle: Word) -> Res<&[u8]> { Ok(&self.buffers[self.slot(handle)?]) }
    fn text(&self, handle: Word) -> Res<&str> { utf8(self.buffer(handle)?) }
    fn path(&self, handle: Word) -> Res<PathBuf> { inside(&self.root, self.text(handle)?) }

    pub fn invoke(&mut self, op: &'static str, x: &[Word], width: u32) -> Res<Word> {
        let limit = mask(width);
        let (_, inputs, output) = signature(op).ok_or("unknown host operation")?;
        if x.len() != inputs.len() { return Err(format!("{op} received the wrong number of inputs")); }
        if output != "value" && self.buffers.len() as Word + 1 > limit {
            return Err("register width cannot represent another buffer handle".into());
        }
        let result = self.perform(op, x, limit).map_err(|e| format!("{op}: {e}"))?;
        if result > limit { return Err(format!("{op}: register width cannot represent the host result")); }
        self.events.push(Event { operation: op, arguments: x.to_vec(), result });
        Ok(result)
    }

    fn perform(&mut self, op: &str, x: &[Word], limit: Word) -> Res<Word> {
        let at = |i: Word, n: usize| usize::try_from(i).ok().filter(|i| *i < n).ok_or("index out of range".to_string());
        let file_only = |p: &Path| if p.is_dir() { Err("is a directory".to_string()) } else { Ok(()) };
        let data = match op {
            "buffer.new" => {
                if x[0] > MAX_BUFFER as Word { return Err("buffer exceeds configured byte limit".into()); }
                vec![0; x[0] as usize]
            }
            "buffer.length" => return Ok(self.buffer(x[0])?.len() as Word),
            "buffer.get" => { let b = self.buffer(x[0])?; return Ok(b[at(x[1], b.len())?] as Word); }
            "buffer.set" => {
                let slot = self.slot(x[0])?;
                let i = at(x[1], self.buffers[slot].len())?;
                self.buffers[slot][i] = u8::try_from(x[2]).map_err(|_| "byte must be in 0..255")?;
                return Ok(x[2]);
            }
            "file.read" => {
                let mut data = vec![];
                fs::File::open(self.path(x[0])?).map_err(io)?.take(MAX_BUFFER as u64 + 1).read_to_end(&mut data).map_err(io)?;
                data
            }
            "file.write" => {
                let (path, data) = (self.path(x[0])?, self.buffer(x[1])?);
                if data.len() as Word > limit { return Err("register width cannot represent the write count".into()); }
                fs::write(path, data).map_err(io)?;
                return Ok(data.len() as Word);
            }
            "path.exists" => return match self.path(x[0])?.metadata() {
                Ok(_) => Ok(1),
                Err(e) if matches!(e.kind(), std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory) => Ok(0),
                Err(e) => Err(io(e)),
            },
            "file.remove" => { let p = self.path(x[0])?; file_only(&p)?; fs::remove_file(p).map_err(io)?; return Ok(1); }
            "file.move" => {
                let (a, b) = (self.path(x[0])?, self.path(x[1])?);
                file_only(&a)?;
                file_only(&b)?;
                fs::rename(a, b).map_err(io)?;
                return Ok(1);
            }
            "directory.create" => { fs::create_dir(self.path(x[0])?).map_err(io)?; return Ok(1); }
            "directory.remove" => { fs::remove_dir(self.path(x[0])?).map_err(io)?; return Ok(1); }
            "directory.list" => {
                let mut names = fs::read_dir(self.path(x[0])?).map_err(io)?
                    .map(|e| e.map_err(io)?.file_name().into_string().map_err(|_| "directory entry name is not valid Unicode".to_string()))
                    .collect::<Res<Vec<_>>>()?;
                names.sort_unstable();
                names.iter().flat_map(|n| n.bytes().chain([0])).collect()
            }
            "list.length" => return Ok(list_items(self.buffer(x[0])?)?.len() as Word),
            "list.get" => { let items = list_items(self.buffer(x[0])?)?; items[at(x[1], items.len())?].to_vec() }
            "list.append" => {
                let (list, item) = (self.buffer(x[0])?, self.buffer(x[1])?);
                list_items(list)?;
                if item.contains(&0) { return Err("list items cannot contain NUL".into()); }
                [list, item, &[0]].concat()
            }
            "path.join" => normalize(&format!("{}/{}", normalize(self.text(x[0])?)?, normalize(self.text(x[1])?)?))?.into_bytes(),
            "text.concat" => [self.text(x[0])?, self.text(x[1])?].concat().into_bytes(),
            "text.ends_with" => return Ok(self.text(x[0])?.ends_with(self.text(x[1])?) as Word),
            "json.get" => {
                let (value, key) = (Json::parse_strict(self.text(x[0])?)?, self.text(x[1])?);
                let found = match &value {
                    Json::Obj(_) => value.get(key),
                    Json::Arr(a) if !key.is_empty() && key.bytes().all(|c| c.is_ascii_digit()) => key.parse::<usize>().ok().and_then(|i| a.get(i)),
                    _ => return Err("JSON get requires an object field or nonnegative list index".into()),
                };
                found.ok_or("JSON field or index does not exist")?.dump(false)?.into_bytes()
            }
            "json.text" => Json::parse_strict(self.text(x[0])?)?.str().map_err(|e| format!("JSON text: {e}"))?.as_bytes().to_vec(),
            "process.run" => process::run(&self.root, self.buffer(x[0])?, self.buffer(x[1])?)?,
            "process.pipeline" => process::pipeline(&self.root, self.buffer(x[0])?, self.buffer(x[1])?)?,
            "process.stdout" | "process.stderr" => process::decode(self.buffer(x[0])?)?.stream(&op[8..])?,
            "process.code" => {
                // Negative POSIX signal exits are represented as 128 + signal.
                let code = process::decode(self.buffer(x[0])?)?.code;
                let code = if code >= 0 { Some(code) } else { code.checked_neg().and_then(|c| c.checked_add(128)) };
                return code.map(|c| c as Word).ok_or_else(|| "exit code is out of range".into());
            }
            "network.http" => http::run(self.buffer(x[0])?)?,
            "network.status" | "network.ok" | "network.body" | "network.require_body" => {
                let (status, body) = http::decode(self.buffer(x[0])?)?;
                let ok = (200..300).contains(&status);
                match op {
                    "network.status" => return Ok(status as Word),
                    "network.ok" => return Ok(ok as Word),
                    "network.require_body" if !ok => return Err(format!("HTTP status {status}")),
                    _ => body,
                }
            }
            "system.info" => self.system(x[0])?,
            "record.pack" => {
                let value = u64::try_from(x[1]).map_err(|_| "record value must fit uint64")?;
                let data = self.buffer(x[0])?;
                [b"VPR1", &(data.len() as u64).to_le_bytes()[..], &value.to_le_bytes(), data].concat()
            }
            "record.buffer" => record(self.buffer(x[0])?)?.0.to_vec(),
            "record.value" => return Ok(record(self.buffer(x[0])?)?.1 as Word),
            _ => return Err("unknown host operation".into()),
        };
        self.put(data)
    }

    fn system(&self, handle: Word) -> Res<Vec<u8>> {
        let value = match self.text(handle)? {
            "platform" => crate::json::s(match std::env::consts::OS { "linux" => "Linux", "windows" => "Windows", "macos" => "Darwin", o => o }),
            "machine" => crate::json::s(match (std::env::consts::OS, std::env::consts::ARCH) {
                ("windows", "x86_64") => "AMD64", ("windows", "aarch64") => "ARM64", ("macos", "aarch64") => "arm64", (_, a) => a }),
            "cpu_count" => Json::Int(cpu_count()),
            "cwd" => crate::json::s(self.root.to_str().ok_or("host root is not valid Unicode")?),
            "pid" => Json::Int(std::process::id() as i128),
            _ => return Err("unknown system query".into()),
        };
        Ok(value.dump(false)?.into_bytes())
    }

    pub fn effects(&self) -> Json {
        Json::Arr(self.events.iter().map(|e| crate::json::obj([
            ("operation", crate::json::s(e.operation)),
            ("arguments", Json::Arr(e.arguments.iter().map(|a| word(*a)).collect())),
            ("result", word(e.result)),
        ])).collect())
    }
    pub fn hex(&self, handle: Word) -> Res<Json> { Ok(crate::json::s(hex(self.buffer(handle)?))) }
}

pub fn word(v: Word) -> Json { i128::try_from(v).map(Json::Int).unwrap_or_else(|_| Json::BigInt(v.to_string())) }

fn cpu_count() -> i128 {
    #[cfg(unix)]
    {
        // Online processors, as os.cpu_count(); available_parallelism() would apply cgroup limits.
        let n = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
        if n > 0 { return n as i128; }
    }
    std::thread::available_parallelism().map_or(1, |n| n.get() as i128)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_are_portable_and_relative() {
        assert_eq!(normalize("./a//b/./c/").unwrap(), "a/b/c");
        for bad in ["", ".", "/", "/a", "..", "a/../b", "a\0", "a\\b", "c:x"] { assert!(normalize(bad).is_err(), "{bad:?}"); }
    }

    #[cfg(unix)]
    #[test]
    fn links_cannot_leave_the_root() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap().join("root");
        fs::create_dir(&root).unwrap();
        let link = |to: &str, name: &str| std::os::unix::fs::symlink(to, root.join(name)).unwrap();
        link("..", "up");
        link("/etc", "etc");
        link("self", "self");
        link("../root/file", "around");
        link("etc/passwd", "chain");
        for i in 0..45 { link(&format!("n{}", i + 1), &format!("n{i}")); }
        link("/etc/passwd", "n45");
        for bad in ["up", "up/x", "etc/passwd", "self", "chain", "n0", "n30"] { assert!(inside(&root, bad).is_err(), "{bad}"); }
        assert_eq!(inside(&root, "around").unwrap(), root.join("file"));
        assert_eq!(inside(&root, "missing/child").unwrap(), root.join("missing/child"));
    }
}
