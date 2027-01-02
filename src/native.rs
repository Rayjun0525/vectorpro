//! Real files, processes and network, confined to one root directory.
use crate::ops::{normalize, MAX_BYTES};
use crate::world::World;
use crate::{http, json::{s, utf8, Json}, process, Res};
use std::collections::VecDeque;
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

/// Without a root, pure calculations still run and everything else is refused.
pub struct Native { root: Option<PathBuf> }

fn io(e: std::io::Error) -> String { e.to_string() }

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

/// Names that Windows gives to devices or silently changes, so that data written there would be lost.
#[cfg(any(windows, test))]
fn reserved(name: &str) -> bool {
    let stem = name.split('.').next().unwrap().trim_end().to_ascii_lowercase();
    let port = |p: &str| stem.strip_prefix(p).is_some_and(|n| n.chars().count() == 1 && "123456789¹²³".contains(n));
    ["con", "prn", "aux", "nul", "conin$", "conout$"].contains(&&stem[..]) || port("com") || port("lpt") || name.ends_with(['.', ' ']) || name.contains(['<', '>', '"', '|', '?', '*'])
}

pub fn inside(root: &Path, name: &str) -> Res<PathBuf> {
    let name = normalize(name)?;
    #[cfg(windows)]
    if let Some(part) = name.split('/').find(|p| reserved(p)) { return Err(format!("{part:?} is not a usable name on Windows")); }
    let path = resolve(root, &name)?;
    if path.starts_with(root) { Ok(path) } else { Err("path escapes the host root".into()) }
}

fn not_directory(p: &Path) -> Res<()> { if p.is_dir() { Err("is a directory".into()) } else { Ok(()) } }

impl Native {
    pub fn new(root: Option<&Path>) -> Res<Native> {
        let Some(root) = root else { return Ok(Native { root: None }) };
        let root = root.canonicalize().map_err(|e| format!("root {}: {e}", root.display()))?;
        // Windows returns \\?\\C:\dir, which many child programs reject as a working directory.
        #[cfg(windows)]
        let root = match root.to_str().and_then(|r| r.strip_prefix(r"\\?\")) {
            Some(r) if !r.starts_with("UNC") => PathBuf::from(r),
            _ => root,
        };
        if !root.is_dir() { return Err("the root must be a directory".into()); }
        Ok(Native { root: Some(root) })
    }
    fn root(&self) -> Res<&Path> { self.root.as_deref().ok_or_else(|| "this function needs --root DIRECTORY".into()) }
    fn path(&self, name: &str) -> Res<PathBuf> { inside(self.root()?, name) }
    fn metadata(&self, path: &str) -> Res<Option<fs::Metadata>> {
        match self.path(path)?.metadata() {
            Ok(m) => Ok(Some(m)),
            Err(e) if matches!(e.kind(), std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory) => Ok(None),
            Err(e) => Err(io(e)),
        }
    }
}

impl World for Native {
    fn read(&mut self, path: &str) -> Res<Arc<Vec<u8>>> {
        let mut data = vec![];
        fs::File::open(self.path(path)?).map_err(io)?.take(MAX_BYTES as u64 + 1).read_to_end(&mut data).map_err(io)?;
        if data.len() > MAX_BYTES { return Err("file exceeds 16 MiB".into()); }
        Ok(Arc::new(data))
    }
    fn write(&mut self, path: &str, data: &Arc<Vec<u8>>) -> Res<()> { fs::write(self.path(path)?, &data[..]).map_err(io) }
    fn exists(&mut self, path: &str) -> Res<bool> { Ok(self.metadata(path)?.is_some()) }
    fn directory(&mut self, path: &str) -> Res<bool> { Ok(self.metadata(path)?.is_some_and(|m| m.is_dir())) }
    fn remove(&mut self, path: &str) -> Res<()> { let p = self.path(path)?; not_directory(&p)?; fs::remove_file(p).map_err(io) }
    fn rename(&mut self, from: &str, to: &str) -> Res<()> {
        let (a, b) = (self.path(from)?, self.path(to)?);
        not_directory(&a)?;
        not_directory(&b)?;
        fs::rename(a, b).map_err(io)
    }
    fn create(&mut self, path: &str) -> Res<()> { fs::create_dir(self.path(path)?).map_err(io) }
    fn remove_directory(&mut self, path: &str) -> Res<()> { fs::remove_dir(self.path(path)?).map_err(io) }
    fn list(&mut self, path: &str) -> Res<Vec<String>> {
        let mut names = fs::read_dir(self.path(path)?).map_err(io)?
            .map(|e| e.map_err(io)?.file_name().into_string().map_err(|_| "a name is not valid Unicode".to_string()))
            .collect::<Res<Vec<_>>>()?;
        names.sort_unstable();
        Ok(names)
    }
    fn outside(&mut self, op: &str, args: &[&[u8]]) -> Res<Vec<u8>> {
        let root = self.root()?;
        match op {
            "process.run" => process::run(root, args[0], args[1]),
            "process.pipeline" => process::pipeline(root, args[0], args[1]),
            "network.http" => http::run(args[0]),
            "port.read" | "port.write" | "port.read_word" | "port.write_word" | "memory.read" | "memory.write" | "cpu.read" | "cpu.write" => Err("the operating system keeps this to itself; run the program without one".into()),
            _ => system(utf8(args[0])?, root),
        }
    }
}

fn system(query: &str, root: &Path) -> Res<Vec<u8>> {
    let value = match query {
        "platform" => s(std::env::consts::OS),
        "machine" => s(std::env::consts::ARCH),
        "cpu_count" => Json::Int(std::thread::available_parallelism().map_or(1, |n| n.get() as i128)),
        "cwd" => s(root.to_str().ok_or("the root is not valid Unicode")?),
        "pid" => Json::Int(std::process::id() as i128),
        _ => return Err("unknown query".into()),
    };
    Ok(value.dump(false)?.into_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_are_portable_and_relative() {
        assert_eq!(normalize("./a//b/./c/").unwrap(), "a/b/c");
        for bad in ["", ".", "/", "/a", "..", "a/../b", "a\0", "a\\b", "c:x"] { assert!(normalize(bad).is_err(), "{bad:?}"); }
    }

    #[test]
    fn device_names_are_known() {
        for bad in ["nul", "NUL.txt", "com1", "lpt9.a", "con .b", "a.", "b ", "x?"] { assert!(reserved(bad), "{bad}"); }
        for good in ["null", "com", "com10", "console", "a.nul", ".hidden", "안녕.txt"] { assert!(!reserved(good), "{good}"); }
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
