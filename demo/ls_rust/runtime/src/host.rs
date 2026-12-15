//! Native host operations: the supplied execution semantics (`vectorpro/host.py`).
//!
//! These are the machine's "instructions" (read a file, list a directory,
//! index a buffer), not learned procedures. Only the subset of `HostContext`
//! needed so far is ported; any other operation is reported as unsupported
//! instead of being approximated. Checks mirror the Python host: portable
//! relative paths only, no escape from the root, byte limits, handle widths.

use std::collections::HashMap;
use std::fs;
use std::path::{Component, Path, PathBuf};

const MAX_BUFFER_BYTES: usize = 16 * 1024 * 1024;

/// (arity, returns a buffer/path handle)
fn signature(op: &str) -> Option<(usize, bool)> {
    Some(match op {
        "buffer.new" => (1, true),
        "buffer.length" => (1, false),
        "buffer.get" => (2, false),
        "buffer.set" => (3, false),
        "file.read" => (1, true),
        "file.write" => (2, false),
        "path.exists" => (1, false),
        "directory.list" => (1, true),
        "list.length" => (1, false),
        "list.get" => (2, true),
        "list.at" => (2, true),
        "list.next" => (2, false),
        "text.append" => (2, true),
        "list.append" => (2, true),
        "text.concat" => (2, true),
        "text.starts_with" => (2, false),
        "text.ends_with" => (2, false),
        "text.byte" => (1, true),
        "directory.entries" => (1, true),
        _ => return None,
    })
}

pub fn arity(op: &str) -> Option<usize> {
    signature(op).map(|s| s.0)
}

/// `MemoryHostContext.normalize`: a portable relative POSIX path, or an error.
pub fn normalize(name: &str) -> Result<String, String> {
    let bad = name.is_empty() || name.contains('\0') || name.starts_with('/') || name.contains('\\') || name.contains(':');
    let parts: Vec<&str> = name.split('/').filter(|p| !p.is_empty() && *p != ".").collect();
    if bad || parts.iter().any(|p| *p == "..") {
        return Err("virtual paths must be portable relative paths".into());
    }
    if parts.is_empty() {
        return Err("virtual path must name a file".into());
    }
    Ok(parts.join("/"))
}

pub struct Host {
    root: PathBuf,
    pub buffers: HashMap<u64, Vec<u8>>,
    next_handle: u64,
    live_bytes: usize,
    collect_at: usize,
    /// Buffers known to hold valid UTF-8 (made from valid texts), so validation
    /// is not repeated on every concatenation. A cache only: results are unchanged.
    utf8_known: std::collections::HashSet<u64>,
}

const FIRST_COLLECTION: usize = 32 * 1024 * 1024;

impl Host {
    pub fn new(root: &Path) -> Result<Host, String> {
        let root = fs::canonicalize(root).map_err(|e| format!("host root {}: {e}", root.display()))?;
        Ok(Host { root, buffers: HashMap::new(), next_handle: 1, live_bytes: 0, collect_at: FIRST_COLLECTION,
                  utf8_known: std::collections::HashSet::new() })
    }

    pub fn put(&mut self, data: Vec<u8>) -> Result<u64, String> {
        if data.len() > MAX_BUFFER_BYTES {
            return Err("buffer exceeds configured byte limit".into());
        }
        let handle = self.next_handle;
        self.next_handle += 1;
        self.live_bytes += data.len();
        self.buffers.insert(handle, data);
        Ok(handle)
    }

    /// Memory management (not part of the Python semantics, which never frees):
    /// whether enough has been allocated since the last collection.
    pub fn wants_collection(&self) -> bool {
        self.live_bytes >= self.collect_at
    }

    /// Conservative collection: keep every buffer whose handle number appears in
    /// `roots` (all live register values). Handles are never reused, so a wrongly
    /// freed buffer would fail loudly as an unknown handle, never alias new data.
    pub fn collect(&mut self, roots: &std::collections::HashSet<u64>) {
        self.buffers.retain(|handle, _| roots.contains(handle));
        self.utf8_known.retain(|handle| roots.contains(handle));
        self.live_bytes = self.buffers.values().map(|b| b.len()).sum();
        self.collect_at = FIRST_COLLECTION.max(2 * self.live_bytes);
    }

    fn buffer(&self, handle: u64) -> Result<&Vec<u8>, String> {
        self.buffers.get(&handle).ok_or_else(|| format!("unknown buffer handle {handle}"))
    }

    fn utf8(&self, handle: u64) -> Result<String, String> {
        String::from_utf8(self.buffer(handle)?.clone()).map_err(|_| "invalid UTF-8 text".to_string())
    }

    /// `HostContext._path`: resolve under the root (following links, like
    /// `Path.resolve(strict=False)`) and refuse anything that leaves it.
    fn path(&self, handle: u64) -> Result<PathBuf, String> {
        let relative = normalize(&self.utf8(handle)?)
            .map_err(|_| "file path escapes the host root or is not a portable relative path".to_string())?;
        let joined = self.root.join(relative);
        let mut existing = joined.clone();
        let mut tail = Vec::new();
        let resolved = loop {
            match fs::canonicalize(&existing) {
                Ok(base) => break tail.iter().rev().fold(base, |p: PathBuf, c: &std::ffi::OsString| p.join(c)),
                Err(_) => match (existing.file_name().map(|n| n.to_owned()), existing.parent()) {
                    (Some(name), Some(parent)) => {
                        tail.push(name);
                        existing = parent.to_path_buf();
                    }
                    _ => break joined.clone(),
                },
            }
        };
        if !resolved.starts_with(&self.root) || resolved.components().any(|c| c == Component::ParentDir) {
            return Err("file path escapes the host root".into());
        }
        Ok(resolved)
    }

    /// OS errors keep their kind so a CLI can report them like the C library.
    fn os_error(&self, path: &Path, error: std::io::Error) -> String {
        format!("os-error:{}:{}", error.raw_os_error().unwrap_or(0), path.display())
    }

    /// A NUL-terminated list's bytes, validated without copying.
    fn list_bytes(&self, handle: u64) -> Result<&Vec<u8>, String> {
        let data = self.buffer(handle)?;
        if !data.is_empty() && *data.last().unwrap() != 0 {
            return Err("lists require NUL-terminated items".into());
        }
        Ok(data)
    }

    fn list_items(&self, handle: u64) -> Result<Vec<Vec<u8>>, String> {
        let data = self.buffer(handle)?;
        if data.is_empty() {
            return Ok(Vec::new());
        }
        if *data.last().unwrap() != 0 {
            return Err("lists require NUL-terminated items".into());
        }
        Ok(data[..data.len() - 1].split(|&b| b == 0).map(|s| s.to_vec()).collect())
    }

    pub fn invoke(&mut self, op: &str, args: &[u64], width: usize) -> Result<u64, String> {
        let (n, returns_handle) = signature(op).ok_or_else(|| format!("host operation {op:?} is not supported by this runtime yet"))?;
        if args.len() != n {
            return Err(format!("{op} expects {n} arguments"));
        }
        let limit = if width >= 64 { u64::MAX } else { (1u64 << width) - 1 };
        if returns_handle && self.next_handle > limit {
            return Err("register width cannot represent another buffer handle".into());
        }
        let result = match op {
            "buffer.new" => {
                if args[0] as usize > MAX_BUFFER_BYTES {
                    return Err("buffer exceeds configured byte limit".into());
                }
                self.put(vec![0; args[0] as usize])?
            }
            "buffer.length" => self.buffer(args[0])?.len() as u64,
            "buffer.get" => *self.buffer(args[0])?.get(args[1] as usize).ok_or("buffer index out of range")? as u64,
            "buffer.set" => {
                let value = u8::try_from(args[2]).map_err(|_| "byte value out of range")?;
                let buffer = self.buffers.get_mut(&args[0]).ok_or("unknown buffer handle")?;
                *buffer.get_mut(args[1] as usize).ok_or("buffer index out of range")? = value;
                args[2]
            }
            "file.read" => {
                let path = self.path(args[0])?;
                let data = fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                self.put(data)?
            }
            "file.write" => {
                let path = self.path(args[0])?;
                let data = self.buffer(args[1])?.clone();
                if (data.len() as u64) > limit {
                    return Err("register width cannot represent the write count".into());
                }
                fs::write(&path, &data).map_err(|e| format!("{}: {e}", path.display()))?;
                data.len() as u64
            }
            "path.exists" => self.path(args[0])?.exists() as u64,
            "directory.list" | "directory.entries" => {
                let path = self.path(args[0])?;
                let mut names = Vec::new();
                for entry in fs::read_dir(&path).map_err(|e| self.os_error(&path, e))? {
                    let name = entry.map_err(|e| self.os_error(&path, e))?.file_name();
                    names.push(name.into_string().map_err(|n| format!("non-UTF-8 file name {n:?}"))?);
                }
                if op == "directory.entries" {
                    // The POSIX readdir view: "." and ".." are entries too.
                    names.extend([".".to_string(), "..".to_string()]);
                }
                names.sort(); // byte order of UTF-8 = code point order, as Python's sorted()
                let mut data = Vec::new();
                for name in names {
                    data.extend_from_slice(name.as_bytes());
                    data.push(0);
                    if data.len() > MAX_BUFFER_BYTES {
                        return Err("directory listing exceeds configured byte limit".into());
                    }
                }
                self.put(data)?
            }
            "list.length" => {
                let data = self.list_bytes(args[0])?;
                data.iter().filter(|&&b| b == 0).count() as u64
            }
            "list.get" => {
                let data = self.list_bytes(args[0])?;
                // Items are the NUL-terminated pieces; an empty list has none.
                let item = if data.is_empty() { None } else { data[..data.len() - 1].split(|&b| b == 0).nth(args[1] as usize) }
                    .ok_or("list index out of range")?
                    .to_vec();
                self.put(item)?
            }
            "list.at" | "list.next" => {
                // Cursor access: args[1] is the byte offset where an item starts;
                // the cost is the item's length, not its position in the list.
                let data = self.list_bytes(args[0])?;
                let offset = usize::try_from(args[1]).ok().filter(|&o| o < data.len() && (o == 0 || data[o - 1] == 0))
                    .ok_or("list offset is not the start of an item")?;
                let end = offset + data[offset..].iter().position(|&b| b == 0).expect("NUL-terminated list");
                if op == "list.at" {
                    let item = data[offset..end].to_vec();
                    self.put(item)?
                } else {
                    (end + 1) as u64
                }
            }
            "text.append" => {
                // In place: the first text grows and keeps its handle, so a growing
                // result is never copied. Both sides must be UTF-8 text.
                if args[0] == args[1] {
                    return Err("text.append needs two different buffers".into());
                }
                for handle in [args[0], args[1]] {
                    if !self.utf8_known.contains(&handle) && std::str::from_utf8(self.buffer(handle)?).is_err() {
                        return Err("invalid UTF-8 text".into());
                    }
                }
                let right = self.buffer(args[1])?.clone();
                let left = self.buffers.get_mut(&args[0]).expect("checked above");
                if left.len() + right.len() > MAX_BUFFER_BYTES {
                    return Err("buffer exceeds configured byte limit".into());
                }
                left.extend_from_slice(&right);
                self.live_bytes += right.len();
                self.utf8_known.insert(args[0]);
                args[0]
            }
            "list.append" => {
                self.list_items(args[0])?; // validates the list encoding
                let value = self.buffer(args[1])?.clone();
                if value.contains(&0) {
                    return Err("list items cannot contain NUL".into());
                }
                let mut data = self.buffer(args[0])?.clone();
                data.extend_from_slice(&value);
                data.push(0);
                self.put(data)?
            }
            "text.byte" => {
                if args[0] >= 128 {
                    return Err("text.byte makes one ASCII byte (0..127), a valid UTF-8 text".into());
                }
                let handle = self.put(vec![args[0] as u8])?;
                self.utf8_known.insert(handle);
                handle
            }
            "text.starts_with" | "text.ends_with" => {
                let (text, part) = (self.utf8(args[0])?, self.utf8(args[1])?);
                (if op == "text.starts_with" { text.starts_with(&part) } else { text.ends_with(&part) }) as u64
            }
            "text.concat" => {
                let (left, right) = (self.buffer(args[0])?, self.buffer(args[1])?);
                for (handle, bytes) in [(args[0], left), (args[1], right)] {
                    if !self.utf8_known.contains(&handle) && std::str::from_utf8(bytes).is_err() {
                        return Err("invalid UTF-8 text".into());
                    }
                }
                let mut joined = Vec::with_capacity(left.len() + right.len());
                joined.extend_from_slice(left);
                joined.extend_from_slice(right);
                let handle = self.put(joined)?;
                self.utf8_known.insert(handle);
                handle
            }
            _ => unreachable!(),
        };
        if result > limit {
            return Err("register width cannot represent the host result".into());
        }
        Ok(result)
    }
}
