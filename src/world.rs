//! What programs can touch. Learning happens in `Memory`; only `native::Native` reaches real files.
#[cfg(not(feature = "std"))]
use crate::base::*;
use crate::ops::normalize;
use crate::Res;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Paths are already normalized.
pub trait World {
    fn read(&mut self, path: &str) -> Res<Arc<Vec<u8>>>;
    fn write(&mut self, path: &str, data: &Arc<Vec<u8>>) -> Res<()>;
    fn exists(&mut self, path: &str) -> Res<bool>;
    fn directory(&mut self, path: &str) -> Res<bool>;
    fn remove(&mut self, path: &str) -> Res<()>;
    fn rename(&mut self, from: &str, to: &str) -> Res<()>;
    fn create(&mut self, path: &str) -> Res<()>;
    fn remove_directory(&mut self, path: &str) -> Res<()>;
    fn list(&mut self, path: &str) -> Res<Vec<String>>;
    fn outside(&mut self, op: &str, args: &[&[u8]]) -> Res<Vec<u8>>;
}

/// Every file (contents) and directory (`None`) under the root.
pub type Files = BTreeMap<String, Option<Arc<Vec<u8>>>>;

/// A process, network or system call that an example observed.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Observed {
    pub op: String,
    pub args: Vec<Vec<u8>>,
    pub result: Vec<u8>,
    /// All files after the call, when it changed them.
    pub after: Option<Files>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Memory { pub files: Files, pub observed: Arc<Vec<Observed>>, pub used: usize }

pub fn parent(path: &str) -> Option<&str> { path.rsplit_once('/').map(|p| p.0) }

/// Checks a snapshot and adds the directories its paths imply.
pub fn complete(files: &mut Files) -> Res<()> {
    for path in files.keys().cloned().collect::<Vec<_>>() {
        if normalize(&path)? != path { return Err(format!("write {path:?} as {:?}", normalize(&path)?)); }
        let mut at = &path[..];
        while let Some(up) = parent(at) {
            if files.entry(up.to_string()).or_insert(None).is_some() { return Err(format!("{up:?} is both a file and a directory")); }
            at = up;
        }
    }
    Ok(())
}

impl Memory {
    pub fn new(files: Files, observed: Vec<Observed>) -> Memory { Memory { files, observed: Arc::new(observed), used: 0 } }
    fn place(&self, path: &str) -> Res<()> {
        match parent(path) {
            Some(p) if !matches!(self.files.get(p), Some(None)) => Err("the parent directory does not exist".into()),
            _ => Ok(()),
        }
    }
    fn children<'a>(&'a self, path: &str) -> impl Iterator<Item = &'a str> + 'a {
        let prefix = format!("{path}/");
        let skip = prefix.len();
        self.files.range(prefix.clone()..).map(|e| &e.0[..]).take_while(move |p| p.starts_with(&prefix)).map(move |p| &p[skip..])
    }
}

impl World for Memory {
    fn read(&mut self, path: &str) -> Res<Arc<Vec<u8>>> {
        self.files.get(path).cloned().flatten().ok_or_else(|| "no such file".into())
    }
    fn write(&mut self, path: &str, data: &Arc<Vec<u8>>) -> Res<()> {
        self.place(path)?;
        if matches!(self.files.get(path), Some(None)) { return Err("is a directory".into()); }
        self.files.insert(path.into(), Some(data.clone()));
        Ok(())
    }
    fn exists(&mut self, path: &str) -> Res<bool> { Ok(self.files.contains_key(path)) }
    fn directory(&mut self, path: &str) -> Res<bool> { Ok(matches!(self.files.get(path), Some(None))) }
    fn remove(&mut self, path: &str) -> Res<()> {
        if !matches!(self.files.get(path), Some(Some(_))) { return Err("no such file".into()); }
        self.files.remove(path);
        Ok(())
    }
    fn rename(&mut self, from: &str, to: &str) -> Res<()> {
        let Some(Some(data)) = self.files.get(from).cloned() else { return Err("no such file".into()) };
        self.write(to, &data)?;
        if from != to { self.files.remove(from); }
        Ok(())
    }
    fn create(&mut self, path: &str) -> Res<()> {
        self.place(path)?;
        if self.files.contains_key(path) { return Err("already exists".into()); }
        self.files.insert(path.into(), None);
        Ok(())
    }
    fn remove_directory(&mut self, path: &str) -> Res<()> {
        if !matches!(self.files.get(path), Some(None)) { return Err("no such directory".into()); }
        if self.children(path).next().is_some() { return Err("directory is not empty".into()); }
        self.files.remove(path);
        Ok(())
    }
    fn list(&mut self, path: &str) -> Res<Vec<String>> {
        if !matches!(self.files.get(path), Some(None)) { return Err("no such directory".into()); }
        let mut names: Vec<String> = self.children(path).filter(|p| !p.contains('/')).map(Into::into).collect();
        names.sort_unstable();
        Ok(names)
    }
    fn outside(&mut self, op: &str, args: &[&[u8]]) -> Res<Vec<u8>> {
        let o = self.observed.get(self.used).filter(|o| o.op == op && o.args.iter().map(|a| &a[..]).eq(args.iter().copied()))
            .ok_or("the example did not observe this call")?;
        let result = o.result.clone();
        if let Some(files) = &o.after { self.files = files.clone(); }
        self.used += 1;
        Ok(result)
    }
}
