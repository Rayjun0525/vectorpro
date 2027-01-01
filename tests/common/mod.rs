#![allow(dead_code)]
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use tensorpro::{file, json::Json, learn, lesson::{Case, Lesson}, native::Native, program::{Module, MAX_STEPS}, world::Files};

pub fn write(root: &Path, files: &Files) {
    for (path, data) in files {
        match data { None => std::fs::create_dir(root.join(path)).unwrap(), Some(d) => std::fs::write(root.join(path), &d[..]).unwrap() }
    }
}

/// Every file and directory that is really there.
pub fn snapshot(root: &Path) -> Files {
    fn walk(at: &Path, prefix: &str, out: &mut Files) {
        for e in std::fs::read_dir(at).unwrap() {
            let e = e.unwrap();
            let name = format!("{prefix}{}", e.file_name().to_str().unwrap());
            if e.file_type().unwrap().is_dir() { walk(&e.path(), &format!("{name}/"), out); out.insert(name, None); }
            else { out.insert(name, Some(Arc::new(std::fs::read(e.path()).unwrap()))); }
        }
    }
    let mut out = BTreeMap::new();
    walk(root, "", &mut out);
    out
}

/// Runs a case on real files and compares everything.
pub fn native(m: &Module, c: &Case) -> bool {
    // One generated name is a Windows device, which real files there cannot have.
    if cfg!(windows) && c.before.keys().chain(c.after.keys()).any(|p| p.split('/').any(|n| n == "nul")) { return true; }
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), &c.before);
    let output = m.run(m.functions.len() - 1, c.inputs.clone(), &mut Native::new(Some(dir.path())).unwrap(), &mut MAX_STEPS.clone());
    output == Ok(c.output.clone()) && snapshot(dir.path()) == c.after
}

pub struct Problem { pub lesson: Lesson, pub unseen: Vec<Case> }

pub fn problems(text: &str) -> Vec<Problem> {
    Json::parse(text).unwrap().arr().unwrap().iter().map(|p| {
        let lesson = Lesson::parse(&p.req("lesson").unwrap().dump(false).unwrap()).unwrap();
        let Json::Obj(mut f) = p.req("lesson").unwrap().clone() else { panic!() };
        for (k, v) in &mut f { if k == b"checks" { *v = p.req("unseen").unwrap().clone(); } }
        Problem { lesson, unseen: Lesson::parse(&Json::Obj(f).dump(false).unwrap()).unwrap().checks }
    }).collect()
}

/// What a saved and reloaded program is, which is what users run.
pub fn learned(lesson: &Lesson, library: &Module, seconds: u64) -> Result<Module, String> {
    let m = learn::learn(lesson, library, Duration::from_secs(seconds))?.module;
    let again = file::decode(&file::encode(&m).unwrap()).unwrap();
    assert_eq!(m, again);
    Ok(again)
}
