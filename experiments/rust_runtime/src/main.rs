//! Experimental interpreter for stored VectorPrograms. The program stays data: it is never
//! translated to native arithmetic. Learned cells run bit by bit through their stored tables.
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

type R<T> = Result<T, String>;
const NONE: usize = usize::MAX;

struct Step { op: usize, args: [usize; 3], dest: usize, test: usize, yes: usize, no: usize }
struct Program { steps: Vec<Step>, inputs: Vec<usize>, init: Vec<usize>, output: usize, extra: u32, budget: Option<u64> }
struct Unit { lsb: bool, map: bool, n_in: usize, n_out: u32, state0: usize, emit: bool, n_state: u32, table: Vec<(u128, usize)> }
enum Body { Unit(Unit), Program(Program), Host(String) }
struct Cap { arity: usize, body: Body }
struct Host { root: PathBuf, buffers: Vec<Vec<u8>> }

fn mask(w: u32) -> u128 { if w >= 128 { u128::MAX } else { (1 << w) - 1 } }
fn nums(v: &Value) -> Vec<f64> { v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect() }
/// One-hot row to index; an all-zero row selects nothing.
fn hot(v: &Value) -> usize { nums(v).iter().position(|x| *x > 0.5).unwrap_or(NONE) }

fn load(path: &str) -> R<(Vec<Cap>, HashMap<String, usize>)> {
    let data: Value = serde_json::from_str(&fs::read_to_string(path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let records = data["capabilities"].as_array().ok_or("no capabilities")?;
    let keys: Vec<Vec<f64>> = records.iter().map(|r| nums(&r["key"])).collect();
    // Same nearest-key addressing as Registry.resolve, done once at load.
    let nearest = |k: &[f64]| {
        let score = |c: &Vec<f64>| c.iter().zip(k).map(|(a, b)| a * b).sum::<f64>();
        (0..keys.len()).max_by(|&a, &b| score(&keys[a]).total_cmp(&score(&keys[b]))).unwrap()
    };
    let (mut caps, mut names) = (vec![], HashMap::new());
    for (i, r) in records.iter().enumerate() {
        let p = &r["provenance"];
        names.insert(r["plan"]["name"].as_str().unwrap().to_string(), i);
        let body = match p["kind"].as_str().unwrap() {
            "host" => Body::Host(p["operation"].as_str().unwrap().into()),
            "unit" => {
                let sig = nums(&p["signature"]);
                let (n_in, n_state, n_out) = (sig[0] as usize, sig[1] as u32, sig[2] as u32);
                let bits = |v: &[f64]| v.iter().enumerate().map(|(i, b)| ((*b > 0.5) as u128) << i).sum::<u128>();
                let table = p["table"].as_array().unwrap().iter().map(|row| {
                    let row = nums(row);
                    (bits(&row[..n_out as usize]), bits(&row[n_out as usize..]) as usize)
                }).collect();
                let s = &p["schema"];
                let map = s["kind"] == "map";
                Body::Unit(Unit { map, n_in, n_out, n_state, table, lsb: map || s["direction"] == "lsb_first",
                    state0: if map { 0 } else { bits(&nums(&s["initial_state"])) as usize },
                    emit: !map && s["emit_final_state"].as_bool().unwrap() })
            }
            _ => {
                let t = &p["program"];
                let rows = |n: &str| t[n].as_array().unwrap();
                let n_regs = rows("init").len();
                let opt = |i: usize| if i >= n_regs { NONE } else { i };
                let steps = (0..rows("keys").len()).map(|s| {
                    let dest = opt(hot(&rows("writes")[s]));
                    let call = t.get("calls").map_or(dest != NONE, |c| c[s].as_f64().unwrap() > 0.5);
                    let a: Vec<usize> = rows("reads")[s].as_array().unwrap().iter().map(hot).collect();
                    Step { op: if call { nearest(&nums(&rows("keys")[s])) } else { NONE }, args: [a[0], a[1], a[2]], dest,
                        test: opt(hot(&rows("cond")[s])), yes: hot(&rows("next_true")[s]), no: hot(&rows("next_false")[s]) }
                }).collect();
                Body::Program(Program { steps, inputs: rows("inputs").iter().map(hot).collect(),
                    init: rows("init").iter().map(hot).collect(), output: hot(&t["output"]),
                    extra: t.get("headroom").map_or(0, |h| h[0].as_f64().unwrap() as u32), budget: p["execution_budget"].as_u64() })
            }
        };
        caps.push(Cap { arity: r["plan"]["arity"].as_u64().unwrap() as usize, body });
    }
    Ok((caps, names))
}

fn run_unit(u: &Unit, x: &[u128], w: u32) -> u128 {
    let (mut out, mut state) = (0u128, u.state0);
    for k in 0..w {
        let i = if u.lsb { k } else { w - 1 - k };
        let mut index = state << u.n_in;
        for (a, v) in x.iter().enumerate() { index |= ((v >> i & 1) as usize) << a; }
        let (y, next) = u.table[index];
        out |= y << (i * u.n_out);
        state = next;
    }
    if u.emit && !u.map && u.n_state > 0 { out |= (state as u128) << (w * u.n_out); }
    out
}

/// `x` are W-bit operands; the raw result may be wider and is fitted by the caller.
fn call(caps: &[Cap], id: usize, x: &[u128], w: u32, host: &mut Option<Host>) -> R<u128> {
    match &caps[id].body {
        Body::Unit(u) => {
            if w * u.n_out + u.n_state > 128 { return Err("width exceeds 128-bit prototype limit".into()); }
            Ok(run_unit(u, x, w))
        }
        Body::Host(op) => host.as_mut().ok_or("host operations require a root")?.invoke(op, x, w),
        Body::Program(p) => {
            let rw = w + p.extra;
            if rw > 127 { return Err("width exceeds 128-bit prototype limit".into()); }
            let m = mask(rw);
            let constants = [0, 1, 1 << (rw - 1), m];
            let mut stack = [0u128; 32];
            let mut heap;
            let regs: &mut [u128] = if p.init.len() <= 32 { &mut stack[..p.init.len()] } else { heap = vec![0; p.init.len()]; &mut heap };
            for (r, c) in regs.iter_mut().zip(&p.init) { *r = constants[*c]; }
            for (r, v) in p.inputs.iter().zip(x) { regs[*r] = *v; }
            let budget = p.budget.unwrap_or(16 * p.steps.len() as u64 * (rw as u64 + 2));
            let (mut pc, mut clocks) = (0, 0);
            while pc < p.steps.len() {
                if clocks == budget { return Err(format!("did not halt within {budget} clocks")); }
                clocks += 1;
                let s = &p.steps[pc];
                if s.op != NONE {
                    let n = caps[s.op].arity;
                    let mut a = [0u128; 3];
                    for k in 0..n { if s.args[k] != NONE { a[k] = regs[s.args[k]]; } }
                    let v = call(caps, s.op, &a[..n], rw, host)? & m;
                    if s.dest != NONE { regs[s.dest] = v; }
                }
                pc = if s.test == NONE || regs[s.test] != 0 { s.yes } else { s.no };
            }
            Ok(regs[p.output] & mask(w))
        }
    }
}

impl Host {
    fn put(&mut self, data: Vec<u8>) -> u128 { self.buffers.push(data); self.buffers.len() as u128 }
    fn buffer(&self, h: u128) -> R<&Vec<u8>> {
        (h as usize).checked_sub(1).and_then(|i| self.buffers.get(i)).ok_or_else(|| "unknown buffer".into())
    }
    fn path(&self, h: u128) -> R<PathBuf> {
        let name = std::str::from_utf8(self.buffer(h)?).map_err(|e| e.to_string())?;
        let parts: Vec<&str> = name.split('/').filter(|p| !p.is_empty() && *p != ".").collect();
        if parts.is_empty() || name.starts_with('/') || name.contains(['\0', '\\', ':']) || parts.contains(&"..") {
            return Err("path is not a portable relative path".into());
        }
        let path = parts.iter().fold(self.root.clone(), |p, x| p.join(x));
        // Reject symlinks that leave the root, including through an existing parent.
        let mut known: &Path = &path;
        while known.symlink_metadata().is_err() { known = known.parent().ok_or("no parent")?; }
        if !known.canonicalize().map_err(|e| e.to_string())?.starts_with(&self.root) { return Err("path escapes the host root".into()); }
        Ok(path)
    }
    fn invoke(&mut self, op: &str, x: &[u128], w: u32) -> R<u128> {
        let io = |e: std::io::Error| e.to_string();
        let result = match op {
            "file.read" => {
                if self.buffers.len() as u128 + 1 > mask(w) { return Err("register width cannot represent another handle".into()); }
                let d = fs::read(self.path(x[0])?).map_err(io)?;
                if d.len() > 16 << 20 { return Err("buffer exceeds configured byte limit".into()); }
                self.put(d)
            }
            "file.write" => {
                let (p, d) = (self.path(x[0])?, self.buffer(x[1])?);
                if d.len() as u128 > mask(w) { return Err("register width cannot represent the write count".into()); }
                fs::write(p, d).map_err(io)?;
                d.len() as u128
            }
            "directory.create" => { fs::create_dir(self.path(x[0])?).map_err(io)?; 1 }
            _ => return Err(format!("{op} is not implemented in this prototype")),
        };
        Ok(result)
    }
}

/// Calls a capability whose inputs are all paths, as learned file procedures are.
fn run_paths(caps: &[Cap], id: usize, root: &str, paths: &[String]) -> R<u128> {
    let mut host = Host { root: Path::new(root).canonicalize().map_err(|e| e.to_string())?, buffers: vec![] };
    let x: Vec<u128> = paths.iter().map(|p| host.put(p.as_bytes().to_vec())).collect();
    if x.len() != caps[id].arity { return Err("input count mismatch".into()); }
    call(caps, id, &x, 16, &mut Some(host))
}

fn main() -> R<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: vectorpro-rs bench REGISTRY JOBS | paths REGISTRY NAME ROOT PATH...";
    if args.len() < 3 { return Err(usage.into()); }
    let begin = Instant::now();
    let (caps, names) = load(&args[1])?;
    let load_ns = begin.elapsed().as_nanos() as u64;
    let id = |n: &str| names.get(n).copied().ok_or(format!("unknown function {n}"));
    match args[0].as_str() {
        "paths" if args.len() > 4 => println!("{}", run_paths(&caps, id(&args[2])?, &args[3], &args[4..])?),
        "bench" => {
            let jobs: Value = serde_json::from_str(&fs::read_to_string(&args[2]).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
            let mut done = vec![];
            for job in jobs.as_array().ok_or("jobs must be a list")? {
                let f = id(job["name"].as_str().unwrap())?;
                if let Some(roots) = job["roots"].as_array() {
                    let paths: Vec<String> = job["paths"].as_array().unwrap().iter().map(|p| p.as_str().unwrap().into()).collect();
                    let (mut ns, mut out) = (vec![], vec![]);
                    for root in roots {
                        let t = Instant::now();
                        let r = run_paths(&caps, f, root.as_str().unwrap(), &paths);
                        ns.push(t.elapsed().as_nanos() as u64);
                        out.push(match r { Ok(v) => json!(v as u64), Err(e) => json!({ "error": e }) });
                    }
                    done.push(json!({"ns": ns, "out": out}));
                    continue;
                }
                let w = job["width"].as_u64().unwrap() as u32;
                let rows: Vec<Vec<u128>> = job["rows"].as_array().unwrap().iter()
                    .map(|r| r.as_array().unwrap().iter().map(|v| v.as_str().unwrap().parse().unwrap()).collect()).collect();
                let (mut ns, mut out) = (vec![], vec![]);
                for _ in 0..job["repeats"].as_u64().unwrap() {
                    out.clear();
                    let t = Instant::now();
                    for r in &rows { out.push(call(&caps, f, std::hint::black_box(r), w, &mut None)?); }
                    ns.push(t.elapsed().as_nanos() as u64);
                }
                done.push(json!({"ns": ns, "out": out.iter().map(|v| v.to_string()).collect::<Vec<_>>()}));
            }
            println!("{}", json!({"load_ns": load_ns, "jobs": done}));
        }
        _ => return Err(usage.into()),
    }
    Ok(())
}
