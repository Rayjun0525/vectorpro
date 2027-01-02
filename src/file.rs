//! The `.tp` file: names in a short JSON header, then every program tensor as 1, 0 and -1.
//!
//! Layout: "TPRO", format version (1 byte), header length (4 bytes, little endian), header,
//! all tensor values in header order at two bits each (00 = 0, 01 = 1, 10 = -1), SHA-256 of
//! everything before it. The hash finds damage; it does not prove who made the file.
#[cfg(not(feature = "std"))]
use crate::base::*;
use crate::cell::{Cell, Row, MAX_INPUTS, MAX_STATES};
use crate::json::{obj, s, utf8, Json};
use crate::ops::{self, Type, Value, OPS};
use crate::program::{Body, Callee, Function, Module, Program, Step};
use crate::Res;
use sha2::{Digest, Sha256};
#[cfg(feature = "std")]
use std::path::Path;

const MAGIC: &[u8] = b"TPRO\x01";
const MAX_SIDE: usize = 1 << 24;

pub struct Tensor { pub name: &'static str, pub shape: Vec<usize>, pub data: Vec<i8> }

impl Tensor {
    /// Starts as all zeros.
    fn new(name: &'static str, shape: &[usize]) -> Tensor { Tensor { name, shape: shape.to_vec(), data: vec![0; shape.iter().product()] } }
    fn at(&self, i: &[usize]) -> usize { i.iter().zip(&self.shape).fold(0, |n, (i, s)| n * s + i) }
    fn set(&mut self, i: &[usize], v: i8) { let at = self.at(i); self.data[at] = v; }
    fn get(&self, i: &[usize]) -> i8 { self.data[self.at(i)] }
    fn sign(&mut self, i: &[usize], v: bool) { self.set(i, if v { 1 } else { -1 }); }
    /// The chosen position of a row of zeros and at most one 1.
    fn pick(&self, i: &[usize]) -> Res<Option<usize>> {
        let size = self.shape[i.len()];
        let start = self.at(&[i, &[0]].concat());
        let mut found = None;
        for (k, v) in self.data[start..start + size].iter().enumerate() {
            match v { 0 => {} 1 if found.is_none() => found = Some(k), _ => return Err(format!("{}: a row must choose at most one", self.name)) }
        }
        Ok(found)
    }
    fn one(&self, i: &[usize]) -> Res<usize> { self.pick(i)?.ok_or_else(|| format!("{}: a row chooses nothing", self.name)) }
}

pub struct TableRow { pub state: usize, pub bits: Vec<i8>, pub out: Option<bool>, pub next: usize }

/// The rows of a calculation, with equal rows merged by ignoring the input bit they differ in.
pub fn table(c: &Cell) -> Vec<TableRow> {
    let mut rows: Vec<TableRow> = c.rows.iter().enumerate().filter_map(|(i, r)| r.map(|r| TableRow {
        state: i >> c.inputs, bits: (0..c.inputs).map(|b| if i >> b & 1 == 1 { 1 } else { -1 }).collect(), out: r.out, next: r.next as usize,
    })).collect();
    'again: loop {
        for a in 0..rows.len() {
            for b in a + 1..rows.len() {
                let (x, y) = (&rows[a], &rows[b]);
                if (x.state, x.out, x.next) != (y.state, y.out, y.next) { continue; }
                let differ: Vec<usize> = (0..c.inputs).filter(|i| x.bits[*i] != y.bits[*i]).collect();
                if let [i] = differ[..] {
                    if x.bits[i] != 0 && y.bits[i] != 0 { rows[a].bits[i] = 0; rows.remove(b); continue 'again; }
                }
            }
        }
        return rows;
    }
}

fn cell_tensors(c: &Cell) -> Vec<Tensor> {
    let rows = table(c);
    let (n, states) = (rows.len(), c.states());
    let mut order = Tensor::new("order", &[1]);
    order.sign(&[0], c.low_first);
    let (mut state, mut bits, mut out, mut next) = (Tensor::new("state", &[n, states]), Tensor::new("bits", &[n, c.inputs]), Tensor::new("write", &[n]), Tensor::new("next", &[n, states]));
    for (i, r) in rows.iter().enumerate() {
        state.set(&[i, r.state], 1);
        for (b, v) in r.bits.iter().enumerate() { bits.set(&[i, b], *v); }
        if let Some(o) = r.out { out.sign(&[i], o); }
        next.set(&[i, r.next], 1);
    }
    let mut finals = Tensor::new("final", &[if c.finals.is_some() { states } else { 0 }, 64]);
    for (i, v) in c.finals.iter().flatten().enumerate() { if let Some(v) = v { for b in 0..64 { finals.sign(&[i, b], v >> b & 1 == 1); } } }
    vec![order, state, bits, out, next, finals]
}

fn number(t: &Tensor, row: usize) -> Res<Option<i64>> {
    let bits: Vec<i8> = (0..64).map(|b| t.get(&[row, b])).collect();
    if bits.iter().all(|b| *b == 0) { return Ok(None); }
    if bits.contains(&0) { return Err("a number has undecided bits".into()); }
    Ok(Some(bits.iter().enumerate().map(|(i, b)| ((*b == 1) as i64) << i).fold(0, |a, b| a | b)))
}

fn cell_of(t: &[Tensor], inputs: usize) -> Res<Cell> {
    let [order, state, bits, out, next, finals] = t else { return Err("a calculation needs six tensors".into()) };
    let [n, states] = state.shape[..] else { return Err("state has the wrong shape".into()) };
    let shapes = [vec![1], vec![n, states], vec![n, inputs], vec![n], vec![n, states]];
    if !(1..=MAX_INPUTS).contains(&inputs) || !(1..=MAX_STATES).contains(&states) || t.iter().zip(&shapes).any(|(t, s)| t.shape != *s)
        || ![vec![0, 64], vec![states, 64]].contains(&finals.shape) || order.data[0] == 0 { return Err("a calculation has the wrong shape".into()); }
    let last = finals.shape[0] > 0;
    let mut rows: Vec<Option<Row>> = vec![None; states << inputs];
    for i in 0..n {
        let write = out.get(&[i]);
        if last != (write == 0) { return Err("a calculation row must either write a bit or leave it to the final state".into()); }
        let row = Row { out: (!last).then_some(write == 1), next: next.one(&[i])? as u8 };
        for v in 0..1usize << inputs {
            let fits = (0..inputs).all(|b| match bits.get(&[i, b]) { 0 => true, w => (w == 1) == (v >> b & 1 == 1) });
            if fits && rows[(state.one(&[i])? << inputs) + v].replace(row).is_some() { return Err("two calculation rows overlap".into()); }
        }
    }
    let finals = if last { Some((0..states).map(|i| number(finals, i)).collect::<Res<_>>()?) } else { None };
    Ok(Cell { inputs, low_first: order.data[0] == 1, finals, rows })
}

/// Distinct callees in order of first use; the header names them.
fn callees(p: &Program) -> Vec<Callee> {
    let mut out = vec![];
    for c in p.steps.iter().filter_map(|s| s.call) { if !out.contains(&c) { out.push(c); } }
    out
}

fn program_tensors(p: &Program, calls: &[Callee]) -> Vec<Tensor> {
    let (n, r) = (p.steps.len(), p.registers.len());
    let arity = p.steps.iter().map(|s| s.args.len()).max().unwrap_or(0);
    let clauses = p.steps.iter().map(|s| s.rules.len()).max().unwrap_or(0);
    let (mut numbers, mut texts) = (vec![], vec![]);
    for v in p.registers.iter().flatten() {
        match v { Value::Int(v) if !numbers.contains(v) => numbers.push(*v), Value::Bytes(b) if !texts.contains(b) => texts.push(b.clone()), _ => {} }
    }
    let mut t = vec![Tensor::new("call", &[n, calls.len()]), Tensor::new("args", &[n, arity, r]), Tensor::new("dest", &[n, r]),
        Tensor::new("rules", &[n, clauses, r]), Tensor::new("yes", &[n, n + 1]), Tensor::new("no", &[n, n + 1]),
        Tensor::new("inputs", &[p.inputs.len(), r]), Tensor::new("output", &[1, r]), Tensor::new("start", &[r, numbers.len() + texts.len()]),
        Tensor::new("numbers", &[numbers.len(), 64]), Tensor::new("texts", &[texts.len(), texts.iter().map(|t| t.len()).max().unwrap_or(0), 8])];
    for (i, s) in p.steps.iter().enumerate() {
        if let Some(c) = s.call { t[0].set(&[i, calls.iter().position(|x| *x == c).unwrap()], 1); }
        for (k, a) in s.args.iter().enumerate() { t[1].set(&[i, k, *a], 1); }
        if let Some(d) = s.dest { t[2].set(&[i, d], 1); }
        for (k, clause) in s.rules.iter().enumerate() { for (a, wanted) in clause { t[3].sign(&[i, k, *a], *wanted); } }
        t[4].set(&[i, s.yes.min(n)], 1);
        if !s.rules.is_empty() { t[5].set(&[i, s.no.min(n)], 1); }
    }
    for (i, a) in p.inputs.iter().enumerate() { t[6].set(&[i, *a], 1); }
    if let Some(o) = p.output { t[7].set(&[0, o], 1); }
    for (i, v) in p.registers.iter().enumerate() {
        match v {
            Some(Value::Int(v)) => t[8].set(&[i, numbers.iter().position(|x| x == v).unwrap()], 1),
            Some(Value::Bytes(b)) => t[8].set(&[i, numbers.len() + texts.iter().position(|x| x == b).unwrap()], 1),
            None => {}
        }
    }
    for (i, v) in numbers.iter().enumerate() { for b in 0..64 { t[9].sign(&[i, b], v >> b & 1 == 1); } }
    for (i, v) in texts.iter().enumerate() { for (k, c) in v.iter().enumerate() { for b in 0..8 { t[10].sign(&[i, k, b], c >> b & 1 == 1); } } }
    t
}

fn program_of(t: &[Tensor], inputs: usize, output: bool, calls: &[Callee], module: &Module) -> Res<Program> {
    let [call, args, dest, rules, yes, no, input, out, start, numbers, texts] = t else { return Err("a program needs eleven tensors".into()) };
    let bad = || "a program has the wrong shape".to_string();
    let ([n, arity, r], [_, clauses, _]) = (&args.shape[..], &rules.shape[..]) else { return Err(bad()) };
    let (n, arity, r, clauses) = (*n, *arity, *r, *clauses);
    let ([kn, 64], [kt, width, 8]) = (&numbers.shape[..], &texts.shape[..]) else { return Err(bad()) };
    let (kn, kt, width) = (*kn, *kt, *width);
    let shapes = [vec![n, calls.len()], vec![n, arity, r], vec![n, r], vec![n, clauses, r], vec![n, n + 1], vec![n, n + 1], vec![inputs, r], vec![1, r], vec![r, kn + kt]];
    if t.iter().zip(&shapes).any(|(t, s)| t.shape != *s) { return Err(bad()); }
    let mut constants = vec![];
    for i in 0..kn { constants.push(Value::Int(number(numbers, i)?.ok_or("a number is empty")?)); }
    for i in 0..kt {
        let mut text = vec![];
        for k in 0..width {
            let bits: Vec<i8> = (0..8).map(|b| texts.get(&[i, k, b])).collect();
            if bits.iter().all(|b| *b == 0) {
                if (k..width).any(|k| (0..8).any(|b| texts.get(&[i, k, b]) != 0)) { return Err("a text has a gap".into()); }
                break;
            }
            if bits.contains(&0) { return Err("a text has undecided bits".into()); }
            text.push(bits.iter().enumerate().fold(0u8, |a, (i, b)| a | ((*b == 1) as u8) << i));
        }
        constants.push(Value::bytes(text));
    }
    let mut p = Program { steps: vec![], registers: vec![], inputs: vec![], output: out.pick(&[0])? };
    for i in 0..r { p.registers.push(start.pick(&[i])?.map(|k| constants[k].clone())); }
    for i in 0..inputs { p.inputs.push(input.one(&[i])?); }
    if (0..inputs).any(|i| p.inputs[..i].contains(&p.inputs[i])) { return Err("two inputs share a register".into()); }
    if p.output.is_some() != output { return Err("the output does not match the signature".into()); }
    for i in 0..n {
        let picked = (0..arity).map(|k| args.pick(&[i, k])).collect::<Res<Vec<_>>>()?;
        let args: Vec<usize> = picked.iter().map_while(|a| *a).collect();
        if picked.iter().flatten().count() != args.len() { return Err("a call has a missing input".into()); }
        let (call, dest) = (call.pick(&[i])?.map(|c| calls[c]), dest.pick(&[i])?);
        let expected = match call { Some(c) => module.signature(c).0.len(), None => dest.is_some() as usize };
        if args.len() != expected { return Err("a call has the wrong number of inputs".into()); }
        let rules: Vec<Vec<(usize, bool)>> = (0..clauses).map(|k| (0..r).filter_map(|a| match rules.get(&[i, k, a]) { 0 => None, v => Some((a, v == 1)) }).collect::<Vec<_>>())
            .filter(|c| !c.is_empty()).collect();
        let no = no.pick(&[i])?;
        if no.is_some() == rules.is_empty() { return Err("a step needs a second exit exactly when it has a rule".into()); }
        let yes = yes.one(&[i])?;
        p.steps.push(Step { call, args, dest, rules, yes, no: no.unwrap_or(yes) });
    }
    Ok(p)
}

fn header(m: &Module) -> (Json, Vec<Tensor>) {
    let mut all = vec![];
    let functions = m.functions.iter().map(|f| {
        let (kind, calls, tensors) = match &f.body {
            Body::Cell(c) => ("calculation", vec![], cell_tensors(c)),
            Body::Program(p) => { let c = callees(p); let t = program_tensors(p, &c); ("program", c, t) }
        };
        let shapes = tensors.iter().map(|t| Json::Arr(t.shape.iter().map(|s| Json::Int(*s as i128)).collect())).collect();
        all.extend(tensors);
        obj([("name", s(&f.name)), ("description", s(&f.description)),
             ("inputs", Json::Arr(f.inputs.iter().map(|(n, t)| Json::Arr(vec![s(n), s(t.name())])).collect())),
             ("output", f.output.map_or(Json::Null, |t| s(t.name()))),
             ("examples", Json::Int(f.examples as i128)), ("checks", Json::Int(f.checks as i128)), ("kind", s(kind)),
             // An operation by name, an earlier function of this file by position.
             ("calls", Json::Arr(calls.iter().map(|c| match c { Callee::Op(o) => s(OPS[*o].name), Callee::Function(f) => Json::Int(*f as i128) }).collect())),
             ("tensors", Json::Arr(shapes))])
    }).collect();
    (Json::Arr(functions), all)
}

pub fn encode(m: &Module) -> Res<Vec<u8>> {
    let (head, tensors) = header(m);
    let head = head.dump(false)?.into_bytes();
    let mut out = MAGIC.to_vec();
    out.extend(u32::try_from(head.len()).map_err(|_| "header too large")?.to_le_bytes());
    out.extend(head);
    let values: Vec<i8> = tensors.into_iter().flat_map(|t| t.data).collect();
    out.extend(values.chunks(4).map(|c| c.iter().enumerate().fold(0u8, |b, (i, v)| b | (match v { 0 => 0, 1 => 1, _ => 2 }) << (2 * i))));
    let hash = Sha256::digest(&out);
    out.extend_from_slice(&hash);
    Ok(out)
}

/// What each tensor of a function is called, in file order.
pub const CELL: [&str; 6] = ["order", "state", "bits", "write", "next", "final"];
pub const PROGRAM: [&str; 11] = ["call", "args", "dest", "rules", "yes", "no", "inputs", "output", "start", "numbers", "texts"];

pub fn decode(data: &[u8]) -> Res<Module> {
    if !data.starts_with(&MAGIC[..4]) { return Err("not a .tp file".into()); }
    if !data.starts_with(MAGIC) { return Err("this .tp file needs a newer version".into()); }
    if data.len() < MAGIC.len() + 36 { return Err("the file is cut off".into()); }
    let (body, hash) = data.split_at(data.len() - 32);
    if Sha256::digest(body)[..] != *hash { return Err("the file is damaged".into()); }
    let size = u32::from_le_bytes(body[5..9].try_into().unwrap()) as usize;
    let head = body.get(9..9 + size).ok_or("the header is cut off")?;
    let packed = &body[9 + size..];
    let (head, mut at) = (Json::parse(utf8(head)?)?, 0usize);
    let mut m = Module::default();
    for f in head.arr()? {
        let name = f.req("name")?.str()?.to_string();
        let function = (|| {
            f.only(&["name", "description", "inputs", "output", "examples", "checks", "kind", "calls", "tensors"])?;
            let cell = match f.req("kind")?.str()? { "calculation" => true, "program" => false, k => return Err(format!("unknown kind {k:?}")) };
            let names: &[&'static str] = if cell { &CELL } else { &PROGRAM };
            let shapes = f.req("tensors")?.arr()?;
            if shapes.len() != names.len() { return Err("wrong number of tensors".into()); }
            let mut tensors = vec![];
            for (name, shape) in names.iter().zip(shapes) {
                let shape = shape.arr()?.iter().map(Json::index).collect::<Res<Vec<_>>>()?;
                if shape.iter().any(|s| *s > MAX_SIDE) { return Err("a tensor is too large".into()); }
                let count = shape.iter().try_fold(1usize, |n, s| n.checked_mul(*s)).filter(|n| *n <= packed.len() * 4 - at).ok_or("the tensors are cut off")?;
                let data = (at..at + count).map(|i| match packed[i / 4] >> (2 * (i % 4)) & 3 { 0 => Ok(0), 1 => Ok(1), 2 => Ok(-1), _ => Err("a value is not 1, 0 or -1".to_string()) }).collect::<Res<_>>()?;
                at += count;
                tensors.push(Tensor { name, shape, data });
            }
            let inputs = f.req("inputs")?.arr()?.iter().map(|i| match i.strs()?[..] { [n, t] => Ok((n.to_string(), Type::parse(t)?)), _ => Err("invalid input".into()) }).collect::<Res<Vec<_>>>()?;
            let output = match f.req("output")? { Json::Null => None, t => Some(Type::parse(t.str()?)?) };
            let calls = f.req("calls")?.arr()?.iter().map(|c| match c {
                Json::Str(_) => ops::find(c.str()?).map(Callee::Op).ok_or_else(|| format!("unknown operation {:?}", c.str().unwrap_or(""))),
                _ => c.index().and_then(|i| if i < m.functions.len() { Ok(Callee::Function(i)) } else { Err("a function may only call earlier ones".into()) }),
            }).collect::<Res<Vec<_>>>()?;
            let body = if cell {
                if output != Some(Type::Int) || inputs.iter().any(|i| i.1 != Type::Int) { return Err("a calculation works on numbers".into()); }
                Body::Cell(cell_of(&tensors, inputs.len())?)
            } else { Body::Program(program_of(&tensors, inputs.len(), output.is_some(), &calls, &m)?) };
            Ok(Function { name: name.clone(), description: f.req("description")?.str()?.into(), inputs, output,
                          examples: f.req("examples")?.index()?, checks: f.req("checks")?.index()?, body })
        })().map_err(|e| format!("{name}: {e}"))?;
        m.functions.push(function);
    }
    if m.functions.is_empty() { return Err("the file has no function".into()); }
    if at.div_ceil(4) != packed.len() { return Err("the file has extra data".into()); }
    Ok(m)
}

#[cfg(feature = "std")]
pub fn load(path: &Path) -> Res<Module> {
    std::fs::read(path).map_err(|e| e.to_string()).and_then(|d| decode(&d)).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(feature = "std")]
pub fn save(m: &Module, path: &Path) -> Res<()> { replace(path, &encode(m)?) }

#[cfg(feature = "std")]
/// Writes next to the target first, so that a failure never leaves half a file.
pub fn replace(path: &Path, data: &[u8]) -> Res<()> {
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let write = || -> std::io::Result<()> {
        let mut f = tempfile::Builder::new().prefix(".tp").tempfile_in(dir)?;
        std::io::Write::write_all(&mut f, data)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            f.as_file().set_permissions(std::fs::Permissions::from_mode(0o644))?;
        }
        f.persist(path)?;
        Ok(())
    };
    write().map_err(|e| format!("{}: {e}", path.display()))
}

/// Copies a function of `from` and everything it calls into `m`, reusing identical ones.
pub fn link(m: &mut Module, from: &Module, f: usize) -> usize {
    let mut function = from.functions[f].clone();
    if let Body::Program(p) = &mut function.body {
        for s in &mut p.steps { if let Some(Callee::Function(g)) = s.call { s.call = Some(Callee::Function(link(m, from, g))); } }
    }
    if let Some(i) = m.functions.iter().position(|g| *g == function) { return i; }
    m.functions.push(function);
    m.functions.len() - 1
}
