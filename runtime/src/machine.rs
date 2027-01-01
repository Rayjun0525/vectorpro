//! The task-agnostic machine: stored one-hot tensors become indices once, at load. Learned cells
//! still run bit by bit through their stored tables; no operation is replaced by native arithmetic.
use crate::host::{signature, Host};
use crate::json::Json;
use crate::Res;
use std::collections::HashMap;

pub type Word = u128;
/// Internal registers and raw results may be wider than the 64-bit contract limit (headroom, carry).
const MAX_BITS: u32 = 127;
const MAX_CALL_DEPTH: usize = 64;

pub struct Step {
    pub call: Option<usize>,
    pub args: [Option<usize>; 3],
    pub dest: Option<usize>,
    pub test: Option<usize>,
    /// An OR of AND clauses over (register, must be non-zero). Replaces `test` when not empty.
    pub rules: Vec<Vec<(usize, bool)>>,
    pub yes: usize,
    pub no: usize,
}

pub struct Program {
    pub steps: Vec<Step>,
    pub inputs: Vec<usize>,
    /// Index into the constants zero, one, top bit, all ones.
    pub init: Vec<usize>,
    output: usize,
    extra: u32,
    budget: Option<u64>,
}

pub struct Unit {
    lsb_first: bool,
    n_in: usize,
    n_out: u32,
    n_state: u32,
    start: usize,
    emit_state: bool,
    table: Vec<(Word, usize)>,
}

pub enum Body { Unit(Unit), Program(Program), Host(&'static str) }

pub struct Capability {
    pub name: String,
    pub description: String,
    pub arity: usize,
    pub output_width: String,
    pub key: Vec<f32>,
    pub provenance: Json,
    pub history: Json,
    pub audit: Json,
    pub body: Body,
    pub effects: bool,
}

pub struct Registry { pub caps: Vec<Capability>, pub names: HashMap<String, usize> }

pub fn mask(width: u32) -> Word { if width >= 128 { Word::MAX } else { (1 << width) - 1 } }

fn bits(row: &[Json]) -> Res<Vec<bool>> {
    row.iter().map(|v| match v.num()? {
        0.0 => Ok(false),
        1.0 => Ok(true),
        _ => Err("program tensors must contain only 0 and 1".into()),
    }).collect()
}

fn rows<'a>(tensor: &'a Json, count: usize, name: &str) -> Res<&'a [Json]> {
    let r = tensor.req(name)?.arr()?;
    if r.len() == count { Ok(r) } else { Err(format!("{name} has the wrong number of rows")) }
}

fn select(row: &Json, size: usize) -> Res<Option<usize>> {
    let b = bits(row.arr()?)?;
    let on: Vec<usize> = (0..b.len()).filter(|&i| b[i]).collect();
    if b.len() != size || on.len() > 1 { return Err("program selector is not one-hot".into()); }
    Ok(on.first().copied())
}

fn one(row: &Json, size: usize) -> Res<usize> {
    select(row, size)?.ok_or_else(|| "program selector is empty".into())
}

/// Rows of -1/0/1: 1 wants a non-zero register, -1 a zero one, 0 ignores it. All-zero rows are unused.
fn rule(clauses: &[Json], count: usize, size: usize) -> Res<Vec<Vec<(usize, bool)>>> {
    if clauses.len() != count { return Err("rules has the wrong shape".into()); }
    let mut out = vec![];
    for clause in clauses {
        let row = clause.arr()?;
        if row.len() != size { return Err("rules has the wrong shape".into()); }
        let mut literals = vec![];
        for (i, v) in row.iter().enumerate() {
            match v.num()? {
                0.0 => {}
                1.0 => literals.push((i, true)),
                -1.0 => literals.push((i, false)),
                _ => return Err("rules must contain only -1, 0 and 1".into()),
            }
        }
        if !literals.is_empty() { out.push(literals); }
    }
    Ok(out)
}

fn floats(v: &Json) -> Res<Vec<f32>> { v.arr()?.iter().map(|x| Ok(x.num()? as f32)).collect() }

fn nearest(keys: &[Vec<f32>], key: &[f32]) -> Res<usize> {
    let (mut best, mut score) = (None, f32::NEG_INFINITY);
    for (i, k) in keys.iter().enumerate() {
        if k.len() != key.len() { return Err("address vectors differ in size".into()); }
        let dot: f32 = k.iter().zip(key).map(|(a, b)| a * b).sum();
        if dot > score { (best, score) = (Some(i), dot); }
    }
    best.ok_or_else(|| "address vector matches no function".into())
}

fn unit(p: &Json, arity: usize) -> Res<Unit> {
    let sig = p.req("signature")?.arr()?.iter().map(Json::index).collect::<Res<Vec<_>>>()?;
    let [n_in, n_state, n_out] = sig[..] else { return Err("invalid cell signature".into()) };
    let schema = p.req("schema")?;
    let (map, lsb_first) = match schema.req("kind")?.str()? {
        "map" => (true, true),
        "scan" => (false, match schema.req("direction")?.str()? {
            "lsb_first" => true, "msb_first" => false, _ => return Err("unknown scan direction".into()) }),
        _ => return Err("unknown schema".into()),
    };
    let initial = if map { vec![] } else { bits(schema.req("initial_state")?.arr()?)? };
    let table = p.req("table")?.arr()?;
    if n_in != arity || schema.req("arity")?.index()? != arity || initial.len() != n_state
        || n_in + n_state > 16 || n_out + n_state > 64 || table.len() != 1 << (n_in + n_state) {
        return Err("cell does not match its schema".into());
    }
    let pack = |b: &[bool]| b.iter().enumerate().map(|(i, v)| (*v as Word) << i).sum::<Word>();
    let table = table.iter().map(|row| {
        let b = bits(row.arr()?)?;
        if b.len() != n_out + n_state { return Err("cell table has the wrong width".into()); }
        Ok((pack(&b[..n_out]), pack(&b[n_out..]) as usize))
    }).collect::<Res<_>>()?;
    let emit_state = !map && match schema.req("emit_final_state")? { Json::Bool(b) => *b, _ => return Err("invalid scan schema".into()) };
    Ok(Unit { lsb_first, n_in, n_out: n_out as u32, n_state: n_state as u32, start: pack(&initial) as usize, emit_state, table })
}

fn program(p: &Json, arity: usize, keys: &[Vec<f32>]) -> Res<Program> {
    let t = p.req("program")?;
    let (n, r) = (t.req("keys")?.arr()?.len(), t.req("init")?.arr()?.len());
    let inputs = rows(t, arity, "inputs")?.iter().map(|x| one(x, r)).collect::<Res<Vec<_>>>()?;
    if inputs.iter().enumerate().any(|(i, x)| inputs[..i].contains(x)) { return Err("two inputs share a register".into()); }
    let (reads, writes, cond) = (rows(t, n, "reads")?, rows(t, n, "writes")?, rows(t, n, "cond")?);
    let (yes, no) = (rows(t, n, "next_true")?, rows(t, n, "next_false")?);
    let calls = match t.get("calls") { Some(c) => Some(bits(c.arr()?)?), None => None };
    if calls.as_ref().is_some_and(|c| c.len() != n) { return Err("calls has the wrong size".into()); }
    let register = |i: usize| (i < r).then_some(i);
    let rules = match t.get("rules") { Some(_) => Some(rows(t, n, "rules")?), None => None };
    let clauses = rules.map_or(Ok(0), |x| x.first().map_or(Ok(0), |s| s.arr().map(<[Json]>::len)))?;
    if rules.is_some() && clauses == 0 { return Err("rules has the wrong shape".into()); }
    let steps = (0..n).map(|s| {
        let dest = register(one(&writes[s], r + 1)?);
        let args = reads[s].arr()?;
        if args.len() != 3 { return Err("reads has the wrong shape".into()); }
        let calls = calls.as_ref().map_or(dest.is_some(), |c| c[s]);
        let rules = match rules { Some(x) => rule(x[s].arr()?, clauses, r)?, None => vec![] };
        let test = register(one(&cond[s], r + 1)?);
        if test.is_some() && !rules.is_empty() { return Err("a step cannot have both a rule and a tested register".into()); }
        Ok(Step {
            call: if calls { Some(nearest(keys, &floats(&t.req("keys")?.arr()?[s])?)?) } else { None },
            args: [select(&args[0], r)?, select(&args[1], r)?, select(&args[2], r)?],
            dest, test, rules, yes: one(&yes[s], n + 1)?, no: one(&no[s], n + 1)?,
        })
    }).collect::<Res<Vec<_>>>()?;
    let extra = match t.get("headroom") {
        None => 0,
        Some(h) => match h.arr()? {
            [v] if v.num()?.fract() == 0.0 && (0.0..=64.0).contains(&v.num()?) => v.num()? as u32,
            _ => return Err("invalid headroom".into()),
        },
    };
    let budget = match p.get("execution_budget") {
        None | Some(Json::Null) => None,
        Some(b) => Some(b.index()? as u64),
    };
    Ok(Program { steps, inputs, init: t.req("init")?.arr()?.iter().map(|x| one(x, 4)).collect::<Res<_>>()?,
                 output: one(t.req("output")?, r)?, extra, budget })
}

impl Registry {
    pub fn load(data: &Json) -> Res<Registry> {
        let records = data.req("capabilities")?.arr()?;
        let keys = records.iter().map(|r| floats(r.req("key")?)).collect::<Res<Vec<_>>>()?;
        let mut registry = Registry { caps: vec![], names: HashMap::new() };
        for (i, r) in records.iter().enumerate() {
            let plan = r.req("plan")?;
            let name = plan.req("name")?.str()?.to_string();
            let body = (|| {
                let (arity, p) = (plan.req("arity")?.index()?, r.req("provenance")?);
                let body = match p.req("kind")?.str()? {
                    "unit" => Body::Unit(unit(p, arity)?),
                    "program" => Body::Program(program(p, arity, &keys)?),
                    "host" => {
                        let (op, inputs, _) = signature(p.req("operation")?.str()?).ok_or("unknown host operation")?;
                        if inputs.len() != arity { return Err("host operation arity mismatch".into()); }
                        Body::Host(op)
                    }
                    k => return Err(format!("unknown provenance kind {k:?}")),
                };
                let output_width = plan.req("output")?.str()?.to_string();
                if !["W", "W+1", "2W", "1"].contains(&output_width.as_str()) { return Err("unknown output width".into()); }
                Ok(Capability {
                    name: name.clone(), description: plan.req("description")?.str()?.into(), arity, output_width,
                    key: keys[i].clone(), provenance: p.clone(), history: r.req("history")?.clone(), audit: r.req("audit")?.clone(),
                    effects: matches!(body, Body::Host(_)), body,
                })
            })().map_err(|e: String| format!("function {name:?}: {e}"))?;
            if registry.names.insert(name.clone(), i).is_some() { return Err(format!("duplicate function {name:?}")); }
            registry.caps.push(body);
        }
        // Reject recursion before anything runs and derive effects from the call graph.
        let mut state = vec![0u8; registry.caps.len()];
        for i in 0..registry.caps.len() { registry.visit(i, &mut state, 0)?; }
        Ok(registry)
    }

    pub fn callees(&self, id: usize) -> Vec<usize> {
        match &self.caps[id].body {
            Body::Program(p) => {
                let mut c: Vec<usize> = p.steps.iter().filter_map(|s| s.call).collect();
                c.sort_unstable();
                c.dedup();
                c
            }
            _ => vec![],
        }
    }

    fn visit(&mut self, id: usize, state: &mut [u8], depth: usize) -> Res<()> {
        if state[id] == 2 { return Ok(()); }
        if state[id] == 1 { return Err(format!("function {:?} is recursive", self.caps[id].name)); }
        if depth > MAX_CALL_DEPTH { return Err("functions are nested too deeply".into()); }
        state[id] = 1;
        for c in self.callees(id) {
            if self.caps[c].arity > 3 { return Err(format!("function {:?} has too many inputs to be called", self.caps[c].name)); }
            self.visit(c, state, depth + 1)?;
            self.caps[id].effects |= self.caps[c].effects;
        }
        state[id] = 2;
        Ok(())
    }

    /// Runs one lane. `x` must fit `width` bits. A unit's raw result can be wider (carry out).
    pub fn run(&self, id: usize, x: &[Word], width: u32, host: &mut Option<Host>) -> Res<Word> {
        match &self.caps[id].body {
            Body::Host(op) => host.as_mut().ok_or("host operations require --host-root")?.invoke(op, x, width),
            Body::Unit(u) => {
                if width as u64 * u.n_out as u64 + u.n_state as u64 > 128 { return Err("result exceeds the executor's 128-bit limit".into()); }
                Ok(u.run(x, width))
            }
            Body::Program(p) => self.run_program(p, x, width, host),
        }
    }

    fn run_program(&self, p: &Program, x: &[Word], width: u32, host: &mut Option<Host>) -> Res<Word> {
        let w = width + p.extra;
        if w > MAX_BITS { return Err("registers exceed the executor's 127-bit limit".into()); }
        let m = mask(w);
        let constants = [0, 1, 1 << (w - 1), m];
        let (mut small, mut large) = ([0 as Word; 32], vec![]);
        let regs: &mut [Word] = if p.init.len() <= 32 { &mut small[..p.init.len()] } else { large.resize(p.init.len(), 0); &mut large };
        for (r, c) in regs.iter_mut().zip(&p.init) { *r = constants[*c]; }
        for (r, v) in p.inputs.iter().zip(x) { regs[*r] = *v; }
        let budget = p.budget.unwrap_or(16 * p.steps.len() as u64 * (w as u64 + 2));
        let (mut pc, mut clocks) = (0, 0);
        while let Some(s) = p.steps.get(pc) {
            if clocks == budget { return Err(format!("program did not halt within {budget} clocks")); }
            clocks += 1;
            if let Some(op) = s.call {
                let mut a = [0; 3];
                for (v, r) in a.iter_mut().zip(&s.args) { if let Some(r) = r { *v = regs[*r]; } }
                let v = self.run(op, &a[..self.caps[op].arity], w, host)? & m;
                if let Some(d) = s.dest { regs[d] = v; }
            }
            let go = if s.rules.is_empty() { s.test.is_none_or(|t| regs[t] != 0) }
                     else { s.rules.iter().any(|c| c.iter().all(|(r, nonzero)| (regs[*r] != 0) == *nonzero)) };
            pc = if go { s.yes } else { s.no };
        }
        Ok(regs[p.output] & mask(width))
    }
}

impl Unit {
    fn run(&self, x: &[Word], width: u32) -> Word {
        let (mut out, mut state) = (0, self.start);
        for k in 0..width {
            let i = if self.lsb_first { k } else { width - 1 - k };
            let mut index = state << self.n_in;
            for (a, v) in x.iter().enumerate() { index |= ((v >> i & 1) as usize) << a; }
            let (y, next) = self.table[index];
            if self.n_out > 0 { out |= y << (i * self.n_out); }
            state = next;
        }
        if self.emit_state && self.n_state > 0 { out |= (state as Word) << (width * self.n_out); }
        out
    }
}
