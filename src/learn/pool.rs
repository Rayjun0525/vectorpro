//! Values a program could compute, found by applying operations to what it already has.
//!
//! Every value is evaluated on all cases at once. Two ways to compute the same values on every
//! case are one entry, and the cheaper way is kept.
use crate::json::Json;
use crate::ops::{self, normalize, Touch, Type, Value, OPS};
use crate::program::{Callee, Module};
use crate::world::{Files, Memory};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

pub type X = Rc<E>;

/// How to compute a value.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum E {
    Input(usize),
    Const(Value),
    /// The current list item (or byte) of a loop, or the latest answer while waiting, and its position.
    Item,
    Index,
    /// `stage` counts the outside calls made before a world-reading call; 0 for pure calls.
    Call(Callee, Vec<X>, u8),
    /// Result of the n-th process, network or system call.
    Outside(usize),
    /// What a loop accumulated.
    Fold(Fold, X),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fold { Text, List, Count, Bytes, With(usize) }

impl E {
    pub fn any(&self, f: &impl Fn(&E) -> bool) -> bool {
        f(self) || match self { E::Call(_, a, _) => a.iter().any(|x| x.any(f)), E::Fold(_, x) => x.any(f), _ => false }
    }
    pub fn in_loop(&self) -> bool {
        match self { E::Item | E::Index => true, E::Fold(..) => false, E::Call(_, a, _) => a.iter().any(|x| x.in_loop()), _ => false }
    }
}

pub fn pure(op: &str, args: Vec<X>) -> X { Rc::new(E::Call(Callee::Op(ops::find(op).unwrap()), args, 0)) }
pub fn constant(v: Value) -> X { Rc::new(E::Const(v)) }

#[derive(Clone)]
pub struct Lane { pub world: usize, pub inputs: Vec<Value>, pub item: Option<(Value, i64)> }

#[derive(Clone)]
pub struct Entry { pub x: X, pub ty: Type, pub vals: Vec<Option<Value>>, pub cost: u32 }

pub struct Pool { pub lanes: Vec<Lane>, pub entries: Vec<Entry>, seen: HashMap<(Option<Type>, Vec<Option<Value>>), usize>, pub stage: u8,
    /// Outside calls so far; the next result is `E::Outside` of this number.
    pub outside: usize }

pub const MAX_ENTRIES: usize = 3000;
/// A fixed text costs more than a computed one, and more the longer it is.
pub fn literal_cost(n: usize) -> u32 { 2 + n as u32 / 4 }

/// Paths and plain bytes with equal contents are the same value.
fn class(t: Type) -> Option<Type> { if matches!(t, Type::Path | Type::Bytes) { None } else { Some(t) } }
pub fn is_text(t: Type) -> bool { matches!(t, Type::Path | Type::Bytes) }

impl Pool {
    pub fn new(lanes: Vec<Lane>, stage: u8, outside: usize) -> Pool { Pool { lanes, entries: vec![], seen: HashMap::new(), stage, outside } }

    pub fn add(&mut self, x: X, ty: Type, vals: Vec<Option<Value>>, cost: u32) -> bool {
        if vals.iter().all(Option::is_none) { return false; }
        let key = (class(ty), vals);
        if let Some(i) = self.seen.get(&key) {
            // A value known to be a path is useful in more places.
            if ty == Type::Path { self.entries[*i].ty = ty; }
            return false;
        }
        self.seen.insert(key.clone(), self.entries.len());
        self.entries.push(Entry { x, ty, vals: key.1, cost });
        true
    }

    /// Adds everything computable with at most `depth` calls.
    pub fn grow(&mut self, module: &Module, worlds: &[Memory], goals: &[Files], depth: u32, stop: &dyn Fn() -> bool) {
        const MANUAL: [&str; 10] = ["buffer.new", "buffer.set", "buffer.has", "list.append", "list.has", "text.concat", "text.ends_with",
                                    "record.pack", "number.next", "json.get"];
        let calls: Vec<(Callee, Vec<Type>, Type, bool)> = (0..OPS.len()).filter(|o| !MANUAL.contains(&OPS[*o].name)).map(Callee::Op)
            .chain((0..module.functions.len()).map(Callee::Function))
            .filter(|c| matches!(module.touch(*c), Touch::Nothing | Touch::Reads))
            .filter_map(|c| { let (i, o) = module.signature(c); Some((c, i, o?, module.touch(c) == Touch::Reads)) }).collect();
        let mut worlds: Vec<Memory> = worlds.to_vec();
        let known = |w: usize, p: &str, worlds: &[Memory]| worlds[w].files.contains_key(p) || goals[w].contains_key(p);
        let json = Callee::Op(ops::find("json.get").unwrap());
        for cost in 1..=depth {
            let level = |p: &Pool, n: u32| (0..p.entries.len()).filter(|i| p.entries[*i].cost == n).collect::<Vec<_>>();
            let levels: Vec<Vec<usize>> = (0..cost).map(|n| level(self, n)).collect();
            for (callee, inputs, output, reads) in &calls {
                let relevant = |p: &Pool, i: usize, t: Type| {
                    let e = &p.entries[i];
                    e.ty == t && !(t == Type::Path && e.cost > 0) || t == Type::Bytes && is_text(e.ty)
                        // Text works as a path when it names something that exists or should.
                        || t == Type::Path && is_text(e.ty) && e.vals.iter().zip(&p.lanes).any(|(v, l)| v.as_ref().and_then(|v| normalize(v.text().ok()?).ok()).is_some_and(|n| known(l.world, &n, &worlds)))
                };
                let mut combos: Vec<(Vec<usize>, u32)> = vec![(vec![], 0)];
                for (k, t) in inputs.iter().enumerate() {
                    let mut next = vec![];
                    for (args, used) in &combos {
                        for n in 0..cost - used {
                            if k + 1 == inputs.len() && used + n + 1 != cost { continue; }
                            for i in &levels[n as usize] { if relevant(self, *i, *t) { next.push(([&args[..], &[*i]].concat(), used + n)); } }
                            if next.len() > 200_000 { break; }
                        }
                    }
                    combos = next;
                }
                for (args, used) in combos {
                    if used + 1 != cost || args.is_empty() { continue; }
                    if self.entries.len() >= MAX_ENTRIES || stop() { return; }
                    if !reads && args.iter().all(|a| matches!(&*self.entries[*a].x, E::Const(_))) { continue; }
                    let vals: Vec<Option<Value>> = (0..self.lanes.len()).map(|l| {
                        let x = args.iter().map(|a| self.entries[*a].vals[l].clone()).collect::<Option<Vec<_>>>()?;
                        apply(module, *callee, x, &mut worlds[self.lanes[l].world])
                    }).collect();
                    let path_result = *output == Type::Path && !vals.iter().zip(&self.lanes).any(|(v, l)| v.as_ref().is_some_and(|v| {
                        // Keep a joined path only if it leads somewhere.
                        let v = v.text().unwrap();
                        known(l.world, v, &worlds) || [&worlds[l.world].files, &goals[l.world]].iter().any(|f| f.range(format!("{v}/")..).next().is_some_and(|e| e.0.starts_with(&format!("{v}/"))))
                    }));
                    if path_result { continue; }
                    let x = Rc::new(E::Call(*callee, args.iter().map(|a| self.entries[*a].x.clone()).collect(), if *reads { self.stage } else { 0 }));
                    self.add(x, *output, vals, cost);
                }
            }
            // JSON fields by a fixed name or by a given one.
            for i in &levels[cost as usize - 1] {
                let e = self.entries[*i].clone();
                if !is_text(e.ty) { continue; }
                let parsed: Vec<Option<Json>> = e.vals.iter().map(|v| {
                    let d = v.as_ref()?.data().ok()?;
                    if matches!(d.first(), Some(b'{' | b'[')) { Json::parse_strict(std::str::from_utf8(d).ok()?).ok() } else { None }
                }).collect();
                let Some(first) = parsed.iter().flatten().next() else { continue };
                let mut keys: Vec<(X, Vec<Option<Value>>, u32)> = match first {
                    Json::Obj(f) => f.iter().take(32).filter(|(k, _)| std::str::from_utf8(k).is_ok()).map(|(k, _)| Value::bytes(k.clone())).collect(),
                    Json::Arr(a) => (0..a.len().min(4)).map(|i| Value::bytes(i.to_string())).collect(),
                    _ => vec![],
                }.into_iter().map(|v| (constant(v.clone()), vec![Some(v); e.vals.len()], 0)).collect();
                keys.extend(self.entries.iter().filter(|k| k.cost == 0 && is_text(k.ty)).map(|k| (k.x.clone(), k.vals.clone(), 0)));
                for (x, k, extra) in keys {
                    let vals: Vec<Option<Value>> = (0..e.vals.len()).map(|l| {
                        parsed[l].as_ref()?;
                        apply(module, json, vec![e.vals[l].clone()?, k[l].clone()?], &mut worlds[self.lanes[l].world])
                    }).collect();
                    self.add(Rc::new(E::Call(json, vec![e.x.clone(), x], 0)), Type::Bytes, vals, cost + extra);
                }
            }
        }
    }
}

/// One call while learning; a failure is an absent value. Bounded so that a slow function cannot stall.
pub fn apply(module: &Module, c: Callee, x: Vec<Value>, world: &mut Memory) -> Option<Value> {
    match c {
        Callee::Op(o) => ops::call(o, x, world).ok(),
        Callee::Function(f) => module.run(f, x, world, &mut 20_000).ok()?,
    }
}

/// The values of a pool on some of its lanes, ready for lookup by the values wanted there.
pub struct View<'a> {
    pub pool: &'a Pool,
    pub lanes: Vec<usize>,
    found: HashMap<Vec<&'a Value>, usize>,
    /// Texts defined on every lane and not empty everywhere.
    texts: Vec<usize>,
    /// Fixed values need support from two different cases.
    pub general: bool,
}

impl<'a> View<'a> {
    pub fn new(pool: &'a Pool, lanes: Vec<usize>) -> View<'a> {
        let mut v = View { pool, found: HashMap::new(), texts: vec![], general: false, lanes };
        v.general = v.lanes.iter().map(|l| pool.lanes[*l].world).collect::<HashSet<_>>().len() > 1;
        for (i, e) in pool.entries.iter().enumerate() {
            let Some(vals) = v.lanes.iter().map(|l| e.vals[*l].as_ref()).collect::<Option<Vec<_>>>() else { continue };
            if is_text(e.ty) && vals.iter().all(|t| t.text().is_ok()) && vals.iter().any(|t| !t.data().unwrap().is_empty()) { v.texts.push(i); }
            let better = |j: &usize| pool.entries[*j].cost > e.cost;
            if v.found.get(&vals).is_none_or(better) { v.found.insert(vals, i); }
        }
        v
    }
    pub fn defined(&self) -> impl Iterator<Item = &'a Entry> + '_ {
        self.pool.entries.iter().filter(|e| self.lanes.iter().all(|l| e.vals[*l].is_some()))
    }
    pub fn lookup(&self, want: &[Value]) -> Option<(X, u32)> {
        self.found.get(&want.iter().collect::<Vec<_>>()).map(|i| (self.pool.entries[*i].x.clone(), self.pool.entries[*i].cost))
    }
    /// A value from the pool, a fixed value, or for text a mix of both joined together.
    pub fn make(&self, want: &[Value]) -> Option<(X, u32)> {
        if let Some(x) = self.lookup(want) { return Some(x); }
        if want.iter().any(|v| matches!(v, Value::Int(_))) {
            return (self.general && want.windows(2).all(|w| w[0] == w[1])).then(|| (constant(want[0].clone()), 2));
        }
        if let (true, Ok(d)) = (self.general && want.windows(2).all(|w| w[0] == w[1]), want[0].data()) { return Some((constant(want[0].clone()), literal_cost(d.len()))); }
        let want: Vec<&str> = want.iter().map(|v| v.text().ok()).collect::<Option<_>>()?;
        self.join(&want, &mut HashMap::new())
    }
    /// The cheapest way to spell the wanted texts from left to right. Remaining parts are solved once.
    fn join(&self, want: &[&str], known: &mut HashMap<Vec<usize>, Option<(X, u32)>>) -> Option<(X, u32)> {
        if want.iter().all(|w| w.is_empty()) { return Some((constant(Value::bytes("")), 0)); }
        if want.windows(2).all(|w| w[0] == w[1]) && self.general { return Some((constant(Value::bytes(want[0])), literal_cost(want[0].len()))); }
        let key: Vec<usize> = want.iter().map(|w| w.len()).collect();
        if let Some(x) = known.get(&key) { return x.clone(); }
        if known.len() > 500 { return None; }
        let common = want[1..].iter().fold(want[0].len(), |n, w| want[0].bytes().zip(w.bytes()).take(n).take_while(|(a, b)| a == b).count());
        let mut best: Option<(X, u32)> = None;
        for i in &self.texts {
            let e = &self.pool.entries[*i];
            let text = |k: usize| e.vals[self.lanes[k]].as_ref().unwrap().text().unwrap();
            for (k, _) in want[0].match_indices(text(0)).take_while(|(k, _)| *k <= common && (*k == 0 || self.general)) {
                let Some(rest) = want.iter().enumerate().map(|(n, w)| w.get(k..)?.strip_prefix(text(n))).collect::<Option<Vec<_>>>() else { continue };
                let cost = e.cost + if k > 0 { 1 + literal_cost(k) } else { 0 };
                let beaten = |best: &Option<(X, u32)>, cost: u32| best.as_ref().is_some_and(|b| b.1 <= cost);
                if beaten(&best, cost) { continue; }
                let mut x = e.x.clone();
                if k > 0 { x = pure("text.concat", vec![constant(Value::bytes(&want[0][..k])), x]); }
                if rest.iter().all(|r| r.is_empty()) { best = Some((x, cost)); continue; }
                // Below a directory, joining paths needs no fixed "/".
                let below = rest.iter().map(|r| r.strip_prefix('/')).collect::<Option<Vec<_>>>()
                    .filter(|b| b.iter().enumerate().all(|(n, b)| normalize(b).is_ok_and(|p| p == *b) && normalize(text(n)).is_ok_and(|p| p == text(n))));
                if let Some((tail, more)) = below.and_then(|b| self.join(&b, known)) {
                    if k == 0 && !beaten(&best, cost + 1 + more) { best = Some((pure("path.join", vec![x.clone(), tail]), cost + 1 + more)); }
                }
                if let Some((tail, more)) = self.join(&rest, known) {
                    if !beaten(&best, cost + 1 + more) { best = Some((pure("text.concat", vec![x, tail]), cost + 1 + more)); }
                }
            }
        }
        known.insert(key, best.clone());
        best
    }

    /// Texts that name something in the world or the goal of every lane, including built ones.
    pub fn paths(&self, worlds: &[Memory], goals: &[Files]) -> Vec<(X, Vec<String>, u32)> {
        let world = |k: usize| self.pool.lanes[self.lanes[k]].world;
        let mut out: Vec<(X, Vec<String>, u32)> = vec![];
        let mut seen = HashSet::new();
        let mut push = |x: X, v: Vec<String>, cost: u32| if seen.insert(v.clone()) { out.push((x, v, cost)); };
        for e in self.defined().filter(|e| is_text(e.ty)) {
            let names: Option<Vec<String>> = self.lanes.iter().map(|l| normalize(e.vals[*l].as_ref()?.text().ok()?).ok()).collect();
            let Some(names) = names else { continue };
            if names.iter().enumerate().all(|(k, n)| worlds[world(k)].files.contains_key(n) || goals[world(k)].contains_key(n)) { push(e.x.clone(), names, e.cost); }
        }
        // Names that changed and no value spells yet: find the piece of each that is known.
        let changed: Vec<Vec<&String>> = (0..self.lanes.len()).map(|k| {
            let (a, b) = (&worlds[world(k)].files, &goals[world(k)]);
            a.keys().filter(|p| a.get(*p) != b.get(*p)).chain(b.keys().filter(|p| !a.contains_key(*p))).collect()
        }).collect();
        let mut targets: Vec<Vec<&String>> = vec![];
        if changed.iter().all(|c| c.len() == 1) { targets.push(changed.iter().map(|c| c[0]).collect()); }
        if self.general { for p in changed[0].iter().take(32) { if worlds.iter().zip(goals).enumerate().all(|(w, (a, b))| !(0..self.lanes.len()).any(|k| world(k) == w) || a.files.contains_key(*p) || b.contains_key(*p)) { targets.push(vec![*p; self.lanes.len()]); } } }
        for p in changed[0].iter().take(32) {
            // The same name in another case has the same depth and the same kind of change.
            let sort = |k: usize, q: &str| {
                let kind = |f: &Files| f.get(q).map(|v| v.is_some());
                (q.matches('/').count(), kind(&worlds[world(k)].files), kind(&goals[world(k)]))
            };
            let alike: Vec<Vec<&String>> = (0..self.lanes.len()).map(|k| if k == 0 { vec![*p] } else { changed[k].iter().filter(|q| sort(k, q) == sort(0, p)).copied().collect() }).collect();
            let count = alike.iter().try_fold(1usize, |n, a| n.checked_mul(a.len())).unwrap_or(usize::MAX);
            if count <= 256 {
                for n in 0..count { let mut n = n; targets.push(alike.iter().map(|a| { let q = a[n % a.len()]; n /= a.len(); q }).collect()); }
                continue;
            }
            for i in &self.texts {
                let text = |k: usize| self.pool.entries[*i].vals[self.lanes[k]].as_ref().unwrap().text().unwrap();
                for (at, t) in p.match_indices(text(0)) {
                    let (head, tail) = (&p[..at], &p[at + t.len()..]);
                    if !self.general && at > 0 { continue; }
                    let fits = |exact: bool| (0..self.lanes.len()).map(|k| {
                        let mut all = alike[k].iter().filter(|q| q.strip_prefix(head).and_then(|q| q.strip_prefix(text(k))).is_some_and(|r| !exact || r == tail));
                        all.next().filter(|_| all.next().is_none()).copied()
                    }).collect::<Option<Vec<_>>>();
                    targets.extend(fits(true).into_iter().chain(fits(false)));
                }
            }
        }
        targets.sort();
        targets.dedup();
        for t in targets.into_iter().take(1000) {
            let want: Vec<Value> = t.iter().map(|p| Value::bytes(p.as_bytes())).collect();
            if let Some((x, cost)) = self.make(&want) { push(x, t.into_iter().cloned().collect(), cost); }
        }
        out
    }
}
