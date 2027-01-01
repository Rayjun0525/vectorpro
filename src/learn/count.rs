//! Calculations that need repetition: "while a test holds, update these numbers together".
use super::build::Builder;
use crate::ops::{self, Type, Value};
use crate::program::{Body, Callee, Module, Program};
use crate::world::{Files, Memory};
use std::collections::HashMap;
use std::sync::{atomic::{AtomicUsize, Ordering}, Mutex};
use std::time::Instant;

const TURNS: usize = 200;
const MAX_VARS: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Call { f: Option<Callee>, args: [usize; 3], n: usize }

#[derive(Clone, Debug)]
struct Shape { start: Vec<i64>, test: (Call, bool), updates: Vec<(usize, Call)>, guard: Option<(usize, Call, bool)>, output: usize }

/// Results for small numbers, which the search asks for over and over.
struct Known<'a> { m: &'a Module, small: Vec<Vec<Option<i64>>> }
const SMALL: i64 = 64;

impl<'a> Known<'a> {
    fn new(m: &'a Module, library: &[(Option<Callee>, usize)]) -> Known<'a> {
        let mut k = Known { m, small: vec![vec![]; m.functions.len()] };
        for (f, n) in library {
            let Some(Callee::Function(i)) = f else { continue };
            let call = |a, b| direct(m, &Call { f: *f, args: [0, 1, 1], n: *n }, &[a, b, 0]);
            k.small[*i] = (-SMALL..SMALL).flat_map(|a| (-SMALL..SMALL).take(if *n == 1 { 1 } else { usize::MAX }).map(move |b| (a, b))).map(|(a, b)| call(a, b)).collect();
        }
        k
    }
}

fn run(k: &Known, c: &Call, v: &[i64; MAX_VARS]) -> Option<i64> {
    let x = [v[c.args[0]], v[c.args[1]], v[c.args[2]]];
    if let Some(Callee::Function(f)) = c.f {
        let near = |v: i64| (-SMALL..SMALL).contains(&v);
        if c.n == 1 && near(x[0]) { return k.small[f][(x[0] + SMALL) as usize]; }
        if c.n == 2 && near(x[0]) && near(x[1]) { return k.small[f][((x[0] + SMALL) * 2 * SMALL + x[1] + SMALL) as usize]; }
    }
    direct(k.m, c, &x)
}

fn direct(m: &Module, c: &Call, x: &[i64; 3]) -> Option<i64> {
    match c.f {
        None => Some(x[0]),
        Some(Callee::Op(_)) => x[0].checked_add(1),
        Some(Callee::Function(f)) => match &m.functions[f].body {
            Body::Cell(cell) => cell.run(&x[..c.n]).ok(),
            Body::Program(_) => m.run(f, x[..c.n].iter().map(|v| Value::Int(*v)).collect(), &mut Memory::new(Files::new(), vec![]), &mut 5_000).ok()??.int().ok(),
        },
    }
}

impl Shape {
    /// Whether the test ever fails, which depends only on the numbers that feed it.
    fn ends(&self, k: &Known, x: &[i64], seen: &mut Ends) -> bool {
        let mut feeds: Vec<usize> = self.test.0.args[..self.test.0.n].to_vec();
        let mut i = 0;
        while i < feeds.len() {
            for (to, c) in &self.updates { if *to == feeds[i] { for a in &c.args[..c.n] { if !feeds.contains(a) { feeds.push(*a); } } } }
            i += 1;
        }
        if self.guard.as_ref().is_some_and(|g| feeds.contains(&g.0)) { return true; }
        let updates: Vec<(usize, Call)> = self.updates.iter().filter(|u| feeds.contains(&u.0)).copied().collect();
        *seen.entry((self.test.0, self.test.1, updates.clone())).or_insert_with(|| {
            let part = Shape { updates, output: feeds[0], ..self.clone() };
            part.last(k, x).is_some()
        })
    }

    fn explains(&self, k: &Known, x: &[i64], y: i64) -> bool { self.last(k, x).is_some_and(|v| v[self.output] == y) }

    /// All numbers when the loop ends.
    fn last(&self, m: &Known, x: &[i64]) -> Option<[i64; MAX_VARS]> {
        let mut v = [0; MAX_VARS];
        v[..x.len()].copy_from_slice(x);
        v[x.len()..x.len() + self.start.len()].copy_from_slice(&self.start);
        for _ in 0..TURNS {
            match run(m, &self.test.0, &v) {
                None => return None,
                Some(t) if (t != 0) != self.test.1 => return Some(v),
                _ => {}
            }
            let old = v;
            for (to, c) in &self.updates {
                if let Some((g, test, wanted)) = &self.guard {
                    if g == to { match run(m, test, &old) { None => return None, Some(t) if (t != 0) != *wanted => continue, _ => {} } }
                }
                v[*to] = run(m, c, &old)?;
            }
            if v == old { return None; }
        }
        None
    }

    fn program(&self, m: &Module, arity: usize) -> Program {
        let mut g = Builder::new(m);
        let inputs: Vec<usize> = (0..arity).map(|_| g.register(None)).collect();
        let mut vars = inputs.clone();
        for s in &self.start { let r = g.register(Some(Value::Int(*s))); vars.push(r); }
        let (top, body, out) = (g.label(), g.label(), g.label());
        let value = |g: &mut Builder, c: &Call, dest: usize| match c.f {
            None => g.copy(vars[c.args[0]], dest),
            Some(f) => g.call(f, c.args[..c.n].iter().map(|a| vars[*a]).collect(), Some(dest)),
        };
        g.place(top);
        let test = if self.test.0.f.is_none() { vars[self.test.0.args[0]] } else { let t = g.register(None); value(&mut g, &self.test.0, t); t };
        g.branch(vec![vec![(test, self.test.1)]], body, out);
        g.place(body);
        // Compute all new numbers from the old ones, then replace them.
        let new: Vec<usize> = self.updates.iter().map(|_| g.register(None)).collect();
        for ((to, c), r) in self.updates.iter().zip(&new) {
            match &self.guard {
                Some((t, test, wanted)) if t == to => {
                    let (change, go) = (g.label(), g.label());
                    g.copy(vars[*to], *r);
                    let flag = if test.f.is_none() { vars[test.args[0]] } else { let f = g.register(None); value(&mut g, test, f); f };
                    g.branch(vec![vec![(flag, *wanted)]], change, go);
                    g.place(change);
                    value(&mut g, c, *r);
                    g.place(go);
                }
                _ => value(&mut g, c, *r),
            }
        }
        for ((to, _), r) in self.updates.iter().zip(&new) { g.copy(*r, vars[*to]); }
        g.branch(vec![], top, top);
        g.place(out);
        let result = vars[self.output];
        g.finish(inputs, Some(result))
    }
}

/// The smallest loop of this form that explains every example.
pub fn learn(m: &Module, examples: &[(Vec<i64>, i64)], until: Instant) -> Option<Program> {
    let arity = examples[0].0.len();
    let mut examples = examples.to_vec();
    examples.sort_by_key(|(x, _)| x.iter().map(|v| v.unsigned_abs() as u128).sum::<u128>());
    // Small cases that still repeat reject most candidates at once.
    examples.sort_by_key(|(x, _)| x.contains(&0));
    let mut library: Vec<(Option<Callee>, usize)> = vec![(ops::find("number.next").map(Callee::Op), 1)];
    for f in 0..m.functions.len() {
        let (i, o) = m.signature(Callee::Function(f));
        if o == Some(Type::Int) && i.iter().all(|t| *t == Type::Int) && i.len() <= 2 && m.touch(Callee::Function(f)) == ops::Touch::Nothing { library.push((Some(Callee::Function(f)), i.len())); }
    }
    let known = Known::new(m, &library);
    for (start, guarded) in [(vec![], false), (vec![0], false), (vec![1], false), (vec![0], true), (vec![1], true), (vec![0, 1], false)] {
        let n = arity + start.len();
        if n > MAX_VARS { continue; }
        let mut calls = vec![];
        for (f, k) in &library {
            for a in 0..n { if *k == 1 { calls.push(Call { f: *f, args: [a, 0, 0], n: 1 }); } else { for b in 0..n { calls.push(Call { f: *f, args: [a, b, 0], n: 2 }); } } }
        }
        let values: Vec<Call> = (0..n).map(|a| Call { f: None, args: [a, 0, 0], n: 1 }).collect();
        let mut tests: Vec<(Call, bool)> = values.iter().map(|c| (*c, true)).collect();
        if !guarded { tests.extend(calls.iter().flat_map(|c| [(*c, true), (*c, false)])); }
        let guards: Vec<(Call, bool)> = calls.iter().filter(|c| c.n == 1).chain(&values).flat_map(|c| [(*c, true), (*c, false)]).collect();
        let mut masks: Vec<usize> = (1..1 << n).collect();
        masks.sort_by_key(|m| m.count_ones());
        for mask in masks {
            let targets: Vec<usize> = (0..n).filter(|v| mask >> v & 1 == 1).collect();
            let options: Vec<Vec<Call>> = targets.iter().map(|t| calls.iter().chain(&values).filter(|c| !(c.f.is_none() && c.args[0] == *t)).copied().collect()).collect();
            let total: usize = options.iter().map(Vec::len).product();
            let form = Form { start: &start, guarded, tests: &tests, guards: &guards, targets: &targets, options: &options, arity };
            // Blocks are searched side by side; the earliest match wins, whichever thread finds it.
            let (next, found) = (AtomicUsize::new(0), Mutex::new(None::<(usize, Shape)>));
            std::thread::scope(|s| for _ in 0..std::thread::available_parallelism().map_or(1, |n| n.get()) {
                s.spawn(|| {
                    let mut seen = HashMap::new();
                    loop {
                        let block = next.fetch_add(1, Ordering::Relaxed) * BLOCK;
                        if block >= total || found.lock().unwrap().as_ref().is_some_and(|f| f.0 < block) || Instant::now() > until { return; }
                        for k in block..total.min(block + BLOCK) {
                            if let Some(shape) = form.find(k, &known, &examples, &mut seen) {
                                let mut f = found.lock().unwrap();
                                if f.as_ref().is_none_or(|f| k < f.0) { *f = Some((k, shape)); }
                                return;
                            }
                        }
                    }
                });
            });
            if let Some((_, shape)) = found.into_inner().unwrap() { return Some(shape.program(m, arity)); }
            if Instant::now() > until { return None; }
        }
    }
    None
}

const BLOCK: usize = 32;
type Ends = HashMap<(Call, bool, Vec<(usize, Call)>), bool>;

/// All loops that update the same numbers.
struct Form<'a> { start: &'a [i64], guarded: bool, tests: &'a [(Call, bool)], guards: &'a [(Call, bool)], targets: &'a [usize], options: &'a [Vec<Call>], arity: usize }

impl Form<'_> {
    /// The first loop with the `k`-th choice of updates that explains every example.
    fn find(&self, k: usize, known: &Known, examples: &[(Vec<i64>, i64)], seen: &mut Ends) -> Option<Shape> {
        let mut rest = k;
        let updates: Vec<(usize, Call)> = self.targets.iter().zip(self.options).map(|(t, o)| { let c = o[rest % o.len()]; rest /= o.len(); (*t, c) }).collect();
        let reads = |c: &Call, v: usize| c.args[..c.n].contains(&v);
        for (test, wanted) in self.tests {
            if !self.targets.iter().any(|t| reads(test, *t)) { continue; }
            for output in self.targets.iter().copied() {
                // Every updated number must matter to the result or to the test.
                let pointless = |g: Option<&Call>| self.targets.iter().any(|t| *t != output && !reads(test, *t) && !g.is_some_and(|g| reads(g, *t)) && !updates.iter().any(|(to, c)| to != t && reads(c, *t)));
                if output >= self.arity && self.start.is_empty() || !self.guarded && pointless(None) { continue; }
                let mut shape = Shape { start: self.start.to_vec(), test: (*test, *wanted), updates: updates.clone(), guard: None, output };
                if !shape.ends(known, &examples[0].0, seen) { continue; }
                let fits = |s: &Shape| examples.iter().all(|(x, y)| s.explains(known, x, *y));
                if !self.guarded { if fits(&shape) { return Some(shape); } continue; }
                for (g, w) in self.guards {
                    if pointless(Some(g)) { continue; }
                    shape.guard = Some((output, *g, *w));
                    if fits(&shape) { return Some(shape); }
                }
            }
        }
        None
    }
}
