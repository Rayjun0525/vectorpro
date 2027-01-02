//! Finds actions that turn every example's files into the wanted ones.
//!
//! An action is considered only if everything it changes ends up as wanted in every case, so each
//! one brings the goal closer. Best-first search orders them and prefers the fewest and simplest.
use super::pool::{apply, is_text, pure, constant, Entry, Fold, Lane, Pool, View, E, X};
use super::rules::{self, Mask, FACTS, MAX_CASES};
use crate::ops::{self, Touch, Type, Value};
use crate::program::{Callee, Module};
use crate::world::{Files, Memory, World};
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

pub type Act = (Callee, Vec<X>);
pub type Facts = Vec<Vec<(X, bool)>>;

#[derive(Clone, Debug, PartialEq)]
pub struct Loop { pub over: X, pub bytes: bool, pub when: Facts, pub body: Vec<Act>, pub folds: Vec<X> }

#[derive(Clone, Debug, PartialEq)]
pub enum Item {
    Do(Act),
    Outside(usize, Vec<X>),
    /// The same outside call again and again, until its result, `E::Item`, fits.
    Wait(usize, Vec<X>, Facts),
    Loop(Loop),
    /// Files changed, and what they now contain matters from here on.
    Look,
}

/// How often a plan may look again at the files it changed.
const LOOKS: u32 = 2;

#[derive(Clone, Debug, PartialEq, Default)]
pub struct Plan { pub items: Vec<Item>, pub output: Option<X> }

/// Everything the search is about: the library, and what each case should become.
pub struct Problem<'a> {
    pub module: &'a Module,
    pub goals: Vec<Files>,
    pub outputs: Vec<Option<Value>>,
    pub until: Instant,
}

impl Problem<'_> {
    pub fn late(&self) -> bool { Instant::now() > self.until }
}

fn op(name: &str) -> Callee { Callee::Op(ops::find(name).unwrap()) }

/// A loop being considered: its items are the lanes of `view`.
pub struct Looping<'a> {
    pub view: View<'a>,
    pub over: X,
    pub bytes: bool,
    pub when: Facts,
    /// Every wanted value that the loop can accumulate.
    folds: Vec<(Vec<Value>, X)>,
}

#[derive(Clone)]
struct Node { worlds: Vec<Memory>, phase: u8, plan: Option<Rc<Link>>, g: u32 }
struct Link { item: Item, phase: u8, before: Option<Rc<Link>> }

/// A plan for the cases of `view`, starting at `worlds`. `looping` allows one loop in the middle.
pub fn search(p: &Problem, view: &View, worlds: &[Memory], depth: u32, looping: Option<&Looping>) -> Option<Plan> {
    search_from(p, view, worlds, depth, looping, LOOKS)
}

fn search_from(p: &Problem, view: &View, worlds: &[Memory], depth: u32, looping: Option<&Looping>, looks: u32) -> Option<Plan> {
    let active: Vec<usize> = { let mut a: Vec<usize> = view.lanes.iter().map(|l| view.pool.lanes[*l].world).collect(); a.dedup(); a };
    let share = looping.map_or(1, |l| active.iter().map(|w| l.view.lanes.iter().filter(|x| l.view.pool.lanes[**x].world == *w).count()).max().unwrap_or(1).max(1) as u32);
    let distance = |w: &[Memory]| active.iter().map(|i| {
        let (have, want) = (&w[*i].files, &p.goals[*i]);
        let add: Vec<_> = want.iter().filter(|(k, v)| have.get(*k) != Some(v)).collect();
        let gone: Vec<_> = have.iter().filter(|(k, _)| !want.contains_key(*k)).collect();
        let moves = gone.iter().filter(|(_, v)| v.is_some() && add.iter().any(|(_, a)| a == v)).count();
        ((add.len() + gone.len() - moves.min(add.len())) as u32).div_ceil(share) * 10 + ((w[*i].observed.len() - w[*i].used) as u32) * 10
    }).max().unwrap_or(0);
    let paths = [view.paths(worlds, &p.goals), looping.map_or(vec![], |l| l.view.paths(worlds, &p.goals))];
    let start = Node { worlds: worlds.to_vec(), phase: 0, plan: None, g: 0 };
    let mut nodes = vec![start];
    let mut heap = BinaryHeap::from([(std::cmp::Reverse(distance(worlds)), 0u32, std::cmp::Reverse(0usize))]);
    let mut best: HashMap<(Vec<Files>, u8), u32> = HashMap::new();
    let mut expanded = 0;
    while let Some((_, _, std::cmp::Reverse(id))) = heap.pop() {
        let node = nodes[id].clone();
        let key = (active.iter().map(|w| node.worlds[*w].files.clone()).collect::<Vec<_>>(), node.phase);
        if best.get(&key).is_some_and(|g| *g < node.g) { continue; }
        expanded += 1;
        if expanded > 5000 || p.late() { return None; }
        if active.iter().all(|w| node.worlds[*w].files == p.goals[*w] && node.worlds[*w].used == node.worlds[*w].observed.len()) {
            // If the output cannot be made, no other order of actions helps: the values stay the same.
            return output(p, view, looping).map(|o| unroll(&node.plan, looping, o));
        }
        // A process or network call comes next whenever its inputs are known.
        if looping.is_none() {
            if let Some((o, args)) = outside(view, &active, &node.worlds) {
                if let Some((worlds, until)) = wait(p, &active, &node.worlds, o) {
                    let after = Node { worlds, ..node.clone() };
                    if let Some(plan) = continue_with(p, view, &active, &after, Item::Wait(o, args.clone(), until), depth, looks) { return Some(plan); }
                }
                if let Some(plan) = continue_with(p, view, &active, &node, Item::Outside(o, args), depth, looks) { return Some(plan); }
            }
        }
        let mut next = vec![];
        for phase in node.phase..if looping.is_some() { 3 } else { 1 } {
            let (v, names) = if phase == 1 { (&looping.unwrap().view, &paths[1]) } else { (view, &paths[0]) };
            let folds = if phase == 2 { &looping.unwrap().folds[..] } else { &[] };
            actions(p, v, names, &node.worlds, folds, &mut |act, cost| next.push((act, cost, phase)));
        }
        for (act, cost, phase) in next {
            let v = if phase == 1 { &looping.unwrap().view } else { view };
            let folds = if phase == 2 { &looping.unwrap().folds[..] } else { &[] };
            let Some(w) = perform(p, v, &act, folds, &node.worlds) else { continue };
            let g = node.g + 10 + cost;
            let key = (active.iter().map(|i| w[*i].files.clone()).collect::<Vec<_>>(), phase);
            if best.get(&key).is_some_and(|b| *b <= g) { continue; }
            best.insert(key, g);
            heap.push((std::cmp::Reverse(g + distance(&w)), g, std::cmp::Reverse(nodes.len())));
            nodes.push(Node { worlds: w, phase, g, plan: Some(Rc::new(Link { item: Item::Do(act), phase, before: node.plan.clone() })) });
        }
    }
    // Nothing more can be done with what was known at the start: look again at the most advanced states.
    if looping.is_some() || looks == 0 { return None; }
    let mut far: Vec<&Node> = nodes[1..].iter().filter(|n| best.get(&(active.iter().map(|w| n.worlds[*w].files.clone()).collect::<Vec<_>>(), 0)) == Some(&n.g)).collect();
    far.sort_by_key(|n| (distance(&n.worlds), n.g));
    far.into_iter().take(12).find_map(|n| if p.late() { None } else { continue_with(p, view, &active, n, Item::Look, depth, looks - 1) })
}

fn unroll(plan: &Option<Rc<Link>>, looping: Option<&Looping>, output: Option<X>) -> Plan {
    let (mut parts, mut at) = ([vec![], vec![], vec![]], plan.as_ref());
    while let Some(l) = at { parts[l.phase as usize].push(l.item.clone()); at = l.before.as_ref(); }
    for p in &mut parts { p.reverse(); }
    let [mut items, body, after] = parts;
    if let Some(l) = looping {
        let mut folds: Vec<X> = vec![];
        let mut note = |x: &X| collect(x, &mut folds);
        for i in &after { if let Item::Do((_, a)) = i { a.iter().for_each(&mut note); } }
        output.iter().for_each(&mut note);
        let body = body.into_iter().map(|i| match i { Item::Do(a) => a, _ => unreachable!() }).collect();
        items.push(Item::Loop(Loop { over: l.over.clone(), bytes: l.bytes, when: l.when.clone(), body, folds }));
    }
    items.extend(after);
    Plan { items, output }
}

fn collect(x: &X, out: &mut Vec<X>) {
    match &**x {
        E::Fold(..) if !out.contains(x) => out.push(x.clone()),
        E::Call(_, a, _) => a.iter().for_each(|a| collect(a, out)),
        _ => {}
    }
}

/// `None` if the wanted output cannot be made; `Some(None)` if there is none.
fn output(p: &Problem, view: &View, looping: Option<&Looping>) -> Option<Option<X>> {
    let want: Vec<&Option<Value>> = view.lanes.iter().map(|l| &p.outputs[view.pool.lanes[*l].world]).collect();
    if want.iter().all(|w| w.is_none()) { return Some(None); }
    let want: Vec<Value> = want.into_iter().cloned().collect::<Option<_>>()?;
    let fold = looping.and_then(|l| l.folds.iter().find(|f| f.0 == want)).map(|f| f.1.clone());
    fold.or_else(|| view.make(&want).map(|x| x.0)).map(Some)
}

/// An observed value; numbers are recorded as decimal text.
fn seen(data: &[u8], t: Type) -> Option<Value> {
    if t == Type::Int { std::str::from_utf8(data).ok()?.parse().ok().map(Value::Int) } else { Some(Value::bytes(data)) }
}

/// The next observed call, if all its inputs can be made the same way in every case.
fn outside(view: &View, active: &[usize], worlds: &[Memory]) -> Option<(usize, Vec<X>)> {
    let next = active.iter().map(|w| worlds[*w].observed.get(worlds[*w].used)).collect::<Option<Vec<_>>>()?;
    let first = next.first()?;
    if next.iter().any(|o| o.op != first.op) { return None; }
    let o = ops::find(&first.op)?;
    let args = (0..first.args.len()).map(|a| {
        let want = next.iter().map(|w| seen(&w.args[a], ops::OPS[o].inputs[a])).collect::<Option<Vec<_>>>()?;
        view.make(&want).map(|x| x.0)
    }).collect::<Option<_>>()?;
    Some((o, args))
}

/// How many times in a row the next observed call was made with the same inputs.
pub fn repeats(w: &Memory) -> usize {
    let Some(first) = w.observed.get(w.used) else { return 0 };
    w.observed[w.used..].iter().take_while(|o| o.op == first.op && o.args == first.args).count()
}

/// If the cases repeat the next call a different number of times: the worlds before the last time,
/// and what tells the last result from the earlier ones.
fn wait(p: &Problem, active: &[usize], worlds: &[Memory], o: usize) -> Option<(Vec<Memory>, Facts)> {
    let counts: Vec<usize> = active.iter().map(|w| repeats(&worlds[*w])).collect();
    if counts.windows(2).all(|c| c[0] == c[1]) || counts.iter().sum::<usize>() > MAX_CASES { return None; }
    let (mut last, mut lanes, mut vals) = (vec![], vec![], vec![]);
    let mut after = worlds.to_vec();
    for (w, n) in active.iter().zip(&counts) {
        for i in 0..*n {
            let call = &worlds[*w].observed[worlds[*w].used + i];
            if i + 1 < *n && call.after.is_some() { return None; }
            last.push(i + 1 == *n);
            lanes.push(Lane { world: *w, inputs: vec![], item: None });
            vals.push(seen(&call.result, ops::OPS[o].output));
        }
        after[*w].used += n - 1;
    }
    let mut pool = Pool::new(lanes, 0, 0);
    pool.add(Rc::new(E::Item), ops::OPS[o].output, vals, 0);
    pool.grow(p.module, worlds, &p.goals, 1, &|| p.late());
    let n = last.len();
    let known: Vec<_> = facts(&View::new(&pool, (0..n).collect())).into_iter()
        .filter(|f| !f.0.any(&|e| matches!(e, E::Call(c, ..) if p.module.touch(*c) != Touch::Nothing))).collect();
    let run = Mask::of(|k| last[k], n);
    Some((after, rule(&known, run, Mask::of(|_| true, n).without(&run))?))
}

/// Knowledge after an outside call, or after a new look: what was known before plus what is new.
pub fn advance(p: &Problem, pool: &Pool, worlds: &mut [Memory], o: Option<usize>, depth: u32) -> Pool {
    let mut next = Pool::new(pool.lanes.clone(), pool.stage + 1, pool.outside + o.is_some() as usize);
    for e in pool.entries.iter().filter(|e| e.cost <= 1).take(300) { next.add(e.x.clone(), e.ty, e.vals.clone(), 0); }
    if let Some(o) = o {
        let vals = pool.lanes.iter().map(|l| {
            let w = &mut worlds[l.world];
            let call = w.observed.get(w.used).filter(|x| x.op == ops::OPS[o].name)?.clone();
            w.outside(&call.op, &call.args.iter().map(|a| &a[..]).collect::<Vec<_>>()).ok().and_then(|r| seen(&r, ops::OPS[o].output))
        }).collect();
        next.add(Rc::new(E::Outside(pool.outside)), ops::OPS[o].output, vals, 0);
    }
    next.grow(p.module, worlds, &p.goals, depth, &|| p.late());
    next
}

fn continue_with(p: &Problem, view: &View, active: &[usize], node: &Node, item: Item, depth: u32, looks: u32) -> Option<Plan> {
    let mut worlds = node.worlds.clone();
    // Only this plan's cases got here; others keep their state and lose nothing.
    let lanes: Vec<Lane> = view.pool.lanes.iter().filter(|l| active.contains(&l.world)).cloned().collect();
    let mut narrow = Pool::new(lanes, view.pool.stage, view.pool.outside);
    for e in &view.pool.entries {
        let vals = e.vals.iter().zip(&view.pool.lanes).filter(|(_, l)| active.contains(&l.world)).map(|(v, _)| v.clone()).collect();
        narrow.add(e.x.clone(), e.ty, vals, e.cost);
    }
    let call = if let Item::Outside(o, _) | Item::Wait(o, ..) = &item { Some(*o) } else { None };
    let pool = advance(p, &narrow, &mut worlds, call, depth);
    let rest = search_from(p, &View::new(&pool, (0..pool.lanes.len()).collect()), &worlds, depth, None, looks)?;
    let mut plan = unroll(&node.plan, None, rest.output);
    plan.items.push(item);
    plan.items.extend(rest.items);
    Some(plan)
}

/// What is at a path: nothing, a directory or a file.
type State<'a> = Option<&'a Option<Arc<Vec<u8>>>>;

/// Calls `emit` with every action that is right in all cases of the view.
fn actions(p: &Problem, view: &View, paths: &[(X, Vec<String>, u32)], worlds: &[Memory], folds: &[(Vec<Value>, X)], emit: &mut dyn FnMut(Act, u32)) {
    let lanes: Vec<usize> = view.lanes.iter().map(|l| view.pool.lanes[*l].world).collect();
    if lanes.is_empty() { return; }
    let all = |names: &[String], f: &dyn Fn(State, State) -> bool|
        lanes.iter().zip(names).all(|(w, n)| f(worlds[*w].files.get(n), p.goals[*w].get(n)));
    for (x, names, cost) in paths {
        if all(names, &|have, want| matches!(have, Some(Some(_))) && !matches!(want, Some(Some(_)))) { emit((op("file.remove"), vec![x.clone()]), *cost); }
        if all(names, &|have, want| have.is_none() && matches!(want, Some(None))) { emit((op("directory.create"), vec![x.clone()]), *cost); }
        if all(names, &|have, want| matches!(have, Some(None)) && !matches!(want, Some(None))) { emit((op("directory.remove"), vec![x.clone()]), *cost); }
        if all(names, &|_, want| matches!(want, Some(Some(_)))) && !all(names, &|have, want| have == want) {
            let content: Vec<Value> = lanes.iter().zip(names).map(|(w, n)| Value::Bytes(p.goals[*w][n].clone().unwrap())).collect();
            let fold = folds.iter().find(|f| f.0 == content).map(|f| (f.1.clone(), 1));
            if let Some((c, more)) = fold.or_else(|| view.make(&content)) { emit((op("file.write"), vec![x.clone(), c]), cost + more); }
            for (from, old, more) in paths {
                let fits = lanes.iter().zip(names.iter().zip(old)).all(|(w, (to, from))| to != from
                    && matches!(worlds[*w].files.get(from), Some(Some(d)) if p.goals[*w][to].as_ref() == Some(d)) && !matches!(p.goals[*w].get(from), Some(Some(_))));
                if fits { emit((op("file.move"), vec![from.clone(), x.clone()]), cost + more); }
            }
        }
    }
    // Learned functions that change files.
    for f in (0..p.module.functions.len()).map(Callee::Function).filter(|f| p.module.touch(*f) == Touch::Writes) {
        let mut combos: Vec<(Vec<X>, u32)> = vec![(vec![], 0)];
        for t in p.module.signature(f).0 {
            let fits = |e: &&Entry| e.cost <= 2 && (e.ty == t || t == Type::Bytes && is_text(e.ty));
            combos = combos.iter().flat_map(|(a, c)| {
                let named = paths.iter().filter(move |_| t == Type::Path).map(|(x, _, n)| (x.clone(), *n));
                let plain = view.defined().filter(fits).filter(move |_| t != Type::Path).map(|e| (e.x.clone(), e.cost));
                named.chain(plain).map(move |(x, n)| ([&a[..], &[x]].concat(), c + n)).collect::<Vec<_>>()
            }).take(2000).collect();
        }
        for (args, cost) in combos { emit((f, args), cost); }
    }
}

/// Value of `x` in one lane, recomputed when it was built after the pool.
pub fn value(p: &Problem, view: &View, x: &X, lane: usize, folds: &[(Vec<Value>, X)], slot: usize) -> Option<Value> {
    if let Some(f) = folds.iter().find(|f| f.1 == *x) { return Some(f.0[slot].clone()); }
    if let E::Const(v) = &**x { return Some(v.clone()); }
    if let Some(e) = view.pool.entries.iter().find(|e| e.x == *x) { return e.vals[lane].clone(); }
    let E::Call(c, args, _) = &**x else { return None };
    let args = args.iter().map(|a| value(p, view, a, lane, folds, slot)).collect::<Option<Vec<_>>>()?;
    apply(p.module, *c, args, &mut Memory::new(Files::new(), vec![]))
}

/// The worlds after an action, if it succeeds everywhere, changes something and only for the better.
pub fn perform(p: &Problem, view: &View, act: &Act, folds: &[(Vec<Value>, X)], worlds: &[Memory]) -> Option<Vec<Memory>> {
    let mut out = worlds.to_vec();
    for (slot, lane) in view.lanes.iter().enumerate() {
        let w = view.pool.lanes[*lane].world;
        let args = act.1.iter().map(|x| value(p, view, x, *lane, folds, slot)).collect::<Option<Vec<_>>>()?;
        match act.0 {
            Callee::Op(o) => { ops::call(o, args, &mut out[w]).ok()?; }
            Callee::Function(f) => { p.module.run(f, args, &mut out[w], &mut 20_000).ok()?; }
        }
    }
    let mut changed = false;
    for (w, (a, b)) in worlds.iter().zip(&out).enumerate() {
        if a.files == b.files { continue; }
        changed = true;
        let goal = &p.goals[w];
        let wrong = b.files.iter().any(|(k, v)| a.files.get(k) != Some(v) && goal.get(k) != Some(v))
            || a.files.iter().any(|(k, v)| !b.files.contains_key(k) && goal.get(k) == Some(v));
        if wrong { return None; }
    }
    changed.then_some(out)
}

/// Facts about the cases of a pool: every number, and whether texts share an ending.
pub fn facts(view: &View) -> Vec<(X, Mask, u32)> {
    let n = view.lanes.len();
    let mut out: Vec<(X, Mask, u32)> = vec![];
    let all = Mask::of(|_| true, n);
    let mut seen = HashSet::from([all, Mask::default()]);
    let mut entries: Vec<&Entry> = view.defined().collect();
    entries.sort_by_key(|e| e.cost);
    let mut push = |x: X, m: Mask, cost: u32, out: &mut Vec<(X, Mask, u32)>| if seen.insert(m) { seen.insert(all.without(&m)); out.push((x, m, cost)); };
    for e in &entries {
        if e.ty == Type::Int && !matches!(&*e.x, E::Const(_)) {
            push(e.x.clone(), Mask::of(|k| e.vals[view.lanes[k]] != Some(Value::Int(0)), n), e.cost, &mut out);
        }
    }
    if view.general || n > 2 {
        for e in entries.iter().filter(|e| is_text(e.ty) && e.cost <= 2) {
            let Some(texts) = view.lanes.iter().map(|l| e.vals[*l].as_ref().unwrap().text().ok()).collect::<Option<Vec<_>>>() else { continue };
            let mut endings = HashSet::new();
            for t in texts.iter().take(40) { for (i, _) in t.char_indices().rev().take(8) { endings.insert(&t[i..]); } }
            let mut endings: Vec<(&str, Mask)> = endings.into_iter().map(|s| (s, Mask::of(|k| texts[k].ends_with(s), n))).filter(|(_, m)| m.count() > 1 && *m != all).collect();
            // For equal facts the longest ending is the one the examples support.
            endings.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.0.cmp(b.0)));
            for (s, m) in endings { push(pure("text.ends_with", vec![e.x.clone(), constant(Value::bytes(s))]), m, e.cost + super::pool::literal_cost(s.len()), &mut out); }
        }
    }
    out.sort_by_key(|f| f.2);
    out.truncate(FACTS);
    out
}

pub fn rule(facts: &[(X, Mask, u32)], run: Mask, skip: Mask) -> Option<Facts> {
    let plain: Vec<(Mask, u32)> = facts.iter().map(|f| (f.1, f.2)).collect();
    Some(rules::find(&plain, run, skip)?.into_iter().map(|c| c.into_iter().map(|(i, w)| (facts[i].0.clone(), w)).collect()).collect())
}

/// Plans with one loop over a list, or over the bytes of a value.
pub fn search_loops(p: &Problem, view: &View, worlds: &[Memory], depth: u32, accept: &mut dyn FnMut(&Plan) -> bool) -> Option<Plan> {
    let outputs: Option<Vec<&Value>> = view.lanes.iter().map(|l| p.outputs[view.pool.lanes[*l].world].as_ref()).collect();
    let mut sources: Vec<(&Entry, bool)> = view.defined().filter(|e| e.ty == Type::List && e.cost <= 2).map(|e| (e, false)).collect();
    // Bytes that become other bytes of the same length may be changed one by one.
    let same = |e: &Entry| {
        let size = |k: usize| e.vals[view.lanes[k]].as_ref().unwrap().data().map_or(0, |d| d.len());
        outputs.as_ref().is_some_and(|o| o.iter().enumerate().all(|(k, v)| v.data().is_ok_and(|d| d.len() == size(k))))
            || view.lanes.iter().enumerate().all(|(k, l)| { let w = view.pool.lanes[*l].world;
                p.goals[w].iter().any(|(n, v)| worlds[w].files.get(n) != Some(v) && v.as_ref().is_some_and(|v| v.len() == size(k))) })
    };
    sources.extend(view.defined().filter(|e| is_text(e.ty) && e.cost <= 1 && same(e)).map(|e| (e, true)));
    for (e, bytes) in sources.into_iter().take(8) {
        let mut lanes = vec![];
        let mut owner = vec![];
        for (slot, l) in view.lanes.iter().enumerate() {
            let data = e.vals[*l].as_ref().unwrap().data().unwrap();
            let items: Vec<Value> = if bytes { data.iter().map(|b| Value::Int(*b as i64)).collect() } else { ops::items(data).unwrap_or_default().into_iter().map(Value::bytes).collect() };
            for (i, v) in items.into_iter().enumerate() {
                lanes.push(Lane { item: Some((v, i as i64)), ..view.pool.lanes[*l].clone() });
                owner.push((*l, slot));
            }
        }
        if lanes.is_empty() || lanes.len() > MAX_CASES { continue; }
        let mut pool = Pool::new(lanes, view.pool.stage, view.pool.outside);
        let items = |f: &dyn Fn(&(Value, i64)) -> Value| pool.lanes.iter().map(|l| Some(f(l.item.as_ref().unwrap()))).collect::<Vec<_>>();
        let (item, index) = (items(&|i| i.0.clone()), items(&|i| Value::Int(i.1)));
        pool.add(Rc::new(E::Item), if bytes { Type::Int } else { Type::Bytes }, item, 0);
        pool.add(Rc::new(E::Index), Type::Int, index, 0);
        for o in view.defined().filter(|o| o.cost <= 1) {
            let vals = owner.iter().map(|(l, _)| o.vals[*l].clone()).collect();
            pool.add(o.x.clone(), o.ty, vals, o.cost);
        }
        pool.grow(p.module, worlds, &p.goals, depth, &|| p.late());
        if p.late() { return None; }
        let every: Vec<usize> = (0..pool.lanes.len()).collect();
        let whole = View::new(&pool, every.clone());
        let known = facts(&whole);
        let n = every.len();
        let all = Mask::of(|_| true, n);
        // Which items to act on: all, those a fact holds for, or those an action is right for.
        let mut masks: Vec<Mask> = vec![all];
        for f in &known { masks.extend([f.1, all.without(&f.1)]); }
        for e in pool.entries.iter().filter(|e| is_text(e.ty) && e.cost <= 2) {
            let state = |k: usize| {
                let w = pool.lanes[k].world;
                let n = ops::normalize(e.vals[k].as_ref()?.text().ok()?).ok()?;
                Some((worlds[w].files.get(&n).cloned(), p.goals[w].get(&n).cloned()))
            };
            let states: Vec<_> = every.iter().map(|k| state(*k)).collect();
            masks.push(Mask::of(|k| matches!(&states[k], Some((a, b)) if a != b), n));
        }
        let mut tried = HashSet::new();
        masks.retain(|m| !m.empty() && tried.insert(*m));
        masks.sort_by_key(|m| std::cmp::Reverse(m.count()));
        for m in masks.into_iter().take(150) {
            if p.late() { return None; }
            let when = if m == all { vec![] } else { match rule(&known, m, all.without(&m)) { Some(r) => r, None => continue } };
            let inner = View::new(&pool, every.iter().copied().filter(|k| m.has(*k)).collect());
            let mut looping = Looping { view: inner, over: e.x.clone(), bytes, when, folds: vec![] };
            looping.folds = folds(p, view, &looping, &owner, e, worlds);
            if let Some(plan) = search(p, view, worlds, depth, Some(&looping)) { if accept(&plan) { return Some(plan); } }
        }
    }
    None
}

/// Accumulated values that some output or changed file could need.
fn folds(p: &Problem, view: &View, l: &Looping, owner: &[(usize, usize)], source: &Entry, worlds: &[Memory]) -> Vec<(Vec<Value>, X)> {
    let n = view.lanes.len();
    let mut wanted: HashSet<&Vec<u8>> = HashSet::new();
    let first = view.pool.lanes[view.lanes[0]].world;
    let mut numbers = HashSet::new();
    match &p.outputs[first] { Some(Value::Bytes(b)) => { wanted.insert(b); } Some(Value::Int(v)) => { numbers.insert(*v); } None => {} }
    wanted.extend(p.goals[first].iter().filter(|(k, v)| worlds[first].files.get(*k) != Some(v)).filter_map(|(_, v)| v.as_deref()));
    if wanted.is_empty() && numbers.is_empty() { return vec![]; }
    let mut out = vec![];
    // Cheap test on the first case before computing all of them.
    let mut push = |x: X, f: &dyn Fn(usize) -> Option<Value>| {
        let head = f(0);
        let hit = match &head { Some(Value::Bytes(b)) => wanted.contains(&**b), Some(Value::Int(v)) => numbers.contains(v), None => false };
        if hit { if let Some(vals) = (0..n).map(f).collect::<Option<Vec<_>>>() { out.push((vals, x)); } }
    };
    let of = |slot: usize| l.view.lanes.iter().enumerate().filter(move |(_, k)| owner[**k].1 == slot).map(|(_, k)| *k);
    push(Rc::new(E::Fold(Fold::Count, constant(Value::Int(1)))), &|s| Some(Value::Int(of(s).count() as i64)));
    for e in l.view.defined() {
        let x = |f: Fold, x: X| Rc::new(E::Fold(f, x));
        match e.ty {
            Type::Int if l.bytes => push(x(Fold::Bytes, e.x.clone()), &|s| {
                let mut data = source.vals[view.lanes[s]].as_ref()?.data().ok()?.to_vec();
                for k in of(s) { data[l.view.pool.lanes[k].item.as_ref()?.1 as usize] = u8::try_from(e.vals[k].as_ref()?.int().ok()?).ok()?; }
                Some(Value::bytes(data))
            }),
            Type::Int => for f in 0..p.module.functions.len() {
                if p.module.signature(Callee::Function(f)) != (vec![Type::Int; 2], Some(Type::Int)) { continue; }
                push(x(Fold::With(f), e.x.clone()), &|s| of(s).try_fold(Value::Int(0), |a, k| apply(p.module, Callee::Function(f), vec![a, e.vals[k].clone()?], &mut Memory::new(Files::new(), vec![]))));
            },
            t if is_text(t) => {
                push(x(Fold::List, e.x.clone()), &|s| Some(Value::bytes(of(s).flat_map(|k| e.vals[k].as_ref().unwrap().data().unwrap().iter().copied().chain([0])).collect::<Vec<_>>())));
                let text = |s: usize, after: &[u8]| Value::bytes(of(s).flat_map(|k| [e.vals[k].as_ref().unwrap().data().unwrap(), after].concat()).collect::<Vec<_>>());
                push(x(Fold::Text, e.x.clone()), &|s| Some(text(s, b"")));
                // A fixed text after each item, as the first wanted value shows it.
                let Some(k) = of(0).next() else { continue };
                let (head, size) = (e.vals[k].as_ref().unwrap().data().unwrap(), text(0, b"").data().unwrap().len());
                let Some(data) = wanted.iter().find(|w| w.starts_with(head) && w.len() > size && (w.len() - size) % of(0).count() == 0) else { continue };
                let after = data[head.len()..head.len() + (data.len() - size) / of(0).count()].to_vec();
                if !view.general || std::str::from_utf8(&after).is_err() { continue; }
                push(x(Fold::Text, pure("text.concat", vec![e.x.clone(), constant(Value::bytes(after.clone()))])), &|s| Some(text(s, &after)));
            }
            _ => {}
        }
    }
    out
}
