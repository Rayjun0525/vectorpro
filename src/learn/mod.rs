//! Learning: from examples of before and after to a program that was checked on unused cases.
pub mod build;
pub mod cell;
pub mod count;
pub mod plan;
pub mod pool;
pub mod rules;

use crate::lesson::{Case, Lesson};
use crate::ops::{Type, Value};
use crate::program::{Body, Module};
use crate::world::{Files, Memory};
use crate::Res;
use build::{Block, End};
use plan::{facts, perform, rule, search, search_loops, Item, Plan, Problem};
use pool::{constant, Lane, Pool, View, E};
use rules::Mask;
use std::time::{Duration, Instant};

const DEPTH: u32 = 5;
const GROUPS: usize = 4;
/// Steps allowed for each example while learning.
const FUEL: u64 = 5_000_000;

pub struct Learned {
    pub module: Module,
    /// Checks that failed first and became examples.
    pub absorbed: usize,
    /// Inputs the calculation refuses because no example covers them.
    pub gap: Option<Vec<i64>>,
}

/// Learns `lesson` using the functions of `library`, within `limit`.
pub fn learn(lesson: &Lesson, library: &Module, limit: Duration) -> Res<Learned> {
    let until = Instant::now() + limit;
    let (mut examples, mut checks) = (lesson.examples.clone(), lesson.checks.clone());
    loop {
        let body = match find(lesson, &examples, library, until) {
            Some(Answer::Body(b)) => b,
            Some(Answer::Ask(x)) => {
                // An unused check may already hold the answer.
                let known = checks.iter().position(|c| c.inputs.iter().zip(&x).all(|(a, b)| *a == Value::Int(*b)));
                if let Some(i) = known { examples.push(checks.remove(i)); continue; }
                let x = lesson.inputs.iter().zip(&x).map(|((n, _), v)| format!("{n} = {v}")).collect::<Vec<_>>().join(", ");
                // The search for a loop over known functions did not finish, so more examples may not be what is missing.
                let late = if Instant::now() > until { format!("nothing found within {} seconds, try more with --seconds; as one table, ", limit.as_secs()) } else { String::new() };
                return Err(format!("{late}the examples fit more than one calculation; add an example with {x}"));
            }
            None if Instant::now() > until => return Err(format!("nothing found within {} seconds", limit.as_secs())),
            None => return Err("no program of the known forms explains the examples".into()),
        };
        let mut module = build::module(library, &lesson.name, &lesson.description, &lesson.inputs, lesson.output, body);
        debug_assert!(examples.iter().all(|c| c.passes(&module, FUEL)));
        match checks.iter().position(|c| !c.passes(&module, FUEL)) {
            // The failed check shows what the examples left open, so it joins them.
            Some(i) => examples.push(checks.remove(i)),
            None if checks.is_empty() => return Err("every check had to be used as an example; add more cases".into()),
            None => {
                let main = module.functions.last_mut().unwrap();
                (main.examples, main.checks) = (examples.len(), checks.len());
                let gap = if let Body::Cell(c) = &main.body { cell::gap(c) } else { None };
                return Ok(Learned { module, absorbed: examples.len() - lesson.examples.len(), gap });
            }
        }
    }
}

enum Answer { Body(Body), Ask(Vec<i64>) }

fn find(lesson: &Lesson, examples: &[Case], library: &Module, until: Instant) -> Option<Answer> {
    let numbers = lesson.output == Some(Type::Int) && !lesson.inputs.is_empty() && lesson.inputs.iter().all(|i| i.1 == Type::Int)
        && examples.iter().all(|c| c.before == c.after && c.observed.is_empty());
    let table: Vec<(Vec<i64>, i64)> = if numbers { examples.iter().map(|c| (c.inputs.iter().map(|v| v.int().unwrap()).collect(), c.output.as_ref().unwrap().int().unwrap())).collect() } else { vec![] };
    let share = |part: u32| (Instant::now() + until.saturating_duration_since(Instant::now()) / part).min(until);
    let works = |b: Body| { let m = build::module(library, &lesson.name, "", &lesson.inputs, lesson.output, b.clone()); examples.iter().all(|c| c.passes(&m, FUEL)).then_some(b) };
    if numbers {
        // A combination of known functions is simpler than a new table.
        if !library.functions.is_empty() { if let Some(b) = plans(lesson, examples, library, share(4), 2).and_then(works) { return Some(Answer::Body(b)); } }
        let mut question = None;
        if lesson.inputs.len() <= crate::cell::MAX_INPUTS { match cell::learn(&table, share(3)) {
            Some(cell::Found::Table(c)) => return Some(Answer::Body(Body::Cell(c))),
            Some(cell::Found::Ask(x)) => question = Some(Answer::Ask(x)),
            None => {}
        } }
        if !library.functions.is_empty() { if let Some(p) = count::learn(library, &table, until) { if let Some(b) = works(Body::Program(p)) { return Some(Answer::Body(b)); } } }
        return question;
    }
    plans(lesson, examples, library, until, DEPTH).and_then(works).map(Answer::Body)
}

fn plans(lesson: &Lesson, examples: &[Case], library: &Module, until: Instant, deepest: u32) -> Option<Body> {
    let p = Problem { module: library, goals: examples.iter().map(|c| c.after.clone()).collect(), outputs: examples.iter().map(|c| c.output.clone()).collect(), until };
    let worlds: Vec<Memory> = examples.iter().map(Case::world).collect();
    let n = examples.len();
    let all: Vec<usize> = (0..n).collect();
    let accept = |cases: &[usize], block: &Block| {
        let body = Body::Program(build::program(library, lesson.inputs.len(), lesson.output.is_some(), block));
        let m = build::module(library, &lesson.name, "", &lesson.inputs, lesson.output, body.clone());
        cases.iter().all(|c| examples[*c].passes(&m, FUEL)).then_some(body)
    };
    for depth in 1..=deepest {
        let mut pool = Pool::new(examples.iter().enumerate().map(|(w, c)| Lane { world: w, inputs: c.inputs.clone(), item: None }).collect(), 0, 0);
        for (i, (_, t)) in lesson.inputs.iter().enumerate() {
            pool.add(E::Input(i).into(), *t, examples.iter().map(|c| Some(c.inputs[i].clone())).collect(), 0);
        }
        for v in [0, 1] { pool.add(constant(Value::Int(v)), Type::Int, vec![Some(Value::Int(v)); n], 0); }
        // Files that are there in every case, before or afterwards, may be meant by name.
        let always = |sides: Vec<&Files>| sides[0].keys().filter(|f| sides.iter().all(|s| s.contains_key(*f))).take(16).cloned().collect::<Vec<_>>();
        let mut fixed = always(worlds.iter().map(|w| &w.files).collect());
        for f in always(p.goals.iter().collect()) { if !fixed.contains(&f) { fixed.push(f); } }
        if n > 1 { for path in &fixed {
            let v = Value::bytes(path.as_bytes());
            pool.add(constant(v.clone()), Type::Path, vec![Some(v); n], 1);
        } }
        pool.grow(library, &worlds, &p.goals, depth, &|| p.late());
        let solve = |cases: &[usize], loops: bool| {
            let view = View::new(&pool, cases.to_vec());
            search(&p, &view, &worlds, depth, None).filter(|plan| accept(cases, &plan.clone().into()).is_some())
                .or_else(|| if loops { search_loops(&p, &view, &worlds, depth.min(3), &mut |plan| accept(cases, &plan.clone().into()).is_some()) } else { None })
        };
        for loops in [false, true] {
            if let Some(plan) = solve(&all, loops) { return accept(&all, &plan.into()); }
            if p.late() { return None; }
            if let Some(groups) = split(n, &|c| solve(c, loops), &|| p.late()) {
                if let Some(block) = join(&p, &pool, &worlds, depth.max(2), &groups) { if let Some(b) = accept(&all, &block) { return Some(b); } }
            }
            if p.late() { return None; }
        }
    }
    None
}

type Group = (Vec<usize>, Plan);

/// Divides the cases into few groups that each have one plan.
fn split(n: usize, solve: &dyn Fn(&[usize]) -> Option<Plan>, late: &dyn Fn() -> bool) -> Option<Vec<Group>> {
    let mut groups: Vec<Group> = vec![];
    let mut left: Vec<usize> = (0..n).collect();
    while !left.is_empty() {
        if groups.len() == GROUPS { return None; }
        let seed = left.remove(0);
        let mut group = vec![seed];
        let mut plan = solve(&group);
        for c in left.clone() {
            if late() { return None; }
            let more = [&group[..], &[c]].concat();
            if let Some(better) = solve(&more) { (group, plan) = (more, Some(better)); }
        }
        left.retain(|c| !group.contains(c));
        groups.push((group, plan?));
    }
    Some(groups)
}

/// Joins the plans of all groups behind conditions that tell their cases apart.
fn join(p: &Problem, pool: &Pool, worlds: &[Memory], depth: u32, groups: &[Group]) -> Option<Block> {
    // Plans that begin with the same outside calls may decide after them, for example on an exit code.
    let calls = |plan: &Plan| plan.items.iter().enumerate().filter(|(_, i)| matches!(i, Item::Outside(..) | Item::Wait(..))).map(|(i, _)| i + 1).collect::<Vec<_>>();
    let shared: Vec<usize> = [0].into_iter().chain(calls(&groups[0].1)).filter(|k| groups.iter().all(|g| g.1.items.get(..*k) == groups[0].1.items.get(..*k))).collect();
    for k in shared.into_iter().rev() {
        let prefix = &groups[0].1.items[..k];
        let mut worlds = worlds.to_vec();
        let mut pools = vec![];
        let reached = prefix.iter().all(|item| {
            let now: &Pool = pools.last().unwrap_or(pool);
            match item {
                Item::Do(a) => perform(p, &View::new(now, (0..now.lanes.len()).collect()), a, &[], &worlds).map(|w| worlds = w).is_some(),
                Item::Outside(..) | Item::Wait(..) | Item::Look => {
                    if matches!(item, Item::Wait(..)) { for w in &mut worlds { w.used += plan::repeats(w).saturating_sub(1); } }
                    let call = if let Item::Outside(o, _) | Item::Wait(o, ..) = item { Some(*o) } else { None };
                    let next = plan::advance(p, now, &mut worlds, call, depth);
                    pools.push(next);
                    true
                }
                Item::Loop(_) => false,
            }
        });
        if !reached { continue; }
        let now = pools.last().unwrap_or(pool);
        let rest: Vec<Group> = groups.iter().map(|(c, plan)| (c.clone(), Plan { items: plan.items[k..].to_vec(), output: plan.output.clone() })).collect();
        if let Some(mut b) = decide(now, &rest) {
            b.items.splice(0..0, prefix.iter().cloned());
            return Some(b);
        }
    }
    None
}

fn decide(pool: &Pool, groups: &[Group]) -> Option<Block> {
    if groups.len() == 1 { return Some(groups[0].1.clone().into()); }
    let mut cases: Vec<usize> = groups.iter().flat_map(|g| g.0.clone()).collect();
    cases.sort_unstable();
    let known = facts(&View::new(pool, cases.clone()));
    for (i, g) in groups.iter().enumerate() {
        let run = Mask::of(|k| g.0.contains(&cases[k]), cases.len());
        let skip = Mask::of(|_| true, cases.len()).without(&run);
        let Some(when) = rule(&known, run, skip) else { continue };
        let rest: Vec<Group> = groups.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, g)| g.clone()).collect();
        if let Some(no) = decide(pool, &rest) {
            return Some(Block { items: vec![], end: End::If(when, Box::new(g.1.clone().into()), Box::new(no)) });
        }
    }
    None
}
