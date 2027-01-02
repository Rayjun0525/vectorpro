//! Turns a found plan into the steps of a program.
use super::plan::{Act, Facts, Item, Loop, Plan};
use super::pool::{Fold, E, X};
use crate::ops::{self, Touch, Type, Value};
use crate::program::{Body, Callee, Function, Module, Program, Rules, Step};
use std::collections::HashMap;

/// Items, then either the result or a choice between two blocks.
#[derive(Clone, Debug)]
pub struct Block { pub items: Vec<Item>, pub end: End }
#[derive(Clone, Debug)]
pub enum End { Output(Option<X>), If(Facts, Box<Block>, Box<Block>) }

impl From<Plan> for Block { fn from(p: Plan) -> Block { Block { items: p.items, end: End::Output(p.output) } } }

/// Registers by the value they hold.
type Scope = HashMap<X, usize>;

/// Targets in `yes` and `no` are labels until the end, when they become step numbers.
pub struct Builder<'a> { module: &'a Module, steps: Vec<Step>, registers: Vec<Option<Value>>, constants: Vec<(Value, usize)>, labels: Vec<usize> }

const NEXT: usize = usize::MAX;
const END: usize = usize::MAX - 1;

fn op(name: &str) -> Callee { Callee::Op(ops::find(name).unwrap()) }

impl<'a> Builder<'a> {
    pub fn new(module: &'a Module) -> Self { Builder { module, steps: vec![], registers: vec![], constants: vec![], labels: vec![] } }
    pub fn register(&mut self, start: Option<Value>) -> usize { self.registers.push(start); self.registers.len() - 1 }
    pub fn constant(&mut self, v: &Value) -> usize {
        if let Some(c) = self.constants.iter().find(|c| c.0 == *v) { return c.1; }
        let r = self.register(Some(v.clone()));
        self.constants.push((v.clone(), r));
        r
    }
    pub fn label(&mut self) -> usize { self.labels.push(NEXT); self.labels.len() - 1 }
    pub fn place(&mut self, label: usize) { self.labels[label] = self.steps.len(); }
    pub fn call(&mut self, c: Callee, args: Vec<usize>, dest: Option<usize>) { self.steps.push(Step { call: Some(c), args, dest, yes: NEXT, no: NEXT, ..Default::default() }); }
    pub fn copy(&mut self, from: usize, to: usize) { self.steps.push(Step { args: vec![from], dest: Some(to), yes: NEXT, no: NEXT, ..Default::default() }); }
    /// Continues at `yes` or `no`, attached to the previous step when nothing can jump in between.
    pub fn branch(&mut self, rules: Rules, yes: usize, no: usize) {
        let at = self.steps.len();
        match self.steps.last_mut() {
            Some(s) if s.rules.is_empty() && s.yes == NEXT && !self.labels.contains(&at) => (s.rules, s.yes, s.no) = (rules, yes, no),
            _ => self.steps.push(Step { rules, yes, no, ..Default::default() }),
        }
    }
    pub fn finish(mut self, inputs: Vec<usize>, output: Option<usize>) -> Program {
        let n = self.steps.len();
        for (i, s) in self.steps.iter_mut().enumerate() {
            for t in [&mut s.yes, &mut s.no] { *t = match *t { NEXT => i + 1, END => n, l => self.labels[l] }; }
            if s.rules.is_empty() { s.no = s.yes; }
        }
        Program { steps: self.steps, registers: self.registers, inputs, output }
    }

    fn eval(&mut self, x: &X, scope: &mut Scope) -> usize {
        if let Some(r) = scope.get(x) { return *r; }
        let r = match &**x {
            E::Const(v) => return self.constant(v),
            E::Call(c, args, _) => {
                let args = args.iter().map(|a| self.eval(a, scope)).collect();
                let r = self.register(None);
                self.call(*c, args, Some(r));
                r
            }
            _ => unreachable!("{x:?} is always in scope"),
        };
        scope.insert(x.clone(), r);
        r
    }
    /// Reads what later actions need before any of them can change it.
    fn read_first<'x>(&mut self, xs: impl Iterator<Item = &'x X>, stage: u8, in_loop: bool, scope: &mut Scope) {
        for x in xs {
            if let E::Call(c, args, s) = &**x {
                self.read_first(args.iter(), stage, in_loop, scope);
                if self.module.touch(*c) == Touch::Reads && *s == stage && (in_loop || !x.in_loop()) && !x.any(&|e| matches!(e, E::Fold(..))) { self.eval(x, scope); }
            }
            if let E::Fold(_, v) = &**x { self.read_first(std::iter::once(v), stage, in_loop, scope); }
        }
    }

    fn rules(&mut self, when: &Facts, scope: &mut Scope) -> Rules {
        when.iter().map(|c| c.iter().map(|(x, wanted)| (self.eval(x, scope), *wanted)).collect()).collect()
    }
    fn act(&mut self, (c, args): &Act, scope: &mut Scope) {
        let args = args.iter().map(|a| self.eval(a, scope)).collect();
        self.call(*c, args, None);
    }

    fn block(&mut self, b: &Block, mut scope: Scope, mut stage: u8, output: Option<usize>, done: usize) {
        let mut uses = vec![];
        used(b, &mut uses);
        self.read_first(uses.iter(), stage, false, &mut scope);
        for item in &b.items {
            match item {
                Item::Do(a) => self.act(a, &mut scope),
                Item::Outside(o, args) => {
                    let args = args.iter().map(|a| self.eval(a, &mut scope)).collect();
                    let r = self.register(None);
                    self.call(Callee::Op(*o), args, Some(r));
                    let n = scope.keys().filter(|x| matches!(&***x, E::Outside(_))).count();
                    scope.insert(E::Outside(n).into(), r);
                    stage += 1;
                    self.read_first(uses.iter(), stage, false, &mut scope);
                }
                Item::Wait(o, args, until) => {
                    let args = args.iter().map(|a| self.eval(a, &mut scope)).collect();
                    let (r, top, out) = (self.register(None), self.label(), self.label());
                    self.place(top);
                    self.call(Callee::Op(*o), args, Some(r));
                    let mut inner = scope.clone();
                    inner.insert(E::Item.into(), r);
                    let rules = self.rules(until, &mut inner);
                    self.branch(rules, out, top);
                    self.place(out);
                    let n = scope.keys().filter(|x| matches!(&***x, E::Outside(_))).count();
                    scope.insert(E::Outside(n).into(), r);
                    stage += 1;
                    self.read_first(uses.iter(), stage, false, &mut scope);
                }
                Item::Loop(l) => self.repeat(l, &mut scope, stage),
                Item::Look => { stage += 1; self.read_first(uses.iter(), stage, false, &mut scope); }
            }
        }
        match &b.end {
            End::Output(x) => {
                if let (Some(x), Some(o)) = (x, output) {
                    let r = self.eval(x, &mut scope);
                    let at = self.steps.len();
                    match self.steps.last_mut() {
                        Some(s) if s.dest == Some(r) && s.rules.is_empty() && !self.labels.contains(&at) => s.dest = Some(o),
                        _ => self.copy(r, o),
                    }
                }
                self.branch(vec![], done, done);
            }
            End::If(when, yes, no) => {
                let (a, b) = (self.label(), self.label());
                let rules = self.rules(when, &mut scope);
                self.branch(rules, a, b);
                self.place(a);
                self.block(yes, scope.clone(), stage, output, done);
                self.place(b);
                self.block(no, scope, stage, output, done);
            }
        }
    }

    fn repeat(&mut self, l: &Loop, scope: &mut Scope, stage: u8) {
        let mut uses: Vec<X> = l.when.iter().flatten().map(|f| f.0.clone()).chain(l.body.iter().flat_map(|a| a.1.clone())).collect();
        uses.extend(l.folds.iter().map(|f| match &**f { E::Fold(_, v) => v.clone(), _ => unreachable!() }));
        // Values that do not change between items are computed once.
        let mut outer = vec![];
        for x in &uses { fixed(x, &mut outer); }
        let list = self.eval(&l.over, scope);
        for x in &outer { self.eval(x, scope); }
        let index = self.register(Some(Value::Int(0)));
        let sums: Vec<(Fold, &X, usize)> = l.folds.iter().map(|f| {
            let E::Fold(kind, v) = &**f else { unreachable!() };
            let start = match kind { Fold::Text | Fold::List => Some(Value::bytes("")), Fold::Bytes => None, _ => Some(Value::Int(0)) };
            let r = self.register(start);
            if *kind == Fold::Bytes { self.copy(list, r); }
            (*kind, v, r)
        }).collect();
        let (top, body, next, out) = (self.label(), self.label(), self.label(), self.label());
        self.place(top);
        let more = self.register(None);
        self.call(op(if l.bytes { "buffer.has" } else { "list.has" }), vec![list, index], Some(more));
        self.branch(vec![vec![(more, true)]], body, out);
        self.place(body);
        let mut inner = scope.clone();
        inner.insert(E::Index.into(), index);
        if uses.iter().any(|x| x.any(&|e| matches!(e, E::Item))) {
            let item = self.register(None);
            self.call(op(if l.bytes { "buffer.get" } else { "list.get" }), vec![list, index], Some(item));
            inner.insert(E::Item.into(), item);
        }
        if !l.when.is_empty() {
            let go = self.label();
            let rules = self.rules(&l.when, &mut inner);
            self.branch(rules, go, next);
            self.place(go);
        }
        self.read_first(uses.iter(), stage, true, &mut inner);
        for a in &l.body { self.act(a, &mut inner); }
        for (kind, v, r) in &sums {
            let v = self.eval(v, &mut inner);
            let (call, args) = match kind {
                Fold::Text => (op("text.concat"), vec![*r, v]),
                Fold::List => (op("list.append"), vec![*r, v]),
                Fold::Count => (op("number.next"), vec![*r]),
                Fold::Bytes => (op("buffer.set"), vec![*r, index, v]),
                Fold::With(f) => (Callee::Function(*f), vec![*r, v]),
            };
            self.call(call, args, Some(*r));
        }
        self.place(next);
        self.call(op("number.next"), vec![index], Some(index));
        self.branch(vec![], top, top);
        self.place(out);
        for (f, (_, _, r)) in l.folds.iter().zip(&sums) { scope.insert(f.clone(), *r); }
    }
}

fn fixed(x: &X, out: &mut Vec<X>) {
    if !x.in_loop() { if matches!(**x, E::Call(..)) { out.push(x.clone()); } return; }
    if let E::Call(_, args, _) = &**x { for a in args { fixed(a, out); } }
}

/// Every expression a block uses, including its later parts.
fn used(b: &Block, out: &mut Vec<X>) {
    for i in &b.items {
        match i {
            Item::Do((_, a)) | Item::Outside(_, a) | Item::Wait(_, a, _) => out.extend(a.iter().cloned()),
            Item::Look => {}
            Item::Loop(l) => {
                out.push(l.over.clone());
                out.extend(l.when.iter().flatten().map(|f| f.0.clone()).chain(l.body.iter().flat_map(|a| a.1.clone())).chain(l.folds.iter().cloned()));
            }
        }
    }
    match &b.end {
        End::Output(x) => out.extend(x.iter().cloned()),
        End::If(when, yes, no) => {
            out.extend(when.iter().flatten().map(|f| f.0.clone()));
            // A branch reads its own values when it starts, unless something outside happened before.
            if b.items.iter().any(|i| matches!(i, Item::Outside(..) | Item::Wait(..))) { used(yes, out); used(no, out); }
        }
    }
}

/// The library plus a new function, keeping only what the new function needs.
pub fn module(library: &Module, name: &str, description: &str, inputs: &[(String, Type)], output: Option<Type>, body: Body) -> Module {
    let mut all = library.clone();
    all.functions.push(Function { name: name.into(), description: description.into(), inputs: inputs.to_vec(), output, examples: 0, checks: 0, body });
    let mut m = Module::default();
    crate::file::link(&mut m, &all, all.functions.len() - 1);
    m
}

pub fn program(library: &Module, arity: usize, output: bool, b: &Block) -> Program {
    let mut g = Builder::new(library);
    let inputs: Vec<usize> = (0..arity).map(|_| g.register(None)).collect();
    let scope = inputs.iter().map(|i| (E::Input(*i).into(), *i)).collect();
    let out = output.then(|| g.register(None));
    g.block(b, scope, 0, out, END);
    g.finish(inputs, out)
}
