//! Functions and their execution. A function is a calculation table or a sequence of steps.
#[cfg(not(feature = "std"))]
use crate::base::*;
use crate::cell::Cell;
use crate::ops::{self, Touch, Type, Value, OPS};
use crate::world::World;
use crate::Res;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Callee {
    Op(usize),
    /// An earlier function of the same module, so calls can never recurse.
    Function(usize),
}

/// An OR of ANDs over (register, must be non-zero).
pub type Rules = Vec<Vec<(usize, bool)>>;

/// Calls something, then continues at `yes` or `no`. Without a call, `args[0]` is copied to `dest`.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Step {
    pub call: Option<Callee>,
    pub args: Vec<usize>,
    pub dest: Option<usize>,
    /// Empty rules always continue at `yes`.
    pub rules: Rules,
    pub yes: usize,
    pub no: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    pub steps: Vec<Step>,
    /// Starting contents of every register; inputs are written over them.
    pub registers: Vec<Option<Value>>,
    pub inputs: Vec<usize>,
    pub output: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Body { Cell(Cell), Program(Program) }

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Function {
    pub name: String,
    pub description: String,
    pub inputs: Vec<(String, Type)>,
    pub output: Option<Type>,
    /// How many examples it was learned from, and how many unused ones it then passed.
    pub examples: usize,
    pub checks: usize,
    pub body: Body,
}

/// Functions in calling order; the last one is the one a file is for.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Module { pub functions: Vec<Function> }

pub const MAX_STEPS: u64 = 1_000_000_000;

impl Module {
    pub fn main(&self) -> &Function { self.functions.last().expect("a module has a function") }

    pub fn signature(&self, c: Callee) -> (Vec<Type>, Option<Type>) {
        match c {
            Callee::Op(o) => (OPS[o].inputs.to_vec(), Some(OPS[o].output)),
            Callee::Function(f) => (self.functions[f].inputs.iter().map(|i| i.1).collect(), self.functions[f].output),
        }
    }
    pub fn callee_name(&self, c: Callee) -> &str {
        match c { Callee::Op(o) => OPS[o].name, Callee::Function(f) => &self.functions[f].name }
    }
    /// The strongest thing a call can do to the world.
    pub fn touch(&self, c: Callee) -> Touch {
        let steps = match c {
            Callee::Op(o) => return OPS[o].touch,
            Callee::Function(f) => match &self.functions[f].body { Body::Cell(_) => return Touch::Nothing, Body::Program(p) => &p.steps },
        };
        steps.iter().filter_map(|s| s.call).map(|c| self.touch(c)).max_by_key(|t| *t as u8).unwrap_or(Touch::Nothing)
    }

    /// Runs function `f`. `fuel` bounds the number of steps, including those of called functions.
    pub fn run(&self, f: usize, inputs: Vec<Value>, world: &mut dyn World, fuel: &mut u64) -> Res<Option<Value>> {
        let function = &self.functions[f];
        if inputs.len() != function.inputs.len() { return Err(format!("{}: wrong number of inputs", function.name)); }
        let p = match &function.body {
            Body::Cell(c) => {
                let mut x = [0; crate::cell::MAX_INPUTS];
                for (x, v) in x.iter_mut().zip(&inputs) { *x = v.int()?; }
                return c.run(&x[..inputs.len()]).map(|v| Some(Value::Int(v))).map_err(|e| format!("{}: {e}", function.name));
            }
            Body::Program(p) => p,
        };
        let mut r = p.registers.clone();
        for (at, v) in p.inputs.iter().zip(inputs) { r[*at] = Some(v); }
        let mut pc = 0;
        while let Some(s) = p.steps.get(pc) {
            *fuel = fuel.checked_sub(1).ok_or("the program ran for too many steps")?;
            let place = |e: String| format!("{} step {pc}: {e}", function.name);
            let mut args = Vec::with_capacity(s.args.len());
            for a in &s.args {
                // A register that is overwritten by this step gives up its value, so buffers need no copy.
                let last = s.dest == Some(*a) && s.args.iter().filter(|b| *b == a).count() == 1;
                let v = if last { r[*a].take() } else { r[*a].clone() };
                args.push(v.ok_or_else(|| place("a value is not available yet".into()))?);
            }
            let result = match s.call {
                None => args.pop(),
                Some(Callee::Op(o)) => Some(ops::call(o, args, world).map_err(place)?),
                Some(Callee::Function(f)) => self.run(f, args, world, fuel).map_err(place)?,
            };
            if let Some(d) = s.dest { r[d] = result; }
            let go = s.rules.is_empty() || {
                let truth = |i: usize| match &r[i] { Some(Value::Int(v)) => Ok(*v != 0), _ => Err(place("a condition needs a number".into())) };
                let mut any = false;
                for clause in &s.rules {
                    let mut all = true;
                    for (i, wanted) in clause { all &= truth(*i)? == *wanted; }
                    any |= all;
                }
                any
            };
            pc = if go { s.yes } else { s.no };
        }
        p.output.map(|o| r[o].take().ok_or_else(|| format!("{}: no output was produced", function.name))).transpose()
    }

    pub fn show(&self, f: usize) -> String {
        let function = &self.functions[f];
        let list = |t: &[(String, Type)]| t.iter().map(|(n, t)| format!("{n}: {}", t.name())).collect::<Vec<_>>().join(", ");
        let mut out = format!("{}({})", function.name, list(&function.inputs));
        if let Some(t) = function.output { out += &format!(" -> {}", t.name()); }
        out += &format!("\n  {}\n  learned from {} examples, passed {} unused ones\n", function.description, function.examples, function.checks);
        let p = match &function.body {
            Body::Cell(c) => {
                out += &format!("  table: {} states, {} bit first\n", c.states(), if c.low_first { "lowest" } else { "highest" });
                for row in crate::file::table(c) {
                    let bits: String = row.bits.iter().map(|b| match b { 1 => '1', -1 => '0', _ => '*' }).collect();
                    out += &format!("    state {} bits {bits}", row.state);
                    if let Some(o) = row.out { out += &format!(" write {}", o as u8); }
                    out += &format!(" -> state {}\n", row.next);
                }
                for (i, v) in c.finals.iter().flatten().enumerate().filter_map(|(i, v)| v.map(|v| (i, v))) { out += &format!("    end in state {i}: {v}\n"); }
                return out;
            }
            Body::Program(p) => p,
        };
        let name = |r: usize| match (p.inputs.iter().position(|i| *i == r), &p.registers[r]) {
            (Some(i), _) => function.inputs[i].0.clone(),
            (_, Some(Value::Int(v))) if p.steps.iter().all(|s| s.dest != Some(r)) => v.to_string(),
            (_, Some(Value::Bytes(b))) if p.steps.iter().all(|s| s.dest != Some(r)) => format!("{:?}", String::from_utf8_lossy(b)),
            _ => format!("r{r}"),
        };
        for (r, v) in p.registers.iter().enumerate() {
            if let Some(v) = v { if name(r) == format!("r{r}") { out += &format!("    r{r} starts as {}\n", match v { Value::Int(v) => v.to_string(), Value::Bytes(b) => format!("{:?}", String::from_utf8_lossy(b)) }); } }
        }
        for (i, s) in p.steps.iter().enumerate() {
            out += &format!("  {i:3}  ");
            if let Some(d) = s.dest { out += &format!("{} = ", name(d)); }
            let args = s.args.iter().map(|a| name(*a)).collect::<Vec<_>>().join(", ");
            match s.call { Some(c) => out += &format!("{}({args})", self.callee_name(c)), None => out += &args }
            let to = |t: usize| if t >= p.steps.len() { "end".to_string() } else { t.to_string() };
            if !s.rules.is_empty() {
                let rules = s.rules.iter().map(|c| c.iter().map(|(r, w)| format!("{}{}", if *w { "" } else { "not " }, name(*r))).collect::<Vec<_>>().join(" and ")).collect::<Vec<_>>().join(" or ");
                if s.call.is_some() || s.dest.is_some() { out += "; "; }
                out += &format!("if {rules} go to {} else {}", to(s.yes), to(s.no));
            } else if s.yes != i + 1 { out += &format!("; go to {}", to(s.yes)); }
            out += "\n";
        }
        if let Some(o) = p.output { out += &format!("  result {}\n", name(o)); }
        out
    }
}
