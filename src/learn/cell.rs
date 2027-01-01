//! Fills a calculation table from input/output examples, starting with every row unknown.
//!
//! All examples first form one tree of bit positions. The search then folds that tree into as few
//! states as possible: each new position either behaves like an existing state everywhere the
//! examples can tell, or becomes a state of its own. Fewest states wins.
use crate::cell::{bits, Cell, Row, MAX_STATES};
use std::collections::HashSet;
use std::time::Instant;

const NONE: u32 = u32::MAX;
const MAX_WORK: u64 = 5_000_000;

/// Found tables: the simplest one, or inputs whose answer would decide between two equally simple ones.
#[derive(Debug)]
pub enum Found { Table(Cell), Ask(Vec<i64>) }

/// How many equally simple tables are compared before accepting the first.
const RIVALS: usize = 200;

const PARTS: usize = 4;

/// The simplest table consistent with `examples`, provided that most of them already lead to it.
pub fn learn(examples: &[(Vec<i64>, i64)], until: Instant) -> Option<Found> {
    // A table whose comparison with other tables was cut short would be a guess.
    compared(examples, until).filter(|f| matches!(f, Found::Ask(_)) || Instant::now() <= until)
}

fn compared(examples: &[(Vec<i64>, i64)], until: Instant) -> Option<Found> {
    let found = simplest(examples, until)?;
    let Found::Table(table) = &found else { return Some(found) };
    // A table that changes when a few examples are left out is a coincidence, not a rule.
    for part in 0..PARTS {
        let mut most: Vec<_> = examples.iter().enumerate().filter(|(i, _)| i % PARTS != part).map(|(_, e)| e.clone()).collect();
        loop {
            match simplest(&most, until) {
                Some(Found::Table(other)) => if let Some(x) = differ(table, &other, examples) { return Some(Found::Ask(x)); },
                // The answer may be one of the examples left out.
                Some(Found::Ask(x)) => match examples.iter().find(|e| e.0 == x) { Some(e) => { most.push(e.clone()); continue; } None => return Some(Found::Ask(x)) },
                None => {}
            }
            break;
        }
    }
    // Few examples for so many rows: a slightly larger table must not disagree either.
    if examples.len() < 2 * table.rows.iter().flatten().count() && table.states() < MAX_STATES {
        return Tables::new(examples, until)?.compare(table.states() + 1, Some(table.clone()));
    }
    Some(found)
}

/// Searches tables by growing number of states.
struct Tables<'a> { examples: &'a [(Vec<i64>, i64)], kinds: Vec<Option<Search>>, until: Instant }

impl<'a> Tables<'a> {
    fn new(examples: &'a [(Vec<i64>, i64)], until: Instant) -> Option<Self> {
        let inputs = examples.first()?.0.len();
        let mut finals: Vec<i64> = examples.iter().map(|w| w.1).collect();
        finals.sort_unstable();
        finals.dedup();
        let mut kinds = vec![];
        for last in [false, true] {
            for low_first in [true, false] {
                // A final value per state could memorize, so every value needs several examples.
                let fits = !last || finals.len() >= 2 && finals.len() * 2 <= examples.len();
                kinds.push(fits.then(|| Search::new(inputs, low_first, last, examples, until)).flatten());
            }
        }
        Some(Tables { examples, kinds, until })
    }

    /// Compares tables of at most `limit` states with `first`, or with the first one found.
    fn compare(&mut self, limit: usize, mut first: Option<Cell>) -> Option<Found> {
        let mut question = None;
        for k in self.kinds.iter_mut() {
            let Some(s) = k else { continue };
            (s.limit, s.red) = (limit, vec![0]);
            let mut count = 0;
            s.search(&mut |c| {
                count += 1;
                match &first { None => first = Some(c), Some(f) => question = differ(f, &c, self.examples) }
                question.is_some() || count >= RIVALS
            });
            if question.is_some() || Instant::now() > self.until { break; }
            if s.work > MAX_WORK { *k = None; }
        }
        question.map(Found::Ask).or(first.map(Found::Table))
    }
}

fn simplest(examples: &[(Vec<i64>, i64)], until: Instant) -> Option<Found> {
    let mut tables = Tables::new(examples, until)?;
    for limit in 1..=MAX_STATES {
        if let Some(found) = tables.compare(limit, None) { return Some(found); }
        if Instant::now() > until { return None; }
    }
    None
}

/// A small input, not among the examples, on which two tables give different answers.
fn differ(a: &Cell, b: &Cell, examples: &[(Vec<i64>, i64)]) -> Option<Vec<i64>> {
    let near = |v: i64| [v, v.wrapping_add(1), v.wrapping_sub(1), v ^ 2, v ^ 4, v ^ 16, !v];
    let mut tries: Vec<Vec<i64>> = vec![vec![]];
    for _ in 0..a.inputs { tries = tries.iter().flat_map(|t| (-9..=9).map(move |v| [&t[..], &[v]].concat())).collect(); }
    for (x, _) in examples {
        // Close pairs of numbers tell comparisons apart, and far ones everything else.
        for i in 0..x.len() { for j in 0..x.len() { for v in near(x[j]) { let mut t = x.clone(); t[i] = v; tries.push(t); } } }
    }
    let smallest = |tries: Vec<Vec<i64>>| tries.into_iter().filter(|t| matches!((a.run(t), b.run(t)), (Ok(x), Ok(y)) if x != y) && !examples.iter().any(|e| e.0 == *t))
        .min_by_key(|t| t.iter().map(|v| v.unsigned_abs() as u128 * 2 + (*v < 0) as u128).sum::<u128>());
    smallest(tries).or_else(|| {
        let any = separate(a, b)?;
        // They do differ somewhere; numbers near powers of two often show it more simply.
        let round: Vec<i64> = (3..16).flat_map(|k| [1i64 << k, (1 << k) + 1, (1 << k) - 1]).flat_map(|v| [v, -v]).chain([0, 1, -1]).collect();
        let mut tries: Vec<Vec<i64>> = vec![vec![]];
        for _ in 0..a.inputs.min(2) { tries = tries.iter().flat_map(|t| round.iter().map(move |v| [&t[..], &[*v]].concat())).collect(); }
        tries.iter_mut().for_each(|t| t.resize(a.inputs, 1));
        Some(smallest(tries).unwrap_or(any))
    })
}

/// Any input on which two tables read in the same direction differ, found by running both at once.
fn separate(a: &Cell, b: &Cell) -> Option<Vec<i64>> {
    if a.low_first != b.low_first || a.finals.is_some() != b.finals.is_some() { return None; }
    type Pair = (u8, u8, bool);
    let mut layers: Vec<Vec<(Pair, usize, usize)>> = vec![vec![((0, 0, false), 0, 0)]];
    for i in 0..64 {
        let mut next: Vec<(Pair, usize, usize)> = vec![];
        let mut seen = HashSet::new();
        for symbol in 0..1 << a.inputs {
            for (from, ((x, y, apart), _, _)) in layers[i].iter().enumerate() {
                let (Some(r), Some(s)) = (a.rows[((*x as usize) << a.inputs) + symbol], b.rows[((*y as usize) << a.inputs) + symbol]) else { continue };
                let pair = (r.next, s.next, *apart || r.out != s.out);
                if seen.insert(pair) { next.push((pair, from, symbol)); }
            }
        }
        layers.push(next);
    }
    let ends = |p: &Pair| match (&a.finals, &b.finals) { (Some(f), Some(g)) => matches!((f[p.0 as usize], g[p.1 as usize]), (Some(x), Some(y)) if x != y), _ => p.2 };
    let mut at = layers[64].iter().position(|n| ends(&n.0))?;
    let mut x = vec![0i64; a.inputs];
    for i in (0..64).rev() {
        let (_, from, symbol) = layers[i + 1][at];
        let bit = if a.low_first { i } else { 63 - i };
        for (k, v) in x.iter_mut().enumerate() { *v |= ((symbol >> k & 1) as i64) << bit; }
        at = from;
    }
    Some(x)
}

/// An input that reaches a row no example filled; running it is an error.
pub fn gap(c: &Cell) -> Option<Vec<i64>> {
    // For each position, how every state is first reached: (state before, bits read).
    let mut reached: Vec<Vec<Option<(usize, usize)>>> = vec![vec![None; c.states()]; 65];
    reached[0][0] = Some((0, 0));
    for i in 0..64 {
        for state in 0..c.states() {
            if reached[i][state].is_none() { continue; }
            for symbol in 0..1 << c.inputs {
                let back = |mut at: usize| {
                    let mut x = vec![0i64; c.inputs];
                    let mut put = |i: usize, symbol: usize| for (k, v) in x.iter_mut().enumerate() { *v |= ((symbol >> k & 1) as i64) << if c.low_first { i } else { 63 - i }; };
                    put(i, symbol);
                    for j in (0..i).rev() { let (from, symbol) = reached[j + 1][at].unwrap(); put(j, symbol); at = from; }
                    x
                };
                match c.rows[(state << c.inputs) + symbol] {
                    None => return Some(back(state)),
                    Some(r) => if reached[i + 1][r.next as usize].is_none() { reached[i + 1][r.next as usize] = Some((state, symbol)); },
                }
            }
        }
    }
    None
}

#[derive(Clone, Copy)]
enum Undo { Child(usize, u32), Out(usize, Option<bool>), Label(usize, Option<i64>) }

struct Search {
    inputs: usize,
    low_first: bool,
    last: bool,
    child: Vec<u32>,
    out: Vec<Option<bool>>,
    label: Vec<Option<i64>>,
    red: Vec<u32>,
    log: Vec<Undo>,
    limit: usize,
    work: u64,
    until: Instant,
}

impl Search {
    fn new(inputs: usize, low_first: bool, last: bool, examples: &[(Vec<i64>, i64)], until: Instant) -> Option<Search> {
        let width = 1 << inputs;
        let mut s = Search { inputs, low_first, last, child: vec![NONE; width], out: vec![None; width], label: vec![None],
                             red: vec![], log: vec![], limit: 0, work: 0, until };
        for (x, y) in examples {
            let mut at = 0usize;
            for i in 0..64 {
                let bit = if low_first { i } else { 63 - i };
                let edge = at * width + bits(x, bit);
                if !last {
                    let wanted = y >> bit & 1 == 1;
                    if s.out[edge].is_some_and(|o| o != wanted) { return None; } // depends on later bits
                    s.out[edge] = Some(wanted);
                }
                if s.child[edge] == NONE {
                    s.child[edge] = s.label.len() as u32;
                    s.label.push(None);
                    s.child.extend(vec![NONE; width]);
                    s.out.extend(vec![None; width]);
                }
                at = s.child[edge] as usize;
            }
            if last {
                if s.label[at].is_some_and(|l| l != *y) { return None; }
                s.label[at] = Some(*y);
            }
        }
        Some(s)
    }

    /// Makes state `a` also behave like tree node `b`; false when examples contradict that.
    fn fold(&mut self, a: u32, b: u32) -> bool {
        self.work += 1;
        let (a, b, width) = (a as usize, b as usize, 1 << self.inputs);
        match (self.label[a], self.label[b]) {
            (Some(x), Some(y)) if x != y => return false,
            (None, Some(y)) => { self.log.push(Undo::Label(a, None)); self.label[a] = Some(y); }
            _ => {}
        }
        for v in 0..width {
            let (ea, eb) = (a * width + v, b * width + v);
            if self.child[eb] == NONE { continue; }
            if self.child[ea] == NONE {
                self.log.push(Undo::Child(ea, NONE));
                self.log.push(Undo::Out(ea, self.out[ea]));
                (self.child[ea], self.out[ea]) = (self.child[eb], self.out[eb]);
            } else {
                if self.out[ea] != self.out[eb] { return false; }
                if !self.fold(self.child[ea], self.child[eb]) { return false; }
            }
        }
        true
    }

    fn rewind(&mut self, to: usize) {
        while self.log.len() > to {
            match self.log.pop().unwrap() {
                Undo::Child(i, v) => self.child[i] = v,
                Undo::Out(i, v) => self.out[i] = v,
                Undo::Label(i, v) => self.label[i] = v,
            }
        }
    }

    /// Offers every table of at most `limit` states to `done`, until it returns true.
    fn search(&mut self, done: &mut dyn FnMut(Cell) -> bool) -> bool {
        if self.work > MAX_WORK || Instant::now() > self.until { return false; }
        let width = 1 << self.inputs;
        // The first position that is not yet one of the states.
        let open = self.red.iter().flat_map(|r| (0..width).map(move |v| *r as usize * width + v))
            .find(|e| self.child[*e] != NONE && !self.red.contains(&self.child[*e]));
        let Some(edge) = open else { let c = self.cell(); return done(c) };
        let node = self.child[edge];
        for r in self.red.clone() {
            let mark = self.log.len();
            self.log.push(Undo::Child(edge, node));
            self.child[edge] = r;
            if self.fold(r, node) && self.search(done) { return true; }
            self.rewind(mark);
        }
        if self.red.len() < self.limit {
            self.red.push(node);
            if self.search(done) { return true; }
            self.red.pop();
        }
        false
    }

    fn cell(&self) -> Cell {
        let width = 1 << self.inputs;
        let state = |node: u32| self.red.iter().position(|r| *r == node).unwrap() as u8;
        let rows = self.red.iter().flat_map(|r| (0..width).map(move |v| *r as usize * width + v))
            .map(|e| (self.child[e] != NONE).then(|| Row { out: self.out[e], next: state(self.child[e]) })).collect();
        Cell { inputs: self.inputs, low_first: self.low_first, rows,
               finals: self.last.then(|| self.red.iter().map(|r| self.label[*r as usize]).collect()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// Learns while answering every question, as a caller would.
    fn taught(answer: &dyn Fn(&[i64]) -> i64, inputs: usize, first: usize) -> (Cell, usize) {
        let mut seed = 7u64;
        let mut rng = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let mut examples = vec![];
        for k in 0..first { let x: Vec<i64> = (0..inputs).map(|_| (rng() % (4 << (k % 8))) as i64 - (2 << (k % 8))).collect(); let y = answer(&x); examples.push((x, y)); }
        for asked in 0..60 {
            match learn(&examples, Instant::now() + Duration::from_secs(20)).expect("a table") {
                Found::Table(c) if gap(&c).is_none() => return (c, asked),
                f => {
                    let x = match f { Found::Ask(x) => x, Found::Table(c) => gap(&c).unwrap() };
                    let y = answer(&x);
                    examples.push((x, y));
                }
            }
        }
        panic!("too many questions");
    }

    #[test]
    fn calculations_hold_for_numbers_far_larger_than_the_examples() {
        type F = fn(&[i64]) -> i64;
        let all: [(&str, usize, F); 22] = [
            ("add", 2, |x| x[0] + x[1]), ("subtract", 2, |x| x[0] - x[1]), ("and", 2, |x| x[0] & x[1]), ("or", 2, |x| x[0] | x[1]), ("xor", 2, |x| x[0] ^ x[1]),
            ("less", 2, |x| (x[0] < x[1]) as i64), ("less or equal", 2, |x| (x[0] <= x[1]) as i64), ("equal", 2, |x| (x[0] == x[1]) as i64),
            ("max", 2, |x| x[0].max(x[1])), ("min", 2, |x| x[0].min(x[1])), ("a + 2b", 2, |x| x[0] + 2 * x[1]),
            ("negate", 1, |x| -x[0]), ("minus one", 1, |x| x[0] - 1), ("plus five", 1, |x| x[0] + 5), ("double", 1, |x| x[0] * 2), ("half", 1, |x| x[0] >> 1),
            ("times three", 1, |x| x[0] * 3), ("times ten", 1, |x| x[0] * 10), ("third", 1, |x| x[0].div_euclid(3)), ("remainder of three", 1, |x| x[0].rem_euclid(3)),
            ("odd", 1, |x| x[0] & 1), ("negative", 1, |x| (x[0] < 0) as i64)];
        for (name, n, f) in all {
            let begin = Instant::now();
            let (c, asked) = taught(&f, n, 24);
            let mut v = 1i64;
            let mut wrong = 0;
            for k in 0..4000 {
                v = v.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let a = v >> (4 + k % 50);
                let b = match k % 3 { 0 => a + (k % 7) - 3, 1 => v.rotate_left(32) >> (4 + k % 47), _ => -a };
                let x = [a / 16, b / 16];
                wrong += (c.run(&x[..n]) != Ok(f(&x[..n]))) as i32;
            }
            println!("{name}: {} states, {asked} questions, {wrong} wrong, {:.1?}", c.states(), begin.elapsed());
            assert_eq!(wrong, 0, "{name}");
        }
    }

    #[test]
    fn no_table_is_returned_after_the_time_is_up() {
        let examples: Vec<_> = (-12..13).map(|v| (vec![v], v * 2)).collect();
        assert!(matches!(learn(&examples, Instant::now() + Duration::from_secs(20)), Some(Found::Table(_))));
        assert!(!matches!(learn(&examples, Instant::now()), Some(Found::Table(_))));
    }

    #[test]
    fn multiplication_is_not_one_table() {
        let examples: Vec<_> = (-5..=5).flat_map(|a| (-5..=5).map(move |b| (vec![a, b], a * b))).collect();
        assert!(!matches!(learn(&examples, Instant::now() + Duration::from_secs(1)), Some(Found::Table(_))));
    }
}
