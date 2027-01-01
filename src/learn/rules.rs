//! Finds when to do something: the simplest OR of ANDs over known facts, where a fact may be negated.

/// A set of up to 512 cases.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
pub struct Mask([u64; 8]);

pub const MAX_CASES: usize = 512;

impl Mask {
    pub fn of(mut f: impl FnMut(usize) -> bool, n: usize) -> Mask {
        let mut m = Mask::default();
        for i in 0..n { if f(i) { m.0[i / 64] |= 1 << (i % 64); } }
        m
    }
    pub fn has(&self, i: usize) -> bool { self.0[i / 64] >> (i % 64) & 1 == 1 }
    fn zip(&self, o: &Mask, f: impl Fn(u64, u64) -> u64) -> Mask { Mask(std::array::from_fn(|i| f(self.0[i], o.0[i]))) }
    pub fn and(&self, o: &Mask) -> Mask { self.zip(o, |a, b| a & b) }
    pub fn or(&self, o: &Mask) -> Mask { self.zip(o, |a, b| a | b) }
    pub fn without(&self, o: &Mask) -> Mask { self.zip(o, |a, b| a & !b) }
    pub fn empty(&self) -> bool { self.0 == [0; 8] }
    pub fn count(&self) -> usize { self.0.iter().map(|w| w.count_ones() as usize).sum() }
}

const LITERALS: usize = 3;
const CLAUSES: usize = 3;
const TERMS: usize = 60;
pub const FACTS: usize = 60;

/// A rule over `facts` (truth in every case, cost) that holds in all of `run` and none of `skip`.
pub fn find(facts: &[(Mask, u32)], run: Mask, skip: Mask) -> Option<Vec<Vec<(usize, bool)>>> {
    let all = run.or(&skip);
    let mut literals = vec![];
    for (i, (truth, cost)) in facts.iter().enumerate() {
        for wanted in [true, false] {
            let m = if wanted { all.and(truth) } else { all.without(truth) };
            if !m.and(&run).empty() && !skip.without(&m).empty() { literals.push((i, wanted, m, cost + 1)); }
        }
    }
    // (literals, which of `run` they cover, cost)
    let mut terms: Vec<(Vec<usize>, Mask, u32)> = vec![];
    let n = literals.len();
    let mut consider = |chosen: &[usize]| {
        let meet = |skip_one: usize| chosen.iter().enumerate().filter(|(k, _)| *k != skip_one).fold(all, |m, (_, l)| m.and(&literals[*l].2));
        let m = meet(usize::MAX);
        if !m.and(&skip).empty() || m.and(&run).empty() { return; }
        // A literal that excludes nothing new only narrows the rule.
        if chosen.len() > 1 && (0..chosen.len()).any(|k| meet(k).and(&skip).empty()) { return; }
        terms.push((chosen.to_vec(), m.and(&run), chosen.iter().map(|l| literals[*l].3).sum::<u32>() + 1));
    };
    for a in 0..n {
        consider(&[a]);
        for b in a + 1..n {
            consider(&[a, b]);
            if LITERALS > 2 { for c in b + 1..n { consider(&[a, b, c]); } }
        }
    }
    terms.sort_by_key(|t| t.2);
    let mut best: Option<(u32, Vec<usize>)> = terms.iter().enumerate().find(|(_, t)| t.1 == run).map(|(i, t)| (t.2, vec![i]));
    let partial: Vec<usize> = (0..terms.len()).filter(|i| terms[*i].1 != run).take(TERMS).collect();
    fn cover(terms: &[(Vec<usize>, Mask, u32)], partial: &[usize], run: Mask, have: Mask, cost: u32, chosen: &mut Vec<usize>, best: &mut Option<(u32, Vec<usize>)>) {
        if best.as_ref().is_some_and(|b| b.0 <= cost) { return; }
        if have == run { *best = Some((cost, chosen.clone())); return; }
        if chosen.len() == CLAUSES { return; }
        for (k, t) in partial.iter().enumerate() {
            if terms[*t].1.without(&have).empty() { continue; }
            chosen.push(*t);
            cover(terms, &partial[k + 1..], run, have.or(&terms[*t].1), cost + terms[*t].2, chosen, best);
            chosen.pop();
        }
    }
    cover(&terms, &partial, run, Mask::default(), 0, &mut vec![], &mut best);
    Some(best?.1.iter().map(|t| terms[*t].0.iter().map(|l| (literals[*l].0, literals[*l].1)).collect()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_two_input_rule_is_found() {
        let facts = [(Mask::of(|c| c & 1 == 1, 4), 0), (Mask::of(|c| c & 2 == 2, 4), 0)];
        for table in 1..15 {
            let run = Mask::of(|c| table >> c & 1 == 1, 4);
            let rule = find(&facts, run, Mask::of(|_| true, 4).without(&run)).unwrap();
            for c in 0..4 { assert_eq!(rule.iter().any(|t| t.iter().all(|(i, w)| (c >> i & 1 == 1) == *w)), run.has(c), "{table} {rule:?}"); }
        }
        // A fact that is the same everywhere cannot explain a difference.
        assert!(find(&[(Mask::of(|_| true, 4), 0)], Mask::of(|c| c == 0, 4), Mask::of(|c| c > 0, 4)).is_none());
    }
}
