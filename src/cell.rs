//! A learned calculation: one small table applied to every bit of its 64-bit inputs.
//!
//! The table maps (state, one bit of each input) to (one output bit, next state). Rows that no
//! example ever reached stay unknown, and running into one is an error instead of a guess.
#[cfg(not(feature = "std"))]
use crate::base::*;
use crate::Res;

pub const MAX_INPUTS: usize = 3;
pub const MAX_STATES: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row { pub out: Option<bool>, pub next: u8 }

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cell {
    pub inputs: usize,
    /// Start at the lowest bit (carries move upward) or at the highest.
    pub low_first: bool,
    /// Without final values, the result is the written output bits; with them, the last state's value.
    pub finals: Option<Vec<Option<i64>>>,
    /// Indexed by state * 2^inputs + input bits. State 0 is the start.
    pub rows: Vec<Option<Row>>,
}

impl Cell {
    pub fn states(&self) -> usize { self.rows.len() >> self.inputs }

    pub fn run(&self, x: &[i64]) -> Res<i64> {
        let unknown = || "this calculation reached a case its examples never showed".to_string();
        let (mut state, mut out) = (0usize, 0u64);
        for i in 0..64 {
            let bit = if self.low_first { i } else { 63 - i };
            let row = self.rows[(state << self.inputs) + bits(x, bit)].ok_or_else(unknown)?;
            if self.finals.is_none() { out |= (row.out.ok_or_else(unknown)? as u64) << bit; }
            state = row.next as usize;
        }
        match &self.finals { None => Ok(out as i64), Some(f) => f[state].ok_or_else(unknown) }
    }
}

pub fn bits(x: &[i64], bit: usize) -> usize {
    x.iter().enumerate().map(|(i, v)| ((v >> bit & 1) as usize) << i).sum()
}
