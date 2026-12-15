//! Task-agnostic fetch-execute cycle over vector programs.
//!
//! A line-by-line port of `vectorpro/machine/kernel.py` for a single lane:
//! registers are W-bit vectors (f32 0/1), arguments are gathered with the read
//! matrix, results land through the write mask, the condition vector tests a
//! register, and the next-step vectors move a one-hot program counter. Which
//! capability a step calls is decided by address-vector similarity, exactly like
//! `Registry._nearest`. Nothing here knows any task or capability by name.

use crate::host::Host;
use crate::vpb::{Body, File, Program, Unit, CONSTANTS, MAX_ARGS};

pub type Bits = Vec<f32>; // LSB first, one f32 per bit

pub fn encode(value: u64, width: usize) -> Result<Bits, String> {
    if width < 64 && value >> width != 0 {
        return Err(format!("{value} does not fit in {width} unsigned bits"));
    }
    Ok((0..width).map(|i| if i < 64 && (value >> i) & 1 == 1 { 1.0 } else { 0.0 }).collect())
}

pub fn decode(bits: &[f32]) -> Result<u64, String> {
    let mut value = 0u64;
    for (i, &b) in bits.iter().enumerate() {
        if b >= 0.5 {
            if i >= 64 {
                return Err("value wider than 64 bits".into());
            }
            value |= 1 << i;
        }
    }
    Ok(value)
}

fn constant_patterns(width: usize) -> [Bits; CONSTANTS] {
    let mut p = [vec![0.0; width], vec![0.0; width], vec![0.0; width], vec![1.0; width]];
    p[1][0] = 1.0;
    p[2][width - 1] = 1.0;
    p
}

/// `fit_width`: truncate or zero-extend a result to the register width.
fn fit(mut bits: Bits, width: usize) -> Bits {
    bits.resize(width, 0.0);
    bits
}

pub struct Machine<'a> {
    pub file: &'a File,
    pub host: Host,
    /// Register values of the calling frames, for conservative buffer collection.
    pub frames: Vec<Vec<u64>>,
}

fn register_values(regs: &[Bits]) -> Vec<u64> {
    regs.iter().filter_map(|r| decode(r).ok()).collect()
}

impl<'a> Machine<'a> {
    /// The resolver: the capability whose address vector is most similar to `key`.
    fn resolve(&self, key: &[f32]) -> usize {
        let norm = key.iter().map(|k| k * k).sum::<f32>().sqrt().max(1e-12);
        let mut best = (0usize, f32::NEG_INFINITY);
        for (i, cap) in self.file.capabilities.iter().enumerate() {
            let score: f32 = cap.key.iter().zip(key).map(|(a, b)| a * b / norm).sum();
            if score > best.1 {
                best = (i, score);
            }
        }
        best.0
    }

    fn arity(&self, cap: usize) -> usize {
        match &self.file.capabilities[cap].body {
            Body::Host(op) => crate::host::arity(op).unwrap_or(0),
            Body::Program(p) => p.arity,
            Body::Unit(u) => u.arity,
        }
    }

    /// `BitExecutable.execute` for one lane: operands are `arity` W-bit vectors.
    pub fn execute(&mut self, cap: usize, operands: &[Bits]) -> Result<Bits, String> {
        let width = operands.first().map(|o| o.len()).ok_or("capability called without operands")?;
        match &self.file.capabilities[cap].body {
            Body::Host(op) => {
                let args = operands.iter().map(|o| decode(o)).collect::<Result<Vec<_>, _>>()?;
                let result = self.host.invoke(op, &args, width)?;
                encode(result, width)
            }
            Body::Program(program) => self.run(program, operands, width),
            Body::Unit(unit) => Ok(run_unit(unit, operands, width)),
        }
    }

    fn run(&mut self, p: &'a Program, operands: &[Bits], out_width: usize) -> Result<Bits, String> {
        let (s_n, r_n) = (p.steps, p.registers);
        let width = out_width + p.headroom;
        let operands: Vec<Bits> = operands.iter().map(|o| fit(o.clone(), width)).collect();
        let budget = if p.budget > 0 { p.budget } else { 16 * s_n * (width + 2) };
        let patterns = constant_patterns(width);

        // regs = init @ constant_patterns, then operands loaded through `inputs`.
        let mut regs: Vec<Bits> = (0..r_n)
            .map(|r| {
                (0..width)
                    .map(|w| (0..CONSTANTS).map(|c| p.init[r * CONSTANTS + c] * patterns[c][w]).sum())
                    .collect()
            })
            .collect();
        // Immediate literals (optional): added to the constant pattern, like `kernel.py`.
        let l_n = p.literal_bits;
        for r in 0..r_n {
            for i in 0..l_n {
                let bit = p.literals[r * l_n + i];
                if i >= width {
                    if bit > 0.5 {
                        return Err("an immediate literal does not fit the register width".into());
                    }
                } else {
                    regs[r][i] += bit;
                }
            }
        }
        for r in 0..r_n {
            let loaded: f32 = (0..p.arity).map(|a| p.inputs[a * r_n + r]).sum();
            for w in 0..width {
                let incoming: f32 = (0..p.arity.min(operands.len())).map(|a| p.inputs[a * r_n + r] * operands[a][w]).sum();
                regs[r][w] = regs[r][w] * (1.0 - loaded) + incoming;
            }
        }

        let d = if s_n > 0 { p.step_keys.len() / s_n } else { 0 };
        let ops: Vec<Option<usize>> = (0..s_n)
            .map(|s| (p.calls[s] > 0.5).then(|| self.resolve(&p.step_keys[s * d..(s + 1) * d])))
            .collect();

        // Sparse views of the read/write/condition matrices: terms with a zero
        // coefficient add exactly 0 for 0/1 register bits, so skipping them gives
        // the same values as the dense products in `kernel.py`, just faster.
        let nonzero = |row: &[f32]| -> Vec<(usize, f32)> {
            row.iter().enumerate().filter(|(_, &v)| v != 0.0).map(|(i, &v)| (i, v)).collect()
        };
        let reads: Vec<Vec<Vec<(usize, f32)>>> = (0..s_n)
            .map(|s| (0..MAX_ARGS).map(|k| nonzero(&p.reads[(s * MAX_ARGS + k) * r_n..(s * MAX_ARGS + k + 1) * r_n])).collect())
            .collect();
        let writes: Vec<Vec<(usize, f32)>> = (0..s_n).map(|s| nonzero(&p.writes[s * (r_n + 1)..s * (r_n + 1) + r_n])).collect();
        let conds: Vec<Vec<(usize, f32)>> = (0..s_n).map(|s| nonzero(&p.cond[s * (r_n + 1)..s * (r_n + 1) + r_n])).collect();

        let mut pc = vec![0.0f32; s_n + 1];
        pc[0] = 1.0;
        let mut clocks = 0;
        while clocks < budget && pc[..s_n].iter().sum::<f32>() > 0.0 {
            clocks += 1;
            let mut new_pc = pc.clone();
            for s in 0..s_n {
                if pc[s] <= 0.5 {
                    continue;
                }
                if let Some(cap) = ops[s] {
                    let k_n = self.arity(cap).min(MAX_ARGS);
                    let args: Vec<Bits> = (0..k_n)
                        .map(|k| (0..width).map(|w| reads[s][k].iter().map(|&(r, v)| v * regs[r][w]).sum()).collect())
                        .collect();
                    let nested = matches!(self.file.capabilities[cap].body, Body::Program(_));
                    if !nested && self.host.wants_collection() {
                        let mut roots: std::collections::HashSet<u64> = self.frames.iter().flatten().copied().collect();
                        roots.extend(register_values(&regs));
                        roots.extend(register_values(&args));
                        self.host.collect(&roots);
                    }
                    if nested {
                        self.frames.push(register_values(&regs));
                    }
                    let result = self.execute(cap, &args);
                    if nested {
                        self.frames.pop();
                    }
                    let result = fit(result?, width);
                    for &(r, m) in &writes[s] {
                        for w in 0..width {
                            regs[r][w] = regs[r][w] * (1.0 - m) + m * result[w];
                        }
                    }
                }
                let c = &p.cond[s * (r_n + 1)..(s + 1) * (r_n + 1)];
                let tested = (0..width).any(|w| conds[s].iter().map(|&(r, v)| v * regs[r][w]).sum::<f32>() > 0.5);
                let flag = tested || c[r_n] > 0.5;
                let next = if flag { &p.next_true } else { &p.next_false };
                new_pc.copy_from_slice(&next[s * (s_n + 1)..(s + 1) * (s_n + 1)]);
            }
            pc = new_pc;
        }
        if pc[s_n] <= 0.5 {
            return Err(format!("program did not halt within {clocks} clocks"));
        }
        Ok((0..out_width).map(|w| (0..r_n).map(|r| p.output[r] * regs[r][w]).sum()).collect())
    }
}

/// `TableCell.step`: threshold the (inputs, state) bits and look the row up.
fn table_row<'u>(unit: &'u Unit, bits: &[f32]) -> &'u [u8] {
    let index = bits.iter().enumerate().fold(0usize, |acc, (j, &b)| acc | (((b >= 0.5) as usize) << j));
    let width = unit.n_outputs + unit.n_state;
    &unit.table[index * width..(index + 1) * width]
}

/// `MapSchema.run` / `ScanSchema.run` for one lane (outputs position-major, LSB first).
fn run_unit(unit: &Unit, operands: &[Bits], width: usize) -> Bits {
    let mut outputs = vec![0.0f32; width * unit.n_outputs];
    let mut state: Vec<f32> = unit.initial_state.iter().map(|&b| b as f32).collect();
    let positions: Vec<usize> = if unit.msb_first { (0..width).rev().collect() } else { (0..width).collect() };
    for i in positions {
        let mut bits: Vec<f32> = (0..unit.arity).map(|k| operands.get(k).map_or(0.0, |o| o[i])).collect();
        if unit.scan {
            bits.extend_from_slice(&state);
        }
        let row = table_row(unit, &bits);
        for o in 0..unit.n_outputs {
            outputs[i * unit.n_outputs + o] = row[o] as f32;
        }
        if unit.scan {
            state = row[unit.n_outputs..].iter().map(|&b| b as f32).collect();
        }
    }
    if unit.scan && unit.emit_final_state {
        outputs.extend_from_slice(&state);
    }
    outputs
}
