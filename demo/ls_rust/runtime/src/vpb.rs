//! Reader for the VPB1 file written by `export_vpb.py`. Data only: no logic is loaded.

pub const CONSTANTS: usize = 4; // zero, one, top, ones (machine/program.py)
pub const MAX_ARGS: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    Value,
    Path,
    Buffer,
}

pub struct Program {
    pub steps: usize,
    pub registers: usize,
    pub arity: usize,
    pub headroom: usize,
    pub budget: usize, // 0 = kernel default
    pub step_keys: Vec<f32>,  // S * key_dim: address vector of each step's callee
    pub reads: Vec<f32>,      // S * MAX_ARGS * R
    pub writes: Vec<f32>,     // S * (R+1)
    pub cond: Vec<f32>,       // S * (R+1)
    pub next_true: Vec<f32>,  // S * (S+1)
    pub next_false: Vec<f32>, // S * (S+1)
    pub inputs: Vec<f32>,     // A * R
    pub init: Vec<f32>,       // R * CONSTANTS
    pub output: Vec<f32>,     // R
    pub calls: Vec<f32>,      // S
    pub literal_bits: usize,  // L: immediate literal width, 0 = none
    pub literals: Vec<f32>,   // R * L
}

/// A learned function unit: a schema walking bit positions with a binary table.
pub struct Unit {
    pub scan: bool,
    pub arity: usize,
    pub n_inputs: usize,
    pub n_state: usize,
    pub n_outputs: usize,
    pub initial_state: Vec<u8>,
    pub msb_first: bool,
    pub emit_final_state: bool,
    pub table: Vec<u8>, // 2^(n_inputs+n_state) rows of (n_outputs + n_state) bits
}

pub enum Body {
    Host(String),
    Program(Program),
    Unit(Unit),
}

pub struct Capability {
    pub name: String,
    pub key: Vec<f32>,
    pub body: Body,
}

pub struct Contract {
    pub id: String,
    pub name: String,
    pub capability: usize,
    pub params: Vec<Kind>,
    pub output: Kind,
}

pub struct File {
    pub capabilities: Vec<Capability>,
    pub contracts: Vec<Contract>,
}

struct Reader<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.data.len()).ok_or("truncated VPB file")?;
        let out = &self.data[self.at..end];
        self.at = end;
        Ok(out)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<usize, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()) as usize)
    }
    fn text(&mut self) -> Result<String, String> {
        let n = u16::from_le_bytes(self.take(2)?.try_into().unwrap()) as usize;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| "invalid UTF-8 in VPB".to_string())
    }
    fn floats(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let raw = self.take(n.checked_mul(4).ok_or("VPB size overflow")?)?;
        Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    fn kind(&mut self) -> Result<Kind, String> {
        match self.u8()? {
            0 => Ok(Kind::Value),
            1 => Ok(Kind::Path),
            2 => Ok(Kind::Buffer),
            other => Err(format!("unknown VPB type {other}")),
        }
    }
}

pub fn parse(data: &[u8]) -> Result<File, String> {
    let mut r = Reader { data, at: 0 };
    if r.take(4)? != b"VPB1" || r.u32()? != 2 {
        return Err("not a VPB version 2 file".into());
    }
    let key_dim = r.u32()?;
    let n_caps = r.u32()?;
    let mut capabilities = Vec::with_capacity(n_caps.min(4096));
    for _ in 0..n_caps {
        let kind = r.u8()?;
        let name = r.text()?;
        let key = r.floats(key_dim)?;
        let body = match kind {
            0 => Body::Host(r.text()?),
            1 => {
                let (s, reg, a, headroom, budget) = (r.u32()?, r.u32()?, r.u32()?, r.u32()?, r.u32()?);
                let mut program = Program {
                    steps: s,
                    registers: reg,
                    arity: a,
                    headroom,
                    budget,
                    step_keys: r.floats(s * key_dim)?,
                    reads: r.floats(s * MAX_ARGS * reg)?,
                    writes: r.floats(s * (reg + 1))?,
                    cond: r.floats(s * (reg + 1))?,
                    next_true: r.floats(s * (s + 1))?,
                    next_false: r.floats(s * (s + 1))?,
                    inputs: r.floats(a * reg)?,
                    init: r.floats(reg * CONSTANTS)?,
                    output: r.floats(reg)?,
                    calls: r.floats(s)?,
                    literal_bits: 0,
                    literals: Vec::new(),
                };
                program.literal_bits = r.u32()?;
                program.literals = r.floats(reg * program.literal_bits)?;
                Body::Program(program)
            }
            2 => {
                let scan = r.u8()? == 1;
                let (arity, n_inputs, n_state, n_outputs) = (r.u32()?, r.u32()?, r.u32()?, r.u32()?);
                if n_inputs != arity || n_inputs + n_state > 16 || (!scan && n_state != 0) {
                    return Err("unsupported unit signature".into());
                }
                let initial_state = r.take(n_state)?.to_vec();
                let msb_first = r.u8()? == 1;
                let emit_final_state = r.u8()? == 1;
                let table = r.take((1usize << (n_inputs + n_state)) * (n_outputs + n_state))?.to_vec();
                Body::Unit(Unit { scan, arity, n_inputs, n_state, n_outputs, initial_state, msb_first, emit_final_state, table })
            }
            other => return Err(format!("unknown capability kind {other}")),
        };
        capabilities.push(Capability { name, key, body });
    }
    let n_contracts = r.u32()?;
    let mut contracts = Vec::new();
    for _ in 0..n_contracts {
        let id = r.text()?;
        let name = r.text()?;
        let capability = r.u32()?;
        if capability >= capabilities.len() {
            return Err("contract points outside the capability table".into());
        }
        let n = r.u8()? as usize;
        let params = (0..n).map(|_| r.kind()).collect::<Result<Vec<_>, _>>()?;
        let output = r.kind()?;
        contracts.push(Contract { id, name, capability, params, output });
    }
    if r.at != data.len() {
        return Err("trailing bytes after VPB contracts".into());
    }
    Ok(File { capabilities, contracts })
}
