//! Python-free executor for vectorpro tensor programs exported as VPB1.
pub mod host;
pub mod kernel;
pub mod vpb;

use host::Host;
use kernel::{decode, encode, Machine};
use vpb::{File, Kind};

pub enum Output {
    Value(u64),
    Bytes(Vec<u8>),
}

/// `VectorRuntime.call_contract` for one lane: an exact stored function, named
/// by contract ID or name, with typed portable arguments. No search or teaching.
pub fn call_contract(file: &File, contract: &str, arguments: &[String], host: Host, width: usize) -> Result<Output, String> {
    if !(1..=64).contains(&width) {
        return Err("contract width must be an integer in 1..64".into());
    }
    let c = file
        .contracts
        .iter()
        .find(|c| c.id == contract || c.name == contract)
        .ok_or_else(|| format!("unknown contract {contract:?}"))?;
    if arguments.len() != c.params.len() {
        return Err(format!("contract {} takes {} argument(s)", c.name, c.params.len()));
    }
    let mut machine = Machine { file, host, frames: Vec::new() };
    let mut operands = Vec::new();
    for (value, kind) in arguments.iter().zip(&c.params) {
        let n = match kind {
            Kind::Value => value.parse::<u64>().map_err(|_| "numeric arguments must be unsigned integers")?,
            Kind::Path => machine.host.put(host::normalize(value)?.into_bytes())?,
            Kind::Buffer => {
                if value.len() % 2 != 0 || !value.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err("buffer input must contain hexadecimal byte pairs".into());
                }
                let bytes = (0..value.len()).step_by(2).map(|i| u8::from_str_radix(&value[i..i + 2], 16).unwrap()).collect();
                machine.host.put(bytes)?
            }
        };
        operands.push(encode(n, width)?);
    }
    let result = decode(&machine.execute(c.capability, &operands)?)?;
    Ok(match c.output {
        Kind::Value => Output::Value(result),
        Kind::Path | Kind::Buffer => Output::Bytes(
            machine.host.buffers.get(&result).ok_or("contract returned an unknown buffer handle")?.clone(),
        ),
    })
}
