//! `vprun PROGRAM.vpb ROOT CONTRACT [ARG...]`: call any exported contract.
//! Prints raw bytes for buffer/path outputs, or the decimal value.
use std::io::Write;
use std::path::Path;
use vectorpro_runtime::{call_contract, host::Host, vpb, Output};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        eprintln!("usage: vprun PROGRAM.vpb HOST_ROOT CONTRACT_ID_OR_NAME [ARG...]");
        std::process::exit(2);
    }
    let result = (|| -> Result<Output, String> {
        let data = std::fs::read(&args[0]).map_err(|e| format!("{}: {e}", args[0]))?;
        let file = vpb::parse(&data)?;
        call_contract(&file, &args[2], &args[3..], Host::new(Path::new(&args[1]))?, 32)
    })();
    match result {
        Ok(Output::Bytes(bytes)) => {
            std::io::stdout().write_all(&bytes).ok();
        }
        Ok(Output::Value(v)) => println!("{v}"),
        Err(message) => {
            eprintln!("vprun: {message}");
            std::process::exit(2);
        }
    }
}
