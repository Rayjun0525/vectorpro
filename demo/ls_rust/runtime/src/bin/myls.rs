//! `myls`: an `ls` whose per-directory listing is a learned tensor program.
//!
//! What is learned (tensors in the embedded `ls.vpb`, executed by the generic
//! kernel): for one directory, which entries to list, in what order and with
//! which separator, for each of six modes (default / -a / -A, newline / --zero).
//!
//! What this file supplies by hand, as a command-line front end (it is NOT
//! learned, and is kept apart so that it is visible): option parsing in the
//! style of getopt_long, --help/--version text, sorting and classifying the
//! command-line operands, `dir:` headers and blank lines between them, error
//! messages with shell-escape quoting, and exit codes. Target behaviour is
//! GNU coreutils 9.4 `ls` with LC_ALL=C and output to a pipe or file.
use std::ffi::OsString;
use std::io::{BufWriter, ErrorKind, Write};
use std::os::unix::ffi::OsStringExt;
use std::path::{Path, PathBuf};
use vectorpro_runtime::{call_contract, host::Host, vpb, Output};

static PROGRAM: &[u8] = include_bytes!("../../../ls.vpb");
const LONG_OPTIONS: [&str; 5] = ["all", "almost-all", "zero", "help", "version"];

#[derive(Clone, Copy, PartialEq)]
enum Hidden {
    Default,
    All,
    AlmostAll,
}

struct Options {
    hidden: Hidden,
    zero: bool,
}

fn help(prog: &str) -> String {
    format!(
        "Usage: {prog} [OPTION]... [FILE]...
List the FILEs, or the entries of directory FILEs (the current directory by default).
Entries are sorted by byte value, as in the C locale.

  -a, --all                  include entries whose names begin with .
                               (also the . and .. directory links)
  -A, --almost-all           like -a, but leave out . and ..
  -1                         one name per line (always the case here)
      --zero                 terminate each name with NUL instead of newline
      --help        display this help and exit
      --version     output version information and exit

Listing a directory runs a vectorpro tensor program learned from examples of
GNU ls output; this front end only parses options and arranges the results.
Not supported: long format, recursion, other sort orders, terminal columns,
and other ls options.

Exit status:
 0  if OK,
 2  if serious trouble (e.g., cannot access command-line argument).
"
    )
}

fn version(prog: &str) -> String {
    format!(
        "{prog} (vectorpro tensor runtime) 0.2.0
The per-directory listing procedures were learned from observed examples and
run as tensors by a task-agnostic kernel; see demo/ls_rust/README.md.
"
    )
}

/// Shell-escape-always quoting, as GNU quotearg does in the C locale.
fn quote(name: &[u8]) -> String {
    let printable = |b: u8| (0x20..0x7f).contains(&b);
    let double_ok = name.contains(&b'\'')
        && name.iter().all(|&b| printable(b) && !b"!$`\\\"".contains(&b));
    if double_ok {
        return format!("\"{}\"", String::from_utf8_lossy(name));
    }
    let mut out = String::from("'");
    let mut quoted = true;
    let mut i = 0;
    while i < name.len() {
        let b = name[i];
        if printable(b) {
            if !quoted {
                out.push('\'');
                quoted = true;
            }
            if b == b'\'' {
                out.push_str("'\\''");
            } else {
                out.push(b as char);
            }
            i += 1;
        } else {
            if quoted {
                out.push('\'');
                quoted = false;
            }
            out.push_str("$'");
            while i < name.len() && !printable(name[i]) {
                match name[i] {
                    7 => out.push_str("\\a"),
                    8 => out.push_str("\\b"),
                    9 => out.push_str("\\t"),
                    10 => out.push_str("\\n"),
                    11 => out.push_str("\\v"),
                    12 => out.push_str("\\f"),
                    13 => out.push_str("\\r"),
                    other => out.push_str(&format!("\\{other:03o}")),
                }
                i += 1;
            }
            out.push('\'');
        }
    }
    if quoted {
        out.push('\'');
    }
    out
}

/// The C library's message for an errno, without Rust's " (os error N)" suffix.
fn strerror(code: i32) -> String {
    let text = std::io::Error::from_raw_os_error(code).to_string();
    match text.rfind(" (os error ") {
        Some(at) => text[..at].to_string(),
        None => text,
    }
}

fn usage_error(prog: &str, message: String) -> ! {
    eprintln!("{prog}: {message}\nTry '{prog} --help' for more information.");
    std::process::exit(2);
}

fn parse(prog: &str, args: Vec<OsString>) -> (Options, Vec<Vec<u8>>) {
    let mut options = Options { hidden: Hidden::Default, zero: false };
    let mut operands = Vec::new();
    let mut only_operands = false;
    for arg in args {
        let raw = arg.into_vec();
        if only_operands || raw.len() < 2 || raw[0] != b'-' {
            operands.push(raw);
        } else if raw == b"--" {
            only_operands = true;
        } else if let Some(long) = raw.strip_prefix(b"--") {
            let (name, value) = match long.iter().position(|&b| b == b'=') {
                Some(at) => (&long[..at], Some(&long[at + 1..])),
                None => (long, None),
            };
            let name = String::from_utf8_lossy(name).into_owned();
            let full = String::from_utf8_lossy(&raw).into_owned();
            let matches: Vec<&str> = match LONG_OPTIONS.iter().find(|o| **o == name) {
                Some(exact) => vec![exact],
                None => LONG_OPTIONS.iter().copied().filter(|o| o.starts_with(name.as_str())).collect(),
            };
            let option = match matches.as_slice() {
                [one] => *one,
                [] => usage_error(prog, format!("unrecognized option '{full}'")),
                many => {
                    let list: Vec<String> = many.iter().map(|o| format!("'--{o}'")).collect();
                    let shown = full.split('=').next().unwrap_or(&full).to_string();
                    usage_error(prog, format!("option '{shown}' is ambiguous; possibilities: {}", list.join(" ")))
                }
            };
            if value.is_some() {
                usage_error(prog, format!("option '--{option}' doesn't allow an argument"));
            }
            match option {
                "all" => options.hidden = Hidden::All,
                "almost-all" => options.hidden = Hidden::AlmostAll,
                "zero" => options.zero = true,
                "help" => {
                    print!("{}", help(prog));
                    std::process::exit(0);
                }
                _ => {
                    print!("{}", version(prog));
                    std::process::exit(0);
                }
            }
        } else {
            for &flag in &raw[1..] {
                match flag {
                    b'a' => options.hidden = Hidden::All,
                    b'A' => options.hidden = Hidden::AlmostAll,
                    b'1' => {}
                    other => {
                        let shown = String::from_utf8_lossy(&[other]).into_owned();
                        usage_error(prog, format!("invalid option -- '{shown}'"))
                    }
                }
            }
        }
    }
    if operands.is_empty() {
        operands.push(b".".to_vec());
    }
    (options, operands)
}

/// Run the learned listing contract for one directory and return its bytes.
fn list_directory(file: &vpb::File, options: &Options, dir: &Path) -> Result<Vec<u8>, String> {
    let contract = match (options.hidden, options.zero) {
        (Hidden::Default, false) => "ls_default",
        (Hidden::All, false) => "ls_all",
        (Hidden::AlmostAll, false) => "ls_almost_all",
        (Hidden::Default, true) => "ls_default_zero",
        (Hidden::All, true) => "ls_all_zero",
        (Hidden::AlmostAll, true) => "ls_almost_all_zero",
    };
    // The host accepts only relative paths under a root: the root is the
    // directory's parent and the contract argument is its name.
    let canonical = std::fs::canonicalize(dir).map_err(|e| format!("os-error:{}:", e.raw_os_error().unwrap_or(0)))?;
    let (root, name) = match (canonical.parent(), canonical.file_name()) {
        (Some(parent), Some(name)) => (parent.to_path_buf(), name),
        _ => return Err("unsupported:listing the filesystem root is not supported by this runtime".into()),
    };
    let name = name.to_str().ok_or("unsupported:a non-UTF-8 directory name is not supported")?.to_string();
    match call_contract(file, contract, &[name], Host::new(&root)?, 32)? {
        Output::Bytes(bytes) => Ok(bytes),
        Output::Value(_) => Err("unsupported:listing contract returned a value".into()),
    }
}

fn main() {
    let mut args = std::env::args_os();
    let argv0 = args.next().unwrap_or_default();
    // Like GNU (set_program_name): messages name the program exactly as invoked.
    let prog = argv0.to_string_lossy().into_owned();
    let (options, operands) = parse(&prog, args.collect());
    let explicit = operands.len() > 1;
    let file = match vpb::parse(PROGRAM) {
        Ok(file) => file,
        Err(e) => {
            eprintln!("{prog}: embedded program: {e}");
            std::process::exit(2);
        }
    };

    let mut status = 0;
    let (mut files, mut dirs) = (Vec::new(), Vec::new());
    for operand in operands {
        let path = PathBuf::from(OsString::from_vec(operand.clone()));
        match std::fs::metadata(&path) {
            Ok(meta) if meta.is_dir() => dirs.push(operand),
            Ok(_) => files.push(operand),
            Err(error) => match std::fs::symlink_metadata(&path) {
                Ok(_) => files.push(operand), // e.g. a dangling symbolic link
                Err(_) => {
                    eprintln!("{prog}: cannot access {}: {}", quote(&operand), strerror(error.raw_os_error().unwrap_or(0)));
                    status = 2;
                }
            },
        }
    }
    files.sort();
    dirs.sort();

    let terminator = if options.zero { 0u8 } else { b'\n' };
    let mut out = BufWriter::new(std::io::stdout().lock());
    let mut written = false;
    let emit = |out: &mut BufWriter<_>, bytes: &[u8]| {
        if let Err(e) = out.write_all(bytes) {
            if e.kind() == ErrorKind::BrokenPipe {
                std::process::exit(141); // what a shell reports for SIGPIPE
            }
            std::process::exit(2);
        }
    };
    for name in &files {
        emit(&mut out, name);
        emit(&mut out, &[terminator]);
        written = true;
    }
    for dir in &dirs {
        let listing = list_directory(&file, &options, Path::new(&OsString::from_vec(dir.clone())));
        match listing {
            Ok(bytes) => {
                if written {
                    emit(&mut out, b"\n");
                }
                if explicit {
                    emit(&mut out, dir);
                    emit(&mut out, b":\n");
                }
                emit(&mut out, &bytes);
                written = true;
            }
            Err(error) => {
                out.flush().ok();
                let reason = match error.strip_prefix("os-error:") {
                    Some(rest) => strerror(rest.split(':').next().and_then(|c| c.parse().ok()).unwrap_or(0)),
                    None => error.strip_prefix("unsupported:").unwrap_or(&error).to_string(),
                };
                eprintln!("{prog}: cannot open directory {}: {reason}", quote(dir));
                status = 2;
            }
        }
    }
    if out.flush().is_err() {
        std::process::exit(2);
    }
    std::process::exit(status);
}
