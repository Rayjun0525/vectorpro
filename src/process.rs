//! Bounded child processes without a shell. Every child is killed and reaped before returning.
use crate::native::inside;
use crate::ops::MAX_BYTES as MAX_BUFFER;
use crate::json::{hex, obj, s, unhex, Json};
use crate::Res;
use std::fs::File;
use std::io::{Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

const MAX_OUTPUT: u64 = MAX_BUFFER as u64 / 2;

pub struct Output { pub code: i128, result: Json }

impl Output {
    pub fn stream(&self, name: &str) -> Res<Vec<u8>> { unhex(self.result.req(name)?.str()?) }
}

pub fn decode(data: &[u8]) -> Res<Output> {
    let bad = |_| "invalid process result".to_string();
    let result = Json::parse_bytes(data)?;
    result.only(&["stdout", "stderr", "code", "codes"]).map_err(bad)?;
    let code = result.req("code").and_then(Json::int).map_err(bad)?;
    for k in ["stdout", "stderr"] { unhex(result.req(k)?.str()?).map_err(bad)?; }
    if let Some(codes) = result.get("codes") {
        if codes.arr()?.is_empty() || codes.arr()?.iter().any(|c| !matches!(c, Json::Int(_) | Json::BigInt(_))) {
            return Err("invalid pipeline exit codes".into());
        }
    }
    Ok(Output { code, result })
}

struct Spec { argv: Vec<String>, cwd: PathBuf, env: Vec<(String, String)>, timeout: f64 }

pub fn timeout(spec: &Json) -> Res<f64> {
    let t = spec.get("timeout").map_or(Ok(5.0), Json::num)?;
    if t > 0.0 && t <= 30.0 { Ok(t) } else { Err("timeout must be in (0,30]".into()) }
}

fn specification(spec: &Json, root: &Path) -> Res<Spec> {
    spec.only(&["argv", "cwd", "env", "timeout"]).map_err(|e| format!("process request: {e}"))?;
    let argv: Vec<String> = spec.req("argv")?.strs()?.into_iter().map(Into::into).collect();
    if argv.first().is_none_or(String::is_empty) || argv.iter().any(|a| a.contains('\0')) {
        return Err("process argv requires nonempty executable and string arguments".into());
    }
    let env = spec.get("env").map_or(Ok(&[][..]), Json::fields)?.iter().map(|(k, v)| {
        let (k, v) = (crate::json::utf8(k)?, v.str()?);
        if k.is_empty() || k.contains(['=', '\0']) || v.contains('\0') { return Err("process env requires string names and values".into()); }
        Ok((k.to_string(), v.to_string()))
    }).collect::<Res<_>>()?;
    let cwd = match spec.get("cwd") { None | Some(Json::Null) => root.to_path_buf(), Some(c) => inside(root, c.str()?)? };
    Ok(Spec { argv, cwd, env, timeout: timeout(spec)? })
}

/// Children started so far. Dropping kills each whole process group, also on errors.
struct Group {
    children: Vec<Child>,
    #[cfg(windows)]
    job: job::Job,
}

/// A Windows job ends every descendant at once, like a POSIX process group.
#[cfg(windows)]
mod job {
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use windows_sys::Win32::System::JobObjects::*;

    pub struct Job(OwnedHandle);

    fn check(ok: i32) -> crate::Res<()> {
        if ok == 0 { Err(std::io::Error::last_os_error().to_string()) } else { Ok(()) }
    }

    impl Job {
        pub fn new() -> crate::Res<Job> {
            // SAFETY: the created handle is owned here; the limits structure outlives the call.
            unsafe {
                let raw = CreateJobObjectW(std::ptr::null(), std::ptr::null());
                check(!raw.is_null() as i32)?;
                let job = Job(OwnedHandle::from_raw_handle(raw));
                let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
                limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                check(SetInformationJobObject(raw, JobObjectExtendedLimitInformation, (&raw const limits).cast(), size_of_val(&limits) as u32))?;
                Ok(job)
            }
        }
        pub fn add(&self, child: &std::process::Child) -> crate::Res<()> {
            // SAFETY: both handles are open.
            check(unsafe { AssignProcessToJobObject(self.0.as_raw_handle(), child.as_raw_handle()) })
        }
        pub fn kill(&self) {
            // SAFETY: the job handle is open.
            unsafe { TerminateJobObject(self.0.as_raw_handle(), 1); }
        }
    }
}

impl Group {
    fn new() -> Res<Group> {
        Ok(Group { children: vec![], #[cfg(windows)] job: job::Job::new()? })
    }
    fn spawn(&mut self, spec: &Spec, stdin: Stdio, stdout: Stdio, stderr: Stdio) -> Res<&mut Child> {
        let mut c = Command::new(&spec.argv[0]);
        c.args(&spec.argv[1..]).current_dir(&spec.cwd).envs(spec.env.iter().map(|(k, v)| (k, v)))
            .stdin(stdin).stdout(stdout).stderr(stderr);
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            // SAFETY: setsid is async-signal-safe and touches no memory of the parent.
            unsafe { c.pre_exec(|| if libc::setsid() < 0 { Err(std::io::Error::last_os_error()) } else { Ok(()) }); }
        }
        self.children.push(c.spawn().map_err(|e| format!("cannot start {:?}: {e}", spec.argv[0]))?);
        let child = self.children.last_mut().unwrap();
        #[cfg(windows)]
        // A child that already exited cannot be assigned and needs no supervision.
        if let Err(e) = self.job.add(child) { if !exited(child)? { return Err(e); } }
        Ok(child)
    }
    /// Kills every whole group, including background children, then reaps the leaders.
    fn kill(&mut self) -> Vec<i128> {
        #[cfg(unix)]
        // SAFETY: unreaped leaders keep their group IDs reserved.
        for c in &self.children { unsafe { libc::killpg(c.id() as i32, libc::SIGKILL); } }
        #[cfg(windows)]
        self.job.kill();
        #[cfg(not(unix))]
        for c in &mut self.children { let _ = c.kill(); }
        self.children.drain(..).map(|mut c| c.wait().map_or(-1, code)).collect()
    }
    /// Waits until every child exits, enforcing output size and the deadline.
    fn wait(&mut self, outputs: &[&File], seconds: f64) -> Res<Vec<i128>> {
        let deadline = Instant::now() + Duration::from_secs_f64(seconds);
        let mut pause = Duration::from_micros(200);
        loop {
            let mut running = false;
            for c in &mut self.children { running |= !exited(c)?; }
            let size = outputs.iter().try_fold(0, |n, f| f.metadata().map(|m| n + m.len())).map_err(|e| e.to_string())?;
            if size > MAX_OUTPUT { return Err("process output exceeds byte limit".into()); }
            if !running { return Ok(self.kill()); }
            let now = Instant::now();
            if now >= deadline { return Err("process timeout".into()); }
            std::thread::sleep(pause.min(deadline - now));
            pause = (pause * 2).min(Duration::from_millis(10));
        }
    }
}

/// Without reaping on POSIX: an unreaped leader keeps its group ID from being reused before the kill.
#[cfg(unix)]
fn exited(c: &mut Child) -> Res<bool> {
    // SAFETY: info is a plain C struct written by waitid for our own child.
    unsafe {
        let mut info: libc::siginfo_t = std::mem::zeroed();
        if libc::waitid(libc::P_PID, c.id(), &mut info, libc::WEXITED | libc::WNOHANG | libc::WNOWAIT) < 0 {
            return Err(std::io::Error::last_os_error().to_string());
        }
        Ok(info.si_signo != 0)
    }
}
#[cfg(not(unix))]
fn exited(c: &mut Child) -> Res<bool> { c.try_wait().map(|s| s.is_some()).map_err(|e| e.to_string()) }

impl Drop for Group { fn drop(&mut self) { self.kill(); } }

fn code(status: ExitStatus) -> i128 {
    #[cfg(unix)]
    if let Some(signal) = std::os::unix::process::ExitStatusExt::signal(&status) { return -(signal as i128); }
    status.code().unwrap_or(-1) as i128
}

fn temporary() -> Res<File> { tempfile::tempfile().map_err(|e| e.to_string()) }
fn share(f: &File) -> Res<Stdio> { Ok(f.try_clone().map_err(|e| e.to_string())?.into()) }
fn contents(mut f: &File) -> Res<Vec<u8>> {
    let mut data = vec![];
    f.rewind().and_then(|_| f.read_to_end(&mut data)).map_err(|e| e.to_string())?;
    Ok(data)
}
pub fn encode(stdout: &[u8], stderr: &[u8], code: i128, codes: Option<Vec<i128>>) -> Res<Vec<u8>> {
    let mut r = obj([("code", Json::Int(code)), ("stderr", s(hex(stderr))), ("stdout", s(hex(stdout)))]);
    if let (Some(c), Json::Obj(f)) = (codes, &mut r) { f.push((b"codes".to_vec(), Json::Arr(c.into_iter().map(Json::Int).collect()))); }
    Ok(r.dump(true)?.into_bytes())
}

/// A file as standard input: no writer thread and no deadlock when the child never reads.
fn source(stdin: &[u8]) -> Res<File> {
    let mut f = temporary()?;
    f.write_all(stdin).and_then(|_| f.rewind()).map_err(|e| e.to_string())?;
    Ok(f)
}

pub fn run(root: &Path, request: &[u8], stdin: &[u8]) -> Res<Vec<u8>> {
    let spec = specification(&Json::parse_bytes(request)?, root)?;
    let (stdout, stderr) = (temporary()?, temporary()?);
    let (reader, mut writer) = std::io::pipe().map_err(|e| e.to_string())?;
    let mut group = Group::new()?;
    group.spawn(&spec, reader.into(), share(&stdout)?, share(&stderr)?)?;
    let input = stdin.to_vec();
    // A pipe, as the Python executor uses. Ends with EPIPE once the killed group closes it.
    // Not joined: a child that left the group could hold the pipe open past the deadline.
    std::thread::spawn(move || { let _ = writer.write_all(&input); });
    let codes = group.wait(&[&stdout, &stderr], spec.timeout);
    drop(group);
    encode(&contents(&stdout)?, &contents(&stderr)?, codes?[0], None)
}

pub fn pipeline(root: &Path, request: &[u8], stdin: &[u8]) -> Res<Vec<u8>> {
    let spec = Json::parse_bytes(request)?;
    spec.only(&["stages", "timeout", "pipefail"]).map_err(|e| format!("pipeline request: {e}"))?;
    let stages = spec.req("stages")?.arr()?;
    if !(1..=8).contains(&stages.len()) { return Err("pipeline needs 1..8 process stages".into()); }
    let pipefail = match spec.get("pipefail") { None => true, Some(Json::Bool(b)) => *b, _ => return Err("invalid pipefail".into()) };
    let limit = timeout(&spec)?;
    let stages = stages.iter().map(|x| specification(x, root)).collect::<Res<Vec<_>>>()?;
    let limit = stages.iter().fold(limit, |t, x| t.min(x.timeout));
    let output = temporary()?;
    let errors = stages.iter().map(|_| temporary()).collect::<Res<Vec<_>>>()?;
    let mut group = Group::new()?;
    let mut previous: Stdio = source(stdin)?.into();
    for (i, stage) in stages.iter().enumerate() {
        let last = i + 1 == stages.len();
        let child = group.spawn(stage, previous, if last { share(&output)? } else { Stdio::piped() }, share(&errors[i])?)?;
        previous = child.stdout.take().map_or_else(Stdio::null, Into::into);
    }
    let codes = group.wait(&errors.iter().chain([&output]).collect::<Vec<_>>(), limit)?;
    drop(group);
    let final_code = *codes.last().unwrap();
    let code = if pipefail { codes.iter().copied().find(|c| *c != 0).unwrap_or(final_code) } else { final_code };
    let diagnostic = errors.iter().map(contents).collect::<Res<Vec<_>>>()?.concat();
    encode(&contents(&output)?, &diagnostic, code, Some(codes))
}
