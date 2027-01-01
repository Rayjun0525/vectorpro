//! Learns many lessons in parallel and runs the results on cases they never saw.
//! Usage: measure PROBLEMS.json SECONDS [RESULT.json]
//! A problem is {"split": text, "length": number, "lesson": {...}, "unseen": [cases]}.
use std::collections::BTreeMap;
use std::sync::{atomic::{AtomicUsize, Ordering}, Mutex};
use std::time::{Duration, Instant};
use tensorpro::{file, json::{obj, s, Json}, learn, lesson::Lesson, program::Module};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let problems = Json::parse(&std::fs::read_to_string(&args[0]).unwrap()).unwrap();
    let problems = problems.arr().unwrap();
    let limit = Duration::from_secs_f64(args[1].parse().unwrap());
    let (next, rows) = (AtomicUsize::new(0), Mutex::new(vec![]));
    std::thread::scope(|t| for _ in 0..4 {
        std::thread::Builder::new().stack_size(64 << 20).spawn_scoped(t, || loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(p) = problems.get(i) else { return };
            let text = p.req("lesson").unwrap().dump(false).unwrap();
            let lesson = Lesson::parse(&text).unwrap();
            let Json::Obj(mut f) = p.req("lesson").unwrap().clone() else { panic!() };
            for (k, v) in &mut f { if k == b"checks" { *v = p.req("unseen").unwrap().clone(); } }
            let unseen = Lesson::parse(&Json::Obj(f).dump(false).unwrap()).unwrap().checks;
            let begin = Instant::now();
            let found = learn::learn(&lesson, &Module::default(), limit);
            let seconds = begin.elapsed().as_secs_f64();
            let passed = found.as_ref().map_or(0, |l| {
                // Judge what a saved file does, not what is in memory.
                let m = file::decode(&file::encode(&l.module).unwrap()).unwrap();
                unseen.iter().filter(|c| c.passes(&m, 1_000_000)).count()
            });
            rows.lock().unwrap().push((i, p.req("split").unwrap().str().unwrap().to_string(), p.req("length").unwrap().index().unwrap(), lesson.name.clone(), found.map(|l| l.absorbed), passed, unseen.len(), seconds));
        }).unwrap();
    });
    let mut rows = rows.into_inner().unwrap();
    rows.sort_by_key(|r| r.0);
    let mut splits: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (k, r) in rows.iter().enumerate() { splits.entry(r.1.clone()).or_default().push(k); }
    for (name, members) in &splits {
        let mut times: Vec<f64> = members.iter().map(|k| rows[*k].7).collect();
        times.sort_by(f64::total_cmp);
        let count = |f: &dyn Fn(usize) -> bool| members.iter().filter(|k| f(**k)).count();
        println!("{name:10} learned {}/{}  right on every unseen case {}  seconds median {:.3} worst {:.2}", count(&|k| rows[k].4.is_ok()), members.len(),
                 count(&|k| rows[k].5 == rows[k].6), times[times.len() / 2], times[times.len() - 1]);
        for k in members { let r = &rows[*k]; if r.5 != r.6 { println!("    {} length {}: {:?}, unseen {}/{}, {:.2}s", r.3, r.2, r.4, r.5, r.6, r.7); } }
    }
    if let Some(path) = args.get(2) {
        let list = rows.iter().map(|r| obj([("split", s(&r.1)), ("length", Json::Int(r.2 as i128)), ("name", s(&r.3)), ("learned", Json::Bool(r.4.is_ok())),
            ("unseen_passed", Json::Int(r.5 as i128)), ("unseen", Json::Int(r.6 as i128)), ("seconds", Json::Float((r.7 * 1e4).round() / 1e4))]).dump(false).unwrap()).collect::<Vec<_>>();
        std::fs::write(path, format!("[\n{}\n]\n", list.join(",\n"))).unwrap();
    }
}
