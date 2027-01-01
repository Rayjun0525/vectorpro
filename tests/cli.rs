//! The `tp` command as a person or an LLM uses it.
use std::path::Path;
use std::process::{Command, Output};

const LESSON: &str = r##"{"name":"note","description":"append a line to the log","inputs":{"message":"bytes"},
 "examples":[{"inputs":{"message":"ab"},"before":{"log.txt":"x\n"},"after":{"log.txt":"x\n- ab\n"}},{"inputs":{"message":"cde"},"before":{"log.txt":""},"after":{"log.txt":"- cde\n"}}],
 "checks":[{"inputs":{"message":"zz top"},"before":{"log.txt":"1\n2\n","other":"o"},"after":{"log.txt":"1\n2\n- zz top\n","other":"o"}}]}"##;

fn tp(dir: &Path, args: &[&str]) -> Output { Command::new(env!("CARGO_BIN_EXE_tp")).args(args).current_dir(dir).output().unwrap() }
fn text(b: &[u8]) -> &str { std::str::from_utf8(b).unwrap() }

#[test]
fn learn_run_show_check() {
    let d = tempfile::tempdir().unwrap();
    let d = d.path();
    std::fs::write(d.join("note.json"), LESSON).unwrap();
    let o = tp(d, &["learn", "note.json"]);
    assert!(o.status.success(), "{}", text(&o.stderr));
    assert!(text(&o.stdout).contains("learned note from 2 examples; it passed 1 unused checks"));
    std::fs::create_dir(d.join("root")).unwrap();
    std::fs::write(d.join("root/log.txt"), "start\n").unwrap();
    for _ in 0..2 { let o = tp(d, &["run", "note.tp", "--root", "root", "message=안녕 a=b"]); assert!(o.status.success(), "{}", text(&o.stderr)); assert!(o.stdout.is_empty()); }
    assert_eq!(std::fs::read_to_string(d.join("root/log.txt")).unwrap(), "start\n- 안녕 a=b\n- 안녕 a=b\n");
    std::fs::write(d.join("m"), "from a file").unwrap();
    assert!(tp(d, &["run", "note.tp", "--root", "root", "message=@m"]).status.success());
    assert!(std::fs::read_to_string(d.join("root/log.txt")).unwrap().ends_with("- from a file\n"));
    let shown = tp(d, &["show", "note.tp"]);
    assert!(text(&shown.stdout).contains("file.write"));
    assert!(text(&tp(d, &["show", "note.tp", "--json"]).stdout).contains("\"touches\":\"writes\""));
    assert!(text(&tp(d, &["check", "note.tp", "note.json"]).stdout).contains("3 of 3 cases passed"));
    std::fs::write(d.join("other.json"), LESSON.replace("- zz top", "* zz top")).unwrap();
    let o = tp(d, &["check", "note.tp", "other.json"]);
    assert_eq!((o.status.code(), text(&o.stdout).contains("check 1: the files differ")), (Some(1), true));
    // The same lesson gives the same file.
    let first = std::fs::read(d.join("note.tp")).unwrap();
    assert!(tp(d, &["learn", "note.json", "-o", "again.tp"]).status.success());
    assert_eq!(first, std::fs::read(d.join("again.tp")).unwrap());
}

#[test]
fn mistakes_are_explained_and_change_nothing() {
    let d = tempfile::tempdir().unwrap();
    let d = d.path();
    std::fs::write(d.join("note.json"), LESSON).unwrap();
    assert!(tp(d, &["learn", "note.json"]).status.success());
    for (args, code, part) in [
        (&[][..], 2, "tp learn"), (&["run", "note.tp"], 2, "needs exactly: message=BYTES"), (&["run", "note.tp", "message=a", "message=b"], 2, "needs exactly"),
        (&["run", "note.tp", "message=a"], 1, "needs --root"), (&["run", "missing.tp"], 1, "missing.tp"), (&["run", "note.json", "message=a"], 1, "not a .tp file"),
        (&["run", "note.tp", "--root", ".", "message=a"], 1, "file.read"), (&["learn", "note.json", "--seconds", "x"], 2, "needs a number"), (&["dance"], 2, "unknown"),
    ] {
        let o = tp(d, args);
        assert_eq!(o.status.code(), Some(code), "{args:?}: {}", text(&o.stderr));
        assert!(text(&o.stderr).contains(part), "{args:?}: {}", text(&o.stderr));
    }
    assert!(!d.join("log.txt").exists());
}

#[test]
fn an_open_calculation_is_asked_about() {
    let d = tempfile::tempdir().unwrap();
    let cases = |l: &[(i64, i64)]| l.iter().map(|(a, b)| format!(r#"{{"inputs":{{"a":{a},"b":{b}}},"output":{}}}"#, a.max(b))).collect::<Vec<_>>().join(",");
    std::fs::write(d.path().join("max.json"), format!(r#"{{"name":"max","inputs":{{"a":"int","b":"int"}},"output":"int","examples":[{}],"checks":[{}]}}"#,
        cases(&[(1, 2), (2, 1), (3, 3), (0, 5)]), cases(&[(100, 7)]))).unwrap();
    let o = tp(d.path(), &["learn", "max.json"]);
    assert!(text(&o.stderr).contains("fit more than one calculation; add an example with a = "), "{}", text(&o.stderr));
    assert!(!d.path().join("max.tp").exists());
}
