//! The .tp file: what it refuses, and that hostile files never crash or hang the reader.
mod common;
use common::{learned, problems};
use sha2::{Digest, Sha256};
use tensorpro::{file, program::Module};

fn samples() -> Vec<Vec<u8>> {
    let more = problems(include_str!("problems/more.json"));
    ["add", "mod3", "backup_txt", "move_missing", "capture_if_ok"].iter().map(|n| {
        let p = more.iter().find(|p| p.lesson.name == *n).unwrap();
        file::encode(&learned(&p.lesson, &Module::default(), 20).unwrap()).unwrap()
    }).collect()
}

fn sealed(mut body: Vec<u8>) -> Vec<u8> { let h = Sha256::digest(&body); body.extend_from_slice(&h); body }

#[test]
fn every_damaged_byte_and_every_cut_is_noticed() {
    for data in samples() {
        for i in 0..data.len() {
            let mut bad = data.clone();
            bad[i] ^= 1 << (i % 8);
            assert!(file::decode(&bad).is_err(), "byte {i}");
            assert!(file::decode(&data[..i]).is_err(), "cut at {i}");
        }
        assert!(file::decode(&[&data[..], b"x"].concat()).is_err());
    }
}

#[test]
fn rewritten_files_are_refused_or_safe() {
    let mut seed = 99u64;
    let mut rng = move |n: usize| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed % n as u64) as usize };
    let (mut accepted, mut total) = (0, 0);
    for data in samples() {
        let body = &data[..data.len() - 32];
        for _ in 0..3000 {
            let mut bad = body.to_vec();
            for _ in 0..1 + rng(3) { let i = rng(bad.len()); match rng(3) { 0 => bad[i] ^= 1 << rng(8), 1 => { bad.remove(i); } _ => bad.insert(i, rng(256) as u8) } }
            total += 1;
            // A valid hash must not be enough: shapes, choices and callees are checked too.
            if let Ok(m) = file::decode(&sealed(bad)) {
                accepted += 1;
                let f = m.functions.len() - 1;
                let x = m.functions[f].inputs.iter().map(|_| tensorpro::ops::Value::bytes("a")).collect();
                let _ = m.run(f, x, &mut tensorpro::world::Memory::new(Default::default(), vec![]), &mut 2000);
                m.show(f);
            }
        }
    }
    println!("{accepted} of {total} altered files still describe a valid program");
}

#[test]
fn huge_shapes_and_the_unused_fourth_value_are_refused() {
    let data = samples().swap_remove(2);
    let head = u32::from_le_bytes(data[5..9].try_into().unwrap()) as usize;
    let text = std::str::from_utf8(&data[9..9 + head]).unwrap();
    let build = |text: String, rest: &[u8]| sealed([b"TPRO\x01", &(text.len() as u32).to_le_bytes()[..], text.as_bytes(), rest].concat());
    let rest = &data[9 + head..data.len() - 32];
    assert!(file::decode(&build(text.into(), rest)).is_ok());
    for shape in ["[0, 9000000000000000000]", "[16777217, 0]", "[4294967296, 4294967296]"] {
        let at = text.find("\"tensors\": [[").map(|i| i + 12).or_else(|| text.find("\"tensors\":[[").map(|i| i + 11)).unwrap();
        let end = at + text[at..].find(']').unwrap() + 1;
        assert!(file::decode(&build(format!("{}{shape}{}", &text[..at], &text[end..]), rest)).is_err());
    }
    let mut three = rest.to_vec();
    three[0] |= 3;
    assert!(file::decode(&build(text.into(), &three)).unwrap_err().contains("not 1, 0 or -1"));
}
