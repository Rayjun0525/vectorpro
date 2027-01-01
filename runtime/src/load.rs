//! Reads program files: `.pt` (a stored zip with a small pickle and raw tensors) and JSON.
//! The pickle reader only builds tensor descriptions. It never runs code from the file.
use crate::json::{utf8, Json};
use crate::Res;
use std::collections::HashMap;
use std::io::{Read, Seek};
use std::path::Path;

const MAX_PICKLE: u64 = 1 << 20;
const MAX_TENSOR: u64 = 1 << 30;

pub fn read(path: &Path) -> Res<Json> {
    let mut file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut magic = [0; 4];
    let n = file.read(&mut magic).map_err(|e| e.to_string())?;
    file.rewind().map_err(|e| e.to_string())?;
    if n == 4 && magic == *b"PK\x03\x04" {
        return tensors(file);
    }
    let mut text = String::new();
    file.read_to_string(&mut text).map_err(|e| format!("program is neither a tensor archive nor JSON text: {e}"))?;
    Json::parse(&text)
}

#[derive(Clone, Debug)]
enum P {
    Mark, None, Bool, Int(i64), Str(String), Global(String), Tuple(Vec<P>), Dict(Vec<(String, P)>),
    Storage { kind: String, file: String, len: u64 },
    Tensor { kind: String, file: String, len: u64, offset: i64, shape: Vec<i64>, stride: Vec<i64> },
    Other,
}

fn unpickle(b: &[u8]) -> Res<P> {
    let bad = || "unsupported or damaged tensor archive".to_string();
    let (mut i, mut stack, mut memo) = (0, Vec::<P>::new(), HashMap::<u32, P>::new());
    let take = |i: &mut usize, n: usize| -> Res<&[u8]> {
        let out = i.checked_add(n).and_then(|end| b.get(*i..end)).ok_or_else(bad)?;
        *i += n;
        Ok(out)
    };
    let to_mark = |stack: &mut Vec<P>| -> Res<Vec<P>> {
        let at = stack.iter().rposition(|p| matches!(p, P::Mark)).ok_or_else(bad)?;
        let items = stack.split_off(at + 1);
        stack.pop();
        Ok(items)
    };
    loop {
        match take(&mut i, 1)?[0] {
            0x80 => { if take(&mut i, 1)?[0] > 2 { return Err(bad()); } }
            b'}' => stack.push(P::Dict(vec![])),
            b')' => stack.push(P::Tuple(vec![])),
            b'(' => stack.push(P::Mark),
            b'N' => stack.push(P::None),
            0x88 | 0x89 => stack.push(P::Bool),
            b'K' => { let v = take(&mut i, 1)?[0]; stack.push(P::Int(v as i64)); }
            b'M' => { let v = take(&mut i, 2)?; stack.push(P::Int(u16::from_le_bytes(v.try_into().unwrap()) as i64)); }
            b'J' => { let v = take(&mut i, 4)?; stack.push(P::Int(i32::from_le_bytes(v.try_into().unwrap()) as i64)); }
            0x8a => {
                let n = take(&mut i, 1)?[0] as usize;
                if n > 8 { return Err(bad()); }
                let raw = take(&mut i, n)?;
                let fill = if raw.last().is_some_and(|x| x & 0x80 != 0) { 0xff } else { 0 };
                let mut v = [fill; 8];
                v[..n].copy_from_slice(raw);
                stack.push(P::Int(i64::from_le_bytes(v)));
            }
            b'X' => {
                let n = u32::from_le_bytes(take(&mut i, 4)?.try_into().unwrap()) as usize;
                stack.push(P::Str(utf8(take(&mut i, n)?)?.into()));
            }
            b'c' => {
                let mut line = || -> Res<String> {
                    let n = b[i..].iter().position(|c| *c == b'\n').ok_or_else(bad)?;
                    let text = utf8(&b[i..i + n])?.to_string();
                    i += n + 1;
                    Ok(text)
                };
                let name = format!("{}.{}", line()?, line()?);
                let known = ["torch._utils._rebuild_tensor_v2", "collections.OrderedDict"];
                if !known.contains(&name.as_str()) && !(name.starts_with("torch.") && name.ends_with("Storage")) {
                    return Err(format!("program archive refers to forbidden object {name}"));
                }
                stack.push(P::Global(name));
            }
            b'q' => { let k = take(&mut i, 1)?[0] as u32; memo.insert(k, stack.last().ok_or_else(bad)?.clone()); }
            b'r' => { let k = u32::from_le_bytes(take(&mut i, 4)?.try_into().unwrap()); memo.insert(k, stack.last().ok_or_else(bad)?.clone()); }
            b'h' => { let k = take(&mut i, 1)?[0] as u32; stack.push(memo.get(&k).ok_or_else(bad)?.clone()); }
            b'j' => { let k = u32::from_le_bytes(take(&mut i, 4)?.try_into().unwrap()); stack.push(memo.get(&k).ok_or_else(bad)?.clone()); }
            b't' => { let v = to_mark(&mut stack)?; stack.push(P::Tuple(v)); }
            op @ 0x85..=0x87 => {
                let at = stack.len().checked_sub(op as usize - 0x84).ok_or_else(bad)?;
                let v = stack.split_off(at);
                stack.push(P::Tuple(v));
            }
            b'Q' => match stack.pop() {
                Some(P::Tuple(t)) => match &t[..] {
                    [P::Str(tag), P::Global(kind), P::Str(file), P::Str(_), P::Int(len)] if tag == "storage" && *len >= 0 =>
                        stack.push(P::Storage { kind: kind.clone(), file: file.clone(), len: *len as u64 }),
                    _ => return Err(bad()),
                },
                _ => return Err(bad()),
            },
            b'R' => {
                let (Some(P::Tuple(args)), Some(P::Global(f))) = (stack.pop(), stack.pop()) else { return Err(bad()) };
                stack.push(if f == "collections.OrderedDict" && args.is_empty() { P::Other } else if f.ends_with("_rebuild_tensor_v2") {
                    let ints = |p: &P| match p {
                        P::Tuple(t) => t.iter().map(|x| if let P::Int(v) = x { Ok(*v) } else { Err(bad()) }).collect::<Res<Vec<i64>>>(),
                        _ => Err(bad()),
                    };
                    match &args[..] {
                        [P::Storage { kind, file, len }, P::Int(offset), shape, stride, ..] =>
                            P::Tensor { kind: kind.clone(), file: file.clone(), len: *len, offset: *offset, shape: ints(shape)?, stride: ints(stride)? },
                        _ => return Err(bad()),
                    }
                } else { return Err(bad()) });
            }
            op @ (b'u' | b's') => {
                let items = if op == b'u' { to_mark(&mut stack)? } else {
                    let at = stack.len().checked_sub(2).ok_or_else(bad)?;
                    stack.split_off(at)
                };
                let Some(P::Dict(d)) = stack.last_mut() else { return Err(bad()) };
                if items.len() % 2 != 0 { return Err(bad()); }
                for pair in items.chunks(2) {
                    let P::Str(k) = &pair[0] else { return Err(bad()) };
                    d.push((k.clone(), pair[1].clone()));
                }
            }
            b'.' => return stack.pop().filter(|_| stack.is_empty()).ok_or_else(bad),
            _ => return Err(bad()),
        }
    }
}

fn tensors(file: std::fs::File) -> Res<Json> {
    let mut zip = zip::ZipArchive::new(std::io::BufReader::new(file)).map_err(|e| format!("tensor archive: {e}"))?;
    let pickle = zip.file_names().filter_map(|n| Some(n.ok()?.into_owned())).find(|n| n.ends_with("/data.pkl") && n.matches('/').count() == 1)
        .ok_or("tensor archive has no data.pkl")?;
    let prefix = pickle.trim_end_matches("data.pkl").to_string();
    let mut member = |name: &str, limit: u64| -> Res<Vec<u8>> {
        let entry = zip.by_name(&format!("{prefix}{name}")).map_err(|e| format!("tensor archive member {name}: {e}"))?;
        if entry.size() > limit { return Err(format!("tensor archive member {name} is too large")); }
        let mut data = vec![];
        entry.take(limit + 1).read_to_end(&mut data).map_err(|e| format!("tensor archive member {name}: {e}"))?;
        Ok(data)
    };
    if let Ok(order) = member("byteorder", 16) {
        if order != b"little" { return Err("only little-endian tensor archives are supported".into()); }
    }
    let P::Dict(entries) = unpickle(&member("data.pkl", MAX_PICKLE)?)? else { return Err("tensor runtime payload must contain only tensors".into()) };
    let mut find = |name: &str, storage: &str, size: u64, columns: Option<i64>| -> Res<Vec<u8>> {
        let t = entries.iter().rev().find(|(k, _)| k == name).map(|(_, v)| v).ok_or_else(|| format!("program archive has no {name} tensor"))?;
        let P::Tensor { kind, file, len, offset, shape, stride } = t else { return Err(format!("{name} is not a tensor")) };
        let (wanted, strides) = match columns {
            Some(c) => (shape.len() == 2 && shape[1] == c, stride[..] == [c, 1]),
            None => (shape.len() == 1, stride[..] == [1]),
        };
        let count = shape.iter().try_fold(1i64, |a, b| a.checked_mul(*b).filter(|v| *v >= 0)).ok_or("invalid tensor shape")?;
        if kind != &format!("torch.{storage}") || !wanted || (!strides && count > 0) || *offset != 0 || *len != count as u64 {
            return Err(format!("invalid typed tensor tree shape/dtype for {name}"));
        }
        let data = member(&format!("data/{file}"), MAX_TENSOR)?;
        if data.len() as u64 != len * size { return Err(format!("tensor {name} has the wrong byte length")); }
        Ok(data)
    };
    if find("version", "LongStorage", 8, None)? != 1i64.to_le_bytes() { return Err("unsupported tensor runtime version".into()); }
    let words = |raw: Vec<u8>| raw.chunks_exact(8).map(|c| <[u8; 8]>::try_from(c).unwrap()).collect::<Vec<_>>();
    let nodes: Vec<i64> = words(find("nodes", "LongStorage", 8, Some(3))?).into_iter().map(i64::from_le_bytes).collect();
    let floats = words(find("floats", "DoubleStorage", 8, None)?).into_iter().map(f64::from_le_bytes).collect();
    let blob = find("bytes", "ByteStorage", 1, None)?;
    let mut tree = Tree { nodes, floats, blob, at: 0 };
    let value = tree.value(0)?;
    if tree.at * 3 == tree.nodes.len() { Ok(value) } else { Err("trailing tensor nodes".into()) }
}

/// Inverse of vectorpro.tensor_codec.encode_tree.
struct Tree { nodes: Vec<i64>, floats: Vec<f64>, blob: Vec<u8>, at: usize }

impl Tree {
    fn bytes(&self, from: i64, len: i64) -> Res<&[u8]> {
        let (from, len) = (usize::try_from(from), usize::try_from(len));
        if let (Ok(f), Ok(n)) = (from, len) {
            if let Some(b) = f.checked_add(n).and_then(|end| self.blob.get(f..end)) { return Ok(b); }
        }
        Err("invalid byte range".into())
    }
    fn value(&mut self, depth: usize) -> Res<Json> {
        if depth > 1000 { return Err("tensor tree is too deep".into()); }
        let n = self.nodes.get(self.at * 3..self.at * 3 + 3).ok_or("truncated tensor tree")?;
        let (tag, v, len) = (n[0], n[1], n[2]);
        self.at += 1;
        let remaining = (self.nodes.len() / 3 - self.at) as i64;
        if matches!(tag, 5 | 6) && !(0..=remaining).contains(&v) { return Err("invalid container length".into()); }
        Ok(match tag {
            0 => Json::Null,
            1 if v == 0 || v == 1 => Json::Bool(v == 1),
            2 => Json::Int(v as i128),
            3 => Json::Float(*usize::try_from(v).ok().and_then(|i| self.floats.get(i)).ok_or("invalid float offset")?),
            4 => { let b = self.bytes(v, len)?; utf8(b)?; Json::Str(b.to_vec()) }
            5 => Json::Arr((0..v).map(|_| self.value(depth + 1)).collect::<Res<_>>()?),
            6 => {
                let mut fields: Vec<(Vec<u8>, Json)> = vec![];
                let mut seen = std::collections::HashSet::new();
                for _ in 0..v {
                    let Json::Str(k) = self.value(depth + 1)? else { return Err("object keys must be unique strings".into()) };
                    if !seen.insert(k.clone()) { return Err("object keys must be unique strings".into()); }
                    let item = self.value(depth + 1)?;
                    fields.push((k, item));
                }
                Json::Obj(fields)
            }
            7 if (1..=16).contains(&len) => {
                let raw = self.bytes(v, len)?;
                let mut wide = [if raw[raw.len() - 1] & 0x80 != 0 { 0xff } else { 0 }; 16];
                wide[..raw.len()].copy_from_slice(raw);
                Json::Int(i128::from_le_bytes(wide))
            }
            7 => return Err("stored integer exceeds 128 bits".into()),
            _ => return Err("unknown tensor node type".into()),
        })
    }
}
