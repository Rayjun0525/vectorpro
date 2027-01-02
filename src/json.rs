//! JSON with Python's `json` module semantics: ordered objects, unbounded integers and Python's
//! float spelling. Contract IDs hash Python's canonical output, so spelling must be identical.
#[cfg(not(feature = "std"))]
use crate::base::*;
use crate::Res;
use std::collections::BTreeMap;

const MAX_DEPTH: usize = 1000;
const MAX_INT_DIGITS: usize = 4300; // Python's default int conversion limit

#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Int(i128),
    /// Canonical decimal digits of an integer outside i128.
    BigInt(String),
    Float(f64),
    /// UTF-8, except that lone `\ud800` escapes keep their three-byte form and fail when used.
    Str(Vec<u8>),
    Arr(Vec<Json>),
    Obj(Vec<(Vec<u8>, Json)>),
}

pub fn s(text: impl Into<String>) -> Json {
    Json::Str(text.into().into_bytes())
}

pub fn obj<const N: usize>(fields: [(&str, Json); N]) -> Json {
    Json::Obj(fields.into_iter().map(|(k, v)| (k.as_bytes().to_vec(), v)).collect())
}

pub fn utf8(bytes: &[u8]) -> Res<&str> {
    core::str::from_utf8(bytes).map_err(|_| "text is not valid UTF-8".into())
}

pub fn unhex(text: &str) -> Res<Vec<u8>> {
    let b = text.as_bytes();
    let digit = |c: u8| (c as char).to_digit(16).map(|d| d as u8).ok_or("expected hexadecimal byte pairs");
    if !b.len().is_multiple_of(2) {
        return Err("expected hexadecimal byte pairs".into());
    }
    b.chunks(2).map(|p| Ok(digit(p[0])? << 4 | digit(p[1])?)).collect()
}

pub fn hex(bytes: &[u8]) -> String {
    const D: &[u8; 16] = b"0123456789abcdef";
    bytes.iter().flat_map(|b| [D[(b >> 4) as usize] as char, D[(b & 15) as usize] as char]).collect()
}

impl Json {
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(f) => f.iter().find(|(k, _)| k == key.as_bytes()).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn req(&self, key: &str) -> Res<&Json> {
        self.get(key).ok_or_else(|| format!("missing field {key:?}"))
    }
    pub fn arr(&self) -> Res<&[Json]> {
        if let Json::Arr(a) = self { Ok(a) } else { Err("expected a list".into()) }
    }
    pub fn fields(&self) -> Res<&[(Vec<u8>, Json)]> {
        if let Json::Obj(f) = self { Ok(f) } else { Err("expected an object".into()) }
    }
    pub fn str(&self) -> Res<&str> {
        if let Json::Str(b) = self { utf8(b) } else { Err("expected a string".into()) }
    }
    pub fn int(&self) -> Res<i128> {
        if let Json::Int(i) = self { Ok(*i) } else { Err("expected an integer".into()) }
    }
    pub fn index(&self) -> Res<usize> {
        usize::try_from(self.int()?).map_err(|_| "expected a nonnegative integer".into())
    }
    /// A number as f64; booleans are not numbers.
    pub fn num(&self) -> Res<f64> {
        match self {
            Json::Int(i) => Ok(*i as f64),
            Json::Float(f) => Ok(*f),
            _ => Err("expected a number".into()),
        }
    }
    pub fn strs(&self) -> Res<Vec<&str>> {
        self.arr()?.iter().map(Json::str).collect()
    }
    pub fn only(&self, allowed: &[&str]) -> Res<()> {
        match self.fields()?.iter().find(|(k, _)| !allowed.iter().any(|a| a.as_bytes() == k)) {
            Some((k, _)) => Err(format!("unexpected field {:?}", String::from_utf8_lossy(k))),
            None => Ok(()),
        }
    }

    /// Compact text. `canonical` = Python's sort_keys=True, ensure_ascii=True.
    pub fn dump(&self, canonical: bool) -> Res<String> {
        let mut out = String::new();
        self.write(&mut out, canonical)?;
        Ok(out)
    }
    fn write(&self, out: &mut String, canonical: bool) -> Res<()> {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Int(i) => out.push_str(&i.to_string()),
            Json::BigInt(d) => out.push_str(d),
            Json::Float(f) => out.push_str(&float(*f)?),
            Json::Str(b) => string(b, out, canonical)?,
            Json::Arr(a) => {
                out.push('[');
                for (i, v) in a.iter().enumerate() {
                    if i > 0 { out.push(','); }
                    v.write(out, canonical)?;
                }
                out.push(']');
            }
            Json::Obj(f) => {
                let mut order: Vec<&(Vec<u8>, Json)> = f.iter().collect();
                if canonical { order.sort_by(|a, b| a.0.cmp(&b.0)); }
                out.push('{');
                for (i, (k, v)) in order.into_iter().enumerate() {
                    if i > 0 { out.push(','); }
                    string(k, out, canonical)?;
                    out.push(':');
                    v.write(out, canonical)?;
                }
                out.push('}');
            }
        }
        Ok(())
    }

    /// json.loads(str): strict strings, last duplicate wins, NaN/Infinity accepted.
    pub fn parse(text: &str) -> Res<Json> {
        Parser { b: text.as_bytes(), i: 0, strict: false }.document()
    }
    /// The json.get/json.text variant: duplicate fields and non-finite constants are errors.
    pub fn parse_strict(text: &str) -> Res<Json> {
        Parser { b: text.as_bytes(), i: 0, strict: true }.document()
    }
    /// json.loads(bytes) for UTF-8 input; an optional byte order mark is skipped.
    pub fn parse_bytes(data: &[u8]) -> Res<Json> {
        Json::parse(utf8(data.strip_prefix(b"\xef\xbb\xbf").unwrap_or(data))?)
    }
}

/// Python's repr(float): shortest round-trip digits, exponent form outside 1e-4..1e16.
fn float(f: f64) -> Res<String> {
    if !f.is_finite() {
        return Err("JSON numbers must be finite".into());
    }
    let mut sci = format!("{f:e}");
    // Two shortest spellings can be equally close. Python picks the even digit, Rust the upper one.
    let digits = sci.split('e').next().unwrap().bytes().filter(u8::is_ascii_digit).count();
    let even = format!("{f:.*e}", digits - 1);
    if even != sci && even.parse() == Ok(f) { sci = even; }
    let (mantissa, exp) = sci.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    if f != 0.0 && !(-4..16).contains(&exp) {
        return Ok(format!("{mantissa}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs()));
    }
    let (sign, number) = mantissa.strip_prefix('-').map_or(("", mantissa), |m| ("-", m));
    let digits = number.replace('.', "");
    let point = exp + 1;
    Ok(if point <= 0 {
        format!("{sign}0.{}{digits}", "0".repeat(-point as usize))
    } else if digits.len() <= point as usize {
        format!("{sign}{digits:0<width$}.0", width = point as usize)
    } else {
        format!("{sign}{}.{}", &digits[..point as usize], &digits[point as usize..])
    })
}

fn string(bytes: &[u8], out: &mut String, ascii: bool) -> Res<()> {
    out.push('"');
    for c in utf8(bytes)?.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if c < ' ' || (ascii && c > '~') => {
                for unit in c.encode_utf16(&mut [0; 2]) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
    Ok(())
}

struct Parser<'a> { b: &'a [u8], i: usize, strict: bool }

impl Parser<'_> {
    fn document(mut self) -> Res<Json> {
        self.space();
        let v = self.value(0)?;
        self.space();
        if self.i == self.b.len() { Ok(v) } else { self.fail("extra data") }
    }
    fn fail<T>(&self, what: &str) -> Res<T> { Err(format!("invalid JSON at byte {}: {what}", self.i)) }
    fn peek(&self) -> Option<u8> { self.b.get(self.i).copied() }
    fn space(&mut self) { while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) { self.i += 1; } }
    fn take(&mut self, word: &str) -> bool {
        let hit = self.b[self.i..].starts_with(word.as_bytes());
        if hit { self.i += word.len(); }
        hit
    }
    fn constant(&self, f: f64) -> Res<Json> {
        if self.strict { self.fail("JSON must be finite") } else { Ok(Json::Float(f)) }
    }
    fn value(&mut self, depth: usize) -> Res<Json> {
        if depth > MAX_DEPTH { return self.fail("nesting is too deep"); }
        match self.peek() {
            Some(b'"') => { self.i += 1; Ok(Json::Str(self.text()?)) }
            Some(b'[') => {
                self.i += 1;
                let mut items = vec![];
                self.space();
                if self.take("]") { return Ok(Json::Arr(items)); }
                loop {
                    self.space();
                    items.push(self.value(depth + 1)?);
                    self.space();
                    if self.take("]") { return Ok(Json::Arr(items)); }
                    if !self.take(",") { return self.fail("expected ',' or ']'"); }
                }
            }
            Some(b'{') => {
                self.i += 1;
                let mut fields: Vec<(Vec<u8>, Json)> = vec![];
                let mut seen: BTreeMap<Vec<u8>, usize> = BTreeMap::new();
                self.space();
                if self.take("}") { return Ok(Json::Obj(fields)); }
                loop {
                    self.space();
                    if !self.take("\"") { return self.fail("expected a field name"); }
                    let key = self.text()?;
                    self.space();
                    if !self.take(":") { return self.fail("expected ':'"); }
                    self.space();
                    let v = self.value(depth + 1)?;
                    if let Some(&at) = seen.get(&key) {
                        if self.strict { return self.fail("duplicate JSON fields"); }
                        fields[at].1 = v;
                    } else {
                        seen.insert(key.clone(), fields.len());
                        fields.push((key, v));
                    }
                    self.space();
                    if self.take("}") { return Ok(Json::Obj(fields)); }
                    if !self.take(",") { return self.fail("expected ',' or '}'"); }
                }
            }
            Some(b'-' | b'0'..=b'9') => {
                if self.take("-Infinity") { return self.constant(f64::NEG_INFINITY); }
                self.number()
            }
            _ if self.take("true") => Ok(Json::Bool(true)),
            _ if self.take("false") => Ok(Json::Bool(false)),
            _ if self.take("null") => Ok(Json::Null),
            _ if self.take("NaN") => self.constant(f64::NAN),
            _ if self.take("Infinity") => self.constant(f64::INFINITY),
            _ => self.fail("expected a value"),
        }
    }
    fn digits(&mut self) -> usize {
        let from = self.i;
        while matches!(self.peek(), Some(b'0'..=b'9')) { self.i += 1; }
        self.i - from
    }
    fn number(&mut self) -> Res<Json> {
        let from = self.i;
        let negative = self.take("-");
        if !self.take("0") && self.digits() == 0 { return self.fail("expected digits"); }
        let integer_end = self.i;
        if self.take(".") && self.digits() == 0 { self.i = integer_end; return self.fail("expected fraction digits"); }
        let mark = self.i;
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) { self.i += 1; }
            if self.digits() == 0 { self.i = mark; return self.fail("expected exponent digits"); }
        }
        let text = core::str::from_utf8(&self.b[from..self.i]).unwrap();
        if self.i > integer_end { return Ok(Json::Float(text.parse().map_err(|_| "invalid number")?)); }
        if text.len() - negative as usize > MAX_INT_DIGITS { return self.fail("integer has too many digits"); }
        Ok(text.parse().map(Json::Int).unwrap_or_else(|_| Json::BigInt(text.into())))
    }
    fn unit(&mut self) -> Res<u32> {
        let h = self.b.get(self.i..self.i + 4).filter(|h| h.iter().all(u8::is_ascii_hexdigit));
        let Some(h) = h else { return self.fail("expected four hexadecimal digits") };
        self.i += 4;
        Ok(u32::from_str_radix(core::str::from_utf8(h).unwrap(), 16).unwrap())
    }
    /// After the opening quote.
    fn text(&mut self) -> Res<Vec<u8>> {
        let mut out = vec![];
        loop {
            let Some(c) = self.peek() else { return self.fail("unterminated string") };
            self.i += 1;
            match c {
                b'"' => return Ok(out),
                0..=0x1f => return self.fail("control character in string"),
                b'\\' => {
                    let Some(e) = self.peek() else { return self.fail("unterminated string") };
                    self.i += 1;
                    match e {
                        b'"' | b'\\' | b'/' => out.push(e),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'b' => out.push(8),
                        b'f' => out.push(12),
                        b'u' => {
                            let mut u = self.unit()?;
                            if (0xd800..0xdc00).contains(&u) && self.b[self.i..].starts_with(b"\\u") {
                                let back = self.i;
                                self.i += 2;
                                let low = self.unit()?;
                                if (0xdc00..0xe000).contains(&low) { u = 0x10000 + ((u - 0xd800) << 10) + (low - 0xdc00); }
                                else { self.i = back; }
                            }
                            match char::from_u32(u) {
                                Some(c) => out.extend(c.encode_utf8(&mut [0; 4]).bytes()),
                                None => out.extend([0xe0 | (u >> 12) as u8, 0x80 | (u >> 6 & 63) as u8, 0x80 | (u & 63) as u8]),
                            }
                        }
                        _ => return self.fail("invalid escape"),
                    }
                }
                c => out.push(c),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_are_spelled_like_python() {
        for (f, text) in [(0.0, "0.0"), (-0.0, "-0.0"), (1.0, "1.0"), (100.0, "100.0"), (1.5, "1.5"), (1e15, "1000000000000000.0"), (1e16, "1e+16"),
                          (1e-4, "0.0001"), (1e-5, "1e-05"), (-1.25e-7, "-1.25e-07"), (5e-324, "5e-324"), (1.7976931348623157e308, "1.7976931348623157e+308"),
                          (123456.789, "123456.789"), (f64::from_bits(0x3f9d_5480_0000_0000), "0.028642654418945312"), (f64::from_bits(0xbfc3_7120_0000_0000), "-0.15188980102539062")] {
            assert_eq!(Json::Float(f).dump(false).unwrap(), text);
        }
        assert!(Json::Float(f64::NAN).dump(false).is_err());
    }

    #[test]
    fn integers_strings_and_duplicates() {
        let same = |t: &str| assert_eq!(Json::parse(t).unwrap().dump(false).unwrap(), t);
        same("[170141183460469231731687303715884105728,-1,0]");
        same(r#"{"z":1,"a":["값","\u0001\"\\"]}"#);
        assert_eq!(Json::parse("-0").unwrap().dump(false).unwrap(), "0");
        assert_eq!(Json::parse(r#""\ud83d\ude00é""#).unwrap().dump(true).unwrap(), r#""\ud83d\ude00\u00e9""#);
        assert!(Json::parse(r#""\ud800""#).unwrap().dump(false).is_err());
        assert_eq!(Json::parse(r#"{"a":1,"a":2}"#).unwrap().dump(false).unwrap(), r#"{"a":2}"#);
        assert!(Json::parse_strict(r#"{"a":1,"a":2}"#).is_err());
        for bad in ["", "01", "1.", "[1,]", "\"\t\"", "nul", "1 2", "{\"a\"}", "\"\\x\""] { assert!(Json::parse(bad).is_err(), "{bad}"); }
        assert!(Json::parse(&"[".repeat(100_000)).is_err());
        assert_eq!(unhex("00fF").unwrap(), [0, 255]);
        assert!(unhex("0").is_err() && unhex("0g").is_err() && unhex("é").is_err());
    }
}
