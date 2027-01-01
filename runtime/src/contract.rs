//! Function contracts, rebuilt from the stored tensors exactly as vectorpro.contracts does.
//! A file whose saved contracts differ from its implementation is rejected.
use crate::host::signature;
use crate::json::{obj, s, Json};
use crate::machine::{Body, Registry};
use crate::operations::OPERATIONS;
use crate::Res;
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashMap};

const XOR: &str = "[[0],[1],[1],[0]]";
const SUB: &str = "[[0,0],[1,0],[1,1],[0,0],[1,1],[0,0],[0,1],[1,1]]";
const SUB_SCHEMA: &str = r#"{"arity":2,"direction":"lsb_first","emit_final_state":true,"initial_state":[0],"kind":"scan"}"#;

fn sha(text: &str) -> String { crate::json::hex(&Sha256::digest(text.as_bytes())) }
fn strings(v: &[impl AsRef<str>]) -> Json { Json::Arr(v.iter().map(|x| s(x.as_ref())).collect()) }

pub struct Builder<'a> { r: &'a Registry, closures: HashMap<usize, String> }

impl<'a> Builder<'a> {
    pub fn new(r: &'a Registry) -> Self { Builder { r, closures: HashMap::new() } }

    fn field(&self, id: usize, key: &str) -> Res<String> {
        self.r.caps[id].provenance.get(key).map_or(Ok(String::new()), |v| v.dump(true))
    }
    fn is_cell(&self, id: usize, signature: &str, table: &str) -> Res<bool> {
        Ok(matches!(self.r.caps[id].body, Body::Unit(_)) && self.field(id, "signature")? == signature && self.field(id, "table")? == table)
    }
    fn input_types(&self, id: usize) -> Res<Vec<String>> {
        let c = &self.r.caps[id];
        Ok(match (&c.body, c.provenance.get("input_types")) {
            (Body::Host(op), _) => signature(op).unwrap().1.iter().map(|x| x.to_string()).collect(),
            (_, Some(t)) => t.strs()?.into_iter().map(Into::into).collect(),
            _ => vec!["value".into(); c.arity],
        })
    }
    fn output_type(&self, id: usize) -> Res<String> {
        let c = &self.r.caps[id];
        Ok(match (&c.body, c.provenance.get("output_type")) {
            (Body::Host(op), _) => signature(op).unwrap().2.into(),
            (_, Some(t)) => t.str()?.into(),
            _ => if c.effects { "unknown" } else { "value" }.into(),
        })
    }
    /// Canonical text of a function with its whole dependency tree.
    fn closure(&mut self, id: usize) -> Res<String> {
        if let Some(c) = self.closures.get(&id) { return Ok(c.clone()); }
        let mut callees = self.r.callees(id);
        callees.sort_by(|a, b| self.r.caps[*a].name.cmp(&self.r.caps[*b].name));
        let parts = callees.into_iter().map(|c| self.closure(c)).collect::<Res<Vec<_>>>()?;
        let c = &self.r.caps[id];
        let text = format!(r#"{{"address":{},"arity":{},"dependencies":[{}],"name":{},"output_width":{},"provenance":{}}}"#,
            self.address(id).dump(true)?, c.arity, parts.join(","), s(&c.name[..]).dump(true)?, s(&c.output_width[..]).dump(true)?, c.provenance.dump(true)?);
        if text.len() > 1 << 28 { return Err("function dependencies are too large".into()); }
        self.closures.insert(id, text.clone());
        Ok(text)
    }
    fn address(&self, id: usize) -> Json { Json::Arr(self.r.caps[id].key.iter().map(|k| Json::Float(*k as f64)).collect()) }
    fn operations(&self, id: usize, found: &mut BTreeSet<&'static str>, seen: &mut BTreeSet<usize>) {
        if !seen.insert(id) { return; }
        if let Body::Host(op) = self.r.caps[id].body { found.insert(op); }
        for c in self.r.callees(id) { self.operations(c, found, seen); }
    }

    fn document(&self, id: usize) -> Res<String> {
        let c = &self.r.caps[id];
        let text = |op: &str| OPERATIONS.iter().find(|r| r.0 == op).unwrap().3;
        let p = match &c.body {
            Body::Host(op) => return Ok(text(op).split(". ").next().unwrap().to_string() + "."),
            Body::Unit(_) if self.is_cell(id, "[2,0,1]", XOR)? => return Ok("Bitwise exclusive OR (XOR) of two integers; bits differ.".into()),
            Body::Unit(_) if self.is_cell(id, "[2,1,1]", SUB)? => return Ok("Subtract the second number from the first number; integer difference with borrow.".into()),
            Body::Unit(_) => return Ok(c.description.clone()),
            Body::Program(p) => p,
        };
        let mut registers: Vec<String> = p.init.iter().map(|i| format!("constant {i}")).collect();
        let types = self.input_types(id)?;
        for (i, r) in p.inputs.iter().enumerate() { registers[*r] = format!("input {}", types.get(i).ok_or("invalid input types")?); }
        let (mut details, mut mutations) = (vec![], vec![]);
        for step in &p.steps {
            let Some(callee) = step.call else { continue };
            let args: Vec<String> = step.args[..self.r.caps[callee].arity].iter().map(|r| registers[r.unwrap_or(0)].clone()).collect();
            let expr = match &self.r.caps[callee].body {
                Body::Host("buffer.get") => format!("byte from {}", args[0]),
                Body::Host("buffer.set") => {
                    mutations.push(if args[2] == "input value" { "Fill all bytes of a file with the same supplied value.".into() }
                                   else { format!("Transform every byte of a file using {}.", args[2]) });
                    format!("write {} into {} at an index", args[2], args[0])
                }
                Body::Host("file.read") => format!("file bytes read from {}", args[0]),
                Body::Host("file.write") => format!("save {} to {}", args[1], args[0]),
                Body::Host(op) => text(op).to_string(),
                Body::Unit(_) if self.is_cell(callee, "[2,0,1]", XOR)? => format!("bitwise exclusive OR (XOR) of {}", args.join(" and ")),
                Body::Unit(_) => format!("{} Applied to {}", self.document(callee)?, args.join(" and ")),
                Body::Program(_) => { let d = self.document(callee)?; mutations.push(d.clone()); d }
            };
            if expr.len() > 1 << 20 { return Err("function description is too large".into()); }
            if let Some(d) = step.dest { registers[d] = expr.clone(); }
            details.push(expr);
        }
        let prov = |k: &str| c.provenance.get(k);
        let control = prov("control").and_then(|v| v.str().ok());
        let mut parts: Vec<String> = vec![];
        match control {
            Some("list-iteration") => parts.push("Iterate over list items using acquired argument routing and calls.".into()),
            Some("list-selection") => parts.push("Conditionally execute acquired calls for selected list items.".into()),
            Some("list-reduction") => parts.push("Accumulate list results using acquired arithmetic and routing.".into()),
            _ if p.steps.iter().enumerate().any(|(i, x)| x.yes <= i || x.no <= i) => parts.push("Repeat indexed operations over the bytes in a file buffer.".into()),
            _ if p.steps.iter().any(|x| !x.rules.is_empty()) => parts.push("Conditionally execute when a stored AND/OR/NOT rule holds; otherwise skip.".into()),
            _ if p.steps.iter().any(|x| x.test.is_some()) => parts.push(if prov("branch_description_version").is_some_and(|v| v.num() == Ok(2.0)) {
                "Execute acquired calls according to stored conditional routing." } else {
                "Conditionally execute when a flag is nonzero; otherwise skip." }.into()),
            _ => {}
        }
        if prov("input_types").is_some() && types.iter().filter(|t| *t == "path").count() > 1 { parts.push("Apply operations to two separate files.".into()); }
        let prefix = parts.len();
        for d in if mutations.is_empty() { details } else { mutations } { if !parts[prefix..].contains(&d) { parts.push(d); } }
        Ok(parts.join(" "))
    }

    pub fn build(&mut self, id: usize) -> Res<Json> {
        let c = &self.r.caps[id];
        self.build_inner(id).map_err(|e| format!("contract of {:?}: {e}", c.name))
    }

    fn build_inner(&mut self, id: usize) -> Res<Json> {
        let c = &self.r.caps[id];
        let kinds = self.input_types(id)?;
        if kinds.len() != c.arity || kinds.iter().any(|k| !["value", "path", "buffer"].contains(&k.as_str())) { return Err("invalid input type contract".into()); }
        let subtraction = self.is_cell(id, "[2,1,1]", SUB)? && self.field(id, "schema")? == SUB_SCHEMA;
        let roles: Vec<&str> = if subtraction {
            vec!["minuend: number to subtract FROM (left operand)", "subtrahend: number to subtract (right operand)"]
        } else {
            kinds.iter().map(|k| match k.as_str() { "path" => "relative file path", "buffer" => "hexadecimal buffer bytes", _ => "numeric parameter" }).collect()
        };
        let (mut found, output) = (BTreeSet::new(), obj([("type", s(self.output_type(id)?)), ("width", s(&c.output_width[..]))]));
        self.operations(id, &mut found, &mut BTreeSet::new());
        let operations: Vec<&str> = found.into_iter().collect();
        let mut parameters: Vec<Vec<(&str, Json)>> = kinds.iter().zip(&roles).enumerate().map(|(i, (kind, role))| {
            let schema = match kind.as_str() {
                "value" => obj([("type", s("integer")), ("minimum", Json::Int(0))]),
                "buffer" => obj([("type", s("string")), ("pattern", s("^(?:[0-9a-fA-F]{2})*$"))]),
                _ => obj([("type", s("string"))]),
            };
            vec![("name", s(format!("x{i}"))), ("type", s(&kind[..])), ("role", s(*role)), ("schema", schema)]
        }).collect();
        let draft = c.provenance.get("contract_draft");
        if let Some(d) = draft {
            for (p, declared) in parameters.iter_mut().zip(check_draft(d, &c.name, &kinds, &output, &operations)?) {
                p[0].1 = declared.req("name")?.clone();
                p[2].1 = declared.req("role")?.clone();
                p.push(("role_source", s("draft declaration, not independent proof")));
            }
        }
        let digest = sha(&self.closure(id)?);
        let c = &self.r.caps[id];
        let mut contract = obj([
            ("version", Json::Int(1)), ("name", s(&c.name[..])), ("description", s(self.document(id)?)),
            ("input_types", strings(&kinds)), ("argument_roles", strings(&roles)),
            ("output_width", s(&c.output_width[..])), ("has_effects", Json::Bool(c.effects)),
            ("parameters", Json::Arr(parameters.into_iter().map(|p| Json::Obj(p.into_iter().map(|(k, v)| (k.as_bytes().to_vec(), v)).collect())).collect())),
            ("output", output), ("width", obj([("minimum", Json::Int(1)), ("maximum", Json::Int(64))])),
            ("execution", obj([("address", self.address(id)), ("requires_host", Json::Bool(c.effects)), ("operations", strings(&operations)), ("digest", s(digest))])),
            ("verification", obj([("source", s("stored training/validation records; not independent intent proof")), ("history", c.history.clone()), ("audit", c.audit.clone())])),
        ]);
        let Json::Obj(f) = &mut contract else { unreachable!() };
        if draft.is_some() { f.push((b"interface_origin".to_vec(), s("validated draft shape/effect bounds; descriptive roles are supplied"))); }
        let id = s(format!("vp1:{}", sha(&Json::Obj(f.clone()).dump(true)?)));
        f.push((b"id".to_vec(), id));
        Ok(contract)
    }
}

fn identifier(v: &Json) -> Res<&str> {
    let t = v.str()?;
    let ok = (1..=64).contains(&t.len()) && t.as_bytes()[0].is_ascii_alphabetic() && t.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
    if ok { Ok(t) } else { Err("names must be identifiers".into()) }
}

fn exact(v: &Json, fields: &[&str]) -> Res<()> {
    v.only(fields)?;
    fields.iter().try_for_each(|f| v.req(f).map(|_| ()))
}

fn bounded(v: &Json, max: usize) -> Res<()> {
    if (1..=max).contains(&v.str()?.chars().count()) { Ok(()) } else { Err("draft text has an invalid length".into()) }
}

/// Same acceptance as validate_draft plus agreement with the acquired implementation.
fn check_draft<'j>(d: &'j Json, name: &str, kinds: &[String], output: &Json, used: &[&str]) -> Res<&'j [Json]> {
    exact(d, &["version", "name", "description", "parameters", "output", "allowed_operations"])?;
    bounded(d.req("description")?, 2000)?;
    let parameters = d.req("parameters")?.arr()?;
    let mut names = BTreeSet::new();
    for p in parameters {
        exact(p, &["name", "type", "role"])?;
        let n = identifier(p.req("name")?)?;
        if ["width", "version", "contract_id"].contains(&n) || !names.insert(n) { return Err("parameter names must be unique and not reserved".into()); }
        bounded(p.req("role")?, 500)?;
    }
    let allowed = d.req("allowed_operations")?.strs()?;
    let distinct: BTreeSet<&str> = allowed.iter().copied().collect();
    let types = parameters.iter().map(|p| p.req("type")?.str()).collect::<Res<Vec<_>>>()?;
    exact(d.req("output")?, &["type", "width"])?;
    if d.req("version")? != &Json::Int(1) || !(1..=3).contains(&parameters.len()) || distinct.len() != allowed.len()
        || allowed.iter().any(|o| signature(o).is_none()) || identifier(d.req("name")?)? != name || types != kinds
        || d.req("output")?.dump(true)? != output.dump(true)? || used.iter().any(|o| !distinct.contains(o)) {
        return Err("stored draft does not match the acquired implementation".into());
    }
    Ok(parameters)
}
