//! Bounded HTTP(S) requests. Error statuses keep their bodies, redirects follow urllib's rules.
use crate::ops::MAX_BYTES as MAX_BUFFER;
use crate::json::{hex, obj, s, unhex, Json};
use crate::process::timeout;
use crate::Res;
use std::io::Read;
use std::time::{Duration, Instant};
use ureq::http::{Method, Request};
use url::Url;

const MAX_BODY: usize = MAX_BUFFER / 2;
const MAX_REDIRECTS: usize = 10;

pub fn decode(data: &[u8]) -> Res<(i128, Vec<u8>)> {
    let r = Json::parse_bytes(data)?;
    r.only(&["status", "body"]).map_err(|_| "invalid HTTP result")?;
    let status = r.req("status")?.int()?;
    if !(100..600).contains(&status) { return Err("invalid HTTP result".into()); }
    Ok((status, unhex(r.req("body")?.str()?)?))
}

pub fn encode(status: i128, body: &[u8]) -> Res<Vec<u8>> {
    Ok(obj([("body", s(hex(body))), ("status", Json::Int(status))]).dump(true)?.into_bytes())
}

fn address(text: &str) -> Res<Url> {
    let bad = || "HTTP requires an http/https URL".to_string();
    if text.bytes().any(|b| b <= b' ' || b >= 0x7f) { return Err(bad()); }
    let url = Url::parse(text).map_err(|_| bad())?;
    if !matches!(url.scheme(), "http" | "https") || url.host_str().is_none_or(str::is_empty) || !text.contains("://") { return Err(bad()); }
    if !url.username().is_empty() || url.password().is_some() { return Err("put credentials in headers, not in the URL".into()); }
    Ok(url)
}

pub fn run(data: &[u8]) -> Res<Vec<u8>> {
    let spec = Json::parse_bytes(data)?;
    spec.only(&["url", "method", "headers", "body", "timeout"]).map_err(|e| format!("HTTP request: {e}"))?;
    let mut url = address(spec.req("url")?.str()?)?;
    let deadline = Instant::now() + Duration::from_secs_f64(timeout(&spec)?);
    let mut method = spec.get("method").map_or(Ok("GET"), Json::str)?;
    if !["GET", "POST", "PUT", "DELETE", "HEAD", "PATCH"].contains(&method) { return Err("unsupported HTTP method".into()); }
    let mut headers = vec![];
    for (k, v) in spec.get("headers").map_or(Ok(&[][..]), Json::fields)? {
        let (k, v) = (crate::json::utf8(k)?, v.str()?);
        if k.is_empty() || k.contains(['\r', '\n', '\0']) || v.contains(['\r', '\n', '\0']) { return Err("invalid HTTP headers".into()); }
        headers.push((k.to_string(), v.to_string()));
    }
    let mut body = match spec.get("body") { None | Some(Json::Null) => None, Some(b) => Some(unhex(b.str()?)?) };
    let has = |h: &[(String, String)], n: &str| h.iter().any(|(k, _)| k.eq_ignore_ascii_case(n));
    if body.is_some() && !has(&headers, "content-type") {
        headers.push(("Content-Type".into(), "application/x-www-form-urlencoded".into()));
    }
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .http_status_as_error(false).max_redirects(0).max_redirects_will_error(false)
        .user_agent(concat!("tensorpro/", env!("CARGO_PKG_VERSION"))).accept("").accept_encoding("identity")
        .tls_config(ureq::tls::TlsConfig::builder().root_certs(ureq::tls::RootCerts::PlatformVerifier).build())
        .build().into();
    for hop in 0.. {
        let left = deadline.checked_duration_since(Instant::now()).filter(|d| !d.is_zero()).ok_or("HTTP timeout")?;
        let mut request = Request::builder().method(Method::from_bytes(method.as_bytes()).unwrap()).uri(url.as_str());
        for (k, v) in &headers { request = request.header(k, v); }
        let fail = |e: ureq::Error| format!("HTTP request failed: {e}");
        let mut response = match &body {
            Some(b) => {
                let r = request.body(&b[..]).map_err(|e| e.to_string())?;
                let r = agent.configure_request(r).timeout_global(Some(left)).allow_non_standard_methods(true).build();
                agent.run(r).map_err(fail)?
            }
            None => {
                let r = request.body(()).map_err(|e| e.to_string())?;
                agent.run(agent.configure_request(r).timeout_global(Some(left)).build()).map_err(fail)?
            }
        };
        let status = response.status().as_u16();
        let next = response.headers().get("location").and_then(|l| l.to_str().ok()).and_then(|l| url.join(l).ok())
            .filter(|u| matches!(u.scheme(), "http" | "https") && u.username().is_empty());
        let follows = matches!((status, method), (301 | 302 | 303 | 307 | 308, "GET" | "HEAD") | (301..=303, "POST"));
        if let (true, Some(mut next)) = (follows && hop < MAX_REDIRECTS, next) {
            if next.fragment().is_none() { next.set_fragment(url.fragment()); }
            let same = next.origin() == url.origin();
            headers.retain(|(k, _)| {
                let k = k.to_ascii_lowercase();
                // Unlike urllib, credentials are not forwarded to another origin.
                !["content-length", "content-type"].contains(&k.as_str()) && (same || !["authorization", "cookie", "proxy-authorization"].contains(&k.as_str()))
            });
            if method != "HEAD" { method = "GET"; }
            body = None;
            url = next;
            continue;
        }
        let mut content = vec![];
        response.body_mut().as_reader().take(MAX_BODY as u64 + 1).read_to_end(&mut content).map_err(|e| format!("HTTP response: {e}"))?;
        if content.len() > MAX_BODY { return Err("HTTP response exceeds byte limit".into()); }
        return encode(status as i128, &content);
    }
    unreachable!()
}
