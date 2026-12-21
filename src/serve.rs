//! Zero-dependency Pure-Rust Adaptive Inference Proxy & 3-Tier Reasoning Router.
//!
//! Fronts `llama-server` (`127.0.0.1:8099` -> `127.0.0.1:8199`), providing:
//! 1. Sub-millisecond streaming pass-through (`TCP_NODELAY`, 64 KB chunk flush).
//! 2. Zero-overhead 3-Tier Adaptive Reasoning Router:
//!    - `Direct` (casual / factual / summary / translation): `enable_thinking: false`,
//!      `reasoning_budget_tokens: 0` (zero CoT bloat, instant answer).
//!    - `Balanced` (short code / SQL / arithmetic / physics / logic): `enable_thinking: true`,
//!      `reasoning_budget_tokens: 224` (bounded by `max_tokens`) without altering user prompt text
//!      so output stays completely free of prompt-tag echoes and preserves 100% KV prefix hits.
//!    - `Deep` (proofs / calculus / system design / debugging / algorithms): `enable_thinking: true`,
//!      `reasoning_budget_tokens: 512` (bounded by `max_tokens`) with untouched user prompt.
//! 3. Qwen4 native sampling guards (`top_k: 20`, `top_p: 0.95`, `min_p: 0.02`,
//!    `repeat_penalty: 1.0`, task-aware `temperature`) applied only when omitted by API clients.

use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningTier {
    Direct,
    Balanced,
    Deep,
}

fn has_math_equation_pattern(lower: &str) -> bool {
    // Strip URLs and Unix paths so query params (`?a=1`) or paths (`/a/b/1`) don't trigger thinking.
    let bytes = lower.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if (b == b'=' || b == b'+' || b == b'*' || b == b'^')
            && idx > 0
            && idx + 1 < bytes.len()
        {
            let prev = bytes[idx - 1];
            let next = bytes[idx + 1];
            if (prev.is_ascii_alphanumeric() || prev == b' ')
                && (next.is_ascii_alphanumeric() || next == b' ')
                && lower[..idx].bytes().any(|c| c.is_ascii_digit())
                && !lower[..idx].ends_with("c+")
                && !lower.contains("http://")
                && !lower.contains("https://")
            {
                return true;
            }
        }
    }
    false
}

pub fn classify_prompt_tier(lower: &str) -> ReasoningTier {
    const DEEP_SIGNALS: &[&str] = &[
        "```",
        "implement",
        "refactor",
        "debug",
        "fix bug",
        "perbaiki kode",
        "review kode",
        "audit",
        "race condition",
        "deadlock",
        "concurrency",
        "async fn",
        "async ",
        "lifetime",
        "algoritm",
        "algorithm",
        "kompleksitas",
        "complexity",
        "time complexity",
        "space complexity",
        "o(n",
        "o(log",
        "optimasi",
        "optimize",
        "dynamic programming",
        "rekursi",
        "recursion",
        "backtracking",
        "dijkstra",
        "topological",
        "buktikan",
        "prove",
        "teorema",
        "integral",
        "turunan",
        "derivative",
        "diferensial",
        "differential",
        "sistem persamaan",
        "persamaan kuadrat",
        "linear algebra",
        "eigen",
        "determinant",
        "determinan",
        "matriks",
        "matrix",
        "combinatorics",
        "silogisme",
        "syllogism",
        "bandingkan secara mendalam",
        "analisis mendalam",
        "step by step",
        "langkah demi langkah",
        "arsitektur",
        "architecture",
    ];
    if DEEP_SIGNALS.iter().any(|k| lower.contains(k)) {
        return ReasoningTier::Deep;
    }

    const BALANCED_SIGNALS: &[&str] = &[
        "fn ",
        "impl ",
        "def ",
        "class ",
        "struct ",
        "pub fn",
        "select ",
        "dense_rank",
        "group by",
        "join ",
        "query sql",
        "regex",
        "buatkan kode",
        "tulis fungsi",
        "write a function",
        "write code",
        "persamaan",
        "hitung",
        "berapa",
        "solve",
        "calculate",
        "logika",
        "logic",
        "energi kinetik",
        "kecepatan",
        "probabilitas",
        "probability",
        "peluang",
        "kombinasi",
        "permutasi",
        "aritmatika",
        "geometri",
        "deret",
        "lebih berat",
        "lebih tinggi",
        "lebih cepat",
    ];
    if BALANCED_SIGNALS.iter().any(|k| lower.contains(k)) || has_math_equation_pattern(lower) {
        return ReasoningTier::Balanced;
    }

    // Long prompts only escalate if they actually contain analytical or coding cues.
    if lower.len() > 420
        && (lower.contains("kode")
            || lower.contains("code")
            || lower.contains("mengapa")
            || lower.contains("why ")
            || lower.contains("analisis"))
    {
        return ReasoningTier::Balanced;
    }

    ReasoningTier::Direct
}

fn is_deterministic_code_or_math(lower: &str) -> bool {
    const DETERMINISTIC_CUES: &[&str] = &[
        "```", "fn ", "impl ", "def ", "class ", "struct ", "select ", "sql",
        "rust", "python", "code", "kode", "fungsi", "function", "algoritm",
        "algorithm", "hitung", "berapa", "solve", "calculate", "prove", "buktikan",
        "integral", "turunan", "matriks", "matrix", "persamaan", "probabilitas",
        "probability", "o(log", "o(n", "silogisme", "syllogism",
    ];
    DETERMINISTIC_CUES.iter().any(|k| lower.contains(k)) || has_math_equation_pattern(lower)
}

fn find_last_user_content_range(json: &str) -> Option<(usize, usize)> {
    let role_pos = json
        .rfind("\"role\":\"user\"")
        .or_else(|| json.rfind("\"role\": \"user\""))?;
    let obj_start = json[..role_pos].rfind('{').unwrap_or(role_pos);
    let tail = &json[obj_start..];
    let ckey = tail.find("\"content\"")?;
    let after_key = &tail[ckey + "\"content\"".len()..];
    let colon = after_key.find(':')?;
    let after_colon = after_key[colon + 1..].trim_start();
    if !after_colon.starts_with('"') {
        return None;
    }
    let trim_offset = after_key[colon + 1..].len() - after_colon.len();
    let content_start = obj_start
        + ckey
        + "\"content\"".len()
        + colon
        + 1
        + trim_offset
        + 1;
    let bytes = json.as_bytes();
    let mut idx = content_start;
    let mut escaped = false;
    while idx < bytes.len() {
        let b = bytes[idx];
        if escaped {
            escaped = false;
        } else if b == b'\\' {
            escaped = true;
        } else if b == b'"' {
            return Some((content_start, idx));
        }
        idx += 1;
    }
    None
}

fn find_json_last_user_content(json: &str) -> String {
    if let Some((s, e)) = find_last_user_content_range(json) {
        let end = e.min(s + 1200);
        return json[s..end].to_lowercase();
    }
    json[..json.len().min(600)].to_lowercase()
}

fn parse_json_usize_field(json: &str, key: &str) -> Option<usize> {
    let needle = format!("\"{key}\"");
    let pos = json.find(&needle)?;
    let after = json[pos + needle.len()..].trim_start();
    let after_colon = after.strip_prefix(':')?.trim_start();
    let digits: String = after_colon
        .bytes()
        .take_while(|b| b.is_ascii_digit())
        .map(|b| b as char)
        .collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse::<usize>().ok()
    }
}

/// Enhances `/v1/chat/completions` JSON bodies with KV-preserving 3-Tier Adaptive
/// reasoning routing, per-request `reasoning_budget_tokens` bounded by `max_tokens`,
/// `cache_prompt: true`, and Qwen4-tuned sampler guards.
pub fn enhance_chat_request(body: &[u8]) -> Vec<u8> {
    let Ok(text) = std::str::from_utf8(body) else {
        return body.to_vec();
    };
    let trimmed = text.trim();
    if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return body.to_vec();
    }

    let mut out = trimmed.to_string();
    let has_kwargs = out.contains("\"chat_template_kwargs\"");
    let has_enable_thinking = out.contains("\"enable_thinking\"");
    let has_budget = out.contains("\"reasoning_budget_tokens\"");
    let user_lower = find_json_last_user_content(&out);
    let tier = classify_prompt_tier(&user_lower);

    let explicit_think = if has_kwargs || has_enable_thinking {
        Some(out.contains("\"enable_thinking\":true") || out.contains("\"enable_thinking\": true"))
    } else {
        None
    };

    let effective_tier = match explicit_think {
        Some(false) => ReasoningTier::Direct,
        Some(true) => {
            if tier == ReasoningTier::Direct {
                ReasoningTier::Deep
            } else {
                tier
            }
        }
        None => tier,
    };

    let mut extra_fields = String::new();
    if !has_kwargs && !has_enable_thinking {
        match effective_tier {
            ReasoningTier::Direct => {
                extra_fields.push_str(",\"chat_template_kwargs\":{\"enable_thinking\":false}");
            }
            ReasoningTier::Balanced | ReasoningTier::Deep => {
                extra_fields.push_str(",\"chat_template_kwargs\":{\"enable_thinking\":true}");
            }
        }
    }
    if !has_budget {
        let max_tok_opt = parse_json_usize_field(&out, "max_tokens")
            .or_else(|| parse_json_usize_field(&out, "max_completion_tokens"));
        let raw_budget = match effective_tier {
            ReasoningTier::Direct => 0,
            ReasoningTier::Balanced => 256,
            ReasoningTier::Deep => 640,
        };
        let budget = match (effective_tier, max_tok_opt) {
            (ReasoningTier::Direct, _) => 0,
            (ReasoningTier::Balanced, Some(mt)) if mt < 128 => 0,
            (ReasoningTier::Deep, Some(mt)) if mt < 160 => 0,
            (ReasoningTier::Balanced, Some(mt)) => raw_budget.min((mt * 40) / 100),
            (ReasoningTier::Deep, Some(mt)) if mt <= 640 => raw_budget.min((mt * 30) / 100),
            (ReasoningTier::Deep, Some(mt)) => raw_budget.min((mt * 45) / 100),
            (_, None) => raw_budget,
        };
        extra_fields.push_str(&format!(",\"reasoning_budget_tokens\":{budget}"));
    }
    if !out.contains("\"cache_prompt\"") {
        extra_fields.push_str(",\"cache_prompt\":true");
    }
    if !out.contains("\"temperature\"") {
        let temp = match effective_tier {
            ReasoningTier::Direct => "0.3",
            ReasoningTier::Balanced | ReasoningTier::Deep => {
                if is_deterministic_code_or_math(&user_lower) {
                    "0.35"
                } else {
                    "0.55"
                }
            }
        };
        extra_fields.push_str(&format!(",\"temperature\":{temp}"));
    }
    if !out.contains("\"top_k\"") {
        extra_fields.push_str(",\"top_k\":40");
    }
    if !out.contains("\"top_p\"") {
        extra_fields.push_str(",\"top_p\":0.95");
    }
    if !out.contains("\"min_p\"") {
        extra_fields.push_str(",\"min_p\":0.02");
    }
    if !out.contains("\"repeat_penalty\"") {
        extra_fields.push_str(",\"repeat_penalty\":1.0");
    }

    if !extra_fields.is_empty()
        && let Some(last_brace) = out.rfind('}')
    {
        out.insert_str(last_brace, &extra_fields);
    }

    out.into_bytes()
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4)
}

fn parse_content_length(header_str: &str) -> usize {
    for line in header_str.lines() {
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
            && let Ok(n) = v.trim().parse::<usize>()
        {
            return n;
        }
    }
    0
}

fn handle_client(mut client: TcpStream, upstream_addr: &str) -> io::Result<()> {
    let _ = client.set_nodelay(true);

    let mut req_buf = Vec::with_capacity(8192);
    let mut tmp = [0u8; 8192];
    let hdr_end = loop {
        let n = client.read(&mut tmp)?;
        if n == 0 {
            return Ok(());
        }
        req_buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = find_header_end(&req_buf) {
            break pos;
        }
        if req_buf.len() > 512 * 1024 {
            return Ok(());
        }
    };

    let header_str = String::from_utf8_lossy(&req_buf[..hdr_end]).into_owned();
    let content_len = parse_content_length(&header_str);
    while req_buf.len() < hdr_end + content_len {
        let n = client.read(&mut tmp)?;
        if n == 0 {
            break;
        }
        req_buf.extend_from_slice(&tmp[..n]);
    }

    let first_line = header_str.lines().next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("/");

    let body = &req_buf[hdr_end..req_buf.len().min(hdr_end + content_len)];
    let final_body =
        if method.eq_ignore_ascii_case("POST") && path.starts_with("/v1/chat/completions") {
            enhance_chat_request(body)
        } else {
            body.to_vec()
        };

    let mut rebuilt_headers = String::with_capacity(header_str.len() + 64);
    for (idx, line) in header_str.split("\r\n").enumerate() {
        if line.is_empty() {
            continue;
        }
        if idx == 0 {
            rebuilt_headers.push_str(line);
            rebuilt_headers.push_str("\r\n");
            continue;
        }
        if let Some((k, _)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            if kl == "host" || kl == "content-length" || kl == "connection" {
                continue;
            }
        }
        rebuilt_headers.push_str(line);
        rebuilt_headers.push_str("\r\n");
    }
    rebuilt_headers.push_str(&format!("Host: {upstream_addr}\r\n"));
    rebuilt_headers.push_str("Connection: close\r\n");
    if !final_body.is_empty() || method.eq_ignore_ascii_case("POST") {
        rebuilt_headers.push_str(&format!("Content-Length: {}\r\n", final_body.len()));
    }
    rebuilt_headers.push_str("\r\n");

    let mut upstream = TcpStream::connect(upstream_addr)?;
    let _ = upstream.set_nodelay(true);
    upstream.write_all(rebuilt_headers.as_bytes())?;
    if !final_body.is_empty() {
        upstream.write_all(&final_body)?;
    }
    upstream.flush()?;

    let mut out_buf = [0u8; 65536];
    loop {
        let n = upstream.read(&mut out_buf)?;
        if n == 0 {
            break;
        }
        client.write_all(&out_buf[..n])?;
        client.flush()?;
    }

    Ok(())
}

/// Runs the blocking Rust Adaptive Inference Proxy on `listen_addr` forwarding to `upstream_addr`.
pub fn run_adaptive_proxy(listen_addr: &str, upstream_addr: &str) -> io::Result<()> {
    let listener = TcpListener::bind(listen_addr)?;
    let upstream = upstream_addr.to_string();
    for stream in listener.incoming() {
        match stream {
            Ok(client) => {
                let up = upstream.clone();
                thread::spawn(move || {
                    let _ = handle_client(client, &up);
                });
            }
            Err(_) => continue,
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_proxy_routes_casual_vs_complex_and_preserves_explicit() {
        let casual = br#"{"messages":[{"role":"user","content":"Halo! Jelaskan singkat dalam 1 kalimat apa itu bahasa pemrograman Rust."}]}"#;
        let out_casual = String::from_utf8(enhance_chat_request(casual)).unwrap();
        assert!(out_casual.contains("\"enable_thinking\":false"));
        assert!(out_casual.contains("\"reasoning_budget_tokens\":0"));
        assert!(out_casual.contains("\"temperature\":0.3"));
        assert!(out_casual.contains("\"repeat_penalty\":1.0"));
        assert!(out_casual.contains("\"top_k\":40"));

        let balanced = br#"{"messages":[{"role":"user","content":"Hitung 3b + 2p = 54000"}]}"#;
        let out_bal = String::from_utf8(enhance_chat_request(balanced)).unwrap();
        assert!(out_bal.contains("\"enable_thinking\":true"));
        assert!(out_bal.contains("\"reasoning_budget_tokens\":256"));
        assert!(out_bal.contains("\"temperature\":0.35"));
        assert!(out_bal.contains("\"Hitung 3b + 2p = 54000\""));

        let deep = br#"{"messages":[{"role":"user","content":"Implement binary search in Rust and prove O(log n)"}]}"#;
        let out_deep = String::from_utf8(enhance_chat_request(deep)).unwrap();
        assert!(out_deep.contains("\"enable_thinking\":true"));
        assert!(out_deep.contains("\"reasoning_budget_tokens\":640"));
        assert!(out_deep.contains("\"temperature\":0.35"));
        assert!(out_deep.contains("\"repeat_penalty\":1.0"));

        // Deep tier budget scales cleanly below max_tokens so final answer never starves
        let deep_bounded = br#"{"messages":[{"role":"user","content":"Implement binary search in Rust and prove O(log n)"}],"max_tokens":512}"#;
        let out_deep_bounded = String::from_utf8(enhance_chat_request(deep_bounded)).unwrap();
        assert!(out_deep_bounded.contains("\"reasoning_budget_tokens\":153"));

        // Open-ended deep comparison uses higher exploration temperature
        let deep_open = br#"{"messages":[{"role":"user","content":"Bandingkan secara mendalam arsitektur mikroservis dan monolit."}]}"#;
        let out_open = String::from_utf8(enhance_chat_request(deep_open)).unwrap();
        assert!(out_open.contains("\"temperature\":0.55"));

        // Long summary or URL shouldn't falsely trigger thinking
        let long_casual = br#"{"messages":[{"role":"user","content":"Ringkas berita ini menjadi dua kalimat sederhana tentang kunjungan ke https://example.com/page?id=123&ref=456 pada tanggal 2026-12-18 yang membahas cuaca cerah dan panen padi di daerah pedesaan sepanjang tahun ini."}]}"#;
        let out_long = String::from_utf8(enhance_chat_request(long_casual)).unwrap();
        assert!(out_long.contains("\"enable_thinking\":false"));

        let explicit = br#"{"messages":[{"role":"user","content":"Solve 2x+3=7"}],"chat_template_kwargs":{"enable_thinking":false},"reasoning_budget_tokens":0}"#;
        let out_explicit = String::from_utf8(enhance_chat_request(explicit)).unwrap();
        assert!(out_explicit.contains("\"enable_thinking\":false"));
        assert!(!out_explicit.contains("\"enable_thinking\":true"));

        // Verify multi-turn KV prefix preservation when transitioning from casual to balanced/deep
        let multiturn = br#"{"messages":[{"role":"user","content":"Halo"},{"role":"assistant","content":"Hai!"},{"role":"user","content":"Hitung 3b + 2p = 54000"}]}"#;
        let out_multi = String::from_utf8(enhance_chat_request(multiturn)).unwrap();
        assert!(out_multi.starts_with(r#"{"messages":[{"role":"user","content":"Halo"},{"role":"assistant","content":"Hai!"},"#));
        assert!(out_multi.contains("\"cache_prompt\":true"));
    }
}
