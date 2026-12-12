use chrono::{DateTime, Days, Duration, FixedOffset, NaiveDate, TimeZone, Utc};
use clap::{Parser, Subcommand};
use rayon::prelude::*;
use regex::Regex;
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, BufRead, BufReader};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::Instant;

const HKT_OFFSET: i32 = 8 * 3600;
const SEARCH_PREVIEW_MAX_CHARS: usize = 100;

fn hkt() -> FixedOffset {
    FixedOffset::east_opt(HKT_OFFSET).unwrap()
}

// --- Data structures ---

#[derive(Deserialize)]
struct HistoryEntry {
    timestamp: Option<serde_json::Value>,
    #[serde(rename = "sessionId")]
    session_id: Option<String>,
    prompt: Option<String>,
    display: Option<String>,
}

#[derive(Deserialize)]
struct TranscriptEntry {
    #[serde(rename = "type")]
    entry_type: Option<String>,
    timestamp: Option<String>,
    #[serde(rename = "sessionId")]
    session_id: Option<String>,
    message: Option<TranscriptMessage>,
}

#[derive(Deserialize)]
struct TranscriptMessage {
    content: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct OpenCodeSession {
    id: Option<String>,
    time: Option<OpenCodeTime>,
}

#[derive(Deserialize)]
struct OpenCodeTime {
    created: Option<i64>,
    updated: Option<i64>,
}

#[derive(Deserialize)]
struct OpenCodeMessage {
    role: Option<String>,
    time: Option<OpenCodeTime>,
    id: Option<String>,
}

#[derive(Deserialize)]
struct OpenCodePart {
    #[serde(rename = "type")]
    part_type: Option<String>,
    text: Option<String>,
}

#[derive(Clone)]
struct Prompt {
    time_str: String,
    timestamp_ms: i64,
    session: String,
    session_full: String,
    prompt: String,
    tool: String,
}

#[derive(Clone)]
struct SearchMatch {
    date: String,
    time_str: String,
    timestamp_ms: i64,
    session: String,
    role: String,
    snippet: String,
    tool: String,
}

enum AntigravityCoverageError {
    Discovery(io::ErrorKind),
    Open(io::ErrorKind),
}

struct QueryResults<T> {
    rows: Vec<T>,
    antigravity_error: Option<AntigravityCoverageError>,
}

struct SessionInfo {
    count: usize,
    first: DateTime<FixedOffset>,
    last: DateTime<FixedOffset>,
    tool: String,
    id_short: String,
}

// --- CLI ---

#[derive(Parser)]
#[command(name = "anam", about = "Search AI coding chat history", version)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,

    /// Date to scan (YYYY-MM-DD, "today", "yesterday")
    #[arg(default_value = "today")]
    date: String,

    /// Show all prompts (not just last 50)
    #[arg(long)]
    full: bool,

    /// Output as JSON
    #[arg(long)]
    json: bool,

    /// Filter by tool (Claude, Codex, OpenCode, Antigravity)
    #[arg(long)]
    tool: Option<String>,
}

#[derive(Subcommand)]
enum Commands {
    /// Search prompts or transcripts
    Search {
        /// Search pattern (regex)
        pattern: String,

        /// Number of days to search
        #[arg(long, default_value = "7")]
        days: u32,

        /// Search user prompts only (default: search full transcripts)
        #[arg(long)]
        prompts_only: bool,

        /// Filter by tool (Claude, Codex, OpenCode, Antigravity)
        #[arg(long)]
        tool: Option<String>,

        /// Filter by role. Each name is tool-specific: you (aliases: user, me),
        /// claude (aliases: assistant, ai), opencode, codex, antigravity
        /// (alias: agy). assistant/ai match Claude turns only, not OpenCode,
        /// Codex or Antigravity.
        #[arg(long)]
        role: Option<String>,

        /// Filter by session ID (prefix match)
        #[arg(long)]
        session: Option<String>,

        /// Emit full untruncated turn content instead of snippets of at most 100 characters
        #[arg(long)]
        full: bool,

        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Dump a session's turns in order, untruncated
    Dump {
        /// Session ID prefix (e.g. first 8 chars)
        session: String,

        /// Include tool_use/tool_result blocks (skipped by default)
        #[arg(long)]
        include_tools: bool,

        /// Filter by tool (Claude, Codex, OpenCode, Antigravity)
        #[arg(long)]
        tool: Option<String>,

        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
}

// --- Path helpers ---

fn home_dir() -> PathBuf {
    dirs::home_dir().expect("Cannot determine home directory")
}

/// Claude config dirs under `home`: the `.claude` directory plus every
/// directory directly in `home` whose name starts with `.claude-` (one config
/// dir per account, e.g. `.claude-account2`). Plain files like `.claude.json`,
/// `.claude_called` or `.claude.json.tmp.*` are ignored. Paths are
/// canonicalized and deduplicated, so a symlink pointing at another config
/// dir is read once, and returned in sorted order.
fn claude_config_dirs(home: &Path) -> Vec<PathBuf> {
    let mut candidates = vec![home.join(".claude")];
    if let Ok(entries) = fs::read_dir(home) {
        for entry in entries.filter_map(|e| e.ok()) {
            let is_claude_dash = entry
                .file_name()
                .to_str()
                .map(|n| n.starts_with(".claude-"))
                .unwrap_or(false);
            if is_claude_dash {
                candidates.push(entry.path());
            }
        }
    }
    let mut dirs: Vec<PathBuf> = candidates
        .into_iter()
        .map(|p| fs::canonicalize(&p).unwrap_or(p))
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    dirs.dedup();
    dirs
}

fn history_files() -> Vec<(String, PathBuf)> {
    // Codex moved from ~/.codex/history.jsonl to rollout transcripts (see scan_codex).
    claude_config_dirs(&home_dir())
        .into_iter()
        .map(|dir| ("Claude".into(), dir.join("history.jsonl")))
        .collect()
}

fn codex_session_roots() -> Vec<PathBuf> {
    let home = home_dir();
    vec![
        home.join(".codex/sessions"),
        home.join(".codex/archived_sessions"),
    ]
}

fn projects_dirs() -> Vec<PathBuf> {
    claude_config_dirs(&home_dir())
        .into_iter()
        .map(|dir| dir.join("projects"))
        .collect()
}

fn opencode_storage() -> PathBuf {
    home_dir().join(".local/share/opencode/storage")
}

/// Antigravity conversations live one-per-directory under
/// `~/.gemini/antigravity-cli/brain/`.
fn antigravity_brain_dir() -> PathBuf {
    home_dir().join(".gemini/antigravity-cli/brain")
}

// --- Time helpers ---

#[derive(Debug, PartialEq, Eq)]
enum DateRangeError {
    InvalidDate,
    UnrepresentableDate,
}

fn hkt_midnight_utc(date: NaiveDate) -> Option<DateTime<Utc>> {
    let midnight = date.and_hms_opt(0, 0, 0)?;
    Some(hkt().from_local_datetime(&midnight).single()?.to_utc())
}

fn date_to_range_ms(date_str: &str) -> Result<(i64, i64), DateRangeError> {
    let date =
        NaiveDate::parse_from_str(date_str, "%Y-%m-%d").map_err(|_| DateRangeError::InvalidDate)?;
    let start = hkt_midnight_utc(date).ok_or(DateRangeError::UnrepresentableDate)?;
    // Hong Kong uses a fixed offset here. The next midnight may lie beyond
    // the local date domain while its UTC instant is still representable.
    let end = start
        .checked_add_days(Days::new(1))
        .ok_or(DateRangeError::UnrepresentableDate)?;
    Ok((start.timestamp_millis(), end.timestamp_millis()))
}

fn today_hkt() -> NaiveDate {
    Utc::now().with_timezone(&hkt()).date_naive()
}

fn resolve_date(input: &str) -> Result<String, DateRangeError> {
    let date = match input {
        "today" => today_hkt(),
        "yesterday" => today_hkt()
            .pred_opt()
            .ok_or(DateRangeError::UnrepresentableDate)?,
        other => return Ok(other.to_string()),
    };
    Ok(date.format("%Y-%m-%d").to_string())
}

fn search_range_ms(days: u32) -> Option<(i64, i64)> {
    let duration = Duration::try_days(i64::from(days))?;
    let end = hkt_midnight_utc(today_hkt().succ_opt()?)?;
    let start = end.checked_sub_signed(duration)?;
    Some((start.timestamp_millis(), end.timestamp_millis()))
}

/// Sort key for OpenCode part files: numeric-aware on the leading integer of
/// the filename (so `2.json` sorts before `10.json`), falling back to the raw
/// name when there is no leading integer.
fn opencode_part_sort_key(name: &std::ffi::OsStr) -> (i64, std::ffi::OsString) {
    let s = name.to_string_lossy();
    let digits: String = s.chars().take_while(|c| c.is_ascii_digit()).collect();
    let n: i64 = digits.parse().unwrap_or(i64::MAX);
    (n, name.to_os_string())
}

/// Read the part files for one OpenCode message from `part_dir`, in natural
/// (numeric) order, joined with a single space like the Claude/Codex paths.
fn opencode_part_text(part_dir: &std::path::Path) -> String {
    let mut text = String::new();
    let rd = match fs::read_dir(part_dir) {
        Ok(rd) => rd,
        Err(_) => return text,
    };
    let mut parts: Vec<_> = rd.filter_map(|e| e.ok()).collect();
    parts.sort_by_key(|e| opencode_part_sort_key(&e.file_name()));
    for pf in parts {
        if let Ok(pc) = fs::read_to_string(pf.path()) {
            if let Ok(part) = serde_json::from_str::<OpenCodePart>(&pc) {
                // Require explicit conversational text; do not infer it for legacy untyped parts.
                if part.part_type.as_deref() != Some("text") {
                    continue;
                }
                if let Some(t) = part.text {
                    if !text.is_empty() {
                        text.push(' ');
                    }
                    text.push_str(&t);
                }
            }
        }
    }
    text
}

/// Convert epoch milliseconds to HKT.
///
/// Valid timestamps (including pre-epoch negatives) convert directly.
/// Values chrono cannot represent are clamped to the Unix epoch
/// (1970-01-01 08:00:00 HKT) rather than `Utc::now()`, so a corrupt
/// record cannot date itself today.
fn ms_to_hkt(ms: i64) -> DateTime<FixedOffset> {
    DateTime::from_timestamp_millis(ms)
        .unwrap_or(DateTime::UNIX_EPOCH)
        .with_timezone(&hkt())
}

// --- Content extraction ---

fn extract_text(content: &serde_json::Value) -> String {
    match content {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(arr) => {
            let mut parts = Vec::new();
            for block in arr {
                if let Some(obj) = block.as_object() {
                    match obj.get("type").and_then(|t| t.as_str()) {
                        Some("text") => {
                            if let Some(text) = obj.get("text").and_then(|t| t.as_str()) {
                                parts.push(text.to_string());
                            }
                        }
                        Some("tool_use") => {
                            if let Some(name) = obj.get("name").and_then(|n| n.as_str()) {
                                parts.push(format!("[tool: {}]", name));
                            }
                        }
                        _ => {}
                    }
                }
            }
            parts.join(" ")
        }
        _ => String::new(),
    }
}

// --- Scan history (date mode) ---

fn scan_history(start_ms: i64, end_ms: i64, tool_filter: Option<&str>) -> QueryResults<Prompt> {
    let mut prompts = Vec::new();

    let files = history_files();
    for (label, path) in &files {
        if let Some(filter) = tool_filter {
            if !label.eq_ignore_ascii_case(filter) {
                continue;
            }
        }
        if !path.exists() {
            continue;
        }
        if let Ok(file) = fs::File::open(path) {
            let reader = BufReader::new(file);
            for line in reader.lines() {
                let line = match line {
                    Ok(l) => l,
                    Err(_) => continue,
                };
                let entry: HistoryEntry = match serde_json::from_str(&line) {
                    Ok(e) => e,
                    Err(_) => continue,
                };
                let ts = match &entry.timestamp {
                    Some(serde_json::Value::Number(n)) => n.as_i64().unwrap_or(0),
                    _ => continue,
                };
                if ts < start_ms || ts >= end_ms {
                    continue;
                }
                let prompt_text = entry.display.or(entry.prompt).unwrap_or_default();
                let session = entry.session_id.unwrap_or_else(|| "unknown".into());
                let dt = ms_to_hkt(ts);

                prompts.push(Prompt {
                    time_str: dt.format("%H:%M").to_string(),
                    timestamp_ms: ts,
                    session: short_session_id(&session),
                    session_full: session,
                    prompt: prompt_text,
                    tool: label.clone(),
                });
            }
        }
    }

    // OpenCode
    if tool_filter.is_none()
        || tool_filter
            .map(|t| t.eq_ignore_ascii_case("opencode"))
            .unwrap_or(false)
    {
        prompts.extend(scan_opencode(start_ms, end_ms));
    }

    // Codex (rollout transcripts)
    if tool_filter.is_none()
        || tool_filter
            .map(|t| t.eq_ignore_ascii_case("codex"))
            .unwrap_or(false)
    {
        prompts.extend(scan_codex(start_ms, end_ms));
    }

    let mut antigravity_error = None;
    if matches_antigravity_tool(tool_filter) {
        let discovery = discover_antigravity_transcripts(start_ms, false, None, false);
        antigravity_error = scan_antigravity(discovery, &mut prompts, start_ms, end_ms);
    }

    prompts.sort_by_key(|p| p.timestamp_ms);
    QueryResults {
        rows: prompts,
        antigravity_error,
    }
}

// --- OpenCode scanning ---

fn opencode_session_may_overlap(time: Option<&OpenCodeTime>, start_ms: i64, end_ms: i64) -> bool {
    if start_ms >= end_ms {
        return false;
    }

    // A message may occur at the update time, including at the query start.
    match time {
        Some(OpenCodeTime {
            created: Some(created),
            updated: Some(updated),
        }) if created <= updated => *created < end_ms && *updated >= start_ms,
        // Missing or reversed bounds cannot safely rule out a session.
        _ => true,
    }
}

fn scan_opencode(start_ms: i64, end_ms: i64) -> Vec<Prompt> {
    let storage = opencode_storage();
    let session_dir = storage.join("session");
    if !session_dir.exists() {
        return Vec::new();
    }

    let mut prompts = Vec::new();

    let session_dirs: Vec<_> = match fs::read_dir(&session_dir) {
        Ok(rd) => rd.filter_map(|e| e.ok()).collect(),
        Err(_) => return Vec::new(),
    };

    for sess_entry in session_dirs {
        let sess_path = sess_entry.path();
        if !sess_path.is_dir() {
            continue;
        }
        let json_files: Vec<_> = match fs::read_dir(&sess_path) {
            Ok(rd) => rd
                .filter_map(|e| e.ok())
                .filter(|e| e.path().extension().map(|x| x == "json").unwrap_or(false))
                .collect(),
            Err(_) => continue,
        };

        for jf in json_files {
            let content = match fs::read_to_string(jf.path()) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let sess: OpenCodeSession = match serde_json::from_str(&content) {
                Ok(s) => s,
                Err(_) => continue,
            };

            if !opencode_session_may_overlap(sess.time.as_ref(), start_ms, end_ms) {
                continue;
            }

            let sess_id = match sess.id {
                Some(id) => id,
                None => continue,
            };

            let msg_dir = storage.join("message").join(&sess_id);
            if !msg_dir.exists() {
                continue;
            }

            let msg_files: Vec<_> = match fs::read_dir(&msg_dir) {
                Ok(rd) => rd
                    .filter_map(|e| e.ok())
                    .filter(|e| {
                        e.file_name()
                            .to_str()
                            .map(|n| n.starts_with("msg_") && n.ends_with(".json"))
                            .unwrap_or(false)
                    })
                    .collect(),
                Err(_) => continue,
            };

            for mf in msg_files {
                let mc = match fs::read_to_string(mf.path()) {
                    Ok(c) => c,
                    Err(_) => continue,
                };
                let msg: OpenCodeMessage = match serde_json::from_str(&mc) {
                    Ok(m) => m,
                    Err(_) => continue,
                };

                if msg.role.as_deref() != Some("user") {
                    continue;
                }

                let ts_ms = msg.time.as_ref().and_then(|t| t.created).unwrap_or(0);
                if ts_ms < start_ms || ts_ms >= end_ms {
                    continue;
                }

                let msg_id = match msg.id {
                    Some(id) => id,
                    None => continue,
                };

                let part_dir = storage.join("part").join(&msg_id);
                let prompt_text = opencode_part_text(&part_dir);

                if !prompt_text.is_empty() {
                    let dt = ms_to_hkt(ts_ms);
                    prompts.push(Prompt {
                        time_str: dt.format("%H:%M").to_string(),
                        timestamp_ms: ts_ms,
                        session: short_session_id(&sess_id),
                        session_full: sess_id.clone(),
                        prompt: prompt_text,
                        tool: "OpenCode".into(),
                    });
                }
            }
        }
    }

    prompts
}

// --- Codex scanning (rollout transcripts) ---

struct CodexMessage {
    timestamp_ms: i64,
    role: String,
    text: String,
}

fn collect_codex_rollouts(dir: &Path, earliest_mtime: i64, out: &mut Vec<PathBuf>) {
    let rd = match fs::read_dir(dir) {
        Ok(r) => r,
        Err(_) => return,
    };
    for entry in rd.filter_map(|e| e.ok()) {
        let path = entry.path();
        let meta = match path.metadata() {
            Ok(m) => m,
            Err(_) => continue,
        };
        if meta.is_dir() {
            collect_codex_rollouts(&path, earliest_mtime, out);
            continue;
        }
        if !meta.is_file() {
            continue;
        }
        let name = match path.file_name().and_then(|n| n.to_str()) {
            Some(n) => n,
            None => continue,
        };
        if !name.starts_with("rollout-") || !name.ends_with(".jsonl") {
            continue;
        }
        if let Ok(mtime) = meta.modified() {
            let epoch = mtime
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs() as i64;
            if epoch >= earliest_mtime {
                out.push(path);
            }
        }
    }
}

fn codex_rollout_files(start_ms: i64) -> Vec<PathBuf> {
    // Keep the one-day lookback for pruning old files. A later append can
    // advance mtime without changing earlier turns, so only messages have an end cutoff.
    let earliest_mtime = (start_ms / 1000) - 86400;
    let mut files = Vec::new();
    for root in codex_session_roots() {
        if root.exists() {
            collect_codex_rollouts(&root, earliest_mtime, &mut files);
        }
    }
    files
}

fn codex_session_id(path: &Path) -> String {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();
    if stem.len() > 36 {
        let mut start = stem.len() - 36;
        while start < stem.len() && !stem.is_char_boundary(start) {
            start += 1;
        }
        stem[start..].to_string()
    } else {
        stem
    }
}

fn codex_messages(path: &Path, time_range: Range<i64>) -> Vec<CodexMessage> {
    let file = match fs::File::open(path) {
        Ok(f) => f,
        Err(_) => return Vec::new(),
    };
    let reader = BufReader::new(file);
    let mut messages = Vec::new();
    for line in reader.lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => continue,
        };
        let val: serde_json::Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(_) => continue,
        };
        if val.get("type").and_then(|t| t.as_str()) != Some("response_item") {
            continue;
        }
        let payload = match val.get("payload") {
            Some(p) => p,
            None => continue,
        };
        if payload.get("type").and_then(|t| t.as_str()) != Some("message") {
            continue;
        }
        let role = match payload.get("role").and_then(|r| r.as_str()) {
            Some("user") => "user",
            Some("assistant") => "assistant",
            _ => continue,
        };
        let ts_str = match val.get("timestamp").and_then(|t| t.as_str()) {
            Some(s) => s,
            None => continue,
        };
        let ts_dt = match DateTime::parse_from_rfc3339(&ts_str.replace('Z', "+00:00")) {
            Ok(dt) => dt,
            Err(_) => continue,
        };
        let timestamp_ms = ts_dt.timestamp_millis();
        if !time_range.contains(&timestamp_ms) {
            continue;
        }
        let mut parts: Vec<String> = Vec::new();
        if let Some(content) = payload.get("content").and_then(|c| c.as_array()) {
            for block in content {
                if let Some(text) = block.get("text").and_then(|t| t.as_str()) {
                    if !text.is_empty() {
                        parts.push(text.to_string());
                    }
                }
            }
        }
        let text = parts.join(" ");
        if text.is_empty() {
            continue;
        }
        messages.push(CodexMessage {
            timestamp_ms,
            role: role.to_string(),
            text,
        });
    }
    messages
}

fn scan_codex(start_ms: i64, end_ms: i64) -> Vec<Prompt> {
    let files = codex_rollout_files(start_ms);
    files
        .par_iter()
        .flat_map(|path| {
            let session_full = codex_session_id(path);
            let session = short_session_id(&session_full);
            let mut out = Vec::new();
            for msg in codex_messages(path, start_ms..end_ms) {
                if msg.role != "user" {
                    continue;
                }
                let dt = ms_to_hkt(msg.timestamp_ms);
                out.push(Prompt {
                    time_str: dt.format("%H:%M").to_string(),
                    timestamp_ms: msg.timestamp_ms,
                    session: session.clone(),
                    session_full: session_full.clone(),
                    prompt: msg.text,
                    tool: "Codex".into(),
                });
            }
            out
        })
        .collect()
}

// --- Antigravity scanning (brain transcripts) ---

struct AntigravityMessage {
    timestamp_ms: i64,
    role: String,
    text: String,
}

#[derive(Default)]
struct AntigravityDiscovery {
    files: Vec<(String, PathBuf)>,
    compact_owner_found: bool,
    error: Option<AntigravityCoverageError>,
}

fn check_antigravity_coverage(error: Option<AntigravityCoverageError>) -> Result<(), String> {
    let (stage, kind) = match error {
        Some(AntigravityCoverageError::Discovery(kind)) => ("discovery", kind),
        Some(AntigravityCoverageError::Open(kind)) => ("read", kind),
        None => return Ok(()),
    };
    // Report the filesystem reason without including paths or transcript content.
    Err(format!("Antigravity transcript {stage} incomplete: {kind}"))
}

fn antigravity_mtime_is_recent(path: &Path, earliest_mtime_epoch: i64) -> bool {
    match path.metadata().and_then(|metadata| metadata.modified()) {
        Ok(time) => {
            let mtime_epoch = time
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs() as i64;
            mtime_epoch >= earliest_mtime_epoch
        }
        Err(_) => false,
    }
}

/// Collect Antigravity transcript files under the brain directory, one per
/// conversation: `(session_full, path)`. Each conversation directory holds
/// `<id>/.system_generated/logs/transcript.jsonl` (compact) and/or
/// `transcript_full.jsonl` (untruncated); `prefer_full` decides which wins
/// when both exist. A `session_filter` skips nonmatching conversation
/// directories before any transcript file is inspected or opened.
fn discover_antigravity_transcripts(
    start_ms: i64,
    prefer_full: bool,
    session_filter: Option<&str>,
    check_compact_owner: bool,
) -> AntigravityDiscovery {
    // Keep the one-day buffer for pruning old files. A later update can leave
    // in-range messages intact, so only message timestamps have an upper cutoff.
    let earliest_mtime_epoch = (start_ms / 1000).saturating_sub(86400);
    let mut discovery = AntigravityDiscovery::default();
    let entries = match fs::read_dir(antigravity_brain_dir()) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return discovery,
        Err(error) => {
            discovery.error = Some(AntigravityCoverageError::Discovery(error.kind()));
            return discovery;
        }
    };
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) => {
                // Keep usable entries but remember the first iteration failure.
                discovery
                    .error
                    .get_or_insert(AntigravityCoverageError::Discovery(error.kind()));
                continue;
            }
        };
        let dir = entry.path();
        if !dir.is_dir() {
            continue;
        }
        let session_full = match entry.file_name().to_str() {
            Some(n) => n.to_string(),
            None => continue,
        };
        if let Some(sf) = session_filter {
            if !session_full.starts_with(sf) && !short_session_id(&session_full).starts_with(sf) {
                continue;
            }
        }
        let logs = dir.join(".system_generated").join("logs");
        let compact = logs.join("transcript.jsonl");
        let full = logs.join("transcript_full.jsonl");
        let candidates = if prefer_full {
            [&full, &compact]
        } else {
            [&compact, &full]
        };
        let Some(path) = candidates.into_iter().find(|path| path.exists()) else {
            continue;
        };
        if antigravity_mtime_is_recent(path, earliest_mtime_epoch) {
            discovery.files.push((session_full, path.clone()));
        } else if check_compact_owner
            && discovery.files.is_empty()
            && !discovery.compact_owner_found
            && path == &full
            && antigravity_mtime_is_recent(&compact, earliest_mtime_epoch)
        {
            // With --full and a session prefix, a compact transcript can still
            // own the prefix without replacing the full file in the results.
            discovery.compact_owner_found = true;
        }
    }
    discovery
}

/// Extract the user prompt from Antigravity `USER_INPUT` content. If the
/// outer `<USER_REQUEST>` is unclosed, a complete `<ADDITIONAL_METADATA>`
/// or `<USER_SETTINGS_CHANGE>` block on a new line can end the prompt instead.
/// Unwrapped strings and unclosed requests without a trailer pass through trimmed.
fn extract_antigravity_user_text(raw: &str) -> String {
    const OPEN: &str = "<USER_REQUEST>";
    const CLOSE: &str = "</USER_REQUEST>";
    const TRAILER_TAGS: [(&str, &str); 2] = [
        ("<ADDITIONAL_METADATA>", "</ADDITIONAL_METADATA>"),
        ("<USER_SETTINGS_CHANGE>", "</USER_SETTINGS_CHANGE>"),
    ];
    if let Some(start) = raw.find(OPEN) {
        let after = &raw[start + OPEN.len()..];
        if let Some(end) = after.find(CLOSE) {
            return after[..end].trim().to_string();
        }

        // Recover only an outer envelope. An opening tag quoted in plain text
        // should not make a later block count as a trailer.
        if raw[..start].trim().is_empty() {
            let trailer_start = TRAILER_TAGS
                .into_iter()
                .filter_map(|(open, close)| {
                    // A trailer needs a closing tag. Bound the line scan once
                    // per section type rather than looking for it on every line.
                    let last_close = after.rfind(close)?;
                    let before_close = &after[..last_close];
                    before_close.match_indices('\n').find_map(|(line_end, _)| {
                        let line_start =
                            before_close[line_end + 1..].trim_start_matches([' ', '\t']);
                        line_start.starts_with(open).then_some(line_end)
                    })
                })
                .min();
            if let Some(end) = trailer_start {
                return after[..end].trim().to_string();
            }
        }
    }
    raw.trim().to_string()
}

/// Parse one Antigravity transcript JSONL file into messages. `USER_INPUT`
/// entries (source `USER_EXPLICIT` or absent) become "user" turns with the
/// `<USER_REQUEST>` envelope stripped; `PLANNER_RESPONSE` entries become
/// "assistant" turns, optionally rendering `[tool_call: ...]` steps when
/// `include_tools` is set. Opening the file can fail; other entry types and
/// malformed/unreadable lines are still skipped.
fn antigravity_messages(path: &Path, include_tools: bool) -> io::Result<Vec<AntigravityMessage>> {
    let file = fs::File::open(path)?;
    let reader = BufReader::new(file);
    let mut messages = Vec::new();
    for line in reader.lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => continue,
        };
        let val: serde_json::Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let ts_str = match val.get("created_at").and_then(|t| t.as_str()) {
            Some(s) => s,
            None => continue,
        };
        let ts_dt = match DateTime::parse_from_rfc3339(&ts_str.replace('Z', "+00:00")) {
            Ok(dt) => dt,
            Err(_) => match ts_str.parse::<DateTime<Utc>>() {
                Ok(dt) => dt.fixed_offset(),
                Err(_) => continue,
            },
        };
        let timestamp_ms = ts_dt.timestamp_millis();
        match val.get("type").and_then(|t| t.as_str()) {
            Some("USER_INPUT") => {
                match val.get("source").and_then(|s| s.as_str()) {
                    None | Some("USER_EXPLICIT") => {}
                    Some(_) => continue,
                }
                let raw = val.get("content").and_then(|c| c.as_str()).unwrap_or("");
                let text = extract_antigravity_user_text(raw);
                if text.is_empty() {
                    continue;
                }
                messages.push(AntigravityMessage {
                    timestamp_ms,
                    role: "user".into(),
                    text,
                });
            }
            Some("PLANNER_RESPONSE") => {
                let mut parts: Vec<String> = Vec::new();
                if let Some(content) = val.get("content").and_then(|c| c.as_str()) {
                    if !content.is_empty() {
                        parts.push(content.to_string());
                    }
                }
                if include_tools {
                    if let Some(calls) = val.get("tool_calls").and_then(|t| t.as_array()) {
                        for call in calls {
                            let name = call.get("name").and_then(|n| n.as_str()).unwrap_or("");
                            if name.is_empty() {
                                continue;
                            }
                            let args = call
                                .get("args")
                                .map(|a| serde_json::to_string(a).unwrap_or_default())
                                .unwrap_or_default();
                            parts.push(format!("[tool_call: {}] {}", name, args));
                        }
                    }
                }
                let text = parts.join("\n");
                if text.is_empty() {
                    continue;
                }
                messages.push(AntigravityMessage {
                    timestamp_ms,
                    role: "assistant".into(),
                    text,
                });
            }
            _ => {}
        }
    }
    Ok(messages)
}

/// True when `tool_filter` selects Antigravity: no filter at all, or a
/// case-insensitive match on "antigravity" or its "agy" alias.
fn matches_antigravity_tool(tool_filter: Option<&str>) -> bool {
    match tool_filter {
        None => true,
        Some(t) => {
            let t = t.to_ascii_lowercase();
            t == "antigravity" || t == "agy"
        }
    }
}

fn append_antigravity_query_rows<T: Send>(
    discovery: AntigravityDiscovery,
    rows: &mut Vec<T>,
    rows_from_messages: impl Fn(&str, Vec<AntigravityMessage>) -> Vec<T> + Sync,
) -> Option<AntigravityCoverageError> {
    // Read and filter files in parallel, but retain every readable sibling in
    // discovery order. Keep the discovery warning if it already explains a gap.
    let file_results: Vec<_> = discovery
        .files
        .par_iter()
        .map(|(session, path)| {
            // Query results include conversational turns, not tool-call payloads.
            antigravity_messages(path, false).map(|messages| rows_from_messages(session, messages))
        })
        .collect();
    let mut error = discovery.error;
    for result in file_results {
        match result {
            Ok(file_rows) => rows.extend(file_rows),
            Err(open_error) => {
                error.get_or_insert(AntigravityCoverageError::Open(open_error.kind()));
            }
        }
    }
    error
}

fn scan_antigravity(
    discovery: AntigravityDiscovery,
    prompts: &mut Vec<Prompt>,
    start_ms: i64,
    end_ms: i64,
) -> Option<AntigravityCoverageError> {
    append_antigravity_query_rows(discovery, prompts, |session_full, messages| {
        let session = short_session_id(session_full);
        let mut out = Vec::new();
        for msg in messages {
            if msg.role != "user" {
                continue;
            }
            if msg.timestamp_ms < start_ms || msg.timestamp_ms >= end_ms {
                continue;
            }
            let dt = ms_to_hkt(msg.timestamp_ms);
            out.push(Prompt {
                time_str: dt.format("%H:%M").to_string(),
                timestamp_ms: msg.timestamp_ms,
                session: session.clone(),
                session_full: session_full.to_owned(),
                prompt: msg.text,
                tool: "Antigravity".into(),
            });
        }
        out
    })
}

// --- Search prompts (fast) ---

fn search_prompts(
    pattern: &str,
    start_ms: i64,
    end_ms: i64,
    tool_filter: Option<&str>,
    role_filter: Option<&str>,
    session_filter: Option<&str>,
    full: bool,
) -> QueryResults<SearchMatch> {
    // Prompts are always role "you" — if filtering for assistant roles, skip entirely
    if let Some(rf) = role_filter {
        if !matches_role("you", rf) {
            return QueryResults {
                rows: Vec::new(),
                antigravity_error: None,
            };
        }
    }

    let regex = Regex::new(&format!("(?i){}", pattern)).unwrap_or_else(|_| {
        eprintln!("Invalid regex pattern: {}", pattern);
        std::process::exit(1);
    });

    let mut matches = Vec::new();

    let files = history_files();
    for (label, path) in &files {
        if let Some(filter) = tool_filter {
            if !label.eq_ignore_ascii_case(filter) {
                continue;
            }
        }
        if !path.exists() {
            continue;
        }
        if let Ok(file) = fs::File::open(path) {
            let reader = BufReader::new(file);
            for line in reader.lines() {
                let line = match line {
                    Ok(l) => l,
                    Err(_) => continue,
                };
                let entry: HistoryEntry = match serde_json::from_str(&line) {
                    Ok(e) => e,
                    Err(_) => continue,
                };
                let ts = match &entry.timestamp {
                    Some(serde_json::Value::Number(n)) => n.as_i64().unwrap_or(0),
                    _ => continue,
                };
                if ts < start_ms || ts >= end_ms {
                    continue;
                }
                let session = entry.session_id.unwrap_or_else(|| "unknown".into());
                if let Some(sf) = session_filter {
                    if !session.starts_with(sf) && !short_session_id(&session).starts_with(sf) {
                        continue;
                    }
                }
                let prompt_text = entry.display.or(entry.prompt).unwrap_or_default();
                if let Some(m) = regex.find(&prompt_text) {
                    let dt = ms_to_hkt(ts);
                    let snippet = if full {
                        prompt_text.clone()
                    } else {
                        make_snippet(&prompt_text, m.start(), m.end())
                    };

                    matches.push(SearchMatch {
                        date: dt.format("%Y-%m-%d").to_string(),
                        time_str: dt.format("%H:%M").to_string(),
                        timestamp_ms: ts,
                        session: short_session_id(&session),
                        role: "you".into(),
                        snippet,
                        tool: label.clone(),
                    });
                }
            }
        }
    }

    // OpenCode
    if tool_filter.is_none()
        || tool_filter
            .map(|t| t.eq_ignore_ascii_case("opencode"))
            .unwrap_or(false)
    {
        let oc_prompts = scan_opencode(start_ms, end_ms);
        for p in &oc_prompts {
            if let Some(sf) = session_filter {
                if !p.session_full.starts_with(sf) && !p.session.starts_with(sf) {
                    continue;
                }
            }
            if let Some(m) = regex.find(&p.prompt) {
                let snippet = if full {
                    p.prompt.clone()
                } else {
                    make_snippet(&p.prompt, m.start(), m.end())
                };
                matches.push(SearchMatch {
                    date: ms_to_hkt(p.timestamp_ms).format("%Y-%m-%d").to_string(),
                    time_str: p.time_str.clone(),
                    timestamp_ms: p.timestamp_ms,
                    session: p.session.clone(),
                    role: "you".into(),
                    snippet,
                    tool: "OpenCode".into(),
                });
            }
        }
    }

    // Codex (rollout transcripts)
    if tool_filter.is_none()
        || tool_filter
            .map(|t| t.eq_ignore_ascii_case("codex"))
            .unwrap_or(false)
    {
        let codex_prompts = scan_codex(start_ms, end_ms);
        for p in &codex_prompts {
            if let Some(sf) = session_filter {
                if !p.session_full.starts_with(sf) && !p.session.starts_with(sf) {
                    continue;
                }
            }
            if let Some(m) = regex.find(&p.prompt) {
                let snippet = if full {
                    p.prompt.clone()
                } else {
                    make_snippet(&p.prompt, m.start(), m.end())
                };
                matches.push(SearchMatch {
                    date: ms_to_hkt(p.timestamp_ms).format("%Y-%m-%d").to_string(),
                    time_str: p.time_str.clone(),
                    timestamp_ms: p.timestamp_ms,
                    session: p.session.clone(),
                    role: "you".into(),
                    snippet,
                    tool: "Codex".into(),
                });
            }
        }
    }

    // Antigravity user prompts
    let mut antigravity_error = None;
    if matches_antigravity_tool(tool_filter) {
        let discovery = discover_antigravity_transcripts(start_ms, full, session_filter, false);
        antigravity_error =
            append_antigravity_query_rows(discovery, &mut matches, |session_full, messages| {
                let mut file_matches = Vec::new();
                let session = short_session_id(session_full);
                for msg in messages {
                    if msg.role != "user" {
                        continue;
                    }
                    if msg.timestamp_ms < start_ms || msg.timestamp_ms >= end_ms {
                        continue;
                    }
                    if let Some(m) = regex.find(&msg.text) {
                        let snippet = if full {
                            msg.text.clone()
                        } else {
                            make_snippet(&msg.text, m.start(), m.end())
                        };
                        let dt = ms_to_hkt(msg.timestamp_ms);
                        file_matches.push(SearchMatch {
                            date: dt.format("%Y-%m-%d").to_string(),
                            time_str: dt.format("%H:%M").to_string(),
                            timestamp_ms: msg.timestamp_ms,
                            session: session.clone(),
                            role: "you".into(),
                            snippet,
                            tool: "Antigravity".into(),
                        });
                    }
                }
                file_matches
            });
    }

    matches.sort_by_key(|m| std::cmp::Reverse(m.timestamp_ms));
    QueryResults {
        rows: matches,
        antigravity_error,
    }
}

// --- Search transcripts (deep) ---

fn contains_bytes(mut haystack: &[u8], needle: &[u8]) -> bool {
    let Some((&first, rest)) = needle.split_first() else {
        return true;
    };
    while let Some(index) = haystack.iter().position(|&byte| byte == first) {
        haystack = &haystack[index + 1..];
        if haystack.starts_with(rest) {
            return true;
        }
    }
    false
}

fn claude_search_files(
    start_ms: i64,
    end_ms: i64,
    session_filter: Option<&str>,
    session_owner_found: bool,
) -> Vec<PathBuf> {
    // Keep the one-day mtime buffer for discovery without a stem owner.
    let start_epoch = (start_ms / 1000) - 86400;
    let end_epoch = (end_ms / 1000) + 86400;

    let mut stem_files = Vec::new();
    let mut recent_files = Vec::new();
    for proj_dir in projects_dirs() {
        if !proj_dir.exists() {
            continue;
        }
        if let Ok(projects) = fs::read_dir(proj_dir) {
            for proj in projects.filter_map(|e| e.ok()) {
                if !proj.path().is_dir() {
                    continue;
                }
                if let Ok(files) = fs::read_dir(proj.path()) {
                    for f in files.filter_map(|e| e.ok()) {
                        let path = f.path();
                        if !path.extension().map(|x| x == "jsonl").unwrap_or(false) {
                            continue;
                        }
                        let Ok(meta) = path.metadata() else {
                            continue;
                        };
                        let Ok(mtime) = meta.modified() else {
                            continue;
                        };
                        let epoch = mtime
                            .duration_since(std::time::UNIX_EPOCH)
                            .unwrap_or_default()
                            .as_secs() as i64;
                        let in_mtime_window = epoch >= start_epoch && epoch <= end_epoch;

                        if let Some(prefix) = session_filter {
                            let stem_matches = path
                                .file_stem()
                                .unwrap_or_default()
                                .to_string_lossy()
                                .starts_with(prefix);
                            // Only a transcript file matching a nonempty prefix can bypass
                            // mtime pruning. Its turns are still filtered by event time.
                            if stem_matches
                                && (in_mtime_window || (!prefix.is_empty() && meta.is_file()))
                            {
                                stem_files.push(path);
                                continue;
                            }
                        }
                        if in_mtime_window {
                            recent_files.push(path);
                        }
                    }
                }
            }
        }
    }
    if !stem_files.is_empty() {
        stem_files
    } else if session_filter.is_some() && session_owner_found {
        Vec::new()
    } else {
        recent_files
    }
}

fn scan_claude_files(
    session_files: &[PathBuf],
    regex: &Regex,
    start_ms: i64,
    end_ms: i64,
    role_filter: Option<&str>,
    session_filter: Option<&str>,
    full: bool,
) -> Vec<SearchMatch> {
    let plain_session = session_filter.filter(|prefix| {
        !prefix.is_empty()
            && prefix
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    });
    let turn_types: &[&[u8]] =
        match role_filter.map(|role| (matches_role("you", role), matches_role("claude", role))) {
            Some((true, false)) => &[b"\"user\""],
            Some((false, true)) => &[b"\"assistant\""],
            _ => &[b"\"user\"", b"\"assistant\""],
        };
    session_files
        .par_iter()
        .flat_map(|path| {
            let mut file_matches = Vec::new();
            let file = match fs::File::open(path) {
                Ok(f) => f,
                Err(_) => return file_matches,
            };
            // A matching stem may stand in for a missing or empty sessionId.
            let session_needle = plain_session
                .filter(|&prefix| {
                    !path
                        .file_stem()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .starts_with(prefix)
                })
                .map(str::as_bytes);
            let mut reader = BufReader::new(file);
            let mut buf = Vec::new();
            loop {
                buf.clear();
                match reader.read_until(b'\n', &mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {}
                }

                // Even plain ASCII prefixes and turn types can be JSON-escaped.
                // A Unicode escape for an ASCII byte starts with \u00.
                if (session_needle.is_some_and(|needle| !contains_bytes(&buf, needle))
                    || !turn_types.iter().any(|ty| contains_bytes(&buf, ty)))
                    && !contains_bytes(&buf, br"\u00")
                {
                    continue;
                }
                let entry: TranscriptEntry = match serde_json::from_slice(&buf) {
                    Ok(e) => e,
                    Err(_) => continue,
                };
                let entry_type = match entry.entry_type.as_deref() {
                    Some("user") | Some("assistant") => entry.entry_type.as_deref().unwrap(),
                    _ => continue,
                };

                let role = if entry_type == "user" {
                    "you"
                } else {
                    "claude"
                };

                // Role filter
                if let Some(rfilt) = role_filter {
                    if !matches_role(role, rfilt) {
                        continue;
                    }
                }

                let ts_str = match &entry.timestamp {
                    Some(s) => s.clone(),
                    None => continue,
                };
                let ts_dt = match DateTime::parse_from_rfc3339(&ts_str.replace('Z', "+00:00")) {
                    Ok(dt) => dt,
                    Err(_) => match ts_str.parse::<DateTime<Utc>>() {
                        Ok(dt) => dt.fixed_offset(),
                        Err(_) => continue,
                    },
                };
                let ts_ms = ts_dt.timestamp_millis();
                if ts_ms < start_ms || ts_ms >= end_ms {
                    continue;
                }

                // Session filter: check entry sessionId, fall back to file stem
                if let Some(sfilt) = session_filter {
                    let sid = entry.session_id.as_deref().unwrap_or_else(|| {
                        // No sessionId in entry — use filename as session
                        ""
                    });
                    let effective_sid = if sid.is_empty() {
                        path.file_stem().unwrap_or_default().to_string_lossy()
                    } else {
                        std::borrow::Cow::Borrowed(sid)
                    };
                    if !effective_sid.starts_with(sfilt) {
                        continue;
                    }
                }

                let content = match &entry.message {
                    Some(msg) => match &msg.content {
                        Some(c) => c,
                        None => continue,
                    },
                    None => continue,
                };

                let text = extract_text(content);
                if text.is_empty() {
                    continue;
                }

                if let Some(m) = regex.find(&text) {
                    let hkt_dt = ts_dt.with_timezone(&hkt());
                    let session = entry.session_id.unwrap_or_else(|| {
                        path.file_stem()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .to_string()
                    });
                    let snippet = if full {
                        text.clone()
                    } else {
                        make_snippet(&text, m.start(), m.end())
                    };

                    file_matches.push(SearchMatch {
                        date: hkt_dt.format("%Y-%m-%d").to_string(),
                        time_str: hkt_dt.format("%H:%M").to_string(),
                        timestamp_ms: ts_ms,
                        session: short_session_id(&session),
                        role: role.into(),
                        snippet,
                        tool: "Claude".into(),
                    });
                }
            }
            file_matches
        })
        .collect()
}

fn search_transcripts(
    pattern: &str,
    start_ms: i64,
    end_ms: i64,
    tool_filter: Option<&str>,
    role_filter: Option<&str>,
    session_filter: Option<&str>,
    full: bool,
) -> QueryResults<SearchMatch> {
    let regex = Regex::new(&format!("(?i){}", pattern)).unwrap_or_else(|_| {
        eprintln!("Invalid regex pattern: {}", pattern);
        std::process::exit(1);
    });

    let mut matches = Vec::new();
    let mut session_owner_found = false;

    // OpenCode transcripts
    if tool_filter.is_none()
        || tool_filter
            .map(|t| t.eq_ignore_ascii_case("opencode"))
            .unwrap_or(false)
    {
        let storage = opencode_storage();
        let session_dir = storage.join("session");
        if session_dir.exists() {
            let session_dirs: Vec<_> = match fs::read_dir(&session_dir) {
                Ok(rd) => rd.filter_map(|e| e.ok()).collect(),
                Err(_) => Vec::new(),
            };

            for sess_entry in session_dirs {
                let sess_path = sess_entry.path();
                if !sess_path.is_dir() {
                    continue;
                }
                let json_files: Vec<_> = match fs::read_dir(&sess_path) {
                    Ok(rd) => rd
                        .filter_map(|e| e.ok())
                        .filter(|e| e.path().extension().map(|x| x == "json").unwrap_or(false))
                        .collect(),
                    Err(_) => continue,
                };

                for jf in json_files {
                    let content = match fs::read_to_string(jf.path()) {
                        Ok(c) => c,
                        Err(_) => continue,
                    };
                    let sess: OpenCodeSession = match serde_json::from_str(&content) {
                        Ok(s) => s,
                        Err(_) => continue,
                    };

                    if !opencode_session_may_overlap(sess.time.as_ref(), start_ms, end_ms) {
                        continue;
                    }

                    let sess_id = match sess.id {
                        Some(id) => id,
                        None => continue,
                    };

                    if let Some(sfilt) = session_filter {
                        if !sess_id.starts_with(sfilt)
                            && !short_session_id(&sess_id).starts_with(sfilt)
                        {
                            continue;
                        }
                        session_owner_found = true;
                    }

                    let msg_dir = storage.join("message").join(&sess_id);
                    if !msg_dir.exists() {
                        continue;
                    }

                    let msg_files: Vec<_> = match fs::read_dir(&msg_dir) {
                        Ok(rd) => rd
                            .filter_map(|e| e.ok())
                            .filter(|e| {
                                e.file_name()
                                    .to_str()
                                    .map(|n| n.starts_with("msg_") && n.ends_with(".json"))
                                    .unwrap_or(false)
                            })
                            .collect(),
                        Err(_) => continue,
                    };

                    for mf in msg_files {
                        let mc = match fs::read_to_string(mf.path()) {
                            Ok(c) => c,
                            Err(_) => continue,
                        };
                        let msg: OpenCodeMessage = match serde_json::from_str(&mc) {
                            Ok(m) => m,
                            Err(_) => continue,
                        };

                        let role_str = msg.role.as_deref().unwrap_or("");
                        if role_str != "user" && role_str != "assistant" {
                            continue;
                        }

                        let role = if role_str == "user" {
                            "you"
                        } else {
                            "opencode"
                        };

                        // Role filter
                        if let Some(rfilt) = role_filter {
                            if !matches_role(role, rfilt) {
                                continue;
                            }
                        }

                        let ts_ms = msg.time.as_ref().and_then(|t| t.created).unwrap_or(0);
                        if ts_ms < start_ms || ts_ms >= end_ms {
                            continue;
                        }

                        let msg_id = match msg.id {
                            Some(id) => id,
                            None => continue,
                        };

                        let part_dir = storage.join("part").join(&msg_id);
                        let text = opencode_part_text(&part_dir);

                        if !text.is_empty() {
                            if let Some(m) = regex.find(&text) {
                                let dt = ms_to_hkt(ts_ms);
                                let snippet = if full {
                                    text.clone()
                                } else {
                                    make_snippet(&text, m.start(), m.end())
                                };

                                matches.push(SearchMatch {
                                    date: dt.format("%Y-%m-%d").to_string(),
                                    time_str: dt.format("%H:%M").to_string(),
                                    timestamp_ms: ts_ms,
                                    session: short_session_id(&sess_id),
                                    role: role.into(),
                                    snippet,
                                    tool: "OpenCode".into(),
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    // Codex transcripts (rollout files)
    if tool_filter.is_none()
        || tool_filter
            .map(|t| t.eq_ignore_ascii_case("codex"))
            .unwrap_or(false)
    {
        let mut codex_files = codex_rollout_files(start_ms);
        if let Some(sfilt) = session_filter {
            codex_files.retain(|path| {
                let session_full = codex_session_id(path);
                session_full.starts_with(sfilt)
                    || short_session_id(&session_full).starts_with(sfilt)
            });
            session_owner_found |= !codex_files.is_empty();
        }
        let rf = role_filter;
        let codex_matches: Vec<SearchMatch> = codex_files
            .par_iter()
            .flat_map(|path| {
                let mut file_matches = Vec::new();
                let session_short = short_session_id(&codex_session_id(path));
                for msg in codex_messages(path, start_ms..end_ms) {
                    let role = match msg.role.as_str() {
                        "user" => "you",
                        "assistant" => "codex",
                        _ => continue,
                    };
                    if let Some(rfilt) = rf {
                        if !matches_role(role, rfilt) {
                            continue;
                        }
                    }
                    let ts_ms = msg.timestamp_ms;
                    if let Some(m) = regex.find(&msg.text) {
                        let dt = ms_to_hkt(ts_ms);
                        let snippet = if full {
                            msg.text.clone()
                        } else {
                            make_snippet(&msg.text, m.start(), m.end())
                        };
                        file_matches.push(SearchMatch {
                            date: dt.format("%Y-%m-%d").to_string(),
                            time_str: dt.format("%H:%M").to_string(),
                            timestamp_ms: ts_ms,
                            session: session_short.clone(),
                            role: role.into(),
                            snippet,
                            tool: "Codex".into(),
                        });
                    }
                }
                file_matches
            })
            .collect();
        matches.extend(codex_matches);
    }

    // Antigravity transcripts
    let mut antigravity_error = None;
    if matches_antigravity_tool(tool_filter) {
        let check_compact_owner = full && session_filter.is_some() && !session_owner_found;
        let discovery =
            discover_antigravity_transcripts(start_ms, full, session_filter, check_compact_owner);
        if session_filter.is_some() {
            session_owner_found |= !discovery.files.is_empty() || discovery.compact_owner_found;
        }
        antigravity_error =
            append_antigravity_query_rows(discovery, &mut matches, |session_full, messages| {
                let mut file_matches = Vec::new();
                let session_short = short_session_id(session_full);
                for msg in messages {
                    let role = match msg.role.as_str() {
                        "user" => "you",
                        "assistant" => "antigravity",
                        _ => continue,
                    };
                    if let Some(rfilt) = role_filter {
                        if !matches_role(role, rfilt) {
                            continue;
                        }
                    }
                    if msg.timestamp_ms < start_ms || msg.timestamp_ms >= end_ms {
                        continue;
                    }
                    if let Some(m) = regex.find(&msg.text) {
                        let dt = ms_to_hkt(msg.timestamp_ms);
                        let snippet = if full {
                            msg.text.clone()
                        } else {
                            make_snippet(&msg.text, m.start(), m.end())
                        };
                        file_matches.push(SearchMatch {
                            date: dt.format("%Y-%m-%d").to_string(),
                            time_str: dt.format("%H:%M").to_string(),
                            timestamp_ms: msg.timestamp_ms,
                            session: session_short.clone(),
                            role: role.into(),
                            snippet,
                            tool: "Antigravity".into(),
                        });
                    }
                }
                file_matches
            });
    }

    // Claude transcripts: a stem match takes priority over the cross-file fallback.
    if tool_filter.is_none()
        || tool_filter
            .map(|t| t.eq_ignore_ascii_case("claude"))
            .unwrap_or(false)
    {
        let session_files =
            claude_search_files(start_ms, end_ms, session_filter, session_owner_found);
        if !session_files.is_empty() {
            let mut claude_matches = scan_claude_files(
                &session_files,
                &regex,
                start_ms,
                end_ms,
                role_filter,
                session_filter,
                full,
            );
            // Keep Claude matches first for equal timestamps, as before.
            claude_matches.append(&mut matches);
            matches = claude_matches;
        }
    }

    matches.sort_by_key(|m| std::cmp::Reverse(m.timestamp_ms));
    QueryResults {
        rows: matches,
        antigravity_error,
    }
}

// --- Helpers ---

/// Short display form of a session ID: the first 8 Unicode scalar values,
/// char-safe for IDs containing multi-byte characters (unlike byte slicing).
fn short_session_id(session_full: &str) -> String {
    session_full.chars().take(8).collect()
}

/// Check if a stored role matches the `--role` filter.
/// Matching is case-insensitive. Each filter is tool-specific:
/// "you" / "user" / "me" → "you"
/// "claude" / "assistant" / "ai" → "claude" only (not OpenCode or Codex)
/// "opencode" → "opencode" only
/// "codex" → "codex" only
/// "antigravity" / "agy" → "antigravity" only
/// Unknown filters match the stored role by case-insensitive name.
fn matches_role(role: &str, filter: &str) -> bool {
    let r = role.to_ascii_lowercase();
    let f = filter.to_ascii_lowercase();
    match f.as_str() {
        "you" | "user" | "me" => r == "you",
        "claude" | "assistant" | "ai" => r == "claude",
        "opencode" => r == "opencode",
        "codex" => r == "codex",
        "antigravity" | "agy" => r == "antigravity",
        _ => r == f,
    }
}

fn make_snippet(text: &str, match_start: usize, match_end: usize) -> String {
    const ELLIPSIS: &str = "...";
    let ellipsis_chars = ELLIPSIS.len();

    // Keep the existing byte-sized context, rounding outward at UTF-8 boundaries.
    let mut start = match_start.saturating_sub(40);
    while start > 0 && !text.is_char_boundary(start) {
        start -= 1;
    }
    let mut end = match_end.saturating_add(60).min(text.len());
    while end < text.len() && !text.is_char_boundary(end) {
        end += 1;
    }

    // Counting just past the limit is enough even when the match spans the turn.
    let match_chars = text[match_start..match_end]
        .chars()
        .take(SEARCH_PREVIEW_MAX_CHARS + 1)
        .count();
    let leading_context = &text[start..match_start];
    let leading_cost = leading_context.chars().count() + if start > 0 { ellipsis_chars } else { 0 };
    let trailing_cost =
        text[match_end..end].chars().count() + if end < text.len() { ellipsis_chars } else { 0 };

    // Give the match priority over context. After it, either keep the old
    // suffix or use an ellipsis, whichever costs fewer characters.
    let min_right_cost = match_chars + trailing_cost.min(ellipsis_chars);
    let mut right_budget = SEARCH_PREVIEW_MAX_CHARS - leading_cost;
    if min_right_cost > right_budget && leading_cost > ellipsis_chars {
        let left_budget = SEARCH_PREVIEW_MAX_CHARS.saturating_sub(min_right_cost + ellipsis_chars);
        let left_bytes: usize = leading_context
            .chars()
            .rev()
            .take(left_budget)
            .map(char::len_utf8)
            .sum();
        start = match_start - left_bytes;
        right_budget = SEARCH_PREVIEW_MAX_CHARS - left_budget - ellipsis_chars;
    }
    if match_chars + trailing_cost > right_budget {
        // Reserve space for the trailing ellipsis before taking a bounded slice.
        let right_bytes: usize = text[match_start..end]
            .chars()
            .take(right_budget - ellipsis_chars)
            .map(char::len_utf8)
            .sum();
        end = match_start + right_bytes;
    }

    let leading = if start > 0 { ELLIPSIS } else { "" };
    let trailing = if end < text.len() { ELLIPSIS } else { "" };
    let mut snippet = String::with_capacity(end - start + leading.len() + trailing.len());
    snippet.push_str(leading);
    snippet.extend(
        text[start..end]
            .chars()
            .map(|ch| if ch == '\n' { ' ' } else { ch }),
    );
    snippet.push_str(trailing);
    snippet
}

// --- Session dump ---

struct Turn {
    timestamp_ms: i64,
    role: String,
    text: String,
}

/// Like extract_text, but keeps full content and optionally renders
/// tool_use/tool_result blocks. With include_tools=false, turns that are
/// pure tool noise extract to empty and are skipped by the caller.
fn extract_dump_text(content: &serde_json::Value, include_tools: bool) -> String {
    match content {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(arr) => {
            let mut parts = Vec::new();
            for block in arr {
                let obj = match block.as_object() {
                    Some(o) => o,
                    None => continue,
                };
                match obj.get("type").and_then(|t| t.as_str()) {
                    Some("text") => {
                        if let Some(text) = obj.get("text").and_then(|t| t.as_str()) {
                            parts.push(text.to_string());
                        }
                    }
                    Some("tool_use") if include_tools => {
                        let name = obj.get("name").and_then(|n| n.as_str()).unwrap_or("?");
                        let input = obj
                            .get("input")
                            .map(|i| serde_json::to_string(i).unwrap_or_default())
                            .unwrap_or_default();
                        parts.push(format!("[tool_use: {}] {}", name, input));
                    }
                    Some("tool_result") if include_tools => {
                        let inner = obj
                            .get("content")
                            .map(|c| extract_dump_text(c, include_tools))
                            .unwrap_or_default();
                        parts.push(format!("[tool_result] {}", inner));
                    }
                    _ => {}
                }
            }
            parts.join("\n")
        }
        _ => String::new(),
    }
}

fn claude_dump_turns(reader: impl BufRead, include_tools: bool) -> impl Iterator<Item = Turn> {
    reader.lines().filter_map(move |line| {
        let entry: TranscriptEntry = serde_json::from_str(&line.ok()?).ok()?;
        let role = match entry.entry_type.as_deref() {
            Some("user") => "you",
            Some("assistant") => "claude",
            _ => return None,
        };
        let timestamp_text = entry.timestamp?;
        let timestamp = DateTime::parse_from_rfc3339(&timestamp_text.replace('Z', "+00:00"))
            .or_else(|_| {
                timestamp_text
                    .parse::<DateTime<Utc>>()
                    .map(|dt| dt.fixed_offset())
            })
            .ok()?;
        let text = extract_dump_text(&entry.message?.content?, include_tools);
        if text.is_empty() {
            return None;
        }
        Some(Turn {
            timestamp_ms: timestamp.timestamp_millis(),
            role: role.to_string(),
            text,
        })
    })
}

fn claude_dump_has_turn(reader: impl BufRead, include_tools: bool) -> bool {
    claude_dump_turns(reader, include_tools).next().is_some()
}

#[cfg(unix)]
type ClaudeDumpFileId = (u64, u64);
#[cfg(not(unix))]
type ClaudeDumpFileId = PathBuf;

fn open_claude_dump_file(path: &Path) -> Option<(fs::File, ClaudeDumpFileId)> {
    if !path.is_file() {
        return None;
    }
    let file = fs::File::open(path).ok()?;
    let metadata = file.metadata().ok()?;
    if !metadata.is_file() {
        return None;
    }
    // Identify the opened file, not its stem, contents, or link path.
    #[cfg(unix)]
    let identity = {
        use std::os::unix::fs::MetadataExt;
        (metadata.dev(), metadata.ino())
    };
    // Without Unix inode metadata, canonical paths still collapse symlinks.
    #[cfg(not(unix))]
    let identity = path.canonicalize().ok()?;
    Some((file, identity))
}

struct ClaudeDumpSource {
    path: PathBuf,
    matching_ids: BTreeSet<String>,
}

fn discover_claude_dump_sources(
    prefix: &str,
    include_tools: bool,
) -> Vec<(ClaudeDumpFileId, ClaudeDumpSource)> {
    let mut sources = BTreeMap::new();
    for proj_dir in projects_dirs() {
        let projects = match fs::read_dir(&proj_dir) {
            Ok(rd) => rd,
            Err(_) => continue,
        };
        for proj in projects.filter_map(|e| e.ok()) {
            if !proj.path().is_dir() {
                continue;
            }
            let files = match fs::read_dir(proj.path()) {
                Ok(rd) => rd,
                Err(_) => continue,
            };
            for f in files.filter_map(|e| e.ok()) {
                let path = f.path();
                if !path.extension().map(|x| x == "jsonl").unwrap_or(false) {
                    continue;
                }
                let stem = path
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_string();
                if !stem.starts_with(prefix) {
                    continue;
                }
                let Some((file, identity)) = open_claude_dump_file(&path) else {
                    continue;
                };
                // Cache one probe per physical file, even for non-renderable sidecars.
                // Keep the discovered account/project path internal to the dump.
                let source = sources.entry(identity).or_insert_with(|| {
                    claude_dump_has_turn(BufReader::new(file), include_tools).then(|| {
                        ClaudeDumpSource {
                            path,
                            matching_ids: BTreeSet::new(),
                        }
                    })
                });
                if let Some(source) = source {
                    source.matching_ids.insert(stem);
                }
            }
        }
    }
    sources
        .into_iter()
        .filter_map(|(identity, source)| source.map(|source| (identity, source)))
        .collect()
}

fn dump_codex_sessions(prefix: &str) -> Vec<(String, String, Vec<Turn>)> {
    let files = codex_rollout_files(i64::MIN);
    let mut found: BTreeMap<String, Vec<Turn>> = BTreeMap::new();
    for path in files {
        let session_full = codex_session_id(&path);
        if !session_full.starts_with(prefix) {
            continue;
        }
        let turns = found.entry(session_full).or_default();
        for msg in codex_messages(&path, i64::MIN..i64::MAX) {
            let role = match msg.role.as_str() {
                "user" => "you",
                "assistant" => "codex",
                _ => continue,
            };
            turns.push(Turn {
                timestamp_ms: msg.timestamp_ms,
                role: role.to_string(),
                text: msg.text,
            });
        }
    }
    found
        .into_iter()
        .map(|(sid, turns)| ("Codex".to_string(), sid, turns))
        .collect()
}

fn dump_opencode_sessions(prefix: &str) -> Vec<(String, String, Vec<Turn>)> {
    let storage = opencode_storage();
    let session_dir = storage.join("session");
    let mut found: BTreeMap<String, Vec<Turn>> = BTreeMap::new();
    let session_dirs = match fs::read_dir(&session_dir) {
        Ok(rd) => rd,
        Err(_) => return Vec::new(),
    };
    for sess_entry in session_dirs.filter_map(|e| e.ok()) {
        let sess_path = sess_entry.path();
        if !sess_path.is_dir() {
            continue;
        }
        let json_files = match fs::read_dir(&sess_path) {
            Ok(rd) => rd,
            Err(_) => continue,
        };
        for jf in json_files.filter_map(|e| e.ok()) {
            if !jf.path().extension().map(|x| x == "json").unwrap_or(false) {
                continue;
            }
            let content = match fs::read_to_string(jf.path()) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let sess: OpenCodeSession = match serde_json::from_str(&content) {
                Ok(s) => s,
                Err(_) => continue,
            };
            let sess_id = match sess.id {
                Some(id) => id,
                None => continue,
            };
            if !sess_id.starts_with(prefix) {
                continue;
            }
            let msg_dir = storage.join("message").join(&sess_id);
            let msg_files = match fs::read_dir(&msg_dir) {
                Ok(rd) => rd,
                Err(_) => continue,
            };
            let turns = found.entry(sess_id).or_default();
            for mf in msg_files.filter_map(|e| e.ok()) {
                let name_ok = mf
                    .file_name()
                    .to_str()
                    .map(|n| n.starts_with("msg_") && n.ends_with(".json"))
                    .unwrap_or(false);
                if !name_ok {
                    continue;
                }
                let mc = match fs::read_to_string(mf.path()) {
                    Ok(c) => c,
                    Err(_) => continue,
                };
                let msg: OpenCodeMessage = match serde_json::from_str(&mc) {
                    Ok(m) => m,
                    Err(_) => continue,
                };
                let role = match msg.role.as_deref() {
                    Some("user") => "you",
                    Some("assistant") => "opencode",
                    _ => continue,
                };
                let ts_ms = msg.time.as_ref().and_then(|t| t.created).unwrap_or(0);
                let msg_id = match msg.id {
                    Some(id) => id,
                    None => continue,
                };
                let part_dir = storage.join("part").join(&msg_id);
                let text = opencode_part_text(&part_dir);
                if text.is_empty() {
                    continue;
                }
                turns.push(Turn {
                    timestamp_ms: ts_ms,
                    role: role.to_string(),
                    text,
                });
            }
        }
    }
    found
        .into_iter()
        .map(|(sid, turns)| ("OpenCode".to_string(), sid, turns))
        .collect()
}

fn dump_antigravity_sessions(
    files: Vec<(String, PathBuf)>,
    prefix: &str,
    include_tools: bool,
) -> Vec<(String, String, Vec<Turn>)> {
    let mut found: BTreeMap<String, Vec<Turn>> = BTreeMap::new();
    for (session_full, path) in files {
        if !session_full.starts_with(prefix) {
            continue;
        }
        let turns = found.entry(session_full).or_default();
        // Dump still treats an unreadable body as empty after discovery.
        for msg in antigravity_messages(&path, include_tools).unwrap_or_default() {
            let role = match msg.role.as_str() {
                "user" => "you",
                "assistant" => "antigravity",
                _ => continue,
            };
            turns.push(Turn {
                timestamp_ms: msg.timestamp_ms,
                role: role.to_string(),
                text: msg.text,
            });
        }
    }
    found
        .into_iter()
        .map(|(sid, turns)| ("Antigravity".to_string(), sid, turns))
        .collect()
}

fn run_dump(
    prefix: &str,
    include_tools: bool,
    tool_filter: Option<&str>,
    json: bool,
) -> Result<(), String> {
    if prefix.is_empty() {
        eprintln!("Session prefix must not be empty");
        std::process::exit(1);
    }

    let antigravity_files = if matches_antigravity_tool(tool_filter) {
        // Incomplete discovery cannot establish uniqueness. Check before
        // reading candidate bodies, preferring full files without an mtime cutoff.
        let discovery = discover_antigravity_transcripts(i64::MIN, true, Some(prefix), false);
        check_antigravity_coverage(discovery.error)?;
        discovery.files
    } else {
        Vec::new()
    };

    let want = |label: &str| {
        tool_filter
            .map(|t| t.eq_ignore_ascii_case(label))
            .unwrap_or(true)
    };
    let mut claude_sources = if want("claude") {
        discover_claude_dump_sources(prefix, include_tools)
    } else {
        Vec::new()
    };
    // Other providers still eagerly read candidates using their existing dump rules.
    let mut candidates = Vec::new();
    if want("codex") {
        candidates.extend(dump_codex_sessions(prefix));
    }
    if want("opencode") {
        candidates.extend(dump_opencode_sessions(prefix));
    }
    candidates.extend(dump_antigravity_sessions(
        antigravity_files,
        prefix,
        include_tools,
    ));

    candidates.retain(|(_, _, turns)| !turns.is_empty());

    let match_count = candidates.len() + claude_sources.len();
    if match_count == 0 {
        eprintln!("No session found matching prefix '{}'", prefix);
        std::process::exit(1);
    }
    if match_count > 1 {
        // Count all matching IDs, including aliases, to identify collisions by stem.
        let mut claude_id_counts = BTreeMap::new();
        for (_, source) in &claude_sources {
            for id in &source.matching_ids {
                *claude_id_counts.entry(id).or_insert(0) += 1;
            }
        }
        let duplicate_claude_ids = claude_id_counts.values().any(|&count| count > 1);
        if duplicate_claude_ids {
            eprintln!(
                "Prefix '{prefix}' matches {match_count} sessions across multiple source locations; \
                 a longer prefix cannot separate identical Claude IDs:"
            );
        } else {
            eprintln!("Prefix '{prefix}' matches {match_count} sessions; be more specific:");
        }
        for (id, count) in claude_id_counts {
            if count > 1 {
                eprintln!("  {id} (Claude, {count} source locations)");
            } else {
                eprintln!("  {id} (Claude)");
            }
        }
        for (tool, sid, turns) in &candidates {
            eprintln!("  {} ({}, {} turns)", sid, tool, turns.len());
        }
        if duplicate_claude_ids {
            eprintln!("Temporarily move the other copies out of Claude's projects directories, then retry.");
        }
        std::process::exit(1);
    }

    let (tool, session_full, mut turns) = if let Some((identity, source)) = claude_sources.pop() {
        // Pick a stable display ID when several names match for the same file.
        let session_id = source.matching_ids.into_iter().next().unwrap();
        // Materialize only the selected source; don't read a replacement at the same path.
        let turns = open_claude_dump_file(&source.path)
            .filter(|(_, current_identity)| *current_identity == identity)
            .map(|(file, _)| {
                claude_dump_turns(BufReader::new(file), include_tools).collect::<Vec<_>>()
            })
            .filter(|turns| !turns.is_empty());
        let Some(turns) = turns else {
            eprintln!(
                "Could not read the Claude transcript for session '{session_id}'; retry the dump"
            );
            std::process::exit(1);
        };
        ("Claude".to_string(), session_id, turns)
    } else {
        candidates.pop().unwrap()
    };
    turns.sort_by_key(|t| t.timestamp_ms);

    if json {
        let output = serde_json::json!({
            "session": session_full,
            "tool": tool,
            "turns": turns.iter().map(|t| {
                let dt = ms_to_hkt(t.timestamp_ms);
                serde_json::json!({
                    "timestamp": t.timestamp_ms,
                    "date": dt.format("%Y-%m-%d").to_string(),
                    "time": dt.format("%H:%M").to_string(),
                    "role": t.role,
                    "content": t.text,
                })
            }).collect::<Vec<_>>(),
        });
        println!("{}", serde_json::to_string_pretty(&output).unwrap());
    } else {
        println!("Session: {} ({})", session_full, tool);
        println!("Turns: {}", turns.len());
        println!();
        for t in &turns {
            let dt = ms_to_hkt(t.timestamp_ms);
            println!(
                "[{} {}] {}:",
                dt.format("%Y-%m-%d"),
                dt.format("%H:%M"),
                t.role
            );
            println!("{}", t.text);
            println!();
        }
    }
    Ok(())
}

// --- Display ---

fn print_scan(prompts: &[Prompt], date_str: &str, full: bool) {
    let mut sessions: BTreeMap<String, SessionInfo> = BTreeMap::new();
    for p in prompts {
        let entry = sessions.entry(p.session_full.clone()).or_insert_with(|| {
            let dt = ms_to_hkt(p.timestamp_ms);
            SessionInfo {
                count: 0,
                first: dt,
                last: dt,
                tool: p.tool.clone(),
                id_short: p.session.clone(),
            }
        });
        entry.count += 1;
        let dt = ms_to_hkt(p.timestamp_ms);
        if dt < entry.first {
            entry.first = dt;
        }
        if dt > entry.last {
            entry.last = dt;
        }
    }

    let mut sorted_sessions: Vec<&SessionInfo> = sessions.values().collect();
    sorted_sessions.sort_by_key(|s| s.first);

    println!("Date: {} (HKT)", date_str);
    println!(
        "Total: {} prompts across {} sessions",
        prompts.len(),
        sessions.len()
    );
    println!();

    if let (Some(first), Some(last)) = (sorted_sessions.first(), sorted_sessions.last()) {
        println!(
            "Time range: {} - {}",
            first.first.format("%H:%M"),
            last.last.format("%H:%M")
        );
        println!();
    }

    println!("Sessions:");
    for s in &sorted_sessions {
        println!(
            "  [{}] {:3} prompts ({}-{}) - {}",
            s.id_short,
            s.count,
            s.first.format("%H:%M"),
            s.last.format("%H:%M"),
            s.tool
        );
    }
    println!();

    let display_prompts = if full {
        prompts.to_vec()
    } else {
        let start = if prompts.len() > 50 {
            prompts.len() - 50
        } else {
            0
        };
        prompts[start..].to_vec()
    };

    let label = if full {
        "All prompts:".to_string()
    } else {
        format!("Recent prompts (last {}):", display_prompts.len())
    };
    println!("{}", label);

    for p in &display_prompts {
        let preview: String = p
            .prompt
            .chars()
            .take(80)
            .collect::<String>()
            .replace('\n', " ");
        let ellipsis = if p.prompt.len() > 80 { "..." } else { "" };
        println!(
            "  {} [{}] ({}) {}{}",
            p.time_str, p.session, p.tool, preview, ellipsis
        );
    }
}

fn print_search(
    results: &QueryResults<SearchMatch>,
    pattern: &str,
    days: u32,
    deep: bool,
    role_filter: Option<&str>,
    session_filter: Option<&str>,
    full: bool,
) {
    let mode = if deep {
        "full transcripts"
    } else {
        "prompts only"
    };
    let mut filters = String::new();
    if let Some(r) = role_filter {
        filters.push_str(&format!(", role={}", r));
    }
    if let Some(s) = session_filter {
        filters.push_str(&format!(", session={}", s));
    }
    println!(
        "Search: \"{}\" (last {} days, {}{})",
        pattern, days, mode, filters
    );

    let matches = &results.rows;
    if matches.is_empty() {
        if results.antigravity_error.is_some() {
            println!("No matches in the sources searched.");
        } else {
            println!("No matches found.");
        }
        return;
    }

    let mut by_date: BTreeMap<String, Vec<&SearchMatch>> = BTreeMap::new();
    for m in matches {
        by_date.entry(m.date.clone()).or_default().push(m);
    }

    println!(
        "Found {} matches across {} days\n",
        matches.len(),
        by_date.len()
    );

    for (date, day_matches) in by_date.iter().rev() {
        println!("  {}:", date);
        let mut sorted = day_matches.clone();
        sorted.sort_by_key(|m| m.timestamp_ms);
        for m in sorted {
            let role_tag = if deep {
                format!("({})", m.role)
            } else {
                String::new()
            };
            if full {
                println!("    {} [{}] {:9}", m.time_str, m.session, role_tag);
                for line in m.snippet.lines() {
                    println!("      {}", line);
                }
                println!();
            } else {
                println!(
                    "    {} [{}] {:9} {}",
                    m.time_str, m.session, role_tag, m.snippet
                );
            }
        }
        println!();
    }
}

fn print_json_scan(prompts: &[Prompt], date_str: &str) {
    let sessions: BTreeMap<String, usize> = {
        let mut map = BTreeMap::new();
        for p in prompts {
            *map.entry(p.session_full.clone()).or_insert(0) += 1;
        }
        map
    };

    let output = serde_json::json!({
        "date": date_str,
        "total": prompts.len(),
        "sessions": sessions.len(),
        "prompts": prompts.iter().map(|p| {
            serde_json::json!({
                "time": p.time_str,
                "timestamp": p.timestamp_ms,
                "session": p.session,
                "prompt": p.prompt,
                "tool": p.tool,
            })
        }).collect::<Vec<_>>(),
    });
    println!("{}", serde_json::to_string_pretty(&output).unwrap());
}

fn print_json_search(matches: &[SearchMatch], full: bool) {
    let output: Vec<_> = matches
        .iter()
        .map(|m| {
            let mut obj = serde_json::json!({
                "date": m.date,
                "time": m.time_str,
                "timestamp": m.timestamp_ms,
                "session": m.session,
                "role": m.role,
                "tool": m.tool,
            });
            let key = if full { "content" } else { "snippet" };
            obj[key] = serde_json::Value::String(m.snippet.clone());
            obj
        })
        .collect();
    println!("{}", serde_json::to_string_pretty(&output).unwrap());
}

// --- Main ---

fn main() {
    if let Err(message) = run(Cli::parse()) {
        eprintln!("{message}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<(), String> {
    match cli.command {
        Some(Commands::Search {
            pattern,
            days,
            prompts_only,
            tool,
            role,
            session,
            full,
            json,
        }) => {
            let deep = !prompts_only;
            let (start_ms, end_ms) = search_range_ms(days).ok_or_else(|| {
                format!("Invalid --days value {days}: search window out of range. Use fewer days.")
            })?;

            let t0 = Instant::now();

            let results = if deep {
                search_transcripts(
                    &pattern,
                    start_ms,
                    end_ms,
                    tool.as_deref(),
                    role.as_deref(),
                    session.as_deref(),
                    full,
                )
            } else {
                search_prompts(
                    &pattern,
                    start_ms,
                    end_ms,
                    tool.as_deref(),
                    role.as_deref(),
                    session.as_deref(),
                    full,
                )
            };

            let elapsed = t0.elapsed();

            if json {
                print_json_search(&results.rows, full);
            } else {
                print_search(
                    &results,
                    &pattern,
                    days,
                    deep,
                    role.as_deref(),
                    session.as_deref(),
                    full,
                );
                println!("({:.1}s)", elapsed.as_secs_f64());
            }
            check_antigravity_coverage(results.antigravity_error)?;
        }
        Some(Commands::Dump {
            session,
            include_tools,
            tool,
            json,
        }) => {
            run_dump(&session, include_tools, tool.as_deref(), json)?;
        }
        None => {
            let date = &cli.date;
            let date_error = |error| match error {
                DateRangeError::InvalidDate => {
                    format!("Invalid date format: {date}. Use YYYY-MM-DD.")
                }
                DateRangeError::UnrepresentableDate => {
                    format!("Invalid date: {date} has no representable Hong Kong day. Choose another date.")
                }
            };
            let date_str = resolve_date(date).map_err(date_error)?;
            let (start_ms, end_ms) = date_to_range_ms(&date_str).map_err(date_error)?;
            let results = scan_history(start_ms, end_ms, cli.tool.as_deref());

            if cli.json {
                print_json_scan(&results.rows, &date_str);
            } else {
                print_scan(&results.rows, &date_str, cli.full);
            }
            check_antigravity_coverage(results.antigravity_error)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::env;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempJsonl(PathBuf);

    impl Drop for TempJsonl {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    fn temp_jsonl(body: &str) -> TempJsonl {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = env::temp_dir().join(format!(
            "anam-unit-{}-{:?}-{}.jsonl",
            std::process::id(),
            std::thread::current().id(),
            nanos
        ));
        fs::write(&path, body).unwrap();
        TempJsonl(path)
    }

    #[test]
    fn contains_bytes_finds_subslices() {
        assert!(contains_bytes(b"", b""));
        assert!(contains_bytes(b"abc", b""));
        assert!(contains_bytes(b"abc", b"a"));
        assert!(contains_bytes(b"abc", b"abc"));
        assert!(contains_bytes(b"aaab", b"aab"));
        assert!(contains_bytes(b"\xff\0abc", b"\xff\0"));
        assert!(!contains_bytes(b"", b"a"));
        assert!(!contains_bytes(b"ab", b"abc"));
        assert!(!contains_bytes(b"aba", b"ac"));
    }

    // --- claude_config_dirs ---

    #[test]
    fn claude_config_dirs_discovers_dedupes_and_sorts() {
        let home = env::temp_dir().join(format!(
            "anam-unit-claude-dirs-{}-{:?}-{}",
            std::process::id(),
            std::thread::current().id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(home.join(".claude")).unwrap();
        fs::create_dir_all(home.join(".claude-account2")).unwrap();
        // Plain files in home that are NOT config dirs.
        fs::write(home.join(".claude.json"), "{}").unwrap();
        fs::write(home.join(".claude_called"), "").unwrap();
        fs::write(home.join(".claude.json.tmp.12345"), "{}").unwrap();
        // A symlink alias of a real config dir must dedupe away after
        // canonicalization, so its sessions are read once.
        #[cfg(unix)]
        std::os::unix::fs::symlink(home.join(".claude-account2"), home.join(".claude-alias"))
            .unwrap();

        let dirs = claude_config_dirs(&home);

        let canon_home = fs::canonicalize(&home).unwrap();
        assert_eq!(
            dirs,
            vec![
                canon_home.join(".claude"),
                canon_home.join(".claude-account2"),
            ]
        );

        let _ = fs::remove_dir_all(&home);
    }

    // --- date_to_range_ms ---

    #[test]
    fn date_to_range_ms_hkt_midnight_exclusive_end() {
        let (start, end) = date_to_range_ms("2026-02-21").unwrap();
        assert_eq!(start, 1_771_603_200_000);
        assert_eq!(end, 1_771_689_600_000);
        assert_eq!(end - start, 86_400_000);
        assert_eq!(
            ms_to_hkt(start).format("%Y-%m-%d %H:%M:%S %:z").to_string(),
            "2026-02-21 00:00:00 +08:00"
        );
        assert_eq!(
            ms_to_hkt(end).format("%Y-%m-%d %H:%M:%S %:z").to_string(),
            "2026-02-22 00:00:00 +08:00"
        );
    }

    #[test]
    fn date_to_range_ms_leap_day() {
        let (start, end) = date_to_range_ms("2024-02-29").unwrap();
        assert_eq!(start, 1_709_136_000_000);
        assert_eq!(end - start, 86_400_000);
        assert_eq!(
            ms_to_hkt(start).format("%Y-%m-%d").to_string(),
            "2024-02-29"
        );
    }

    #[test]
    fn date_to_range_ms_rejects_non_iso() {
        assert_eq!(date_to_range_ms("today"), Err(DateRangeError::InvalidDate));
    }

    // --- resolve_date ---

    #[test]
    fn resolve_date_literal_passthrough() {
        assert_eq!(resolve_date("2026-02-21").unwrap(), "2026-02-21");
    }

    #[test]
    fn resolve_date_today_and_yesterday_are_hkt_calendar_days() {
        let today = resolve_date("today").unwrap();
        let yesterday = resolve_date("yesterday").unwrap();
        let today_d = NaiveDate::parse_from_str(&today, "%Y-%m-%d").unwrap();
        let yesterday_d = NaiveDate::parse_from_str(&yesterday, "%Y-%m-%d").unwrap();
        assert_eq!(today_d - yesterday_d, Duration::days(1));
        let now_hkt = Utc::now().with_timezone(&hkt()).date_naive();
        assert_eq!(today_d, now_hkt);
    }

    // --- ms_to_hkt ---

    #[test]
    fn ms_to_hkt_known_instant_and_millis() {
        let dt = ms_to_hkt(1_771_603_200_000);
        assert_eq!(dt.offset().local_minus_utc(), HKT_OFFSET);
        assert_eq!(
            dt.format("%Y-%m-%d %H:%M:%S").to_string(),
            "2026-02-21 00:00:00"
        );
        let dt = ms_to_hkt(1_771_603_200_500);
        assert_eq!(dt.timestamp_subsec_millis(), 500);
    }

    #[test]
    fn ms_to_hkt_unix_epoch_is_eight_am_hkt() {
        let dt = ms_to_hkt(0);
        assert_eq!(
            dt.format("%Y-%m-%d %H:%M:%S %:z").to_string(),
            "1970-01-01 08:00:00 +08:00"
        );
    }

    #[test]
    fn ms_to_hkt_negative_millis_convert_not_now() {
        // -1500 ms is 1969-12-31 23:59:58.500 UTC = 1970-01-01 07:59:58.500 HKT.
        let got = ms_to_hkt(-1500);
        assert_eq!(
            got.format("%Y-%m-%d %H:%M:%S%.3f %:z").to_string(),
            "1970-01-01 07:59:58.500 +08:00"
        );
        let now_year = Utc::now().with_timezone(&hkt()).format("%Y").to_string();
        assert_ne!(got.format("%Y").to_string(), now_year);
    }

    #[test]
    fn ms_to_hkt_out_of_range_clamps_to_unix_epoch() {
        // Unrepresentable millis clamp to Unix epoch, not Utc::now().
        let got = ms_to_hkt(i64::MAX);
        assert_eq!(
            got.format("%Y-%m-%d %H:%M:%S %:z").to_string(),
            "1970-01-01 08:00:00 +08:00"
        );
        let now_year = Utc::now().with_timezone(&hkt()).format("%Y").to_string();
        assert_ne!(got.format("%Y").to_string(), now_year);
    }

    // --- matches_role ---

    #[test]
    fn matches_role_aliases() {
        assert!(matches_role("you", "you"));
        assert!(matches_role("you", "user"));
        assert!(matches_role("you", "me"));
        assert!(matches_role("you", "YOU"));
        assert!(!matches_role("claude", "you"));

        assert!(matches_role("claude", "claude"));
        assert!(matches_role("claude", "assistant"));
        assert!(matches_role("claude", "ai"));
        // claude/assistant/ai are Claude-specific, not a family matcher.
        assert!(!matches_role("opencode", "claude"));
        assert!(!matches_role("codex", "assistant"));
        assert!(!matches_role("opencode", "ai"));
        assert!(!matches_role("codex", "claude"));

        assert!(matches_role("opencode", "opencode"));
        assert!(!matches_role("claude", "opencode"));
        assert!(!matches_role("codex", "opencode"));

        assert!(matches_role("codex", "codex"));
        assert!(!matches_role("claude", "codex"));

        assert!(matches_role("antigravity", "antigravity"));
        assert!(matches_role("antigravity", "agy"));
        assert!(matches_role("ANTIGRAVITY", "AgY"));
        assert!(!matches_role("claude", "antigravity"));
        assert!(!matches_role("codex", "agy"));
        assert!(!matches_role("you", "antigravity"));
        // assistant/ai stay Claude-only, never matching Antigravity turns.
        assert!(!matches_role("antigravity", "assistant"));
        assert!(!matches_role("antigravity", "ai"));

        assert!(matches_role("tool", "TOOL"));
        assert!(!matches_role("you", "human"));

        // Filter and stored role are both case-insensitive.
        assert!(matches_role("You", "you"));
        assert!(matches_role("CLAUDE", "Assistant"));
        assert!(matches_role("OpenCode", "OPENCODE"));
    }

    // --- make_snippet ---

    #[test]
    fn make_snippet_short_string_is_unchanged() {
        assert_eq!(make_snippet("short", 0, 5), "short");
        assert_eq!(make_snippet("", 0, 0), "");
    }

    #[test]
    fn make_snippet_adds_ellipses_and_flattens_newlines() {
        let text = "x".repeat(200);
        let snippet = make_snippet(&text, 100, 105);
        assert!(snippet.starts_with("..."));
        assert!(snippet.ends_with("..."));

        let text = "line1\nline2 MATCH line3";
        let start = text.find("MATCH").unwrap();
        let snippet = make_snippet(text, start, start + 5);
        assert!(snippet.contains("line1 line2 MATCH line3"));
        assert!(!snippet.contains('\n'));
    }

    #[test]
    fn make_snippet_walks_off_cjk_char_boundaries() {
        let prefix = "字".repeat(14);
        let suffix = "字".repeat(30);
        let text = format!("{prefix}TARGET{suffix}");
        let start = text.find("TARGET").unwrap();
        assert!(!text.is_char_boundary(start.saturating_sub(40)));
        let snippet = make_snippet(&text, start, start + 6);
        assert!(snippet.contains("TARGET"));
    }

    #[test]
    fn bounded_preview_clips_a_long_match_without_losing_its_start() {
        let prefix = "前置 context ".repeat(20);
        let matched = format!("MATCH\n{}end-sentinel", "English 中文 🦀 ".repeat(50));
        let text = format!("{prefix}{matched}");
        let snippet = make_snippet(&text, prefix.len(), text.len());

        assert!(snippet.chars().count() <= 100);
        assert!(snippet.starts_with("..."));
        assert!(snippet.ends_with("..."));
        assert!(snippet.contains("MATCH English 中文"));
        assert!(!snippet.contains('\n'));
        assert!(!snippet.contains("end-sentinel"));
    }

    #[test]
    fn bounded_preview_keeps_the_whole_late_match_and_nearby_context() {
        let text = format!("{}before\nTARGET after", "x".repeat(200));
        let start = text.find("TARGET").unwrap();
        let snippet = make_snippet(&text, start, start + "TARGET".len());

        assert_eq!(snippet, format!("...{}before TARGET after", "x".repeat(33)));
    }

    // --- extract_text ---

    #[test]
    fn extract_text_string_blocks_and_skips() {
        assert_eq!(extract_text(&json!("hello")), "hello");
        assert_eq!(
            extract_text(&json!([
                {"type": "text", "text": "a"},
                {"type": "text", "text": "b"}
            ])),
            "a b"
        );
        assert_eq!(
            extract_text(&json!([{"type": "tool_use", "name": "Edit"}])),
            "[tool: Edit]"
        );
        assert_eq!(
            extract_text(&json!([
                {"type": "text", "text": "hi"},
                {"type": "tool_use", "name": "Read"},
                {"type": "tool_result", "content": "ignored"}
            ])),
            "hi [tool: Read]"
        );
        assert_eq!(extract_text(&json!(null)), "");
        assert_eq!(extract_text(&json!({"type": "text", "text": "nope"})), "");
        assert_eq!(extract_text(&json!(["bare string"])), "");
        assert_eq!(
            extract_text(&json!([{"type": "thinking", "thinking": "secret"}])),
            ""
        );
    }

    // --- extract_dump_text ---

    #[test]
    fn extract_dump_text_omits_or_renders_tools() {
        let mixed = json!([
            {"type": "text", "text": "hello"},
            {"type": "tool_use", "name": "Edit", "input": {"path": "a.rs"}},
            {"type": "tool_result", "content": "ok"}
        ]);
        assert_eq!(extract_dump_text(&mixed, false), "hello");
        let with_tools = extract_dump_text(&mixed, true);
        assert!(with_tools.contains("hello"));
        assert!(with_tools.contains("[tool_use: Edit]"));
        assert!(
            with_tools.contains("\"path\":\"a.rs\"") || with_tools.contains("\"path\": \"a.rs\"")
        );
        assert!(with_tools.contains("[tool_result] ok"));
        assert!(with_tools.contains('\n'));
        assert_eq!(extract_dump_text(&json!("plain"), false), "plain");
        assert_eq!(extract_dump_text(&json!(42), true), "");
    }

    #[test]
    fn extract_dump_text_recurses_into_tool_result_blocks() {
        let nested = json!([
            {"type": "tool_result", "content": [{"type": "text", "text": "inner"}]}
        ]);
        assert_eq!(extract_dump_text(&nested, true), "[tool_result] inner");
        assert_eq!(extract_dump_text(&nested, false), "");
    }

    #[test]
    fn claude_dump_probe_stops_at_first_renderable_turn_with_active_tool_filter() {
        let lines = [
            "not JSON",
            r#"{"type":"edit-log"}"#,
            r#"{"type":"user","timestamp":"invalid","message":{"content":"invalid timestamp"}}"#,
            r#"{"type":"assistant","timestamp":"2026-02-21T00:00:00Z","message":{"content":[{"type":"tool_use","name":"Read"}]}}"#,
            r#"{"type":"user","timestamp":"2026-02-21T00:00:01Z","message":{"content":"first text"}}"#,
            r#"{"type":"user","timestamp":"2026-02-21T00:00:02Z","message":{"content":"later text"}}"#,
        ];
        let transcript = lines.join("\n");
        for (include_tools, lines_read) in [(false, 5), (true, 4)] {
            let mut reader = std::io::Cursor::new(transcript.as_bytes());
            assert!(claude_dump_has_turn(&mut reader, include_tools));
            let expected_bytes: usize = lines[..lines_read].iter().map(|line| line.len() + 1).sum();
            assert_eq!(reader.position(), expected_bytes as u64);
        }
    }

    // --- codex_session_id ---

    #[test]
    fn codex_session_id_takes_trailing_uuid() {
        let uuid = "12345678-1234-1234-1234-123456789abc";
        let path = PathBuf::from(format!("/tmp/rollout-2026-02-21T08-00-00-{uuid}.jsonl"));
        assert_eq!(codex_session_id(&path), uuid);
        assert_eq!(
            codex_session_id(Path::new("rollout-short.jsonl")),
            "rollout-short"
        );
        assert_eq!(codex_session_id(Path::new("")), "");
    }

    #[test]
    fn codex_session_id_walks_char_boundary_on_cut() {
        let stem = format!("é{}", "a".repeat(35));
        assert!(stem.len() > 36);
        let cut = stem.len() - 36;
        assert!(!stem.is_char_boundary(cut));
        let id = codex_session_id(&PathBuf::from(format!("{stem}.jsonl")));
        assert!(!id.is_empty());
        assert!(id.is_char_boundary(id.len()));
    }

    // --- synthetic JSONL fixtures per session format ---

    #[test]
    fn claude_history_jsonl_fixture() {
        let line = r#"{"timestamp":1771603200000,"sessionId":"aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee","display":"shown","prompt":"raw"}"#;
        let entry: HistoryEntry = serde_json::from_str(line).unwrap();
        assert_eq!(
            entry.session_id.as_deref(),
            Some("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
        );
        let ts = match &entry.timestamp {
            Some(serde_json::Value::Number(n)) => n.as_i64().unwrap(),
            other => panic!("expected numeric timestamp, got {other:?}"),
        };
        assert_eq!(ts, 1_771_603_200_000);
        assert_eq!(
            entry.display.clone().or(entry.prompt.clone()).as_deref(),
            Some("shown")
        );

        let prompt_only: HistoryEntry = serde_json::from_str(
            r#"{"timestamp":1771603200000,"sessionId":"s","prompt":"only prompt"}"#,
        )
        .unwrap();
        assert_eq!(
            prompt_only.display.or(prompt_only.prompt).as_deref(),
            Some("only prompt")
        );

        // String timestamps deserialize but scan_history only accepts Number.
        let iso: HistoryEntry = serde_json::from_str(
            r#"{"timestamp":"2026-02-21T00:00:00Z","sessionId":"s","prompt":"iso"}"#,
        )
        .unwrap();
        assert!(!matches!(iso.timestamp, Some(serde_json::Value::Number(_))));
    }

    #[test]
    fn claude_transcript_jsonl_fixture() {
        let user: TranscriptEntry = serde_json::from_str(
            r#"{"type":"user","timestamp":"2026-02-21T00:00:00.000Z","sessionId":"sess-1","message":{"content":"plain user"}}"#,
        )
        .unwrap();
        assert_eq!(user.entry_type.as_deref(), Some("user"));
        let text = extract_text(user.message.as_ref().unwrap().content.as_ref().unwrap());
        assert_eq!(text, "plain user");

        let assistant: TranscriptEntry = serde_json::from_str(
            r#"{"type":"assistant","timestamp":"2026-02-21T00:00:01.000Z","sessionId":"sess-1","message":{"content":[{"type":"text","text":"reply"},{"type":"tool_use","name":"Bash"}]}}"#,
        )
        .unwrap();
        let content = assistant.message.unwrap().content.unwrap();
        assert_eq!(extract_text(&content), "reply [tool: Bash]");
        assert_eq!(extract_dump_text(&content, false), "reply");
    }

    #[test]
    fn codex_rollout_jsonl_fixture() {
        let body = concat!(
            r#"{"type":"session_meta","timestamp":"2026-02-21T04:00:00.000Z"}"#,
            "\n",
            r#"{"type":"response_item","timestamp":"2026-02-21T04:00:00.500Z","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"auth middleware"}]}}"#,
            "\n",
            r#"{"type":"response_item","timestamp":"2026-02-21T04:00:01Z","payload":{"type":"message","role":"assistant","content":[{"text":"here is a patch"}]}}"#,
            "\n",
            r#"{"type":"response_item","timestamp":"2026-02-21T04:00:02Z","payload":{"type":"function_call","name":"exec"}}"#,
            "\n",
            r#"{"type":"response_item","timestamp":"2026-02-21T04:00:03Z","payload":{"type":"message","role":"system","content":[{"text":"skip me"}]}}"#,
            "\n",
            r#"{"type":"response_item","timestamp":"2026-02-21T04:00:04Z","payload":{"type":"message","role":"user","content":[{"text":""}]}}"#,
            "\n",
            "not json\n",
        );
        let tmp = temp_jsonl(body);
        let msgs = codex_messages(&tmp.0, i64::MIN..i64::MAX);
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].role, "user");
        assert_eq!(msgs[0].text, "auth middleware");
        assert_eq!(msgs[0].timestamp_ms, 1_771_646_400_500);
        assert_eq!(msgs[0].timestamp_ms % 1000, 500);
        assert_eq!(msgs[1].role, "assistant");
        assert_eq!(msgs[1].text, "here is a patch");
    }

    #[test]
    fn opencode_json_fixtures() {
        let sess: OpenCodeSession = serde_json::from_str(
            r#"{"id":"ses_abc123","time":{"created":1771603200000,"updated":1771603300000},"extra":true}"#,
        )
        .unwrap();
        assert_eq!(sess.id.as_deref(), Some("ses_abc123"));
        assert_eq!(sess.time.as_ref().unwrap().created, Some(1_771_603_200_000));
        assert_eq!(sess.time.as_ref().unwrap().updated, Some(1_771_603_300_000));

        let msg: OpenCodeMessage = serde_json::from_str(
            r#"{"id":"msg_1","role":"user","time":{"created":1771603200000}}"#,
        )
        .unwrap();
        assert_eq!(msg.role.as_deref(), Some("user"));
        assert_eq!(msg.id.as_deref(), Some("msg_1"));

        let part: OpenCodePart =
            serde_json::from_str(r#"{"type":"text","text":"hello from opencode"}"#).unwrap();
        assert_eq!(part.text.as_deref(), Some("hello from opencode"));
    }

    // --- Antigravity ---

    #[test]
    fn extract_antigravity_user_text_unwraps_request_tag() {
        let raw = "<USER_REQUEST>\nfix the login bug\n</USER_REQUEST>\n<ADDITIONAL_METADATA>{\"cwd\":\"/tmp\"}</ADDITIONAL_METADATA>\n<USER_SETTINGS_CHANGE>{\"mode\":\"plan\"}</USER_SETTINGS_CHANGE>";
        assert_eq!(extract_antigravity_user_text(raw), "fix the login bug");

        // Empty request extracts to empty, dropping the metadata blocks.
        assert_eq!(
            extract_antigravity_user_text(
                "<USER_REQUEST>\n</USER_REQUEST>\n<ADDITIONAL_METADATA>x</ADDITIONAL_METADATA>"
            ),
            ""
        );

        // Plain unwrapped strings pass through, trimmed.
        assert_eq!(
            extract_antigravity_user_text("  plain prompt  "),
            "plain prompt"
        );
        assert_eq!(extract_antigravity_user_text(""), "");

        // Opening tag without a closing one falls back to the trimmed raw.
        assert_eq!(
            extract_antigravity_user_text("<USER_REQUEST> dangling"),
            "<USER_REQUEST> dangling"
        );
    }

    #[test]
    fn extract_antigravity_user_text_ends_unclosed_request_at_first_trailer() {
        assert_eq!(
            extract_antigravity_user_text(concat!(
                "<USER_REQUEST>\n  fixture words  \n",
                "<ADDITIONAL_METADATA>fixture metadata</ADDITIONAL_METADATA>",
            )),
            "fixture words"
        );
        assert_eq!(
            extract_antigravity_user_text(concat!(
                "<USER_REQUEST>\n",
                "<USER_SETTINGS_CHANGE>fixture setting</USER_SETTINGS_CHANGE>",
            )),
            ""
        );
        assert_eq!(
            extract_antigravity_user_text(concat!(
                "  <USER_REQUEST>fixture words\r\n",
                "  <USER_SETTINGS_CHANGE>\r\nfixture setting\r\n</USER_SETTINGS_CHANGE>\r\n",
                "<ADDITIONAL_METADATA>fixture metadata</ADDITIONAL_METADATA>",
            )),
            "fixture words"
        );
    }

    #[test]
    fn extract_antigravity_user_text_keeps_tag_examples_in_prompts() {
        let block = "<ADDITIONAL_METADATA>example</ADDITIONAL_METADATA>";
        let body = format!("fixture words\n{block}\nmore words");
        assert_eq!(
            extract_antigravity_user_text(&format!("<USER_REQUEST>\n{body}\n</USER_REQUEST>")),
            body
        );

        let plain = format!("fixture words about <USER_REQUEST>\n{block}");
        assert_eq!(
            extract_antigravity_user_text(&format!("  {plain}  ")),
            plain
        );

        let inline = format!("<USER_REQUEST>\nfixture words about {block}");
        assert_eq!(extract_antigravity_user_text(&inline), inline);

        let ordinary = "<USER_REQUEST>\n<USER_SETTINGS_CHANGE> is a tag name\n<EXAMPLE>x</EXAMPLE>";
        assert_eq!(extract_antigravity_user_text(ordinary), ordinary);
    }

    #[test]
    fn antigravity_messages_parses_and_skips() {
        let body = concat!(
            r#"{"type":"USER_INPUT","created_at":"2026-02-21T04:00:00Z","source":"USER_EXPLICIT","content":"<USER_REQUEST>\nauth middleware please\n</USER_REQUEST>\n<ADDITIONAL_METADATA>meta-secret</ADDITIONAL_METADATA>"}"#,
            "\n",
            r#"{"type":"USER_INPUT","created_at":"2026-02-21T04:00:00.500Z","content":"<USER_REQUEST>no source field</USER_REQUEST>"}"#,
            "\n",
            r#"{"type":"USER_INPUT","created_at":"2026-02-21T04:00:01Z","source":"REPLAYER","content":"<USER_REQUEST>injected</USER_REQUEST>"}"#,
            "\n",
            r#"{"type":"PLANNER_RESPONSE","created_at":"2026-02-21T04:00:02Z","content":"here is the plan"}"#,
            "\n",
            r#"{"type":"PLANNER_RESPONSE","created_at":"2026-02-21T04:00:03Z","content":"","tool_calls":[{"name":"read_file","args":{"path":"a.rs"}}]}"#,
            "\n",
            r#"{"type":"SYSTEM_MESSAGE","created_at":"2026-02-21T04:00:04Z","content":"sys"}"#,
            "\n",
            r#"{"type":"GENERIC","created_at":"2026-02-21T04:00:05Z","content":"gen"}"#,
            "\n",
            r#"{"type":"CHECKPOINT","created_at":"2026-02-21T04:00:06Z"}"#,
            "\n",
            r#"{"type":"ERROR_MESSAGE","created_at":"2026-02-21T04:00:07Z","content":"err"}"#,
            "\n",
            "not json\n",
            r#"{"type":"USER_INPUT","content":"<USER_REQUEST>missing created_at</USER_REQUEST>"}"#,
            "\n",
        );
        let tmp = temp_jsonl(body);

        // Without tools: pure tool-call steps vanish, noise types are ignored,
        // non USER_EXPLICIT sources, malformed lines and timestamp-less
        // entries are skipped.
        let msgs = antigravity_messages(&tmp.0, false).unwrap();
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[0].role, "user");
        assert_eq!(msgs[0].text, "auth middleware please");
        assert!(!msgs[0].text.contains("meta-secret"));
        let expected_ms = DateTime::parse_from_rfc3339("2026-02-21T04:00:00+00:00")
            .unwrap()
            .timestamp()
            * 1000;
        assert_eq!(msgs[0].timestamp_ms, expected_ms);
        assert_eq!(msgs[1].role, "user");
        assert_eq!(msgs[1].text, "no source field");
        assert_eq!(msgs[2].role, "assistant");
        assert_eq!(msgs[2].text, "here is the plan");

        // With tools: the pure tool-call step renders as [tool_call: ...].
        let msgs = antigravity_messages(&tmp.0, true).unwrap();
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[3].role, "assistant");
        assert!(msgs[3].text.contains("[tool_call: read_file]"));
        assert!(msgs[3].text.contains("a.rs"));
    }
}
