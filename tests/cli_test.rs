use predicates::prelude::*;
use std::path::{Path, PathBuf};

/// Every child uses an explicit fixture HOME without inherited overrides.
fn anam(synthetic_home: &Path) -> assert_cmd::Command {
    let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_anam"));
    command.env_clear().env("HOME", synthetic_home);
    assert_cmd::Command::from_std(command)
}

struct PrivateTestHome(PathBuf);

impl PrivateTestHome {
    fn new() -> Self {
        let nanos = chrono::Utc::now()
            .timestamp_nanos_opt()
            .expect("timestamp for synthetic HOME");
        let home = std::env::temp_dir().join(format!(
            "anam-cli-home-{}-{:?}-{nanos}",
            std::process::id(),
            std::thread::current().id(),
        ));
        let mut builder = std::fs::DirBuilder::new();
        // Create only this directory, atomically: a collision must never reuse a home.
        builder.recursive(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder
            .create(&home)
            .expect("create a private synthetic HOME");
        Self(home)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for PrivateTestHome {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// --version is NOT declared on the Cli struct, so it is treated as an unknown
// argument. The binary should exit non-zero and print a usage hint.
#[test]
fn test_version() {
    let home = PrivateTestHome::new();
    anam(home.path())
        .arg("--version")
        .assert()
        .success()
        .stdout(predicate::str::contains("anam"));
}

// --help exits 0 and shows the about text and a Usage line.
#[test]
fn test_help() {
    let home = PrivateTestHome::new();
    anam(home.path())
        .arg("--help")
        .assert()
        .success()
        .stdout(predicate::str::contains("Search AI coding chat history"))
        .stdout(predicate::str::contains("Usage"));
}

// No args: scans today — exits 0 even when no JSONL data files exist.
#[test]
fn test_no_args() {
    let home = PrivateTestHome::new();
    anam(home.path()).assert().success();
}

// `search --help` exits 0 and documents the key flags.
#[test]
fn test_search_help() {
    let home = PrivateTestHome::new();
    anam(home.path())
        .args(["search", "--help"])
        .assert()
        .success()
        .stdout(predicate::str::contains("pattern"))
        .stdout(predicate::str::contains("--days"))
        .stdout(predicate::str::contains("--prompts-only"))
        .stdout(predicate::str::contains("--role"))
        .stdout(predicate::str::contains("Claude turns only"))
        .stdout(predicate::str::contains("--session"));
}

// `search` with no positional pattern: exits non-zero with a clap error
// mentioning the missing argument.
#[test]
fn test_search_missing_pattern() {
    let home = PrivateTestHome::new();
    anam(home.path())
        .arg("search")
        .assert()
        .failure()
        .stderr(predicate::str::contains("pattern").or(predicate::str::contains("required")));
}

// A date argument in the wrong format: exits non-zero and prints "Invalid date".
#[test]
fn test_invalid_date() {
    let home = PrivateTestHome::new();
    anam(home.path())
        .arg("not-a-date")
        .assert()
        .failure()
        .stderr(predicate::str::contains("Invalid date"));
}

fn assert_date_range_argument_error(args: &[&str], diagnostic_parts: &[&str]) {
    let home = PrivateTestHome::new();
    let result = anam(home.path())
        .args(args)
        .assert()
        .code(predicate::eq(1).or(predicate::eq(2)))
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("panicked").not());
    let stderr = String::from_utf8_lossy(&result.get_output().stderr);
    for &part in diagnostic_parts {
        assert!(
            stderr.contains(part),
            "expected {part:?} in stderr: {stderr}"
        );
    }
}

#[test]
fn date_range_input_rejects_unrepresentable_deep_search() {
    assert_date_range_argument_error(
        &["search", "x", "--days", "4294967295"],
        &["--days", "4294967295"],
    );
}

#[test]
fn date_range_input_rejects_unrepresentable_prompts_only_search() {
    assert_date_range_argument_error(
        &["search", "x", "--days", "4294967295", "--prompts-only"],
        &["--days", "4294967295"],
    );
}

#[test]
fn date_range_input_rejects_unrepresentable_hong_kong_midnight() {
    assert_date_range_argument_error(
        &["--json", "--", "-262143-01-01"],
        &["date", "-262143-01-01"],
    );
}

#[test]
fn date_range_input_accepts_representable_signed_boundary_dates() {
    let home = PrivateTestHome::new();
    for date in ["-262143-01-02", "+262142-12-31"] {
        let result = anam(home.path())
            .args(["--json", "--", date])
            .assert()
            .success()
            .stderr(predicate::str::is_empty());
        let output: serde_json::Value =
            serde_json::from_slice(&result.get_output().stdout).unwrap();
        assert_eq!(
            output,
            serde_json::json!({"date": date, "total": 0, "sessions": 0, "prompts": []})
        );
    }
}

#[test]
fn date_range_input_accepts_zero_and_representable_search_horizons() {
    let home = PrivateTestHome::new();
    for days in ["0", "1", "365", "1000000"] {
        for mode in [None, Some("--prompts-only")] {
            anam(home.path())
                .args(["search", "x", "--days", days, "--json"])
                .args(mode)
                .assert()
                .success()
                .stdout("[]\n")
                .stderr(predicate::str::is_empty());
        }
    }
}

// `search` with `--tool` flag: flag is accepted; exits 0 (no data → no matches).
#[test]
fn test_search_tool_filter_accepted() {
    let home = PrivateTestHome::new();
    anam(home.path())
        .args(["search", "anything", "--tool", "Claude", "--days", "1"])
        .assert()
        .success();
}

// `search` with `--role` flag: flag is accepted; exits 0.
#[test]
fn test_search_role_filter_accepted() {
    let home = PrivateTestHome::new();
    anam(home.path())
        .args(["search", "anything", "--role", "you", "--days", "1"])
        .assert()
        .success();
}

// An invalid regex pattern causes the binary to print "Invalid regex" and exit non-zero.
#[test]
fn test_search_invalid_regex() {
    let home = PrivateTestHome::new();
    anam(home.path())
        .args(["search", "[unclosed", "--days", "1"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("Invalid regex"));
}

// `search` with `--full` flag: flag is accepted; exits 0 (no data → no matches).
#[test]
fn test_search_full_flag_accepted() {
    let home = PrivateTestHome::new();
    anam(home.path())
        .args(["search", "anything", "--full", "--days", "1"])
        .assert()
        .success();
}

// `dump --help` exits 0 and documents the key flags.
#[test]
fn test_dump_help() {
    let home = PrivateTestHome::new();
    anam(home.path())
        .args(["dump", "--help"])
        .assert()
        .success()
        .stdout(predicate::str::contains("session"))
        .stdout(predicate::str::contains("--include-tools"))
        .stdout(predicate::str::contains("--json"));
}

// `dump` with no positional session prefix: exits non-zero with a clap error.
#[test]
fn test_dump_missing_session() {
    let home = PrivateTestHome::new();
    anam(home.path())
        .arg("dump")
        .assert()
        .failure()
        .stderr(predicate::str::contains("session").or(predicate::str::contains("required")));
}

// `dump` with a prefix that matches nothing: exits non-zero with a clear message.
#[test]
fn test_dump_no_match() {
    let home = PrivateTestHome::new();
    anam(home.path())
        .args(["dump", "zzzzzzzz-no-such-session"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("No session found"));
}

// `search --json` returns a JSON array containing the matching fixture turn.
#[test]
fn test_search_json_output() {
    let home = PrivateTestHome::new();
    let prompt = "anything in this synthetic transcript";
    write_claude_session(
        home.path(),
        ".claude",
        "json-output",
        "66666666-6666-4666-8666-666666666666",
        prompt,
    );

    let result = anam(home.path())
        .args(["search", "anything", "--days", "1", "--json"])
        .assert()
        .success();
    let rows: Vec<serde_json::Value> = serde_json::from_slice(&result.get_output().stdout)
        .expect("search should print a JSON array");
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0]["tool"], "Claude");
    assert_eq!(rows[0]["role"], "you");
    assert_eq!(rows[0]["snippet"], prompt);
}

#[test]
fn bounded_preview_json_clips_wide_regex_but_full_keeps_the_original_turn() {
    let home = PrivateTestHome::new();
    let text = format!(
        "preview-start\n{}end-sentinel",
        "English 中文 🦀 ".repeat(35)
    );
    let rollouts = home.path().join(".codex/sessions");
    std::fs::create_dir_all(&rollouts).unwrap();
    let turn = serde_json::json!({
        "type": "response_item",
        "timestamp": chrono::Utc::now().to_rfc3339(),
        "payload": {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": text}]
        }
    });
    std::fs::write(
        rollouts.join("rollout-77777777-7777-4777-8777-777777777777.jsonl"),
        turn.to_string(),
    )
    .unwrap();

    for mode in [None, Some("--prompts-only")] {
        let search = |pattern: &str, full: bool| {
            let result = anam(home.path())
                .args([
                    "search", pattern, "--days", "1", "--tool", "Codex", "--json",
                ])
                .args(mode)
                .args(full.then_some("--full"))
                .assert()
                .success();
            let [row]: [serde_json::Value; 1] =
                serde_json::from_slice(&result.get_output().stdout).expect("exactly one match");
            assert_eq!(row["session"], "77777777");
            assert_eq!(row["role"], "you");
            assert_eq!(row["tool"], "Codex");
            row
        };

        let pattern = "(?s)preview-start.*end-sentinel";
        let full = search(pattern, true);
        assert_eq!(full["content"].as_str(), Some(text.as_str()));
        assert!(full.get("snippet").is_none());

        let short = search(pattern, false);
        assert!(short.get("content").is_none());
        let snippet = short["snippet"].as_str().unwrap();
        assert!(snippet.chars().count() <= 100, "{mode:?}: {snippet:?}");
        assert!(snippet.starts_with("preview-start English 中文"));
        assert!(snippet.ends_with("..."));
        assert!(!snippet.contains("end-sentinel"));

        let late = search("end-sentinel", false);
        let late_snippet = late["snippet"].as_str().unwrap();
        assert!(late_snippet.chars().count() <= 100);
        assert!(late_snippet.starts_with("..."));
        assert!(late_snippet.ends_with("end-sentinel"));

        let empty = search("", false);
        let empty_snippet = empty["snippet"].as_str().unwrap();
        assert!(empty_snippet.chars().count() <= 100);
        assert!(empty_snippet.starts_with("preview-start English 中文"));
    }
}

#[test]
fn test_codex_date_scan_keeps_in_day_prompts_after_rollout_mtime_advances() {
    use chrono::{DateTime, Utc};
    use serde_json::{json, Value};
    use std::fs::{self, File};
    use std::io::Write;
    use std::time::{Duration, SystemTime};

    let home = std::env::temp_dir().join(format!(
        "anam-cli-codex-date-{}-{}",
        std::process::id(),
        Utc::now().timestamp_nanos_opt().unwrap(),
    ));
    fs::create_dir(&home).expect("create a fresh synthetic HOME");

    let modified_at = |stamp| SystemTime::from(DateTime::parse_from_rfc3339(stamp).unwrap());
    let in_day_mtime = modified_at("2025-04-08T04:00:00Z");
    let write_rollout = |relative_path: &str, prompts: &[(&str, &str)]| {
        let path = home.join(".codex").join(relative_path);
        fs::create_dir_all(path.parent().unwrap()).expect("create rollout directory");
        let mut file = File::create(path).expect("create rollout");
        for &(timestamp, prompt) in prompts {
            let row = json!({
                "type": "response_item",
                "timestamp": timestamp,
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": prompt}]
                }
            });
            writeln!(file, "{row}").expect("write synthetic turn");
        }
        file.set_modified(in_day_mtime).expect("set in-day mtime");
        file
    };

    let spanning_rollout = write_rollout(
        "sessions/2025/04/07/rollout-2025-04-07T06-00-00-11111111-1111-4111-8111-111111111111.jsonl",
        &[
            ("2025-04-07T15:59:59Z", "before midnight"),
            ("2025-04-07T16:00:00Z", "at midnight"),
            ("2025-04-08T01:00:00Z", "wanted"),
            ("2025-04-08T16:00:00Z", "next midnight"),
            ("2025-04-11T01:00:00Z", "later"),
        ],
    );
    write_rollout(
        "archived_sessions/rollout-2025-04-08T00-30-00-22222222-2222-4222-8222-222222222222.jsonl",
        &[("2025-04-08T00:30:00Z", "archived")],
    );

    let assert_selected_prompts = || {
        let result = anam(&home)
            .args(["2025-04-08", "--tool", "Codex", "--json"])
            .timeout(Duration::from_secs(8))
            .assert()
            .success();
        let output: Value = serde_json::from_slice(&result.get_output().stdout).unwrap();
        let prompts: Vec<_> = output["prompts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["prompt"].as_str().unwrap())
            .collect();
        assert_eq!(prompts, ["at midnight", "archived", "wanted"]);
    };

    // Change only mtime to isolate discovery from message-time filtering.
    assert_selected_prompts();
    spanning_rollout
        .set_modified(modified_at("2025-04-11T04:00:00Z"))
        .expect("advance spanning rollout mtime");
    assert_selected_prompts();
}

#[test]
fn test_opencode_date_scan_includes_prompts_from_spanning_session() {
    use chrono::{DateTime, Duration, Utc};
    use serde_json::json;

    let home = std::env::temp_dir().join(format!(
        "anam-cli-opencode-date-{}-{}",
        std::process::id(),
        Utc::now().timestamp_nanos_opt().unwrap(),
    ));
    std::fs::create_dir(&home).expect("create a fresh synthetic HOME");
    let storage = home.join(".local/share/opencode/storage");

    let start = DateTime::parse_from_rfc3339("2025-04-08T00:00:00+08:00")
        .unwrap()
        .timestamp_millis();
    let day_ms = Duration::days(1).num_milliseconds();
    let midnight_next_day = start + day_ms;
    let midday = start + day_ms / 2;
    let same_day_prompt = start + 1_500;

    // Neither session endpoint is on April 8, but its prompts must still be
    // selected by message time: include midnight, exclude the next midnight.
    write_opencode_date_session(
        &storage,
        "ses_span",
        start - day_ms,
        start + 2 * day_ms,
        &[
            (start - 1, "before"),
            (start, "start"),
            (midday, "middle"),
            (midnight_next_day, "after"),
        ],
    );
    write_opencode_date_session(
        &storage,
        "ses_same",
        start + 1_000,
        start + 2_000,
        &[(same_day_prompt, "same")],
    );

    let result = anam(&home)
        .args(["2025-04-08", "--json", "--tool", "OpenCode"])
        .timeout(std::time::Duration::from_secs(8))
        .assert()
        .success();
    let output: serde_json::Value = serde_json::from_slice(&result.get_output().stdout).unwrap();
    assert_eq!(
        output["prompts"],
        json!([
            {"prompt": "start", "time": "00:00", "timestamp": start, "session": "ses_span", "tool": "OpenCode"},
            {"prompt": "same", "time": "00:00", "timestamp": same_day_prompt, "session": "ses_same", "tool": "OpenCode"},
            {"prompt": "middle", "time": "12:00", "timestamp": midday, "session": "ses_span", "tool": "OpenCode"},
        ]),
        "expected only the requested day's prompts, in timestamp order across sessions"
    );
    assert_eq!(output["total"], 3);
    assert_eq!(output["sessions"], 2);
}

fn write_opencode_date_session(
    storage: &std::path::Path,
    session_id: &str,
    created: i64,
    updated: i64,
    prompts: &[(i64, &str)],
) {
    use serde_json::json;
    use std::fs;

    let write_json = |relative_path: &str, value: serde_json::Value| {
        let path = storage.join(relative_path);
        fs::create_dir_all(path.parent().unwrap()).expect("create fixture directory");
        fs::write(path, value.to_string()).expect("write OpenCode fixture JSON");
    };
    write_json(
        &format!("session/fixture/{session_id}.json"),
        json!({"id": session_id, "time": {"created": created, "updated": updated}}),
    );

    for (index, &(timestamp, prompt)) in prompts.iter().enumerate() {
        let message_id = format!("msg_{session_id}_{index}");
        write_json(
            &format!("message/{session_id}/{message_id}.json"),
            json!({"id": message_id, "role": "user", "time": {"created": timestamp}}),
        );
        write_json(
            &format!("part/{message_id}/1.json"),
            json!({"type": "text", "text": prompt}),
        );
    }
}

const OPENCODE_PART_TYPE_SESSION: &str = "ses_type";

fn opencode_part_type_fixture() -> (PrivateTestHome, chrono::DateTime<chrono::FixedOffset>) {
    use serde_json::json;
    use std::fs;

    let home = PrivateTestHome::new();
    let storage = home.path().join(".local/share/opencode/storage");
    let hkt = chrono::FixedOffset::east_opt(8 * 3600).unwrap();
    let first_turn = (chrono::Utc::now() - chrono::Duration::hours(1)).with_timezone(&hkt);
    let timestamp = first_turn.timestamp_millis();
    let session_id = OPENCODE_PART_TYPE_SESSION;
    let write_json = |relative_path: &str, value: &serde_json::Value| {
        let path = storage.join(relative_path);
        fs::create_dir_all(path.parent().unwrap()).expect("create OpenCode fixture directory");
        fs::write(path, value.to_string()).expect("write OpenCode fixture JSON");
    };

    write_json(
        &format!("session/fixture/{session_id}.json"),
        &json!({"id": session_id, "time": {"created": timestamp, "updated": timestamp + 2}}),
    );

    let hidden_parts = [
        (
            3,
            json!({"type": "reasoning", "text": "hidden-part-reasoning"}),
        ),
        (4, json!({"type": "tool", "text": "hidden-part-tool"})),
        (5, json!({"text": "hidden-part-untyped"})),
        (6, json!({"type": "unknown", "text": "hidden-part-unknown"})),
        (7, json!({"type": null, "text": "hidden-part-null"})),
        (8, json!({"type": 42, "text": "hidden-part-invalid"})),
    ];
    for (id, role, offset, has_conversation) in [
        ("msg_prompt", "user", 0, true),
        ("msg_reply", "assistant", 1, true),
        ("msg_hidden_only", "user", 2, false),
    ] {
        write_json(
            &format!("message/{session_id}/{id}.json"),
            &json!({"id": id, "role": role, "time": {"created": timestamp + offset}}),
        );
        for (number, part) in &hidden_parts {
            write_json(&format!("part/{id}/{number}.json"), part);
        }
        if has_conversation {
            // Lexical order would put 10 before 2; skipped parts must add no separators.
            write_json(
                &format!("part/{id}/2.json"),
                &json!({"type": "text", "text": "alpha"}),
            );
            write_json(
                &format!("part/{id}/10.json"),
                &json!({"type": "text", "text": "omega"}),
            );
        }
    }
    (home, first_turn)
}

#[test]
fn opencode_text_part_type_day_scan_counts_only_conversational_prompts() {
    let (home, first_turn) = opencode_part_type_fixture();
    let date = first_turn.format("%Y-%m-%d").to_string();
    let result = anam(home.path())
        .args([&date, "--tool", "OpenCode", "--full", "--json"])
        .assert()
        .success();
    let output: serde_json::Value = serde_json::from_slice(&result.get_output().stdout).unwrap();
    assert_eq!(
        output,
        serde_json::json!({
            "date": date,
            "total": 1,
            "sessions": 1,
            "prompts": [{
                "time": first_turn.format("%H:%M").to_string(),
                "timestamp": first_turn.timestamp_millis(),
                "session": OPENCODE_PART_TYPE_SESSION,
                "prompt": "alpha omega",
                "tool": "OpenCode",
            }],
        })
    );
}

#[test]
fn opencode_text_part_type_search_renders_only_conversational_rows() {
    let (home, _) = opencode_part_type_fixture();
    for mode in [None, Some("--prompts-only")] {
        for full in [false, true] {
            // An empty pattern would also match a blank row from the skipped-only message.
            let result = anam(home.path())
                .args(["search", "", "--days", "3", "--tool", "OpenCode", "--json"])
                .args(mode)
                .args(full.then_some("--full"))
                .assert()
                .success();
            let rows: Vec<serde_json::Value> =
                serde_json::from_slice(&result.get_output().stdout).unwrap();
            // Search returns the newest match first, unlike dump.
            let expected_roles: &[&str] = if mode.is_some() {
                &["you"]
            } else {
                &["opencode", "you"]
            };
            assert_eq!(
                rows.len(),
                expected_roles.len(),
                "{mode:?}, {full}: {rows:?}"
            );
            let field = if full { "content" } else { "snippet" };
            for (row, role) in rows.iter().zip(expected_roles) {
                assert_eq!(row["role"], *role);
                assert_eq!(row["session"], OPENCODE_PART_TYPE_SESSION);
                assert_eq!(row[field], "alpha omega", "{mode:?}, {full}: {row}");
            }
        }
    }
}

#[test]
fn opencode_text_part_type_search_does_not_match_hidden_markers() {
    let (home, _) = opencode_part_type_fixture();
    for mode in [None, Some("--prompts-only")] {
        anam(home.path())
            .args([
                "search",
                "hidden-part-",
                "--days",
                "3",
                "--tool",
                "OpenCode",
                "--full",
                "--json",
            ])
            .args(mode)
            .assert()
            .success()
            .stdout("[]\n");
    }
}

#[test]
fn opencode_text_part_type_dump_renders_only_conversation_even_with_tools() {
    let (home, _) = opencode_part_type_fixture();
    for mode in [None, Some("--include-tools")] {
        let result = anam(home.path())
            .args([
                "dump",
                OPENCODE_PART_TYPE_SESSION,
                "--tool",
                "OpenCode",
                "--json",
            ])
            .args(mode)
            .assert()
            .success();
        let output: serde_json::Value =
            serde_json::from_slice(&result.get_output().stdout).unwrap();
        assert_eq!(output["session"], OPENCODE_PART_TYPE_SESSION);
        let turns = output["turns"].as_array().unwrap();
        assert_eq!(turns.len(), 2, "{mode:?}: {turns:?}");
        for (turn, role) in turns.iter().zip(["you", "opencode"]) {
            assert_eq!(turn["role"], role);
            assert_eq!(turn["content"], "alpha omega", "{mode:?}: {turn}");
        }
    }
}

// Defect 1 (audit report): OpenCode part files were sorted by raw filename
// bytes, so 12 parts rendered 1,10,11,12,2,… This fixture recreates the
// minimal case (12 parts, user message, dump path) and asserts natural order.
#[test]
fn test_opencode_parts_natural_order() {
    let home = opencode_sandbox("ordtest", "ses_ordtest", "msg_ord1", 12, |i| {
        format!("PART{:02}", i)
    });

    let out = anam(&home)
        .args(["dump", "ses_ordtest", "--json"])
        .output()
        .expect("failed to run anam");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "dump failed: {}{}",
        stdout,
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        stdout.contains(
            "PART01 PART02 PART03 PART04 PART05 PART06 PART07 PART08 PART09 PART10 PART11 PART12"
        ),
        "expected parts in natural 1..12 order, got: {}",
        stdout
    );

    let _ = std::fs::remove_dir_all(&home);
}

// Defect 2 (audit report): OpenCode parts were concatenated with no
// separator, so a regex matched across part boundaries ("pass" + "word123"
// fused into "password123"). The fix joins parts with a single space like
// the Claude/Codex paths.
#[test]
fn test_opencode_parts_no_cross_boundary_match() {
    let home = opencode_sandbox("septest", "ses_septest", "msg_sep1", 2, |i| {
        if i == 1 {
            "pass".to_string()
        } else {
            "word123".to_string()
        }
    });

    // The fused string must NOT match once parts are space-joined.
    let out = anam(&home)
        .args(["search", "password123", "--days", "1", "--json"])
        .output()
        .expect("failed to run anam");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.trim() == "[]",
        "regex must not match across part boundaries, got: {}",
        stdout
    );

    // Positive control: the space-joined text IS searchable as written.
    let out = anam(&home)
        .args(["search", "pass word123", "--days", "1", "--json"])
        .output()
        .expect("failed to run anam");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("pass word123"),
        "space-joined parts should be searchable, got: {}",
        stdout
    );

    let _ = std::fs::remove_dir_all(&home);
}

// Claude Code sessions live in every Claude config dir under HOME: ~/.claude
// plus one ~/.claude-<account> dir per account. This sandbox seeds one user
// session under .claude and one under .claude-account2, then asserts one
// `anam search` reads both config dirs (unique keyword per session).
#[test]
fn test_search_reads_all_claude_config_dirs() {
    let home = claude_config_sandbox("cfgsearch");

    // A keyword unique to the .claude-account2 session is found.
    let out = anam(&home)
        .args(["search", "walrus", "--days", "30", "--json"])
        .output()
        .expect("failed to run anam");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "search failed: {}{}",
        stdout,
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        stdout.contains("22222222") && stdout.contains("walrus"),
        "expected the .claude-account2 session in results, got: {}",
        stdout
    );

    // One search reads BOTH config dirs in a single pass.
    let out = anam(&home)
        .args(["search", "anamcfg", "--days", "30", "--json"])
        .output()
        .expect("failed to run anam");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "search failed: {}{}",
        stdout,
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        stdout.contains("11111111"),
        "expected the .claude session in results, got: {}",
        stdout
    );
    assert!(
        stdout.contains("22222222"),
        "expected the .claude-account2 session in results, got: {}",
        stdout
    );

    let _ = std::fs::remove_dir_all(&home);
}

// `anam dump <prefix>` must reach sessions stored under a non-default
// Claude config dir (~/.claude-account2/projects/...), not just ~/.claude.
#[test]
fn test_dump_reads_second_claude_config_dir() {
    let home = claude_config_sandbox("cfgdump");

    let out = anam(&home)
        .args(["dump", "22222222"])
        .output()
        .expect("failed to run anam");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "dump failed: {}{}",
        stdout,
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        stdout.contains("Session: 22222222-2222-4222-8222-222222222222 (Claude)"),
        "expected the account2 session header, got: {}",
        stdout
    );
    assert!(
        stdout.contains("walrus"),
        "expected the account2 session content, got: {}",
        stdout
    );

    let _ = std::fs::remove_dir_all(&home);
}

const CLAUDE_DUMP_ID: &str = "12345678-1234-4234-8234-123456789abc";
const CLAUDE_DUMP_PREFIX: &str = "12345678";

#[test]
fn claude_dump_identity_rejects_same_id_in_distinct_projects_for_both_output_modes() {
    let home = PrivateTestHome::new();
    let first = "synthetic first source marker";
    let second = "synthetic second source marker";
    write_claude_session(home.path(), ".claude", "primary", CLAUDE_DUMP_ID, first);
    write_claude_session(
        home.path(),
        ".claude-account2",
        "secondary",
        CLAUDE_DUMP_ID,
        second,
    );

    for id in [CLAUDE_DUMP_PREFIX, CLAUDE_DUMP_ID] {
        for mode in [None, Some("--json")] {
            anam(home.path())
                .args(["dump", id])
                .args(mode)
                .assert()
                .failure()
                .stdout(predicate::str::is_empty())
                .stderr(predicate::str::contains("multiple source locations"))
                .stderr(predicate::str::contains(CLAUDE_DUMP_ID))
                .stderr(predicate::str::contains(first).not())
                .stderr(predicate::str::contains(second).not())
                .stderr(predicate::str::contains(home.path().to_str().unwrap()).not());
        }
    }
}

#[test]
fn claude_dump_identity_does_not_merge_byte_identical_copies() {
    let home = PrivateTestHome::new();
    let marker = "synthetic copied source marker";
    write_claude_session(home.path(), ".claude", "original", CLAUDE_DUMP_ID, marker);
    let copy = home.path().join(".claude/projects/copy");
    std::fs::create_dir_all(&copy).unwrap();
    let filename = format!("{CLAUDE_DUMP_ID}.jsonl");
    std::fs::copy(
        home.path()
            .join(".claude/projects/original")
            .join(&filename),
        copy.join(&filename),
    )
    .unwrap();

    anam(home.path())
        .args(["dump", CLAUDE_DUMP_ID, "--tool", "Claude", "--json"])
        .assert()
        .failure()
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("multiple source locations"))
        .stderr(predicate::str::contains(marker).not());
}

#[test]
fn claude_dump_identity_rejects_empty_prefix_even_with_one_session() {
    let home = PrivateTestHome::new();
    write_claude_session(
        home.path(),
        ".claude",
        "only-project",
        CLAUDE_DUMP_ID,
        "synthetic single source marker",
    );

    for tool in [
        None,
        Some("Claude"),
        Some("Codex"),
        Some("OpenCode"),
        Some("agy"),
    ] {
        anam(home.path())
            .args(["dump", ""])
            .args(tool.into_iter().flat_map(|label| ["--tool", label]))
            .assert()
            .failure()
            .stdout(predicate::str::is_empty())
            .stderr(predicate::str::contains("Session prefix must not be empty"));
    }
}

#[cfg(unix)]
#[test]
fn claude_dump_identity_reads_file_aliases_once_and_ignores_sidecar() {
    let home = PrivateTestHome::new();
    let marker = "synthetic aliased source marker";
    write_claude_session(home.path(), ".claude", "original", CLAUDE_DUMP_ID, marker);
    let original = home.path().join(".claude/projects/original");
    let aliases = home.path().join(".claude-account2/projects/aliases");
    std::fs::create_dir_all(&aliases).unwrap();
    let filename = format!("{CLAUDE_DUMP_ID}.jsonl");
    std::os::unix::fs::symlink(original.join(&filename), aliases.join(&filename)).unwrap();
    std::fs::hard_link(
        original.join(&filename),
        original.join(format!("{CLAUDE_DUMP_ID}-hardlink.jsonl")),
    )
    .unwrap();
    std::fs::write(
        aliases.join(format!("{CLAUDE_DUMP_ID}-edit-log.jsonl")),
        r#"{"type":"edit-log"}"#,
    )
    .unwrap();

    let result = anam(home.path())
        .args(["dump", CLAUDE_DUMP_PREFIX, "--json"])
        .assert()
        .success();
    let dump: serde_json::Value = serde_json::from_slice(&result.get_output().stdout).unwrap();
    assert_eq!(dump["session"], CLAUDE_DUMP_ID);
    let turns = dump["turns"].as_array().unwrap();
    assert_eq!(turns.len(), 1);
    assert_eq!(turns[0]["content"], marker);
}

struct ClaudeSearchFixture(std::path::PathBuf);

impl ClaudeSearchFixture {
    fn new(files: &[(&str, &str)]) -> Self {
        let now = chrono::Utc::now();
        let home = std::env::temp_dir().join(format!(
            "anam-cli-claude-search-{}-{:?}-{}",
            std::process::id(),
            std::thread::current().id(),
            now.timestamp_nanos_opt().unwrap(),
        ));
        let dir = home.join(".claude/projects/test-project");
        std::fs::create_dir_all(&dir).unwrap();
        let timestamp = now.to_rfc3339();
        for (file, body) in files {
            std::fs::write(dir.join(file), body.replace("@timestamp@", &timestamp)).unwrap();
        }
        Self(home)
    }

    fn assert_matches(&self, args: &[&str], expected: &[(&str, &str)]) {
        let result = anam(&self.0)
            .args(["search", ".", "--json"])
            .args(args)
            .assert()
            .success()
            .stderr(predicate::str::is_empty());
        let rows: Vec<serde_json::Value> =
            serde_json::from_slice(&result.get_output().stdout).unwrap();
        let mut matches: Vec<_> = rows
            .iter()
            .map(|row| {
                assert_eq!(row["tool"], "Claude");
                (
                    row["role"].as_str().unwrap(),
                    row["snippet"].as_str().unwrap(),
                )
            })
            .collect();
        matches.sort_unstable();
        let mut expected = expected.to_vec();
        expected.sort_unstable();
        assert_eq!(matches, expected);
    }
}

impl Drop for ClaudeSearchFixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn test_claude_search_cross_file_session_with_noise() {
    let mixed = r#"{"type":"progress","sessionId":"aaaa1111-0000-0000-0000-000000000001","data":{"output":"@payload@"},"timestamp":"@timestamp@"}
{"type":"progress","sessionId":"unrelated","data":{"output":"@payload@"},"timestamp":"@timestamp@"}
{"type":"user","sessionId":"unrelated","timestamp":"@timestamp@","message":{"content":"same file, wrong session: aaaa1111"}}
{"type":"user","sessionId":"aaaa1111-0000-0000-0000-000000000001","timestamp":"@timestamp@","message":{"content":"cross-file match"}}"#
        .replace("@payload@", &"x".repeat(1024 * 1024));
    let fixture = ClaudeSearchFixture::new(&[
        ("bbbb2222-other.jsonl", &mixed),
        (
            "unrelated.jsonl",
            r#"{"type":"assistant","sessionId":"unrelated","timestamp":"@timestamp@","message":{"content":"other file, wrong session"}}"#,
        ),
    ]);
    fixture.assert_matches(&["--session", "aaaa1111"], &[("you", "cross-file match")]);
}

#[test]
fn test_claude_search_session_falls_back_to_stem() {
    let fixture = ClaudeSearchFixture::new(&[(
        "cccc3333-fallback.jsonl",
        r#"{"type":"user","timestamp":"@timestamp@","message":{"content":"missing session ID"}}
{"type": "assistant","sessionId": "","timestamp":"@timestamp@","message":{"content":"empty session ID"}}
{"type":"user","sessionId":"different","timestamp":"@timestamp@","message":{"content":"explicit ID overrides stem"}}"#,
    )]);
    fixture.assert_matches(
        &["--session", "cccc3333"],
        &[
            ("you", "missing session ID"),
            ("claude", "empty session ID"),
        ],
    );
}

#[test]
fn test_claude_search_stem_match_skips_unrelated_claude_files() {
    let fixture = ClaudeSearchFixture::new(&[
        (
            "eeee5555-main.jsonl",
            r#"{"type":"user","sessionId":"eeee5555-main","timestamp":"@timestamp@","message":{"content":"stem-owned turn"}}"#,
        ),
        (
            "ffff6666-other.jsonl",
            r#"{"type":"user","sessionId":"eeee5555-main","timestamp":"@timestamp@","message":{"content":"unrelated file turn"}}"#,
        ),
    ]);
    fixture.assert_matches(&["--session", "eeee5555"], &[("you", "stem-owned turn")]);
}

#[test]
fn explicit_claude_stem_mtime_shifts_leave_only_in_range_turns() {
    use chrono::{Duration, FixedOffset, Utc};
    use serde_json::{json, Value};
    use std::fs::{self, File};
    use std::io::Write;
    use std::time::SystemTime;

    let home = PrivateTestHome::new();
    let project = home.path().join(".claude/projects/test-project");
    fs::create_dir_all(&project).unwrap();
    let session = "abcd1234-0000-4000-8000-000000000001";
    let prefix = "abcd1234";
    let mut transcript = File::create(project.join(format!("{session}.jsonl"))).unwrap();
    let now = Utc::now();
    let hkt = FixedOffset::east_opt(8 * 3600).unwrap();
    // An hour ago stays within the two-day window even near HKT midnight.
    let wanted_at = (now - Duration::hours(1)).with_timezone(&hkt);
    for (timestamp, text) in [
        (wanted_at, "mtime regression wanted"),
        (wanted_at - Duration::days(20), "mtime regression too old"),
    ] {
        let turn = json!({
            "type": "user",
            "sessionId": session,
            "timestamp": timestamp.to_rfc3339(),
            "message": {"content": text},
        });
        writeln!(transcript, "{turn}").unwrap();
    }
    let expected = json!([{
        "date": wanted_at.format("%Y-%m-%d").to_string(),
        "time": wanted_at.format("%H:%M").to_string(),
        "timestamp": wanted_at.timestamp_millis(),
        "session": prefix,
        "role": "you",
        "tool": "Claude",
        "snippet": "mtime regression wanted",
    }]);
    let search = |args: &[&str]| -> Value {
        let result = anam(home.path())
            .args(["search", "mtime regression", "--days", "2", "--json"])
            .args(args)
            .assert()
            .success()
            .stderr(predicate::str::is_empty());
        serde_json::from_slice(&result.get_output().stdout).unwrap()
    };

    // Change only the JSONL mtime; turn timestamps stay the same in every search.
    for shift_days in [0, -8, 8] {
        transcript
            .set_modified(SystemTime::from(now + Duration::days(shift_days)))
            .unwrap();
        for filter in [session, prefix] {
            assert_eq!(
                search(&["--session", filter]),
                expected,
                "mtime shifted by {shift_days} days, session filter {filter}"
            );
        }
        if shift_days != 0 {
            assert_eq!(search(&[]), json!([]));
            assert_eq!(search(&["--session", ""]), json!([]));
        }
    }
}

#[test]
fn test_claude_search_role_filter_accepts_compact_and_spaced_json() {
    let fixture = ClaudeSearchFixture::new(&[(
        "roles.jsonl",
        r#"{"type":"user","timestamp":"@timestamp@","message":{"content":"compact user turn"}}
{"type": "assistant","timestamp":"@timestamp@","message":{"content":"spaced assistant turn"}}"#,
    )]);
    fixture.assert_matches(&["--role", "you"], &[("you", "compact user turn")]);
    fixture.assert_matches(
        &["--role", "claude"],
        &[("claude", "spaced assistant turn")],
    );
    fixture.assert_matches(
        &[],
        &[
            ("you", "compact user turn"),
            ("claude", "spaced assistant turn"),
        ],
    );
}

#[test]
fn test_claude_search_accepts_json_escaped_sessions_and_types() {
    let fixture = ClaudeSearchFixture::new(&[(
        "escaped.jsonl",
        r#"{"type":"user","sessionId":"f\u0061st_123-other","timestamp":"@timestamp@","message":{"content":"escaped ASCII session"}}
{"type":"\u0061ssistant","sessionId":"fast_123-other","timestamp":"@timestamp@","message":{"content":"escaped turn type"}}
{"type":"user","sessionId":"\u96ea-tag-other","timestamp":"@timestamp@","message":{"content":"escaped Unicode session"}}
{"type":"user","sessionId":"alpha\/beta-other","timestamp":"@timestamp@","message":{"content":"escaped slash in session"}}"#,
    )]);
    fixture.assert_matches(
        &["--session", "fast_123", "--role", "you"],
        &[("you", "escaped ASCII session")],
    );
    fixture.assert_matches(
        &["--session", "fast_123", "--role", "claude"],
        &[("claude", "escaped turn type")],
    );
    fixture.assert_matches(
        &["--session", "雪-tag"],
        &[("you", "escaped Unicode session")],
    );
    fixture.assert_matches(
        &["--session", "alpha/beta"],
        &[("you", "escaped slash in session")],
    );
}

/// Build a synthetic Claude HOME sandbox under the system temp dir with one
/// user-message session JSONL in each of two config dirs:
/// `<home>/.claude/projects/proj-primary/1111….jsonl` (text mentions
/// "quokka") and `<home>/.claude-account2/projects/proj-account2/2222….jsonl`
/// (text mentions "walrus"); both texts share the "anamcfg" keyword. The JSONL
/// line shape mirrors the Claude transcript fixtures in src/main.rs. Returns
/// the sandbox home path.
fn claude_config_sandbox(tag: &str) -> std::path::PathBuf {
    use std::time::{SystemTime, UNIX_EPOCH};

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let home = std::env::temp_dir().join(format!(
        "anam-cli-test-{}-{}-{}",
        tag,
        std::process::id(),
        nanos
    ));

    write_claude_session(
        &home,
        ".claude",
        "proj-primary",
        "11111111-1111-4111-8111-111111111111",
        "anamcfg-primary quokka one",
    );
    write_claude_session(
        &home,
        ".claude-account2",
        "proj-account2",
        "22222222-2222-4222-8222-222222222222",
        "anamcfg-account2 walrus two",
    );

    home
}

/// Write one Claude Code session JSONL file at
/// `<home>/<config>/projects/<proj>/<sess>.jsonl` holding a single user turn
/// with `text` as content and a current timestamp.
fn write_claude_session(home: &std::path::Path, config: &str, proj: &str, sess: &str, text: &str) {
    use std::fs;

    let dir = home.join(config).join("projects").join(proj);
    fs::create_dir_all(&dir).expect("mkdir projects");

    let now = chrono::Utc::now()
        .format("%Y-%m-%dT%H:%M:%S%.3fZ")
        .to_string();
    let line = serde_json::json!({
        "type": "user",
        "timestamp": now,
        "sessionId": sess,
        "message": { "content": text },
    })
    .to_string();
    fs::write(dir.join(format!("{}.jsonl", sess)), line).expect("write session");
}

/// Build a synthetic OpenCode HOME sandbox under the system temp dir with one
/// session, one user message, and `count` part files `1.json`..`N.json` whose
/// text comes from `text_for(i)`. Returns the sandbox home path.
fn opencode_sandbox(
    tag: &str,
    sess_id: &str,
    msg_id: &str,
    count: usize,
    text_for: impl Fn(usize) -> String,
) -> std::path::PathBuf {
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    let home = std::env::temp_dir().join(format!("anam-cli-test-{}-{}", tag, std::process::id()));
    let storage = home.join(".local/share/opencode/storage");
    fs::create_dir_all(storage.join("session/owner")).expect("mkdir session");
    fs::create_dir_all(storage.join("message").join(sess_id)).expect("mkdir message");
    fs::create_dir_all(storage.join("part").join(msg_id)).expect("mkdir part");

    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_millis() as i64;

    fs::write(
        storage
            .join("session/owner")
            .join(format!("{}.json", sess_id)),
        format!(
            "{{\"id\":\"{sid}\",\"time\":{{\"created\":{now},\"updated\":{now}}}}}",
            sid = sess_id,
            now = now_ms
        ),
    )
    .expect("write session");

    fs::write(
        storage
            .join("message")
            .join(sess_id)
            .join(format!("{}.json", msg_id)),
        format!(
            "{{\"id\":\"{mid}\",\"role\":\"user\",\"time\":{{\"created\":{now}}}}}",
            mid = msg_id,
            now = now_ms
        ),
    )
    .expect("write message");

    for i in 1..=count {
        fs::write(
            storage
                .join("part")
                .join(msg_id)
                .join(format!("{}.json", i)),
            format!("{{\"type\":\"text\",\"text\":\"{}\"}}", text_for(i)),
        )
        .expect("write part");
    }

    home
}

// -- Antigravity --

const AGY_BRAIN: &str = ".gemini/antigravity-cli/brain";
const AGY_BLOCKER_CONTENT: &str = "synthetic blocker body, not a transcript";
const AGY_CLAUDE_PROMPT: &str = "root fixture prompt";

fn agy_root_json_queries(date: &str) -> [Vec<&str>; 3] {
    [
        vec![date, "--json"],
        vec![
            "search",
            AGY_CLAUDE_PROMPT,
            "--days",
            "2",
            "--prompts-only",
            "--json",
        ],
        vec!["search", AGY_CLAUDE_PROMPT, "--days", "2", "--json"],
    ]
}

fn agy_empty_json(date: &str) -> [serde_json::Value; 3] {
    use serde_json::json;
    [
        json!({"date": date, "total": 0, "sessions": 0, "prompts": []}),
        json!([]),
        json!([]),
    ]
}

fn obstruct_agy_root(home: &Path, blocked_path: &str) {
    let blocker = home.join(blocked_path);
    std::fs::create_dir_all(blocker.parent().unwrap()).unwrap();
    std::fs::write(blocker, AGY_BLOCKER_CONTENT).unwrap();
}

fn assert_agy_discovery_incomplete(result: &assert_cmd::assert::Assert, home: &Path) {
    let output = result.get_output();
    let stderr = std::str::from_utf8(&output.stderr).unwrap();
    assert_eq!(
        stderr.lines().count(),
        1,
        "expected one diagnostic: {stderr}"
    );
    assert!(stderr.contains("Antigravity"), "{stderr}");
    let description = stderr.to_ascii_lowercase();
    assert!(description.contains("incomplete"), "{stderr}");
    assert!(description.contains("discovery"), "{stderr}");
    for stream in [&output.stdout, &output.stderr] {
        let text = std::str::from_utf8(stream).unwrap();
        assert!(!text.contains(AGY_BLOCKER_CONTENT), "{text}");
        assert!(!text.contains(home.to_str().unwrap()), "{text}");
    }
}

#[test]
fn agy_root_availability_absent_and_empty_are_clean() {
    let date = "2025-04-08";
    for empty_directory in [false, true] {
        let home = PrivateTestHome::new();
        if empty_directory {
            std::fs::create_dir_all(home.path().join(AGY_BRAIN)).unwrap();
        }
        for (args, expected) in agy_root_json_queries(date).iter().zip(agy_empty_json(date)) {
            let result = anam(home.path())
                .args(args)
                .args(["--tool", "Antigravity"])
                .assert()
                .success()
                .stderr(predicate::str::is_empty());
            let actual: serde_json::Value =
                serde_json::from_slice(&result.get_output().stdout).unwrap();
            assert_eq!(actual, expected, "{args:?}, empty root: {empty_directory}");
        }
    }
}

#[test]
fn agy_root_availability_regular_file_fails_only_when_selected() {
    let date = "2025-04-08";
    let home = PrivateTestHome::new();
    obstruct_agy_root(home.path(), AGY_BRAIN);
    for (args, expected) in agy_root_json_queries(date).iter().zip(agy_empty_json(date)) {
        for tool in ["Antigravity", "AGY", "Claude", "OpenCode", "Codex"] {
            let result = anam(home.path()).args(args).args(["--tool", tool]).assert();
            let result = if matches!(tool, "Antigravity" | "AGY") {
                let result = result.failure();
                assert_agy_discovery_incomplete(&result, home.path());
                result
            } else {
                result.success().stderr(predicate::str::is_empty())
            };
            let actual: serde_json::Value =
                serde_json::from_slice(&result.get_output().stdout).unwrap();
            assert_eq!(actual, expected, "{args:?}, tool: {tool}");
        }
    }
}

#[test]
fn agy_root_availability_obstructed_parent_preserves_claude_results() {
    use serde_json::json;

    let home = PrivateTestHome::new();
    obstruct_agy_root(home.path(), ".gemini/antigravity-cli");
    let local = chrono::Utc::now().with_timezone(&chrono::FixedOffset::east_opt(8 * 3600).unwrap());
    let timestamp = local.timestamp_millis();
    let time = local.format("%H:%M").to_string();
    let date = local.format("%Y-%m-%d").to_string();
    let session = "11111111-1111-4111-8111-111111111111";
    let claude = home.path().join(".claude");
    let project = claude.join("projects/fixture");
    std::fs::create_dir_all(&project).unwrap();
    // Day scan and prompts-only search read history; deep search reads the transcript.
    std::fs::write(
        claude.join("history.jsonl"),
        json!({"timestamp": timestamp, "sessionId": session, "prompt": AGY_CLAUDE_PROMPT})
            .to_string(),
    )
    .unwrap();
    std::fs::write(
        project.join(format!("{session}.jsonl")),
        json!({
            "type": "user", "timestamp": local.to_rfc3339(), "sessionId": session,
            "message": {"content": AGY_CLAUDE_PROMPT},
        })
        .to_string(),
    )
    .unwrap();

    let scan = json!({
        "date": date, "total": 1, "sessions": 1, "prompts": [{
            "time": time, "timestamp": timestamp, "session": "11111111",
            "prompt": AGY_CLAUDE_PROMPT, "tool": "Claude",
        }],
    });
    let search = json!([{
        "date": date, "time": time, "timestamp": timestamp, "session": "11111111",
        "role": "you", "snippet": AGY_CLAUDE_PROMPT, "tool": "Claude",
    }]);
    for (args, expected) in agy_root_json_queries(&date)
        .iter()
        .zip([scan, search.clone(), search])
    {
        let result = anam(home.path()).args(args).assert().failure();
        assert_agy_discovery_incomplete(&result, home.path());
        let actual: serde_json::Value =
            serde_json::from_slice(&result.get_output().stdout).unwrap();
        assert_eq!(actual, expected, "{args:?}");
    }
}

#[test]
fn agy_root_availability_incomplete_human_search_does_not_claim_no_matches() {
    let home = PrivateTestHome::new();
    obstruct_agy_root(home.path(), AGY_BRAIN);
    for mode in [None, Some("--prompts-only")] {
        let result = anam(home.path())
            .args(["search", AGY_CLAUDE_PROMPT, "--tool", "agy"])
            .args(mode)
            .assert()
            .failure()
            .stdout(predicate::str::contains("Search:"))
            .stdout(predicate::str::contains("No matches found.").not());
        assert_agy_discovery_incomplete(&result, home.path());
    }
}

#[test]
fn agy_root_availability_dump_fails_closed_for_selected_root() {
    let home = PrivateTestHome::new();
    obstruct_agy_root(home.path(), AGY_BRAIN);
    let session = "11111111-1111-4111-8111-111111111111";
    write_claude_session(
        home.path(),
        ".claude",
        "fixture",
        session,
        AGY_CLAUDE_PROMPT,
    );

    for json in [None, Some("--json")] {
        // Neither a seemingly unique Claude result nor an AGY-only miss is definitive.
        for tool in [&[][..], &["--tool", "agy"][..]] {
            let result = anam(home.path())
                .args(["dump", "11111111"])
                .args(json)
                .args(tool)
                .assert()
                .failure()
                .stdout(predicate::str::is_empty())
                .stderr(predicate::str::contains("No session found").not())
                .stderr(predicate::str::contains(AGY_CLAUDE_PROMPT).not());
            assert_agy_discovery_incomplete(&result, home.path());
        }
        anam(home.path())
            .args(["dump", "11111111", "--tool", "Claude"])
            .args(json)
            .assert()
            .success()
            .stdout(predicate::str::contains(AGY_CLAUDE_PROMPT))
            .stderr(predicate::str::is_empty());
    }
}

/// Conversation id used by the Antigravity sandboxes below.
const AGY_CONV: &str = "33333333-3333-4333-8333-333333333333";

/// Build a synthetic Antigravity HOME sandbox under the system temp dir.
/// The caller seeds transcripts with `write_antigravity_transcript`.
fn antigravity_home(tag: &str) -> std::path::PathBuf {
    use std::time::{SystemTime, UNIX_EPOCH};

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    std::env::temp_dir().join(format!(
        "anam-cli-test-{}-{}-{}",
        tag,
        std::process::id(),
        nanos
    ))
}

/// Write an Antigravity transcript file at
/// `<home>/.gemini/antigravity-cli/brain/<conv>/.system_generated/logs/<file>`
/// holding one JSON line per value.
fn write_antigravity_transcript(
    home: &std::path::Path,
    conv: &str,
    file: &str,
    lines: &[serde_json::Value],
) {
    use std::fs;

    let dir = home
        .join(".gemini/antigravity-cli/brain")
        .join(conv)
        .join(".system_generated/logs");
    fs::create_dir_all(&dir).expect("mkdir brain logs");
    let mut body = String::new();
    for line in lines {
        body.push_str(&line.to_string());
        body.push('\n');
    }
    fs::write(dir.join(file), body).expect("write transcript");
}

#[cfg(unix)]
fn assert_agy_file_read_coverage(search_flags: Option<&[&str]>) {
    use serde_json::json;
    use std::fs::{self, Permissions};
    use std::io::ErrorKind;
    use std::os::unix::{fs::PermissionsExt, process::CommandExt};

    const TRANSCRIPT: &str = "transcript.jsonl";
    const NEEDLE: &str = "fixture-needle";
    const GOOD_PROMPT: &str = "fixture-needle-good";
    const DENIED_PROMPT: &str = "fixture-needle-denied";
    const DENIED_SESSION: &str = "44444444-4444-4444-8444-444444444444";

    let home = PrivateTestHome::new();
    let hong_kong = chrono::FixedOffset::east_opt(8 * 3600).unwrap();
    // Use fixed hours on yesterday's Hong Kong date, well inside the search window.
    let date = chrono::Utc::now()
        .with_timezone(&hong_kong)
        .date_naive()
        .pred_opt()
        .unwrap()
        .to_string();
    let [(good_path, good_row), (denied_path, denied_row)] = [
        (AGY_CONV, "12:00", GOOD_PROMPT),
        (DENIED_SESSION, "13:00", DENIED_PROMPT),
    ]
    .map(|(session, time, prompt)| {
        let created_at = format!("{date}T{time}:00+08:00");
        let timestamp = chrono::DateTime::parse_from_rfc3339(&created_at)
            .unwrap()
            .timestamp_millis();
        write_antigravity_transcript(
            home.path(),
            session,
            TRANSCRIPT,
            &[json!({"type": "USER_INPUT", "created_at": created_at, "content": prompt})],
        );
        let path = home
            .path()
            .join(AGY_BRAIN)
            .join(session)
            .join(".system_generated/logs")
            .join(TRANSCRIPT);
        let (short_session, _) = session.split_once('-').unwrap();
        let row = if search_flags.is_some() {
            json!({"date": date, "time": time, "timestamp": timestamp, "session": short_session,
                           "role": "you", "snippet": prompt, "tool": "Antigravity"})
        } else {
            json!({"time": time, "timestamp": timestamp, "session": short_session,
                           "prompt": prompt, "tool": "Antigravity"})
        };
        (path, row)
    });

    assert!(denied_path.metadata().unwrap().is_file());
    fs::set_permissions(&denied_path, Permissions::from_mode(0o000)).unwrap();
    let unprivileged_executable = match fs::File::open(&denied_path) {
        Err(error) => {
            assert_eq!(error.kind(), ErrorKind::PermissionDenied);
            None
        }
        Ok(_) => {
            // A privileged test runner can bypass chmod. Let only the synthetic
            // fixture be traversed by an unprivileged child, including its binary.
            for path in [&good_path, &denied_path] {
                for directory in path.ancestors().skip(1) {
                    fs::set_permissions(directory, Permissions::from_mode(0o755)).unwrap();
                    if directory == home.path() {
                        break;
                    }
                }
            }
            fs::set_permissions(&good_path, Permissions::from_mode(0o644)).unwrap();
            let executable = home.path().join("fixture-anam");
            fs::copy(env!("CARGO_BIN_EXE_anam"), &executable).unwrap();
            fs::set_permissions(&executable, Permissions::from_mode(0o755)).unwrap();
            Some(executable)
        }
    };

    let query = |pattern: &str, json: bool| {
        let mut command = if let Some(executable) = &unprivileged_executable {
            let mut child = std::process::Command::new(executable);
            child
                .env_clear()
                .env("HOME", home.path())
                .gid(65534)
                .uid(65534);
            assert_cmd::Command::from_std(child)
        } else {
            anam(home.path())
        };
        if let Some(flags) = search_flags {
            command.args(["search", pattern, "--days", "7"]).args(flags);
        } else {
            command.arg(&date);
        }
        command.args(["--tool", "agy"]);
        if json {
            command.arg("--json");
        }
        command.assert()
    };

    let partial = query(NEEDLE, true);
    let human_miss = search_flags.map(|_| query("unmatched fixture text", false));
    fs::set_permissions(&denied_path, Permissions::from_mode(0o644)).unwrap();
    let complete = query(NEEDLE, true)
        .success()
        .stderr(predicate::str::is_empty());

    let partial_json: serde_json::Value =
        serde_json::from_slice(&partial.get_output().stdout).unwrap();
    let complete_json: serde_json::Value =
        serde_json::from_slice(&complete.get_output().stdout).unwrap();
    if search_flags.is_some() {
        assert_eq!(partial_json, json!([good_row]));
        assert_eq!(complete_json, json!([denied_row, good_row]));
    } else {
        assert_eq!(
            partial_json,
            json!({"date": date, "total": 1, "sessions": 1, "prompts": [good_row]})
        );
        assert_eq!(
            complete_json,
            json!({"date": date, "total": 2, "sessions": 2, "prompts": [good_row, denied_row]})
        );
    }

    let assert_safe_warning = |result: &assert_cmd::assert::Assert| {
        let stderr = std::str::from_utf8(&result.get_output().stderr).unwrap();
        assert_eq!(
            stderr.lines().count(),
            1,
            "expected one diagnostic: {stderr}"
        );
        assert!(stderr.contains("Antigravity"), "{stderr}");
        assert!(
            stderr.to_ascii_lowercase().contains("incomplete"),
            "{stderr}"
        );
        for private_text in [
            home.path().to_str().unwrap(),
            AGY_BRAIN,
            TRANSCRIPT,
            DENIED_SESSION,
            GOOD_PROMPT,
            DENIED_PROMPT,
        ] {
            assert!(
                !stderr.contains(private_text),
                "diagnostic leaked fixture data: {stderr}"
            );
        }
    };
    assert_safe_warning(&partial.failure());
    if let Some(result) = human_miss {
        assert_safe_warning(
            &result
                .failure()
                .stdout(predicate::str::contains("Search:"))
                .stdout(predicate::str::contains("No matches found.").not())
                .stdout(predicate::str::contains(DENIED_PROMPT).not()),
        );
    }
}

#[cfg(unix)]
#[test]
fn agy_file_read_date_scan_keeps_readable_sibling_and_reports_incomplete_coverage() {
    assert_agy_file_read_coverage(None);
}

#[cfg(unix)]
#[test]
fn agy_file_read_deep_search_keeps_readable_sibling_and_reports_incomplete_coverage() {
    assert_agy_file_read_coverage(Some(&[]));
}

#[cfg(unix)]
#[test]
fn agy_file_read_prompts_only_keeps_readable_sibling_and_reports_incomplete_coverage() {
    assert_agy_file_read_coverage(Some(&["--prompts-only"]));
}

#[test]
fn test_fractional_event_json_search_and_dump_order() {
    use chrono::{FixedOffset, Utc};
    use serde_json::{json, Value};
    use std::fs;

    let now = Utc::now();
    let epoch_second_ms = now.timestamp() * 1000;
    let offset = FixedOffset::east_opt(8 * 3600).unwrap();
    // Write the later turn first; both timestamps are in the same UTC second.
    let turns = [
        (
            now.format("%Y-%m-%dT%H:%M:%S.900Z").to_string(),
            "fractional later turn",
        ),
        (
            now.with_timezone(&offset)
                .format("%Y-%m-%dT%H:%M:%S.100%:z")
                .to_string(),
            "fractional earlier turn",
        ),
    ];
    let session = "55555555-5555-4555-8555-555555555555";
    let claude = turns.each_ref().map(|(stamp, text)| {
        json!({"type": "user", "timestamp": stamp, "message": {"content": text}}).to_string()
    });
    let claude_file = format!("{session}.jsonl");
    let fixture = ClaudeSearchFixture::new(&[(&claude_file, &claude.join("\n"))]);

    let codex = turns.each_ref().map(|(stamp, text)| {
        json!({
            "type": "response_item",
            "timestamp": stamp,
            "payload": {"type": "message", "role": "user", "content": [{"text": text}]},
        })
        .to_string()
    });
    let rollouts = fixture.0.join(".codex/sessions");
    fs::create_dir_all(&rollouts).unwrap();
    let rollout = rollouts.join(format!("rollout-{session}.jsonl"));
    fs::write(rollout, codex.join("\n")).unwrap();

    let antigravity = turns
        .each_ref()
        .map(|(stamp, text)| json!({"type": "USER_INPUT", "created_at": stamp, "content": text}));
    write_antigravity_transcript(&fixture.0, session, "transcript.jsonl", &antigravity);

    let run = |tool: &str, args: &[&str]| -> Value {
        let result = anam(&fixture.0)
            .args(args)
            .args(["--tool", tool, "--json"])
            .assert()
            .success();
        serde_json::from_slice(&result.get_output().stdout).unwrap()
    };
    let assert_turns = |rows: &Value, expected, tool, command| {
        let actual: Vec<_> = rows
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                (
                    row["timestamp"].as_i64().unwrap(),
                    row["content"].as_str().unwrap(),
                )
            })
            .collect();
        assert_eq!(actual, expected, "{tool} {command}");
    };

    let earlier = (epoch_second_ms + 100, "fractional earlier turn");
    let later = (epoch_second_ms + 900, "fractional later turn");
    for tool in ["Claude", "Codex", "Antigravity"] {
        let search = run(tool, &["search", "fractional", "--days", "2", "--full"]);
        assert_turns(&search, [later, earlier], tool, "search");
        let dump = run(tool, &["dump", session]);
        assert_turns(&dump["turns"], [earlier, later], tool, "dump");
    }
}

fn agy_now() -> String {
    chrono::Utc::now()
        .format("%Y-%m-%dT%H:%M:%S%.3fZ")
        .to_string()
}

/// One USER_INPUT line wrapping `text` in the real Antigravity envelope,
/// with metadata that must never leak into search results.
fn agy_user_line(text: &str) -> serde_json::Value {
    let content = format!(
        "<USER_REQUEST>\n{}\n</USER_REQUEST>\n<ADDITIONAL_METADATA>{{\"secret\":\"agy-secretmeta\"}}</ADDITIONAL_METADATA>",
        text
    );
    serde_json::json!({
        "type": "USER_INPUT",
        "created_at": agy_now(),
        "source": "USER_EXPLICIT",
        "content": content,
    })
}

/// One PLANNER_RESPONSE line with `text` and optional tool calls.
fn agy_planner_line(text: &str, tool_calls: Option<serde_json::Value>) -> serde_json::Value {
    let mut obj = serde_json::json!({
        "type": "PLANNER_RESPONSE",
        "created_at": agy_now(),
        "content": text,
    });
    if let Some(tc) = tool_calls {
        obj["tool_calls"] = tc;
    }
    obj
}

// `anam search` reads Antigravity transcripts: --tool antigravity and its
// agy alias, --role antigravity / --role you, the exact cytokinesis
// session-filter invocation shape (`search "." --session <id> --json`, full
// id and short prefix), and no matches from <ADDITIONAL_METADATA> content.
#[test]
fn test_search_antigravity_transcripts() {
    let home = antigravity_home("agysearch");
    write_antigravity_transcript(
        &home,
        AGY_CONV,
        "transcript.jsonl",
        &[
            agy_user_line("anamagy quokka user turn"),
            agy_planner_line("anamagy walrus assistant turn", None),
            // Pure tool-call step: carries the search token only in its args,
            // which must never surface in search output.
            agy_planner_line(
                "",
                Some(serde_json::json!([
                    {"name": "agy_hidden_tool", "args": {"note": "anamagy tool args"}}
                ])),
            ),
        ],
    );

    let run = |args: &[&str]| {
        let out = anam(&home).args(args).output().expect("failed to run anam");
        assert!(
            out.status.success(),
            "anam {:?} failed: {}{}",
            args,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).to_string()
    };

    // --tool antigravity finds both turns with canonical roles and label.
    let stdout = run(&[
        "search",
        "anamagy",
        "--days",
        "1",
        "--json",
        "--tool",
        "antigravity",
    ]);
    assert!(stdout.contains("quokka"), "user turn missing: {}", stdout);
    assert!(
        stdout.contains("walrus"),
        "assistant turn missing: {}",
        stdout
    );
    assert!(
        stdout.contains("\"role\": \"you\""),
        "role you missing: {}",
        stdout
    );
    assert!(
        stdout.contains("\"role\": \"antigravity\""),
        "role antigravity missing: {}",
        stdout
    );
    assert!(
        stdout.contains("\"tool\": \"Antigravity\""),
        "tool label missing: {}",
        stdout
    );
    assert!(
        stdout.contains("33333333"),
        "short session missing: {}",
        stdout
    );
    // Tool-call noise stays out of search: the token appears in the pure
    // tool-call step's args, but neither the tool name nor a [tool_call:
    // rendering may leak into results.
    assert!(
        !stdout.contains("[tool_call:"),
        "tool-call blobs leaked into search: {}",
        stdout
    );
    assert!(
        !stdout.contains("agy_hidden_tool"),
        "tool-call step leaked into search: {}",
        stdout
    );

    // --tool agy alias works the same.
    let stdout = run(&[
        "search", "anamagy", "--days", "1", "--json", "--tool", "agy",
    ]);
    assert!(
        stdout.contains("quokka") && stdout.contains("walrus"),
        "agy alias must behave like antigravity: {}",
        stdout
    );

    // --role antigravity keeps only assistant turns.
    let stdout = run(&[
        "search",
        "anamagy",
        "--days",
        "1",
        "--json",
        "--role",
        "antigravity",
    ]);
    assert!(
        stdout.contains("walrus"),
        "assistant filtered out: {}",
        stdout
    );
    assert!(
        !stdout.contains("quokka"),
        "user turn leaked into antigravity role: {}",
        stdout
    );

    // --role you keeps only user turns.
    let stdout = run(&[
        "search", "anamagy", "--days", "1", "--json", "--role", "you",
    ]);
    assert!(stdout.contains("quokka"), "user filtered out: {}", stdout);
    assert!(
        !stdout.contains("walrus"),
        "assistant turn leaked into you role: {}",
        stdout
    );

    // Exact cytokinesis invocation shape, full session id...
    let stdout = run(&["search", ".", "--session", AGY_CONV, "--json"]);
    assert!(
        stdout.contains("quokka") && stdout.contains("walrus"),
        "full session filter must match: {}",
        stdout
    );

    // ...and short prefix form.
    let stdout = run(&["search", ".", "--session", "33333333", "--json"]);
    assert!(
        stdout.contains("quokka") && stdout.contains("walrus"),
        "session prefix filter must match: {}",
        stdout
    );

    // Text inside <ADDITIONAL_METADATA> never matches.
    let stdout = run(&["search", "agy-secretmeta", "--days", "1", "--json"]);
    assert!(
        stdout.trim() == "[]",
        "metadata leaked into search results: {}",
        stdout
    );

    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn test_search_skips_claude_fallback_when_antigravity_owns_session() {
    let fixture = ClaudeSearchFixture::new(&[(
        "other.jsonl",
        r#"{"type":"user","sessionId":"abcd1234-0000-0000-0000-000000000001","timestamp":"@timestamp@","message":{"content":"claude fallback turn"}}"#,
    )]);
    write_antigravity_transcript(
        &fixture.0,
        "abcd1234-0000-0000-0000-000000000001",
        "transcript.jsonl",
        &[agy_planner_line("antigravity owned turn", None)],
    );

    let search = |pattern: &str, args: &[&str]| -> Vec<serde_json::Value> {
        let result = anam(&fixture.0)
            .args(["search", pattern, "--session", "abcd1234", "--json"])
            .args(args)
            .assert()
            .success()
            .stderr(predicate::str::is_empty());
        serde_json::from_slice(&result.get_output().stdout).unwrap()
    };

    let rows = search("turn", &[]);
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0]["tool"], "Antigravity");
    assert_eq!(rows[0]["snippet"], "antigravity owned turn");

    assert!(search("does_not_exist_xyz", &[]).is_empty());
    // Claude would match these filters if ownership depended on Antigravity hits.
    assert!(search("claude fallback", &[]).is_empty());
    assert!(search("turn", &["--role", "you"]).is_empty());

    let rows = search("turn", &["--tool", "Claude"]);
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0]["tool"], "Claude");
    assert_eq!(rows[0]["snippet"], "claude fallback turn");
}

// `anam search --prompts-only` finds Antigravity user prompts and skips
// assistant text.
#[test]
fn test_search_antigravity_prompts_only() {
    let home = antigravity_home("agyprompt");
    write_antigravity_transcript(
        &home,
        AGY_CONV,
        "transcript.jsonl",
        &[
            agy_user_line("anamagy quokka user turn"),
            agy_planner_line("anamagy walrus assistant turn", None),
        ],
    );

    let out = anam(&home)
        .args([
            "search",
            "anamagy",
            "--prompts-only",
            "--days",
            "1",
            "--json",
        ])
        .output()
        .expect("failed to run anam");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "search failed: {}{}",
        stdout,
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(stdout.contains("quokka"), "user prompt missing: {}", stdout);
    assert!(
        stdout.contains("\"role\": \"you\""),
        "role you missing: {}",
        stdout
    );
    assert!(
        stdout.contains("\"tool\": \"Antigravity\""),
        "tool label missing: {}",
        stdout
    );
    assert!(
        !stdout.contains("walrus"),
        "assistant text leaked into prompts-only results: {}",
        stdout
    );

    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn test_antigravity_date_scan_keeps_in_day_prompts_after_transcript_mtime_advances() {
    use chrono::DateTime;
    use serde_json::{json, Value};
    use std::fs::File;
    use std::time::{Duration, SystemTime};

    let home = antigravity_home("agydate");
    let transcript_name = "transcript.jsonl";
    // April 8 in Hong Kong starts at 16:00 UTC on April 7.
    let turns = [
        ("2025-04-07T15:59:59Z", "before midnight"),
        ("2025-04-07T16:00:00Z", "wanted"),
        ("2025-04-08T16:00:00Z", "next midnight"),
        ("2025-04-11T01:00:00Z", "later"),
    ]
    .map(|(timestamp, prompt)| {
        json!({
            "type": "USER_INPUT",
            "source": "USER_EXPLICIT",
            "created_at": timestamp,
            "content": prompt,
        })
    });
    write_antigravity_transcript(&home, AGY_CONV, transcript_name, &turns);
    let transcript = File::options()
        .write(true)
        .open(
            home.join(".gemini/antigravity-cli/brain")
                .join(AGY_CONV)
                .join(".system_generated/logs")
                .join(transcript_name),
        )
        .expect("open synthetic transcript");

    // Change only mtime: discovery must keep the file, but message bounds still apply.
    for stamp in ["2025-04-08T04:00:00Z", "2025-04-11T04:00:00Z"] {
        let mtime = SystemTime::from(DateTime::parse_from_rfc3339(stamp).unwrap());
        transcript
            .set_modified(mtime)
            .expect("set transcript mtime");
        let result = anam(&home)
            .args(["2025-04-08", "--tool", "antigravity", "--json"])
            .timeout(Duration::from_secs(8))
            .assert()
            .success();
        let output: Value = serde_json::from_slice(&result.get_output().stdout).unwrap();
        let prompts: Vec<_> = output["prompts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["prompt"].as_str().unwrap())
            .collect();
        assert_eq!(prompts, ["wanted"], "transcript mtime: {stamp}");
    }
}

// `anam today --json --tool antigravity` lists Antigravity prompts in the
// date scan (assistant turns are not prompts).
#[test]
fn test_today_json_tool_antigravity() {
    let home = antigravity_home("agytoday");
    write_antigravity_transcript(
        &home,
        AGY_CONV,
        "transcript.jsonl",
        &[
            agy_user_line("anamagy quokka user turn"),
            agy_planner_line("anamagy walrus assistant turn", None),
        ],
    );

    let out = anam(&home)
        .args(["today", "--json", "--tool", "antigravity"])
        .output()
        .expect("failed to run anam");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "scan failed: {}{}",
        stdout,
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        stdout.contains("\"total\": 1"),
        "expected one prompt: {}",
        stdout
    );
    assert!(stdout.contains("quokka"), "prompt text missing: {}", stdout);
    assert!(
        stdout.contains("\"tool\": \"Antigravity\""),
        "tool label missing: {}",
        stdout
    );
    assert!(
        !stdout.contains("walrus"),
        "assistant text leaked into date scan: {}",
        stdout
    );

    let _ = std::fs::remove_dir_all(&home);
}

// `anam dump <prefix> --json` prefers transcript_full.jsonl over the compact
// transcript.jsonl and renders tool calls only with --include-tools.
#[test]
fn test_dump_antigravity_prefers_full_and_include_tools() {
    let home = antigravity_home("agydump");
    write_antigravity_transcript(
        &home,
        AGY_CONV,
        "transcript.jsonl",
        &[
            agy_user_line("COMPACTONLY compact user turn"),
            agy_planner_line("COMPACTONLY compact reply", None),
        ],
    );
    write_antigravity_transcript(
        &home,
        AGY_CONV,
        "transcript_full.jsonl",
        &[
            agy_user_line("anamagy FULLMARK user turn"),
            agy_planner_line("anamagy FULLMARK reply", None),
            agy_planner_line(
                "",
                Some(serde_json::json!([
                    {"name": "agy_tool", "args": {"path": "b.rs"}}
                ])),
            ),
        ],
    );

    // Dump prefers the untruncated transcript when both exist, and tool
    // calls stay hidden without --include-tools.
    let out = anam(&home)
        .args(["dump", "33333333", "--json"])
        .output()
        .expect("failed to run anam");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "dump failed: {}{}",
        stdout,
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        stdout.contains("FULLMARK"),
        "transcript_full.jsonl not preferred: {}",
        stdout
    );
    assert!(
        !stdout.contains("COMPACTONLY"),
        "compact transcript used: {}",
        stdout
    );
    assert!(
        stdout.contains("\"tool\": \"Antigravity\""),
        "tool label missing: {}",
        stdout
    );
    assert!(
        stdout.contains("\"role\": \"you\"") && stdout.contains("\"role\": \"antigravity\""),
        "canonical roles missing: {}",
        stdout
    );
    assert!(
        !stdout.contains("[tool_call:"),
        "tool calls must be hidden without --include-tools: {}",
        stdout
    );

    // --include-tools renders [tool_call: ...] steps.
    let out = anam(&home)
        .args(["dump", "33333333", "--json", "--include-tools"])
        .output()
        .expect("failed to run anam");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "dump --include-tools failed: {}{}",
        stdout,
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        stdout.contains("[tool_call: agy_tool]"),
        "tool call step missing: {}",
        stdout
    );
    assert!(
        stdout.contains("FULLMARK"),
        "full transcript not preferred: {}",
        stdout
    );

    let _ = std::fs::remove_dir_all(&home);
}
