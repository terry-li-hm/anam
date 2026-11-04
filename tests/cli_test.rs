use predicates::prelude::*;

/// Build an `assert_cmd::Command` pointing at the `anam` binary.
/// Uses the `CARGO_BIN_EXE_anam` env var set by cargo for integration tests,
/// via the `cargo_bin_cmd!` macro — avoids the deprecated `Command::cargo_bin` API.
macro_rules! anam {
    () => {
        assert_cmd::cargo_bin_cmd!("anam")
    };
}

// --version is NOT declared on the Cli struct, so it is treated as an unknown
// argument. The binary should exit non-zero and print a usage hint.
#[test]
fn test_version() {
    anam!()
        .arg("--version")
        .assert()
        .success()
        .stdout(predicate::str::contains("anam"));
}

// --help exits 0 and shows the about text and a Usage line.
#[test]
fn test_help() {
    anam!()
        .arg("--help")
        .assert()
        .success()
        .stdout(predicate::str::contains("Search AI coding chat history"))
        .stdout(predicate::str::contains("Usage"));
}

// No args: scans today — exits 0 even when no JSONL data files exist.
#[test]
fn test_no_args() {
    anam!().assert().success();
}

// `search --help` exits 0 and documents the key flags.
#[test]
fn test_search_help() {
    anam!()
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
    anam!()
        .arg("search")
        .assert()
        .failure()
        .stderr(predicate::str::contains("pattern").or(predicate::str::contains("required")));
}

// A date argument in the wrong format: exits non-zero and prints "Invalid date".
#[test]
fn test_invalid_date() {
    anam!()
        .arg("not-a-date")
        .assert()
        .failure()
        .stderr(predicate::str::contains("Invalid date"));
}

// `search` with `--tool` flag: flag is accepted; exits 0 (no data → no matches).
#[test]
fn test_search_tool_filter_accepted() {
    anam!()
        .args(["search", "anything", "--tool", "Claude", "--days", "1"])
        .assert()
        .success();
}

// `search` with `--role` flag: flag is accepted; exits 0.
#[test]
fn test_search_role_filter_accepted() {
    anam!()
        .args(["search", "anything", "--role", "you", "--days", "1"])
        .assert()
        .success();
}

// An invalid regex pattern causes the binary to print "Invalid regex" and exit non-zero.
#[test]
fn test_search_invalid_regex() {
    anam!()
        .args(["search", "[unclosed", "--days", "1"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("Invalid regex"));
}

// `search` with `--full` flag: flag is accepted; exits 0 (no data → no matches).
#[test]
fn test_search_full_flag_accepted() {
    anam!()
        .args(["search", "anything", "--full", "--days", "1"])
        .assert()
        .success();
}

// `dump --help` exits 0 and documents the key flags.
#[test]
fn test_dump_help() {
    anam!()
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
    anam!()
        .arg("dump")
        .assert()
        .failure()
        .stderr(predicate::str::contains("session").or(predicate::str::contains("required")));
}

// `dump` with a prefix that matches nothing: exits non-zero with a clear message.
#[test]
fn test_dump_no_match() {
    anam!()
        .args(["dump", "zzzzzzzz-no-such-session"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("No session found"));
}

// `search` with `--json` produces a JSON array when history data is present.
// Ignored because it requires real JSONL history files on disk.
#[test]
#[ignore = "requires ~/.claude/history.jsonl or other real data files on disk"]
fn test_search_json_output() {
    let output = anam!()
        .args(["search", "anything", "--days", "1", "--json"])
        .output()
        .expect("failed to run anam");

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.trim().starts_with('['),
        "Expected JSON array output, got: {}",
        stdout
    );
}

// Defect 1 (audit report): OpenCode part files were sorted by raw filename
// bytes, so 12 parts rendered 1,10,11,12,2,… This fixture recreates the
// minimal case (12 parts, user message, dump path) and asserts natural order.
#[test]
fn test_opencode_parts_natural_order() {
    let home = opencode_sandbox("ordtest", "ses_ordtest", "msg_ord1", 12, |i| {
        format!("PART{:02}", i)
    });

    let out = anam!()
        .env("HOME", &home)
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
    let out = anam!()
        .env("HOME", &home)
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
    let out = anam!()
        .env("HOME", &home)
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
    let out = anam!()
        .env("HOME", &home)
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
    let out = anam!()
        .env("HOME", &home)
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

    let out = anam!()
        .env("HOME", &home)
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
