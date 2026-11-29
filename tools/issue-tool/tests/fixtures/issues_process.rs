//! 合同测试的标准库假 gh，永远不访问网络或凭证。

use std::{
    env, fs,
    io::{self, Read, Write},
    path::Path,
    process,
};

const REPO: &str = "fixture-owner/fixture-repo";
const URL: &str = "https://github.com/fixture-owner/fixture-repo/issues/17";
const PAGE: &str = r#""pageInfo":{"hasNextPage":false}"#;

fn main() {
    let executable = env::current_exe().unwrap();
    let root = executable.parent().unwrap();
    let args: Vec<_> = env::args().skip(1).collect();
    let mode = fs::read_to_string(root.join("mode")).unwrap();
    assert_eq!(env::var("GH_HOST").unwrap(), "github.com");
    assert!(env::var_os("GH_REPO").is_none());
    if args == ["api", "graphql", "--input", "-"] {
        let mut input = String::new();
        io::stdin().read_to_string(&mut input).unwrap();
        let query = string_value(&input, "query");
        if query.contains("mutation PublishIssue") {
            log(root, &["graphql", "create"]);
            create(root, &mode, &input);
        } else {
            assert_eq!(string_value(&input, "owner"), r#""fixture-owner""#);
            assert_eq!(string_value(&input, "repo"), r#""fixture-repo""#);
            if query.contains("query PublicationFields") {
                log(root, &["graphql", "fields"]);
                fields(&mode, input.contains(r#""priority":true"#));
            } else {
                assert!(query.contains("query PublishedIssue"));
                assert!(input.contains(r#""number":17"#));
                log(root, &["graphql", "readback"]);
                readback(root, &mode, input.contains(r#""priority":true"#));
            }
        }
    } else {
        let args: Vec<_> = args.iter().map(String::as_str).collect();
        log(root, &args);
        match args.as_slice() {
            [
                "api",
                "--hostname",
                "github.com",
                "--method",
                "GET",
                endpoint,
            ] => rest(&mode, endpoint),
            ["issue", "list", ..] => search(root, &mode, &args),
            _ => panic!("unexpected gh arguments {args:?}"),
        }
    }
}

fn fields(mode: &str, priority: bool) {
    let issue_fields = if !priority {
        String::new()
    } else if mode == "priority-unavailable" {
        format!(r#", "issueFields":{{{PAGE},"nodes":[{{}}]}}"#)
    } else {
        format!(
            r#", "issueFields":{{{PAGE},"nodes":[{{}},{{"id":"priority-field","name":"Priority","options":[{{"id":"priority-high","name":"High"}},{{"id":"priority-low","name":"Low"}}]}}]}}"#
        )
    };
    let enabled = mode != "type-disabled";
    println!(
        r#"{{"data":{{"repository":{{"id":"fixture-repo-id","nameWithOwner":"{REPO}","issueTypes":{{{PAGE},"nodes":[{{"id":"type-bug","name":"Bug","isEnabled":{enabled}}},{{"id":"type-task","name":"Task","isEnabled":true}},{{"id":"type-feature","name":"Feature","isEnabled":true}}]}}{issue_fields}}}}}}}"#
    );
}

fn create(root: &Path, mode: &str, input: &str) {
    assert_eq!(string_value(input, "repositoryId"), r#""fixture-repo-id""#);
    assert!(!input.contains(r#""labels": "#));
    assert!(!input.contains("DONOTEXPORT"));
    let journal = publishing_record();
    let kind = match string_value(input, "issueTypeId") {
        r#""type-bug""# => "Bug",
        r#""type-task""# => "Task",
        r#""type-feature""# => "Feature",
        other => panic!("unexpected type {other}"),
    };
    let priority = if input.contains(r#""issueFields":["#) {
        assert_eq!(string_value(input, "fieldId"), r#""priority-field""#);
        assert!(journal.contains(r#""priority": "high""#));
        assert_eq!(
            string_value(input, "singleSelectOptionId"),
            r#""priority-high""#
        );
        "High"
    } else {
        assert!(!journal.contains(r#""priority":"#));
        ""
    };
    fs::write(root.join("title"), string_value(input, "title")).unwrap();
    fs::write(root.join("type"), kind).unwrap();
    fs::write(root.join("body"), string_value(input, "body")).unwrap();
    fs::write(root.join("priority"), priority).unwrap();
    fs::write(root.join("created"), "17").unwrap();
    if mode == "uncertain" {
        eprintln!("fixture response lost after request");
        process::exit(2);
    }
    let errors = if mode == "known-with-errors" {
        r#", "errors":[{"message":"fixture partial result"}]"#
    } else {
        ""
    };
    println!(
        r#"{{"data":{{"createIssue":{{"issue":{}}}}}{errors}}}"#,
        identity()
    );
    if mode == "known-with-errors" {
        process::exit(1);
    }
}

fn readback(root: &Path, mode: &str, read_priority: bool) {
    assert!(
        publishing_record().contains(URL),
        "已知远端身份必须在回读前落盘"
    );
    if mode == "readback-failed" {
        eprintln!("fixture readback failed");
        process::exit(4);
    }
    let title = fs::read_to_string(root.join("title")).unwrap();
    let body = fs::read_to_string(root.join("body")).unwrap();
    let kind = fs::read_to_string(root.join("type")).unwrap();
    let priority = fs::read_to_string(root.join("priority")).unwrap();
    assert_eq!(read_priority, !priority.is_empty());
    let fields = if read_priority {
        let value = if mode == "priority-mismatched" {
            "Low"
        } else {
            &priority
        };
        let option = value.to_ascii_lowercase();
        format!(
            r#", "issueFieldValues":{{{PAGE},"nodes":[{{"name":"{value}","optionId":"priority-{option}","field":{{"id":"priority-field"}}}}]}}"#
        )
    } else {
        String::new()
    };
    let id = identity();
    let prefix = id.strip_suffix('}').unwrap();
    let issue = format!(
        r#"{prefix},"title":{title},"body":{body},"issueType":{{"name":"{kind}"}}{fields}}}"#
    );
    println!("{}{}{}", r#"{"data":{"repository":{"issue":"#, issue, "}}}");
}

fn identity() -> String {
    format!(r#"{{"number":17,"url":"{URL}","repository":{{"nameWithOwner":"{REPO}"}}}}"#)
}

fn rest(mode: &str, endpoint: &str) {
    let suffix = endpoint
        .strip_prefix("repos/fixture-owner/fixture-repo")
        .unwrap();
    match suffix {
        "" => println!(
            r#"{{"full_name":"{REPO}","has_issues":{},"archived":false,"permissions":{{"push":{}}}}}"#,
            mode != "issues-disabled",
            mode != "no-permission"
        ),
        "/issues/9" | "/issues/17" => {
            let number = suffix.rsplit('/').next().unwrap();
            println!(
                r#"{{"number":{number},"html_url":"https://github.com/{REPO}/issues/{number}","repository_url":"https://api.github.com/repos/{REPO}"}}"#
            );
        }
        suffix if suffix.starts_with("/commits/") => {
            if mode == "commit-unavailable" {
                eprintln!("fixture commit not found");
                process::exit(4);
            }
            let sha = suffix.rsplit('/').next().unwrap();
            println!(r#"{{"sha":"{sha}"}}"#);
        }
        _ => panic!("unexpected endpoint {endpoint}"),
    }
}

fn search(root: &Path, mode: &str, args: &[&str]) {
    let option = |flag| args[args.iter().position(|arg| *arg == flag).unwrap() + 1];
    assert_eq!(option("--repo"), REPO);
    assert_eq!(option("--state"), "all");
    assert_eq!(option("--limit"), "10");
    if mode == "publishing-write-failed" {
        let path = fs::read_to_string(root.join("record-target")).unwrap();
        let path = Path::new(&path);
        fs::rename(path, root.join("retained-record.json")).unwrap();
        fs::create_dir(path).unwrap();
    }
    if mode == "candidates" {
        println!(
            r#"[{{"number":9,"url":"https://github.com/{REPO}/issues/9","title":"existing","state":"CLOSED"}}]"#
        );
    } else {
        println!("[]");
    }
}

fn publishing_record() -> String {
    let output = process::Command::new("git")
        .args(["rev-parse", "--path-format=absolute", "--git-common-dir"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let common = String::from_utf8(output.stdout).unwrap();
    fs::read_dir(Path::new(common.trim()).join("xtask/issues/v2/backlog"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
        .map(|path| fs::read_to_string(path).unwrap())
        .find(|record| record.contains(r#""status": "publishing""#))
        .expect("Publishing must be durable before create/readback")
}

// 夹具只需读取 JSON 字符串字面量；回读时保留转义原样，测试真实序列化。
fn string_value<'a>(json: &'a str, key: &str) -> &'a str {
    let marker = format!("\"{key}\":");
    let (_, value) = json.split_once(&marker).unwrap();
    let value = value.trim_start();
    assert!(value.starts_with('"'));
    let mut escaped = false;
    for (offset, ch) in value.char_indices().skip(1) {
        match ch {
            _ if escaped => escaped = false,
            '\\' => escaped = true,
            '"' => return &value[..=offset],
            _ => {}
        }
    }
    panic!("unterminated JSON string")
}

fn log(root: &Path, args: &[&str]) {
    let mut calls = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(root.join("calls"))
        .unwrap();
    let line = format!(
        "[{}]\n",
        args.iter()
            .map(|arg| format!("{arg:?}"))
            .collect::<Vec<_>>()
            .join(",")
    );
    calls.write_all(line.as_bytes()).unwrap();
}
