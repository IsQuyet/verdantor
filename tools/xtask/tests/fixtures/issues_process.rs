//! 合同测试的标准库假 gh，永远不访问网络或凭证。

use std::{
    env, fs,
    io::{self, Read, Write},
    path::Path,
    process,
};

fn main() {
    let executable = env::current_exe().unwrap();
    let root = executable.parent().unwrap();
    let args: Vec<_> = env::args().skip(1).collect();
    let mode = fs::read_to_string(root.join("mode")).unwrap();
    let mut calls = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(root.join("calls"))
        .unwrap();
    writeln!(
        calls,
        "[{}]",
        args.iter()
            .map(|value| quote(value))
            .collect::<Vec<_>>()
            .join(",")
    )
    .unwrap();
    assert_eq!(env::var("GH_HOST").unwrap(), "github.com");
    assert!(env::var_os("GH_REPO").is_none());
    if args.first().is_some_and(|arg| arg == "api") {
        assert_eq!(&args[1..5], ["--hostname", "github.com", "--method", "GET"]);
        let endpoint = args.last().unwrap();
        match endpoint.as_str() {
            "repos/fixture-owner/fixture-repo" => println!(
                "{{\"full_name\":\"fixture-owner/fixture-repo\",\"has_issues\":{},\"archived\":false,\"permissions\":{{\"push\":{}}}}}",
                mode != "issues-disabled",
                mode != "no-permission"
            ),
            "repos/fixture-owner/fixture-repo/issue-types" => {
                if mode == "invalid-types" {
                    println!("{{}}");
                } else {
                    println!(
                        "[{{\"name\":\"Bug\",\"is_enabled\":{}}},{{\"name\":\"Feature\",\"is_enabled\":true}},{{\"name\":\"Task\",\"is_enabled\":true}}]",
                        mode != "type-disabled"
                    );
                }
            }
            "repos/fixture-owner/fixture-repo/issues/17" => readback(root, &mode),
            endpoint if endpoint.starts_with("repos/fixture-owner/fixture-repo/commits/") => {
                if mode == "commit-unavailable" {
                    eprintln!("fixture commit not found");
                    process::exit(4);
                }
                let sha = endpoint.rsplit('/').next().unwrap();
                let actual = if mode == "commit-mismatched" {
                    "0000000000000000000000000000000000000000"
                } else {
                    sha
                };
                println!("{{\"sha\":{}}}", quote(actual));
            }
            _ => panic!("unexpected endpoint {endpoint}"),
        }
    } else if args.get(0..2) == Some(&[String::from("issue"), String::from("list")]) {
        assert_eq!(option(&args, "--repo"), "fixture-owner/fixture-repo");
        assert_eq!(option(&args, "--state"), "all");
        assert_eq!(option(&args, "--limit"), "10");
        if mode == "head-changed" {
            let new_head = fs::read_to_string(root.join("new-head")).unwrap();
            assert!(
                process::Command::new("git")
                    .args(["update-ref", "HEAD", new_head.trim()])
                    .status()
                    .unwrap()
                    .success()
            );
        }
        if mode == "search-failed" {
            eprintln!("fixture search denied");
            process::exit(3);
        }
        if mode == "search-malformed" {
            println!("{{\"bad\":true}}");
        } else if mode == "candidates" {
            println!(
                "[{{\"number\":9,\"url\":\"https://github.com/fixture-owner/fixture-repo/issues/9\",\"title\":\"existing\",\"state\":\"CLOSED\"}}]"
            );
        } else {
            println!("[]");
        }
    } else if args.get(0..2) == Some(&[String::from("issue"), String::from("create")]) {
        assert_eq!(option(&args, "--repo"), "fixture-owner/fixture-repo");
        assert_eq!(option(&args, "--body-file"), "-");
        assert!(
            !args
                .iter()
                .any(|arg| arg == "--label" || arg == "--project")
        );
        fs::write(root.join("title"), option(&args, "--title")).unwrap();
        fs::write(root.join("type"), option(&args, "--type")).unwrap();
        let mut body = String::new();
        io::stdin().read_to_string(&mut body).unwrap();
        fs::write(root.join("body"), body).unwrap();
        fs::write(root.join("created"), "17").unwrap();
        if mode == "uncertain" {
            eprintln!("fixture response lost after request");
            process::exit(2);
        }
        println!("https://github.com/fixture-owner/fixture-repo/issues/17");
    } else {
        panic!("unexpected gh arguments {args:?}");
    }
}

fn readback(root: &Path, mode: &str) {
    if mode == "readback-failed" {
        eprintln!("fixture readback failed");
        process::exit(4);
    }
    let title = fs::read_to_string(root.join("title")).unwrap();
    let body = fs::read_to_string(root.join("body")).unwrap();
    let kind = fs::read_to_string(root.join("type")).unwrap();
    let kind = match mode {
        "type-lost" => "null".into(),
        "type-without-enabled" => format!(
            "{{\"id\":1,\"node_id\":\"fixture-type\",\"name\":{},\"description\":null}}",
            quote(&kind)
        ),
        "type-mismatched" => "{\"name\":\"Task\"}".into(),
        _ => format!("{{\"name\":{},\"is_enabled\":true}}", quote(&kind)),
    };
    let repository = if mode == "wrong-repository" {
        "elsewhere/wrong"
    } else {
        "fixture-owner/fixture-repo"
    };
    println!(
        "{{\"number\":17,\"html_url\":\"https://github.com/fixture-owner/fixture-repo/issues/17\",\"repository_url\":\"https://api.github.com/repos/{repository}\",\"title\":{},\"body\":{},\"type\":{kind}}}",
        quote(&title),
        quote(&body)
    );
}

fn option<'a>(args: &'a [String], flag: &str) -> &'a str {
    &args[args.iter().position(|arg| arg == flag).unwrap() + 1]
}

fn quote(value: &str) -> String {
    let mut result = String::from("\"");
    for character in value.chars() {
        match character {
            '"' => result.push_str("\\\""),
            '\\' => result.push_str("\\\\"),
            '\n' => result.push_str("\\n"),
            '\r' => result.push_str("\\r"),
            '\t' => result.push_str("\\t"),
            control if control.is_control() => {
                use std::fmt::Write;
                write!(result, "\\u{:04x}", u32::from(control)).unwrap();
            }
            other => result.push(other),
        }
    }
    result.push('"');
    result
}
