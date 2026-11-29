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
    if executable.file_stem().unwrap() == "backlog" {
        assert_eq!(args, ["task", "view", "TASK-1", "--json"]);
        assert!(env::var_os("BACKLOG_CWD").is_none());
        assert!(Path::new("backlog.config.yml").is_file());
        print!("{}", fs::read_to_string(root.join("task-view.json")).unwrap());
        return;
    }
    let mode = fs::read_to_string(root.join("mode")).unwrap();
    if executable.file_stem().unwrap() == "git" {
        proxy_git(root, &args, &mode);
        return;
    }
    let mut calls = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(root.join("calls"))
        .unwrap();
    let line = format!(
        "[{}]\n",
        args.iter()
            .map(|value| quote(value))
            .collect::<Vec<_>>()
            .join(",")
    );
    calls.write_all(line.as_bytes()).unwrap();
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
            "repos/fixture-owner/fixture-repo/issues/9" => println!(
                "{{\"number\":9,\"html_url\":\"https://github.com/fixture-owner/fixture-repo/issues/9\",\"repository_url\":\"https://api.github.com/repos/fixture-owner/fixture-repo\"}}"
            ),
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
        if mode == "publishing-write-failed" {
            obstruct_record(root);
        }
        if mode == "spawn-failed" {
            let executable = env::current_exe().unwrap();
            fs::rename(&executable, root.join("gh.disabled")).unwrap();
            fs::write(&executable, b"invalid executable fixture").unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&executable, fs::Permissions::from_mode(0o700)).unwrap();
            }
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
        let records = records();
        assert!(
            records
                .iter()
                .any(|record| record.contains("\"status\": \"publishing\"")),
            "Publishing must be durable before create starts"
        );
        fs::write(root.join("title"), option(&args, "--title")).unwrap();
        fs::write(root.join("type"), option(&args, "--type")).unwrap();
        let mut body = String::new();
        io::stdin().read_to_string(&mut body).unwrap();
        fs::write(root.join("body"), body).unwrap();
        fs::write(root.join("created"), "17").unwrap();
        if mode == "hold-create" {
            hold(root, "send-waiting");
        }
        if mode == "known-write-failed" {
            obstruct_record(root);
        }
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
    if root.join("created").exists()
        && matches!(
            mode,
            "readback-failed" | "link-write-failed" | "hold-readback"
        )
    {
        let records = records();
        if records
            .iter()
            .any(|record| record.contains("\"status\": \"publishing\""))
        {
            assert!(
                records.iter().any(|record| record
                    .contains("https://github.com/fixture-owner/fixture-repo/issues/17")),
                "Known identity must be durable before readback"
            );
        }
    }
    if mode == "hold-readback" {
        hold(root, "readback-waiting");
    }
    if mode == "link-write-failed" {
        obstruct_record(root);
    }
    if mode == "readback-failed" {
        eprintln!("fixture readback failed");
        process::exit(4);
    }
    let title = fs::read_to_string(root.join("title")).unwrap_or_default();
    let body = fs::read_to_string(root.join("body")).unwrap_or_default();
    let kind = fs::read_to_string(root.join("type")).unwrap_or_else(|_| "Bug".into());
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
    let extra = if mode == "link-pr" {
        ",\"pull_request\":{\"url\":\"fixture\"}"
    } else {
        ""
    };
    println!(
        "{{\"number\":17,\"html_url\":\"https://github.com/fixture-owner/fixture-repo/issues/17\",\"repository_url\":\"https://api.github.com/repos/{repository}\",\"title\":{},\"body\":{},\"type\":{kind}{extra}}}",
        quote(&title),
        quote(&body)
    );
}

fn real_git() -> std::ffi::OsString {
    let executable = env::current_exe().unwrap();
    fs::read_to_string(executable.parent().unwrap().join("real-git"))
        .map_or_else(|_| "git".into(), Into::into)
}

fn proxy_git(root: &Path, args: &[String], mode: &str) {
    if mode == "rollback-write-failed"
        && args.first().is_some_and(|arg| arg == "rev-parse")
        && args.get(1).is_some_and(|arg| arg == "--verify")
        && records()
            .iter()
            .any(|record| record.contains("\"status\": \"publishing\""))
    {
        obstruct_record(root);
        eprintln!("fixture git rev-parse failed during publishing");
        process::exit(1);
    }
    let output = process::Command::new(real_git())
        .args(args)
        .output()
        .unwrap();
    io::stdout().write_all(&output.stdout).unwrap();
    io::stderr().write_all(&output.stderr).unwrap();
    process::exit(output.status.code().unwrap_or(1));
}

fn hold(root: &Path, marker: &str) {
    fs::write(root.join(marker), "waiting").unwrap();
    for _ in 0..1500 {
        if root.join("release").exists() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    fs::write(root.join("sender-released"), "done").unwrap();
}

fn records() -> Vec<String> {
    let output = process::Command::new(real_git())
        .args(["rev-parse", "--path-format=absolute", "--git-common-dir"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let common = String::from_utf8(output.stdout).unwrap();
    let directory = Path::new(common.trim()).join("xtask/issues/v2");
    [directory.clone(), directory.join("backlog")]
        .into_iter()
        .filter(|path| path.is_dir())
        .flat_map(|directory| {
            fs::read_dir(directory)
                .unwrap()
                .map(|entry| entry.unwrap().path())
        })
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension == "json")
        })
        .filter_map(|path| fs::read_to_string(path).ok())
        .collect()
}

fn obstruct_record(root: &Path) {
    let path = fs::read_to_string(root.join("record-target")).unwrap();
    let path = Path::new(&path);
    fs::rename(path, root.join("retained-record.json")).unwrap();
    fs::create_dir(path).unwrap();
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
