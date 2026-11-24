use std::{
    ffi::{OsStr, OsString},
    path::{Component, Path, PathBuf},
    process::Command,
};

use crate::error::TaskError;

const USAGE: &str = "cargo xtask verify-package -p <package> --path <workspace-relative-path>...\ncargo xtask ast-grep [-p|--package <package>]\ncargo xtask source-loc [-p|--package <package>]\ncargo xtask profile doctor|run|capture --help\ncargo xtask issue note|prepare|export|index|search|create|link --help";

#[derive(Debug, Eq, PartialEq)]
struct CommandSpec {
    program: OsString,
    args: Vec<OsString>,
}

enum Task {
    Help,
    VerifyPackage {
        package: OsString,
        paths: Vec<OsString>,
    },
    AstGrep(Option<OsString>),
    SourceLoc(Option<OsString>),
    Profile(Vec<OsString>),
    Issue(Vec<OsString>),
}

pub(super) fn run(args: &[OsString]) -> Result<(), TaskError> {
    match parse(args)? {
        Task::Help => {
            println!("{USAGE}");
            Ok(())
        }
        Task::VerifyPackage { package, paths } => {
            run_commands(&workspace_root(), package_commands(&package, &paths))
        }
        Task::AstGrep(package) => {
            let workspace_root = workspace_root();
            let scan_path = crate::ast_grep::scan_path(&workspace_root, package.as_deref())
                .map_err(TaskError::AstGrep)?;
            run_commands(&workspace_root, ast_grep_commands(&scan_path))
        }
        Task::SourceLoc(package) => crate::source_loc::run(&workspace_root(), package.as_deref())
            .map_err(TaskError::SourceLoc),
        Task::Profile(args) => crate::profiling::run(&workspace_root(), &args),
        Task::Issue(args) => {
            let directory = std::env::current_dir().map_err(|error| {
                TaskError::Issue(format!("读取 Issue 命令的当前目录失败：{error}"))
            })?;
            crate::issues::run(&directory, &args)
        }
    }
}

fn parse(args: &[OsString]) -> Result<Task, TaskError> {
    match args.first().and_then(|arg| arg.to_str()) {
        Some("--help" | "-h") if args.len() == 1 => Ok(Task::Help),
        Some("verify-package") if args.len() == 2 && (args[1] == "--help" || args[1] == "-h") => {
            Ok(Task::Help)
        }
        Some("verify-package") => parse_verify_package(&args[1..]),
        Some("profile") => Ok(Task::Profile(args[1..].to_vec())),
        Some("issue") => Ok(Task::Issue(args[1..].to_vec())),
        Some("ast-grep") => parse_ast_grep(&args[1..]),
        Some("source-loc") => parse_source_loc(&args[1..]),
        _ => Err(TaskError::InvalidInput(USAGE)),
    }
}

fn parse_source_loc(args: &[OsString]) -> Result<Task, TaskError> {
    match args {
        [] => Ok(Task::SourceLoc(None)),
        [flag] if flag == "--help" || flag == "-h" => Ok(Task::Help),
        [flag, package] if flag == "-p" || flag == "--package" => {
            let package = package
                .to_str()
                .filter(|package| !package.is_empty() && !package.starts_with('-'))
                .ok_or(TaskError::InvalidInput(USAGE))?;
            Ok(Task::SourceLoc(Some(package.into())))
        }
        _ => Err(TaskError::InvalidInput(USAGE)),
    }
}

fn parse_ast_grep(args: &[OsString]) -> Result<Task, TaskError> {
    match args {
        [] => Ok(Task::AstGrep(None)),
        [flag] if flag == "--help" || flag == "-h" => Ok(Task::Help),
        [flag, package] if flag == "-p" || flag == "--package" => {
            let package = package
                .to_str()
                .filter(|package| !package.is_empty() && !package.starts_with('-'))
                .ok_or(TaskError::InvalidInput(USAGE))?;
            Ok(Task::AstGrep(Some(package.into())))
        }
        _ => Err(TaskError::InvalidInput(USAGE)),
    }
}

fn parse_verify_package(args: &[OsString]) -> Result<Task, TaskError> {
    let mut package = None;
    let mut paths = Vec::new();
    let mut index = 0;

    while index < args.len() {
        match args[index].to_str() {
            Some("-p" | "--package") => {
                if package.is_some() {
                    return Err(TaskError::InvalidInput(USAGE));
                }
                let value = args
                    .get(index + 1)
                    .filter(|value| !value.is_empty())
                    .ok_or(TaskError::InvalidInput(USAGE))?;
                package = Some(value.clone());
                index += 2;
            }
            Some("--path") => {
                let value = args
                    .get(index + 1)
                    .filter(|value| is_workspace_relative(value))
                    .ok_or(TaskError::InvalidInput(USAGE))?;
                paths.push(value.clone());
                index += 2;
            }
            _ => return Err(TaskError::InvalidInput(USAGE)),
        }
    }

    let package = package.ok_or(TaskError::InvalidInput(USAGE))?;
    if paths.is_empty() {
        return Err(TaskError::InvalidInput(USAGE));
    }
    Ok(Task::VerifyPackage { package, paths })
}

fn is_workspace_relative(path: &OsStr) -> bool {
    !path.is_empty()
        && Path::new(path)
            .components()
            .all(|component| matches!(component, Component::Normal(_)))
}

fn package_commands(package: &OsStr, paths: &[OsString]) -> Vec<CommandSpec> {
    let mut cargo_test = vec!["test".into(), "--locked".into(), "-p".into()];
    cargo_test.push(package.to_owned());

    let cargo_check = vec![
        "check".into(),
        "--locked".into(),
        "-p".into(),
        package.to_owned(),
        "--no-default-features".into(),
        "--all-targets".into(),
    ];
    let cargo_clippy = vec![
        "clippy".into(),
        "--locked".into(),
        "-p".into(),
        package.to_owned(),
        "--all-targets".into(),
        "--all-features".into(),
        "--no-deps".into(),
        "--".into(),
        "-D".into(),
        "warnings".into(),
    ];
    let mut git_diff = vec!["diff".into(), "--check".into(), "--".into()];
    git_diff.extend(paths.iter().cloned());

    vec![
        CommandSpec {
            program: "cargo".into(),
            args: cargo_test,
        },
        CommandSpec {
            program: "cargo".into(),
            args: cargo_check,
        },
        CommandSpec {
            program: "cargo".into(),
            args: cargo_clippy,
        },
        CommandSpec {
            program: "cargo".into(),
            args: vec![
                "fmt".into(),
                "-p".into(),
                package.to_owned(),
                "--check".into(),
            ],
        },
        CommandSpec {
            program: "git".into(),
            args: git_diff,
        },
    ]
}

fn ast_grep_commands(scan_path: &OsStr) -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            program: "ast-grep".into(),
            args: vec!["test".into(), "--config".into(), "sgconfig.yml".into()],
        },
        CommandSpec {
            program: "ast-grep".into(),
            args: vec![
                "scan".into(),
                "--config".into(),
                "sgconfig.yml".into(),
                scan_path.to_owned(),
            ],
        },
    ]
}

fn run_commands(workspace_root: &Path, commands: Vec<CommandSpec>) -> Result<(), TaskError> {
    for command in commands {
        println!("运行 {}", command.display());
        let status = Command::new(&command.program)
            .args(&command.args)
            .current_dir(workspace_root)
            .status()
            .map_err(|source| TaskError::StartCommand {
                program: command.program.clone(),
                source,
            })?;
        if !status.success() {
            return Err(TaskError::CommandFailed {
                command: command.display(),
                status,
            });
        }
    }
    Ok(())
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

impl CommandSpec {
    fn display(&self) -> String {
        let args = self
            .args
            .iter()
            .map(|arg| format!("\"{}\"", arg.to_string_lossy().escape_default()))
            .collect::<Vec<_>>()
            .join(" ");
        format!(
            "\"{}\" {args}",
            self.program.to_string_lossy().escape_default()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // package 验收只运行指定 package，并按规定顺序保留各工具参数。
    #[test]
    fn package_commands_keep_the_required_scope_and_order() {
        let paths = [OsString::from("tools/xtask/src/main.rs")];
        let commands = package_commands(OsStr::new("xtask"), &paths);

        assert_eq!(commands.len(), 5);
        assert_eq!(commands[0].program, "cargo");
        assert_eq!(commands[0].args, ["test", "--locked", "-p", "xtask"]);
        assert_eq!(
            commands[1].args,
            [
                "check",
                "--locked",
                "-p",
                "xtask",
                "--no-default-features",
                "--all-targets"
            ]
        );
        assert_eq!(
            commands[2].args,
            [
                "clippy",
                "--locked",
                "-p",
                "xtask",
                "--all-targets",
                "--all-features",
                "--no-deps",
                "--",
                "-D",
                "warnings"
            ]
        );
        assert_eq!(commands[3].args, ["fmt", "-p", "xtask", "--check"]);
        assert_eq!(
            commands[4].args,
            ["diff", "--check", "--", "tools/xtask/src/main.rs"]
        );
    }

    // ast-grep 规则回归始终先运行，扫描路径由 package 选择决定。
    #[test]
    fn ast_grep_commands_preserve_rule_tests_and_scope_scan_path() {
        let commands = ast_grep_commands(OsStr::new("crates/space"));

        assert_eq!(commands.len(), 2);
        assert_eq!(commands[0].args, ["test", "--config", "sgconfig.yml"]);
        assert_eq!(
            commands[1].args,
            ["scan", "--config", "sgconfig.yml", "crates/space"]
        );
        assert_eq!(ast_grep_commands(OsStr::new("."))[1].args[3], ".");
    }

    // ast-grep package 参数支持两种写法，并拒绝缺值、重复参数和未知参数。
    #[test]
    fn ast_grep_package_arguments_are_optional_and_unambiguous() {
        assert!(matches!(
            parse(&["ast-grep".into()]),
            Ok(Task::AstGrep(None))
        ));
        for flag in ["-p", "--package"] {
            assert!(matches!(
                parse(&["ast-grep".into(), flag.into(), "space".into()]),
                Ok(Task::AstGrep(Some(package))) if package == "space"
            ));
        }
        assert!(parse(&["ast-grep".into(), "-p".into()]).is_err());
        assert!(
            parse(&[
                "ast-grep".into(),
                "-p".into(),
                "space".into(),
                "--package".into(),
                "mesh".into()
            ])
            .is_err()
        );
        assert!(parse(&["ast-grep".into(), "--unknown".into()]).is_err());
    }

    // source-loc 支持默认全 workspace 与可选 package 筛选。
    #[test]
    fn source_loc_package_arguments_are_optional_and_unambiguous() {
        assert!(matches!(
            parse(&["source-loc".into()]),
            Ok(Task::SourceLoc(None))
        ));
        for flag in ["-p", "--package"] {
            assert!(matches!(
                parse(&["source-loc".into(), flag.into(), "space".into()]),
                Ok(Task::SourceLoc(Some(package))) if package == "space"
            ));
        }
        assert!(matches!(
            parse(&["source-loc".into(), "--help".into()]),
            Ok(Task::Help)
        ));
        assert!(parse(&["source-loc".into(), "-p".into()]).is_err());
        assert!(
            parse(&[
                "source-loc".into(),
                "-p".into(),
                "space".into(),
                "--package".into(),
                "mesh".into()
            ])
            .is_err()
        );
    }

    // 子命令非零退出时任务入口必须保留失败状态。
    #[test]
    fn run_commands_reports_non_success_status() {
        #[cfg(windows)]
        let command = CommandSpec {
            program: "cmd.exe".into(),
            args: vec!["/C".into(), "exit 1".into()],
        };
        #[cfg(not(windows))]
        let command = CommandSpec {
            program: "sh".into(),
            args: vec!["-c".into(), "exit 1".into()],
        };
        let error = run_commands(&workspace_root(), vec![command]).unwrap_err();

        assert!(matches!(error, TaskError::CommandFailed { .. }));
    }

    // package 验收要求实际路径参数，拒绝缺失参数和越出 workspace 的路径。
    #[test]
    fn verify_package_requires_package_and_workspace_paths() {
        let missing_paths = [OsString::from("-p"), OsString::from("xtask")];
        assert!(
            parse(
                &[OsString::from("verify-package")]
                    .into_iter()
                    .chain(missing_paths)
                    .collect::<Vec<_>>()
            )
            .is_err()
        );

        let parent_path = [
            OsString::from("verify-package"),
            OsString::from("-p"),
            OsString::from("xtask"),
            OsString::from("--path"),
            OsString::from("../Cargo.toml"),
        ];
        assert!(parse(&parent_path).is_err());
    }
}
