use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::OnceLock,
};

use serde_json::{Value, json};

pub(super) const FORM: &str = include_str!("../../../../../.github/ISSUE_TEMPLATE/record.yml");

struct CompiledFixture {
    _directory: tempfile::TempDir,
    executable: PathBuf,
}

fn fixture_executable() -> &'static Path {
    static FIXTURE: OnceLock<CompiledFixture> = OnceLock::new();
    &FIXTURE
        .get_or_init(|| {
            let directory = tempfile::tempdir().unwrap();
            let executable = directory
                .path()
                .join(format!("fixture{}", std::env::consts::EXE_SUFFIX));
            let status = Command::new("rustc")
                .arg("--edition=2024")
                .arg("-Cdebuginfo=0")
                .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/issues_process.rs"))
                .arg("-o")
                .arg(&executable)
                .status()
                .unwrap();
            assert!(status.success());
            CompiledFixture {
                _directory: directory,
                executable,
            }
        })
        .executable
}

pub(super) struct Fixture {
    _directory: tempfile::TempDir,
    pub(super) repository: PathBuf,
    pub(super) tools: PathBuf,
    pub(super) input: PathBuf,
}

pub(super) struct Note {
    pub(super) id: String,
    pub(super) path: PathBuf,
}

impl Note {
    pub(super) fn record(&self) -> Value {
        serde_json::from_slice(&fs::read(&self.path).unwrap()).unwrap()
    }
}

impl Fixture {
    pub(super) fn new(mode: &str) -> Self {
        let directory = tempfile::tempdir().unwrap();
        let repository = directory.path().join("repo with spaces 中文");
        let tools = directory.path().join("tools");
        fs::create_dir_all(repository.join(".github/ISSUE_TEMPLATE")).unwrap();
        fs::create_dir_all(&tools).unwrap();
        fs::write(repository.join(".github/ISSUE_TEMPLATE/record.yml"), FORM).unwrap();
        fs::write(tools.join("mode"), mode).unwrap();
        fs::copy(
            fixture_executable(),
            tools.join(format!("gh{}", std::env::consts::EXE_SUFFIX)),
        )
        .unwrap();
        let input = directory.path().join("input with spaces 中文.json");
        let fixture = Self {
            _directory: directory,
            repository,
            tools,
            input,
        };
        fixture.git(&["init", "--initial-branch=fixture-branch"]);
        fixture.git(&[
            "config",
            "user.name",
            "fixture author unrelated to discoverer",
        ]);
        fixture.git(&["config", "user.email", "fixture@example.invalid"]);
        fixture.git(&[
            "remote",
            "add",
            "origin",
            "git@github.com:fixture-owner/fixture-repo.git",
        ]);
        fixture.git(&["add", ".github"]);
        fixture.git(&["commit", "-m", "fixture"]);
        fixture.write_input(&valid_input());
        fixture
    }

    pub(super) fn write_input(&self, input: &Value) {
        fs::write(&self.input, serde_json::to_vec_pretty(input).unwrap()).unwrap();
    }

    pub(super) fn form(&self) -> PathBuf {
        self.repository.join(".github/ISSUE_TEMPLATE/record.yml")
    }

    pub(super) fn run(&self, action: &str, extra: &[&str]) -> Output {
        self.run_mode(action, "none", extra)
    }

    pub(super) fn run_mode(&self, action: &str, mode: &str, extra: &[&str]) -> Output {
        let mut command = self.command();
        command
            .args(["issue", action, "--input"])
            .arg(&self.input)
            .args(["--version-mode", mode])
            .args(extra);
        if action == "create" {
            let note = self.note();
            command.args(["--note", &note.id]);
        }
        command.output().unwrap()
    }

    pub(super) fn note(&self) -> Note {
        self.note_with(&json!({"title":"private-title", "note":"private-observation", "private":{"discoverer":"private-finder", "recovery":"private-session C:\\private\\trace"}}))
    }

    pub(super) fn note_with(&self, value: &Value) -> Note {
        let input = self.tools.join("local input 中文.json");
        fs::write(&input, serde_json::to_vec_pretty(value).unwrap()).unwrap();
        let output = self
            .command()
            .args(["issue", "note", "--input"])
            .arg(input)
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
        let noted = output_json(&output);
        Note {
            id: noted["note"].as_str().unwrap().into(),
            path: PathBuf::from(noted["path"].as_str().unwrap()),
        }
    }

    pub(super) fn create_command(&self, note: &Note, mode: &str, extra: &[&str]) -> Command {
        let mut command = self.command();
        command
            .args(["issue", "create", "--input"])
            .arg(&self.input)
            .args(["--note", &note.id, "--version-mode", mode])
            .args(extra);
        command
    }

    pub(super) fn link(&self, note: &Note, url: &str) -> Output {
        self.command()
            .args(["issue", "link", "--note", &note.id, "--url", url])
            .output()
            .unwrap()
    }

    pub(super) fn command(&self) -> Command {
        let mut paths = vec![self.tools.clone()];
        paths.extend(std::env::split_paths(
            &std::env::var_os("PATH").unwrap_or_default(),
        ));
        let mut command = Command::new(env!("CARGO_BIN_EXE_xtask"));
        command
            .current_dir(&self.repository)
            .env("PATH", std::env::join_paths(paths).unwrap())
            .env("GH_TOKEN", "fixture-not-a-real-token")
            .env("GITHUB_TOKEN", "fixture-not-a-real-token")
            .env("GH_REPO", "wrong-owner/wrong-repository");
        command
    }

    pub(super) fn git(&self, args: &[&str]) -> String {
        let output = Command::new("git")
            .current_dir(&self.repository)
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", self.repository.join("empty-config"))
            .args(args)
            .output()
            .unwrap();
        assert!(output.status.success(), "git {args:?}: {}", stderr(&output));
        String::from_utf8(output.stdout).unwrap().trim().into()
    }

    pub(super) fn install_git_proxy(&self) {
        let name = format!("git{}", std::env::consts::EXE_SUFFIX);
        let real = std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
            .map(|directory| directory.join(&name))
            .find(|path| path.is_file())
            .unwrap();
        fs::write(self.tools.join("real-git"), real.to_str().unwrap()).unwrap();
        fs::copy(fixture_executable(), self.tools.join(name)).unwrap();
    }

    pub(super) fn calls(&self) -> Vec<Vec<String>> {
        fs::read_to_string(self.tools.join("calls"))
            .unwrap_or_default()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }
}

pub(super) fn valid_input() -> Value {
    json!({
        "title": "偶发更新停顿",
        "type": "Bug",
        "source": "运行时观察",
        "verification": "已观察到，尚未稳定复现",
        "description": "移动过程中观察到一次停顿，尚未定位。"
    })
}

pub(super) fn output_json(output: &Output) -> Value {
    serde_json::from_slice(&output.stdout).unwrap_or_else(|error| {
        panic!(
            "{error}; stdout={}; stderr={}",
            String::from_utf8_lossy(&output.stdout),
            stderr(output)
        )
    })
}

pub(super) fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}
