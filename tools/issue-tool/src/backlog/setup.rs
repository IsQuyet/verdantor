use std::fs::{self, DirBuilder};
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use serde::Deserialize;

use crate::error::IssueError;
use crate::git;

#[derive(Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Backlog YAML 以四个独立布尔字段声明写入与 Git 操作"
)]
struct Settings {
    backlog_directory: PathBuf,
    filesystem_only: bool,
    remote_operations: bool,
    check_active_branches: bool,
    auto_commit: bool,
}

pub(crate) struct Paths {
    pub(crate) checkout: PathBuf,
    pub(crate) shared: PathBuf,
}

pub(crate) fn initialize(root: &Path) -> Result<Paths, IssueError> {
    let paths = paths(root)?;
    if linked(&paths)? {
        return Ok(paths);
    }
    let common = git::common_dir(root)?;
    for directory in [
        common.join("xtask"),
        common.join("xtask/issues"),
        paths.shared.clone(),
    ] {
        create_private_directory(&directory)?;
    }
    if let Err(error) = create_link(&paths.shared, &paths.checkout)
        && !linked(&paths)?
    {
        return Err(io_error("创建 Backlog 工作树链接", &paths.checkout, &error));
    }
    if !linked(&paths)? {
        return Err(IssueError::Issue("Backlog 链接创建后无法确认目标".into()));
    }
    Ok(paths)
}

pub(crate) fn detach(root: &Path) -> Result<Paths, IssueError> {
    let paths = paths(root)?;
    if linked(&paths)? {
        // Windows 的目录联接用非递归 RemoveDirectory 解绑，Unix 则移除目录符号链接本身。
        #[cfg(windows)]
        let result = fs::remove_dir(&paths.checkout);
        #[cfg(unix)]
        let result = fs::remove_file(&paths.checkout);
        result.map_err(|error| io_error("解除 Backlog 工作树链接", &paths.checkout, &error))?;
    }
    Ok(paths)
}

pub(crate) fn require_link(root: &Path) -> Result<(), IssueError> {
    let paths = paths(root)?;
    if !linked(&paths)? {
        return Err(IssueError::Issue(
            "当前工作树尚未连接 Backlog 共享目录，请执行 cargo issue init".into(),
        ));
    }
    Ok(())
}

fn paths(root: &Path) -> Result<Paths, IssueError> {
    let config = root.join("backlog.config.yml");
    let bytes =
        fs::read(&config).map_err(|error| io_error("读取 Backlog 配置", &config, &error))?;
    let settings: Settings = serde_saphyr::from_slice(&bytes)
        .map_err(|error| IssueError::Issue(format!("Backlog 配置无效：{error}")))?;
    if !settings.filesystem_only
        || settings.remote_operations
        || settings.check_active_branches
        || settings.auto_commit
    {
        return Err(IssueError::Issue(
            "共享 Backlog 要求 filesystem_only 启用，且关闭远端、跨分支读取及自动提交".into(),
        ));
    }
    let relative = &settings.backlog_directory;
    if !matches!(relative.components().collect::<Vec<_>>().as_slice(), [Component::Normal(name)] if *name == ".backlog" || *name == "backlog")
    {
        return Err(IssueError::Issue(
            "backlog_directory 须为仓库根目录下的 .backlog 或 backlog".into(),
        ));
    }
    ensure_ignored(root, relative)?;
    let common = git::common_dir(root)?;
    let shared = common.join("xtask/issues/backlog");
    for directory in [
        common.join("xtask"),
        common.join("xtask/issues"),
        shared.clone(),
    ] {
        refuse_redirect(&directory)?;
    }
    Ok(Paths {
        checkout: root.join(relative),
        shared,
    })
}

fn ensure_ignored(root: &Path, path: &Path) -> Result<(), IssueError> {
    let run = |args: &[&str]| {
        Command::new("git")
            .current_dir(root)
            .args(args)
            .arg(path)
            .output()
            .map_err(|error| IssueError::Issue(format!("检查 Backlog 路径时无法启动 Git：{error}")))
    };
    let tracked = run(&["--literal-pathspecs", "ls-files", "--"])?;
    let ignored = run(&["check-ignore", "--quiet", "--"])?;
    if !tracked.status.success() || !ignored.status.success() || !tracked.stdout.is_empty() {
        return Err(IssueError::Issue(format!(
            "Backlog 工作树路径必须已被 Git 忽略且无跟踪文件：{}；{}{}",
            path.display(),
            String::from_utf8_lossy(&tracked.stderr),
            String::from_utf8_lossy(&ignored.stderr)
        )));
    }
    Ok(())
}

fn linked(paths: &Paths) -> Result<bool, IssueError> {
    match fs::symlink_metadata(&paths.checkout) {
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
        Err(error) => Err(io_error("检查 Backlog 工作树路径", &paths.checkout, &error)),
        Ok(_) => {
            let target = paths.checkout.canonicalize().ok();
            let shared = paths.shared.canonicalize().ok();
            if target.is_some() && target == shared && paths.shared.is_dir() {
                return Ok(true);
            }
            Err(IssueError::Issue(format!(
                "Backlog 工作树路径已存在且未指向共享目录，已保留：{}",
                paths.checkout.display()
            )))
        }
    }
}

fn refuse_redirect(path: &Path) -> Result<(), IssueError> {
    match fs::symlink_metadata(path) {
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(io_error("检查 Backlog 目录", path, &error)),
        Ok(metadata) if metadata.is_dir() && !is_redirect(&metadata) => Ok(()),
        Ok(_) => Err(IssueError::Issue(format!(
            "Backlog 父目录和共享目录必须是普通目录：{}",
            path.display()
        ))),
    }
}

fn create_private_directory(path: &Path) -> Result<(), IssueError> {
    let builder = &mut DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        builder.mode(0o700);
    }
    match builder.create(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == ErrorKind::AlreadyExists => refuse_redirect(path),
        Err(error) => Err(io_error("创建 Backlog 目录", path, &error)),
    }
}

#[cfg(windows)]
fn is_redirect(metadata: &fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt as _;

    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
    metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
}

#[cfg(not(windows))]
fn is_redirect(metadata: &fs::Metadata) -> bool {
    metadata.file_type().is_symlink()
}

#[cfg(windows)]
fn create_link(target: &Path, link: &Path) -> std::io::Result<()> {
    junction::create(target, link)
}

#[cfg(unix)]
fn create_link(target: &Path, link: &Path) -> std::io::Result<()> {
    std::os::unix::fs::symlink(target, link)
}

fn io_error(action: &str, path: &Path, error: &std::io::Error) -> IssueError {
    IssueError::Issue(format!("{action} {} 失败：{error}", path.display()))
}
