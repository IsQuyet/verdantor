use std::{
    fs::{self, File, OpenOptions},
    io::{ErrorKind, Write},
    path::{Path, PathBuf},
};

use fs2::FileExt;

use super::{
    State,
    model::{BacklogStamp, FORMAT_VERSION, Record},
};
use crate::error::IssueError;
use crate::git;
use crate::identity::{BacklogId, IssueIdentity};

pub(crate) struct LockedRecord {
    path: PathBuf,
    directory: PathBuf,
    record: Record,
    _lock: File,
}

impl LockedRecord {
    pub(crate) fn open_backlog(
        root: &Path,
        id: &BacklogId,
        created_at: &str,
    ) -> Result<Self, IssueError> {
        let directory = backlog_directory(root)?;
        create_directory(&directory)?;
        let lock = lock(&directory, id.as_str())?;
        let path = backlog_path(&directory, id);
        let record = if let Some(record) = read_backlog(&path, id, created_at)? {
            record
        } else {
            let stamp = BacklogStamp {
                task_id: id.as_str().into(),
                created_at: created_at.into(),
            };
            let record = Record {
                format_version: FORMAT_VERSION,
                backlog: stamp,
                state: State::Pending,
            };
            save(&directory, &path, &record)?;
            record
        };
        Ok(Self {
            path,
            directory,
            record,
            _lock: lock,
        })
    }

    pub(crate) fn state(&self) -> &State {
        &self.record.state
    }

    pub(crate) fn remember_publication(
        &mut self,
        known: Option<IssueIdentity>,
        diagnostic: Option<String>,
    ) -> Result<(), IssueError> {
        let State::Publishing {
            repository,
            submission,
            ..
        } = self.state()
        else {
            return Err(IssueError::Issue(
                "只有 Publishing 记录可以追加发布结果".into(),
            ));
        };
        let next = State::Publishing {
            repository: repository.clone(),
            submission: submission.clone(),
            known,
            diagnostic,
        };
        self.replace(next)
    }

    pub(crate) fn replace(&mut self, state: State) -> Result<(), IssueError> {
        let next = Record {
            format_version: FORMAT_VERSION,
            backlog: self.record.backlog.clone(),
            state,
        };
        next.validate()?;
        save(&self.directory, &self.path, &next)?;
        self.record = next;
        Ok(())
    }
}

pub(crate) fn backlog_state(
    root: &Path,
    id: &BacklogId,
    created_at: &str,
) -> Result<State, IssueError> {
    let path = backlog_path(&backlog_directory(root)?, id);
    Ok(read_backlog(&path, id, created_at)?.map_or(State::Pending, |record| record.state))
}

fn backlog_directory(root: &Path) -> Result<PathBuf, IssueError> {
    Ok(storage_directory(root)?.join("backlog"))
}

fn backlog_path(directory: &Path, id: &BacklogId) -> PathBuf {
    directory.join(format!("{}.json", id.as_str()))
}

fn read_backlog(
    path: &Path,
    id: &BacklogId,
    created_at: &str,
) -> Result<Option<Record>, IssueError> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(IssueError::Issue(format!(
                "读取 Backlog 发布事务 {} 失败：{error}",
                id.as_str()
            )));
        }
    };
    let record: Record = serde_json::from_slice(&bytes).map_err(|error| {
        IssueError::Issue(format!("Backlog 发布事务 {} 损坏：{error}", id.as_str()))
    })?;
    if record.backlog.task_id != id.as_str() || record.backlog.created_at != created_at {
        return Err(IssueError::Issue(format!(
            "Backlog 任务 {} 与原发布身份不一致，已保留原事务，请使用新的任务 ID",
            id.as_str()
        )));
    }
    record.validate()?;
    Ok(Some(record))
}

fn storage_directory(directory: &Path) -> Result<PathBuf, IssueError> {
    Ok(git::common_dir(directory)?
        .join("xtask/issues")
        .join(format!("v{FORMAT_VERSION}")))
}

fn create_directory(directory: &Path) -> Result<(), IssueError> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder
        .create(directory)
        .map_err(|error| IssueError::Issue(format!("创建发布事务目录失败：{error}")))
}

fn private_options() -> OpenOptions {
    let mut options = OpenOptions::new();
    options.write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options
}

fn lock(directory: &Path, id: &str) -> Result<File, IssueError> {
    let file = private_options()
        .read(true)
        .create(true)
        .truncate(false)
        .open(directory.join(format!("{id}.lock")))
        .map_err(|error| IssueError::Issue(format!("打开发布事务 {id} 锁失败：{error}")))?;
    FileExt::try_lock_exclusive(&file)
        .map_err(|error| IssueError::Issue(format!("发布事务 {id} 锁被占用或无法取得：{error}")))?;
    Ok(file)
}

fn save(directory: &Path, path: &Path, record: &Record) -> Result<(), IssueError> {
    let result = (|| {
        let mut temporary = tempfile::NamedTempFile::new_in(directory)?;
        let bytes = serde_json::to_vec_pretty(record).map_err(std::io::Error::other)?;
        temporary.write_all(&bytes)?;
        temporary.write_all(
            b"
",
        )?;
        temporary.as_file().sync_all()?;
        temporary.persist(path).map_err(|error| error.error)?;
        Ok::<_, std::io::Error>(())
    })();
    result.map_err(|error| {
        IssueError::Issue(format!(
            "原子保存发布事务 {} 失败：{error}",
            record.backlog.task_id
        ))
    })
}
