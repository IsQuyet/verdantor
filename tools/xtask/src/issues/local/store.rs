use std::{
    fs::{self, File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
};

use fs2::FileExt;

use super::{
    LocalNote, State,
    model::{FORMAT_VERSION, Record},
};
use crate::{
    error::TaskError,
    issues::{
        git,
        identity::{IssueIdentity, NoteId},
    },
};

pub(in crate::issues) struct LockedRecord {
    pub(in crate::issues) path: PathBuf,
    directory: PathBuf,
    record: Record,
    _lock: File,
}

pub(in crate::issues) fn create(
    directory: &Path,
    note: LocalNote,
) -> Result<LockedRecord, TaskError> {
    let directory = storage_directory(directory)?;
    create_directory(&directory)?;
    let id = NoteId::new();
    let path = directory.join(format!("{id}.json"));
    let lock = lock(&directory, id)?;
    if path.exists() {
        return Err(TaskError::Issue("本地暂记 UUID 已存在".into()));
    }
    let record = Record {
        format_version: FORMAT_VERSION,
        id,
        state: State::Pending { note },
    };
    save(&directory, &path, &record)?;
    Ok(LockedRecord {
        path,
        directory,
        record,
        _lock: lock,
    })
}

impl LockedRecord {
    pub(in crate::issues) fn open(directory: &Path, id: NoteId) -> Result<Self, TaskError> {
        let directory = storage_directory(directory)?;
        // 打开既有条目时不创建存储目录；未知 UUID 始终是明确的读取失败。
        let lock = lock(&directory, id)?;
        let path = directory.join(format!("{id}.json"));
        let bytes = fs::read(&path)
            .map_err(|error| TaskError::Issue(format!("读取 note {id} 失败：{error}")))?;
        let record: Record = serde_json::from_slice(&bytes)
            .map_err(|error| TaskError::Issue(format!("note {id} 文件损坏或格式无效：{error}")))?;
        record.validate(id)?;
        Ok(Self {
            path,
            directory,
            record,
            _lock: lock,
        })
    }

    pub(in crate::issues) fn id(&self) -> NoteId {
        self.record.id
    }

    pub(in crate::issues) fn state(&self) -> &State {
        &self.record.state
    }

    pub(in crate::issues) fn remember_publication(
        &mut self,
        known: Option<IssueIdentity>,
        diagnostic: Option<String>,
    ) -> Result<(), TaskError> {
        let State::Publishing {
            note,
            repository,
            submission,
            ..
        } = self.state()
        else {
            return Err(TaskError::Issue(
                "只有 Publishing 记录可以追加发布结果".into(),
            ));
        };
        let next = State::Publishing {
            note: note.clone(),
            repository: repository.clone(),
            submission: submission.clone(),
            known,
            diagnostic,
        };
        self.replace(next)
    }

    pub(in crate::issues) fn replace(&mut self, state: State) -> Result<(), TaskError> {
        let next = Record {
            format_version: FORMAT_VERSION,
            id: self.record.id,
            state,
        };
        next.validate(self.record.id)?;
        save(&self.directory, &self.path, &next)?;
        self.record = next;
        Ok(())
    }
}

fn storage_directory(directory: &Path) -> Result<PathBuf, TaskError> {
    Ok(git::common_dir(directory)?
        .join("xtask/issues")
        .join(format!("v{FORMAT_VERSION}")))
}

fn create_directory(directory: &Path) -> Result<(), TaskError> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder
        .create(directory)
        .map_err(|error| TaskError::Issue(format!("创建私有暂记目录失败：{error}")))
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

fn lock(directory: &Path, id: NoteId) -> Result<File, TaskError> {
    let file = private_options()
        .read(true)
        .create(true)
        .truncate(false)
        .open(directory.join(format!("{id}.lock")))
        .map_err(|error| TaskError::Issue(format!("打开 note {id} 锁失败：{error}")))?;
    FileExt::try_lock_exclusive(&file)
        .map_err(|error| TaskError::Issue(format!("note {id} 锁被占用或无法取得：{error}")))?;
    Ok(file)
}

fn save(directory: &Path, path: &Path, record: &Record) -> Result<(), TaskError> {
    let temporary = directory.join(format!(".{}.{}.tmp", record.id, NoteId::new()));
    let result = (|| {
        let mut file = private_options().create_new(true).open(&temporary)?;
        let bytes = serde_json::to_vec_pretty(record).map_err(std::io::Error::other)?;
        file.write_all(&bytes)?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        drop(file);
        // 同目录关闭后替换，失败路径保留原文件；未完成的临时文件不参与读取。
        fs::rename(&temporary, path)
    })();
    if let Err(error) = result {
        let _ = fs::remove_file(&temporary);
        return Err(TaskError::Issue(format!(
            "原子保存 note {} 失败：{error}",
            record.id
        )));
    }
    Ok(())
}
