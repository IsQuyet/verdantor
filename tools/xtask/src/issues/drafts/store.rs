use std::{
    collections::BTreeSet,
    fs::{self, File, OpenOptions},
    io::{ErrorKind, Write},
    path::{Path, PathBuf},
};

use fs2::FileExt;
use tempfile::NamedTempFile;

use super::{
    model::Draft,
    render::{self, INDEX_MARKER},
    source::Source,
};
use crate::{
    error::TaskError,
    issues::{
        identity::NoteId,
        input::Input,
        limits::{DRAFT_STEM_MIN, DRAFT_STEM_STEP},
    },
};

pub(super) struct Directory {
    pub(super) path: PathBuf,
    _lock: File,
}

impl Directory {
    pub(super) fn open(root: &Path) -> Result<Self, TaskError> {
        let path = root.join("issues");
        if occupied(&path)? {
            let metadata = fs::symlink_metadata(&path).map_err(|error| io_error(&error))?;
            if metadata.file_type().is_symlink() || !metadata.is_dir() {
                return Err(TaskError::Issue(format!(
                    "草稿目录必须为普通目录：{}",
                    path.display()
                )));
            }
        } else {
            match fs::create_dir(&path) {
                Ok(()) => {}
                Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
                Err(error) => return Err(io_error(&error)),
            }
            let metadata = fs::symlink_metadata(&path).map_err(|error| io_error(&error))?;
            if metadata.file_type().is_symlink() || !metadata.is_dir() {
                return Err(TaskError::Issue("草稿目录在创建期间被替换".into()));
            }
        }
        let lock_path = path.join(".lock");
        check_regular(&lock_path)?;
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|error| io_error(&error))?;
        lock.try_lock_exclusive()
            .map_err(|error| TaskError::Issue(format!("草稿目录正被占用或无法加锁：{error}")))?;
        Ok(Self { path, _lock: lock })
    }

    pub(super) fn scan(&self) -> Result<Vec<Draft>, TaskError> {
        let mut drafts = Vec::new();
        let mut ids = BTreeSet::new();
        for entry in fs::read_dir(&self.path).map_err(|error| io_error(&error))? {
            let path = entry.map_err(|error| io_error(&error))?.path();
            if path.extension().is_none_or(|extension| extension != "json") {
                continue;
            }
            check_regular(&path)?;
            let Source::Managed(draft) = Source::load(&path)? else {
                return Err(TaskError::Issue(format!(
                    "草稿目录要求受管理 JSON：{}",
                    path.display()
                )));
            };
            if !ids.insert(draft.id.to_string()) {
                return Err(TaskError::Issue(format!(
                    "草稿 UUID 重复：{}（{}）",
                    draft.id,
                    path.display()
                )));
            }
            drafts.push(draft);
        }
        drafts.sort_by(|left, right| left.file_stem.cmp(&right.file_stem));
        Ok(drafts)
    }

    pub(super) fn allocate(&self, id: NoteId) -> Result<String, TaskError> {
        let compact = id.compact();
        for length in (DRAFT_STEM_MIN..=compact.len()).step_by(DRAFT_STEM_STEP) {
            let stem = &compact[..length];
            if !occupied(&self.json(stem))? && !occupied(&self.markdown(stem))? {
                return Ok(stem.to_owned());
            }
        }
        Err(TaskError::Issue(format!(
            "UUID {id} 的所有短文件名均已占用"
        )))
    }

    pub(super) fn json(&self, stem: &str) -> PathBuf {
        self.path.join(format!("{stem}.json"))
    }

    pub(super) fn markdown(&self, stem: &str) -> PathBuf {
        self.path.join(format!("{stem}.md"))
    }

    pub(super) fn index(&self) -> PathBuf {
        self.path.join("index.md")
    }

    pub(super) fn save(&self, draft: &Draft) -> Result<(), TaskError> {
        let path = self.json(&draft.file_stem);
        check_regular(&path)?;
        if occupied(&path)? {
            let Source::Managed(existing) = Source::load(&path)? else {
                return Err(TaskError::Issue("已有 JSON 不属于受管理草稿".into()));
            };
            if existing.id != draft.id {
                return Err(TaskError::Issue(format!(
                    "已有草稿属于其他 UUID：{}",
                    path.display()
                )));
            }
        }
        let bytes = serde_json::to_vec_pretty(draft)
            .map_err(|error| TaskError::Issue(format!("序列化草稿失败：{error}")))?;
        replace(&path, &bytes)
    }

    pub(super) fn preflight(&self, entries: &[(Draft, Input, String)]) -> Result<(), TaskError> {
        check_generated(&self.index(), INDEX_MARKER)?;
        for (draft, _, _) in entries {
            check_generated(&self.markdown(&draft.file_stem), &render::marker(draft))?;
        }
        Ok(())
    }

    pub(super) fn derive(&self, entries: &[(Draft, Input, String)]) -> Result<(), TaskError> {
        for (draft, input, body) in entries {
            let path = self.markdown(&draft.file_stem);
            check_generated(&path, &render::marker(draft))?;
            replace(&path, render::markdown(draft, input, body).as_bytes())?;
        }
        let path = self.index();
        check_generated(&path, INDEX_MARKER)?;
        replace(&path, render::index(entries)?.as_bytes())
    }
}

fn occupied(path: &Path) -> Result<bool, TaskError> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
        Err(error) => Err(io_error(&error)),
    }
}

fn check_regular(path: &Path) -> Result<(), TaskError> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_file() => Ok(()),
        Ok(_) => Err(TaskError::Issue(format!(
            "目标必须为普通文件，保留现有对象：{}",
            path.display()
        ))),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(io_error(&error)),
    }
}

fn check_generated(path: &Path, marker: &str) -> Result<(), TaskError> {
    check_regular(path)?;
    if occupied(path)? {
        let text = fs::read_to_string(path).map_err(|error| io_error(&error))?;
        if !text.starts_with(marker) {
            return Err(TaskError::Issue(format!(
                "保留非本事项生成的文件：{}",
                path.display()
            )));
        }
    }
    Ok(())
}

fn replace(path: &Path, bytes: &[u8]) -> Result<(), TaskError> {
    let parent = path
        .parent()
        .ok_or_else(|| TaskError::Issue("草稿目标缺少父目录".into()))?;
    let mut temporary = NamedTempFile::new_in(parent).map_err(|error| io_error(&error))?;
    temporary
        .write_all(bytes)
        .map_err(|error| io_error(&error))?;
    temporary
        .as_file()
        .sync_all()
        .map_err(|error| io_error(&error))?;
    let result = if occupied(path)? {
        temporary.persist(path)
    } else {
        temporary.persist_noclobber(path)
    };
    result.map_err(|error| TaskError::Issue(format!("保存 {} 失败：{error}", path.display())))?;
    Ok(())
}

fn io_error(error: &std::io::Error) -> TaskError {
    TaskError::Issue(format!("草稿 I/O 失败：{error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    // 前缀碰撞只延长新条目，且与用户已有 Markdown 文件共享占用检查。
    #[test]
    fn prefix_collisions_and_unrelated_files_extend_only_the_new_stem() {
        let root = tempfile::tempdir().unwrap();
        let directory = Directory::open(root.path()).unwrap();
        let first = NoteId::parse("12345678-1111-4111-8111-111111111111").unwrap();
        let second = NoteId::parse("12345678-2222-4222-8222-222222222222").unwrap();

        let first_stem = directory.allocate(first).unwrap();
        assert_eq!(first_stem, "12345678");
        fs::write(directory.markdown(&first_stem), "已有文件").unwrap();

        let extended_first = directory.allocate(first).unwrap();
        assert_eq!(extended_first, "123456781111");
        let second_stem = directory.allocate(second).unwrap();
        assert_eq!(second_stem, "123456782222");
    }

    // 所有 UUID 前缀都被占用时明确失败并保留占用文件。
    #[test]
    fn exhausted_prefixes_fail_without_overwriting_existing_files() {
        let root = tempfile::tempdir().unwrap();
        let directory = Directory::open(root.path()).unwrap();
        let id = NoteId::parse("12345678-1111-4111-8111-111111111111").unwrap();
        let compact = id.compact();
        for length in (DRAFT_STEM_MIN..=compact.len()).step_by(DRAFT_STEM_STEP) {
            fs::write(directory.markdown(&compact[..length]), "保留").unwrap();
        }
        let error = directory.allocate(id).unwrap_err();
        assert!(error.to_string().contains("所有短文件名均已占用"));
        for length in (DRAFT_STEM_MIN..=compact.len()).step_by(DRAFT_STEM_STEP) {
            assert_eq!(
                fs::read_to_string(directory.markdown(&compact[..length])).unwrap(),
                "保留"
            );
        }
    }
}
