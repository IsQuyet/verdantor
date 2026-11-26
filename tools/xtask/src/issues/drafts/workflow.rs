use std::{
    fs,
    path::{Path, PathBuf},
};

use super::{
    model::{Draft, DraftStatus},
    source::Source,
    store::Directory,
    time,
};
use crate::{
    error::TaskError,
    issues::{
        form::Form,
        identity::NoteId,
        input::Input,
        local::{self, LocalNote, LockedRecord, State},
        version::{Version, VersionMode},
    },
};

pub(in crate::issues) struct Exported {
    pub(in crate::issues) id: NoteId,
    pub(in crate::issues) file_stem: String,
    pub(in crate::issues) json: PathBuf,
    pub(in crate::issues) markdown: PathBuf,
    pub(in crate::issues) index: PathBuf,
}

pub(in crate::issues) struct Indexed {
    pub(in crate::issues) count: usize,
    pub(in crate::issues) open: usize,
    pub(in crate::issues) closed: usize,
    pub(in crate::issues) index: PathBuf,
}

pub(in crate::issues) struct Transitioned {
    pub(in crate::issues) id: NoteId,
    pub(in crate::issues) file_stem: String,
    pub(in crate::issues) status: DraftStatus,
    pub(in crate::issues) json: PathBuf,
    pub(in crate::issues) markdown: PathBuf,
    pub(in crate::issues) index: PathBuf,
}

pub(in crate::issues) fn export(
    root: &Path,
    form: &Form,
    source: &Source,
    mode: VersionMode,
    note: Option<NoteId>,
    version: &Version,
) -> Result<Exported, TaskError> {
    let directory = Directory::open(root)?;
    let mut head = (mode == VersionMode::Head).then(|| version.clone());
    let mut entries = prepare(root, form, directory.scan()?, &mut head)?;
    directory.preflight(&entries)?;
    let id = match note {
        Some(id) => {
            LockedRecord::open(root, id)?;
            id
        }
        None => local::create(root, LocalNote::default())?.id(),
    };
    let mut saved = None;
    let mut operation = || -> Result<Exported, TaskError> {
        let existing = entries.iter().find(|(draft, _, _)| draft.id == id);
        let now = time::now_utc()?;
        let draft = if let Some((draft, _, _)) = existing {
            if let Source::Managed(source_draft) = source
                && source_draft.file_stem != draft.file_stem
            {
                return Err(TaskError::Issue("同一 UUID 已分配其他 file_stem".into()));
            }
            Draft::update_from(draft, mode, now, source.fields().clone())
        } else if let Source::Managed(source_draft) = source {
            Draft::update_from(source_draft, mode, now, source.fields().clone())
        } else {
            let stem = directory.allocate(id)?;
            Draft::create(id, stem, mode, now, source.fields().clone())
        };
        draft.validate(&directory.json(&draft.file_stem))?;
        let input = Input::from_fields(&draft.input, form, version)?;
        let body = input.render(form);
        entries.retain(|(existing, _, _)| existing.id != id);
        entries.push((draft.clone(), input, body));
        entries.sort_by(|left, right| left.0.file_stem.cmp(&right.0.file_stem));
        directory.preflight(&entries)?;
        directory.save(&draft)?;
        saved = Some(directory.json(&draft.file_stem));
        directory.derive(&entries)?;
        Ok(Exported {
            id,
            json: directory.json(&draft.file_stem),
            markdown: directory.markdown(&draft.file_stem),
            index: directory.index(),
            file_stem: draft.file_stem,
        })
    };
    operation().map_err(|error| {
        let stage = if let Some(path) = &saved {
            format!(
                "权威 JSON 已保存于 {}；请用 issue index 重建阅读稿",
                path.display()
            )
        } else {
            "本次尚未保存权威 JSON；输入保留，可沿用此 note 重试".to_owned()
        };
        TaskError::Issue(format!(
            "草稿导出失败，note {id}，目录 {}：{stage}；{error}",
            directory.path.display()
        ))
    })
}

pub(in crate::issues) fn close(
    root: &Path,
    form: &Form,
    path: &Path,
    resolution: &str,
) -> Result<Transitioned, TaskError> {
    transition(root, form, path, |draft, now| draft.close(now, resolution))
}

pub(in crate::issues) fn reopen(
    root: &Path,
    form: &Form,
    path: &Path,
) -> Result<Transitioned, TaskError> {
    transition(root, form, path, Draft::reopen)
}

pub(in crate::issues) fn index(root: &Path, form: &Form) -> Result<Indexed, TaskError> {
    let directory = Directory::open(root)?;
    let entries = prepare(root, form, directory.scan()?, &mut None)?;
    directory.preflight(&entries)?;
    directory.derive(&entries).map_err(|error| {
        TaskError::Issue(format!(
            "阅读稿刷新失败，权威 JSON 保留；修复后重试 issue index：{error}"
        ))
    })?;
    let closed = entries
        .iter()
        .filter(|(draft, _, _)| draft.is_closed())
        .count();
    Ok(Indexed {
        count: entries.len(),
        open: entries.len() - closed,
        closed,
        index: directory.index(),
    })
}

fn transition(
    root: &Path,
    form: &Form,
    path: &Path,
    mutate: impl FnOnce(&mut Draft, String) -> Result<(), TaskError>,
) -> Result<Transitioned, TaskError> {
    let Source::Managed(target) = Source::load(path)? else {
        return Err(TaskError::Issue(format!(
            "状态变更仅支持 issues/ 目录下的受管理草稿 JSON：{}",
            path.display()
        )));
    };
    let directory = Directory::open(root)?;
    let expected = directory.json(&target.file_stem);
    let target_canonical = fs::canonicalize(path).map_err(|error| {
        TaskError::Issue(format!("解析草稿路径 {} 失败：{error}", path.display()))
    })?;
    let expected_canonical = fs::canonicalize(&expected).map_err(|_| {
        TaskError::Issue(format!(
            "目标草稿不在当前仓库 issues/ 目录内：{}",
            path.display()
        ))
    })?;
    if target_canonical != expected_canonical {
        return Err(TaskError::Issue(format!(
            "目标草稿不在当前仓库 issues/ 目录内：{}",
            path.display()
        )));
    }
    ensure_local_lifecycle_allowed(root, target.id)?;
    let mut entries = prepare(root, form, directory.scan()?, &mut None)?;
    directory.preflight(&entries)?;
    let Some(entry) = entries
        .iter_mut()
        .find(|(draft, _, _)| draft.id == target.id)
    else {
        return Err(TaskError::Issue(format!(
            "草稿目录中未找到对应草稿：{}",
            target.file_stem
        )));
    };
    let now = time::now_utc()?;
    mutate(&mut entry.0, now)?;
    entry.0.validate(&expected)?;
    let updated = entry.0.clone();
    directory.save(&updated)?;
    directory.derive(&entries).map_err(|error| {
        TaskError::Issue(format!(
            "权威 JSON 已保存于 {}；阅读稿刷新失败，请用 issue index 重建：{error}",
            expected.display()
        ))
    })?;
    Ok(Transitioned {
        id: updated.id,
        json: directory.json(&updated.file_stem),
        markdown: directory.markdown(&updated.file_stem),
        index: directory.index(),
        file_stem: updated.file_stem,
        status: updated.status,
    })
}

fn ensure_local_lifecycle_allowed(root: &Path, id: NoteId) -> Result<(), TaskError> {
    let Ok(record) = LockedRecord::open(root, id) else {
        return Ok(());
    };
    match record.state() {
        State::Pending { .. } => Ok(()),
        State::Publishing { .. } => Err(TaskError::Issue(
            "该草稿对应的私有暂记处于 Publishing，请先完成远端核验或恢复，不在本地更改状态".into(),
        )),
        State::Linked { issue, .. } => Err(TaskError::Issue(format!(
            "该事项已关联 GitHub #{} {}，远端状态由 GitHub 管理，不在本地更改状态",
            issue.number, issue.url
        ))),
    }
}

fn prepare(
    root: &Path,
    form: &Form,
    drafts: Vec<Draft>,
    head: &mut Option<Version>,
) -> Result<Vec<(Draft, Input, String)>, TaskError> {
    drafts
        .into_iter()
        .map(|draft| {
            let version = if draft.version_mode == VersionMode::Head {
                if head.is_none() {
                    *head = Some(VersionMode::Head.resolve(root, draft.input.version_field())?);
                }
                head.clone()
                    .ok_or_else(|| TaskError::Issue("缺少已解析的 HEAD".into()))?
            } else {
                draft
                    .version_mode
                    .resolve(root, draft.input.version_field())?
            };
            let input = Input::from_fields(&draft.input, form, &version).map_err(|error| {
                TaskError::Issue(format!("草稿 {} 校验失败：{error}", draft.file_stem))
            })?;
            let body = input.render(form);
            Ok((draft, input, body))
        })
        .collect()
}
