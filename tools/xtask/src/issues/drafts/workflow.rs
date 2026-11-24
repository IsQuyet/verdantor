use std::path::{Path, PathBuf};

use super::{model::Draft, source::Source, store::Directory};
use crate::{
    error::TaskError,
    issues::{
        form::Form,
        identity::NoteId,
        input::Input,
        local::{self, LocalNote, LockedRecord},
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
        let stem = if let Some((draft, _, _)) = existing {
            if let Source::Managed(source) = source
                && source.file_stem != draft.file_stem
            {
                return Err(TaskError::Issue("同一 UUID 已分配其他 file_stem".into()));
            }
            draft.file_stem.clone()
        } else if let Source::Managed(draft) = source {
            draft.file_stem.clone()
        } else {
            directory.allocate(id)?
        };
        let draft = Draft::new(id, stem, mode, source.fields().clone());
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

pub(in crate::issues) fn index(root: &Path, form: &Form) -> Result<(usize, PathBuf), TaskError> {
    let directory = Directory::open(root)?;
    let entries = prepare(root, form, directory.scan()?, &mut None)?;
    directory.preflight(&entries)?;
    directory.derive(&entries).map_err(|error| {
        TaskError::Issue(format!(
            "阅读稿刷新失败，权威 JSON 保留；修复后重试 issue index：{error}"
        ))
    })?;
    Ok((entries.len(), directory.index()))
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
                    *head = Some(VersionMode::Head.resolve(root)?);
                }
                head.clone()
                    .ok_or_else(|| TaskError::Issue("缺少已解析的 HEAD".into()))?
            } else {
                draft.version_mode.resolve(root)?
            };
            let input = Input::from_fields(&draft.input, form, &version).map_err(|error| {
                TaskError::Issue(format!("草稿 {} 校验失败：{error}", draft.file_stem))
            })?;
            let body = input.render(form);
            Ok((draft, input, body))
        })
        .collect()
}
