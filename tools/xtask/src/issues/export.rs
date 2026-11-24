use std::{io::Write, path::Path};

use tempfile::NamedTempFile;

use crate::error::TaskError;

pub(super) fn write(path: &Path, body: &str) -> Result<(), TaskError> {
    let directory = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut temporary = NamedTempFile::new_in(directory).map_err(|error| {
        TaskError::Issue(format!(
            "创建 Markdown 导出临时文件失败（目标 {}）：{error}",
            path.display()
        ))
    })?;
    temporary.write_all(body.as_bytes()).map_err(|error| {
        TaskError::Issue(format!(
            "写入 Markdown 导出内容失败（目标 {}）：{error}",
            path.display()
        ))
    })?;
    // 完整生成后才创建目标，已有文件和链接均保留原样。
    temporary.persist_noclobber(path).map_err(|error| {
        TaskError::Issue(format!(
            "保存 Markdown 导出文件失败（目标 {}，已有文件保留）：{error}",
            path.display()
        ))
    })?;
    Ok(())
}
