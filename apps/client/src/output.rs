use std::{fs, io, path::Path};

/// 在启动长任务前检查已经存在的目标和缺失的父目录，不创建占位文件。
///
/// 这不是写入许可或文件名的租约。最终输出仍须使用 `create_new`，处理检查之后的
/// 文件系统变化、平台路径限制和实际写入权限，不能因预检通过而覆盖已有文件。
pub(crate) fn check_new_output_location(path: &Path) -> io::Result<()> {
    if path.file_name().is_none() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "输出路径必须指向一个文件名",
        ));
    }
    match fs::symlink_metadata(path) {
        Ok(_) => {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("拒绝覆盖已有输出：{}", path.display()),
            ));
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if !fs::metadata(parent)?.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::NotADirectory,
            format!("输出父路径不是目录：{}", parent.display()),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // 已有证据路径返回 AlreadyExists，文件内容保持原样。
    #[test]
    fn existing_evidence_is_rejected_before_work_and_is_not_modified() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("evidence.json");
        fs::write(&path, b"original evidence").unwrap();
        assert_eq!(
            check_new_output_location(&path).unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
        assert_eq!(fs::read(path).unwrap(), b"original evidence");
    }

    // 输出父目录缺失时返回 NotFound，并保持目录缺失状态。
    #[test]
    fn missing_parent_is_rejected_without_creating_it() {
        let directory = tempfile::tempdir().unwrap();
        let parent = directory.path().join("missing");
        assert_eq!(
            check_new_output_location(&parent.join("evidence.png"))
                .unwrap_err()
                .kind(),
            io::ErrorKind::NotFound
        );
        assert!(!parent.exists());
    }

    // 合法输出位置校验成功后仍保持目标文件尚未创建。
    #[test]
    fn valid_location_does_not_leave_a_placeholder() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("future.png");
        check_new_output_location(&path).unwrap();
        assert!(!path.exists());
    }

    // 已有目录作为文件输出位置时返回 AlreadyExists。
    #[test]
    fn a_directory_is_not_a_new_output_file() {
        let directory = tempfile::tempdir().unwrap();
        assert_eq!(
            check_new_output_location(directory.path())
                .unwrap_err()
                .kind(),
            io::ErrorKind::AlreadyExists
        );
    }

    // 空输出路径返回 InvalidInput。
    #[test]
    fn empty_path_is_not_an_output_location() {
        assert_eq!(
            check_new_output_location(Path::new("")).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
    }
}
