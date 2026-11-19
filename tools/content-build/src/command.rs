use std::{
    ffi::OsString,
    fs, io,
    io::Write as _,
    path::{Component, Path, PathBuf},
};

use content::{compiled_schema, definitions_schema, manifest_schema};
use content_io::{LoadLimits, load_packs};

use crate::error::CommandError;

const USAGE: &str = "content-build build <content目录> <产物路径>\ncontent-build schema <输出目录>";
type CommandResult<T> = Result<T, CommandError>;

fn at<T>(path: &Path, result: io::Result<T>) -> CommandResult<T> {
    result.map_err(|source| CommandError::File {
        path: path.to_owned(),
        source,
    })
}

pub(super) fn run(args: &[OsString]) -> CommandResult<()> {
    match args {
        [command] if command == "--help" || command == "-h" => {
            println!("{USAGE}");
            Ok(())
        }
        [command, root, output] if command == "build" => build(Path::new(root), Path::new(output)),
        [command, output] if command == "schema" => write_schemas(Path::new(output)),
        _ => Err(CommandError::InvalidInput(USAGE)),
    }
}

fn build(root: &Path, output: &Path) -> CommandResult<()> {
    let source_root = at(root, fs::canonicalize(root))?;
    let output = at(output, resolve_destination(output))?;
    if output.starts_with(&source_root) {
        return Err(CommandError::InvalidInput("编译产物必须位于内容源目录之外"));
    }
    let output = output.as_path();
    let entries = at(root, fs::read_dir(root))?;
    let mut directories = Vec::new();
    for entry in entries {
        let entry = at(root, entry)?;
        if at(&entry.path(), entry.file_type())?.is_dir() {
            directories.push(entry.path());
        }
    }
    directories.sort();
    if directories.is_empty() {
        return Err(CommandError::InvalidInput("content 目录中没有内容包"));
    }
    // 全部解析、有效资源读取和编译成功后才接触产物，失败保留上一次可用输出。
    let compiled = load_packs(&directories, LoadLimits::default()).map_err(CommandError::Load)?;
    write(
        output,
        &compiled.artifact_json().map_err(CommandError::Compile)?,
    )?;
    println!(
        "已编译 {} 个内容包，内容身份 {}，产物 {}",
        directories.len(),
        compiled.id(),
        output.display()
    );
    Ok(())
}

fn write_schemas(output: &Path) -> CommandResult<()> {
    for (name, schema) in [
        ("manifest.schema.json", manifest_schema()),
        ("definitions.schema.json", definitions_schema()),
        ("compiled.schema.json", compiled_schema()),
    ] {
        write(
            &output.join(name),
            &serde_json::to_vec_pretty(&schema).map_err(CommandError::Json)?,
        )?;
    }
    println!("已生成内容源 Schema：{}", output.display());
    Ok(())
}

fn resolve_destination(path: &Path) -> io::Result<PathBuf> {
    let mut resolved = PathBuf::new();
    for component in std::path::absolute(path)?.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                resolved.pop();
            }
            Component::Prefix(_) | Component::RootDir => resolved.push(component),
            Component::Normal(_) => {
                resolved.push(component);
                match fs::symlink_metadata(&resolved) {
                    Ok(_) => resolved = fs::canonicalize(&resolved)?,
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                    Err(error) => return Err(error),
                }
            }
        }
    }
    Ok(resolved)
}

fn write(path: &Path, bytes: &[u8]) -> CommandResult<()> {
    let absolute = at(path, std::path::absolute(path))?;
    let parent = absolute
        .parent()
        .ok_or(CommandError::InvalidInput("产物必须是文件路径"))?;
    at(parent, fs::create_dir_all(parent))?;
    let mut temporary = at(parent, tempfile::NamedTempFile::new_in(parent))?;
    at(path, temporary.write_all(bytes))?;
    // 替换目录项，不截断旧文件，避免通过硬链接修改另一处的输入源文件。
    at(
        path,
        temporary
            .persist(path)
            .map(|_| ())
            .map_err(|error| error.error),
    )
}
