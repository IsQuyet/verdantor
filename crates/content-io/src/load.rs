use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, Cursor, Read},
    path::{Path, PathBuf},
};

use content::{
    CompiledContent, ContentLimits, PackSource, ParseError, ResourcePath, TexturePixels,
    compile_with_resources_and_limits,
};
use image::{ImageFormat, ImageReader};

use crate::{LoadError, LoadLimit, LoadLimits};

/// 从显式包目录读取一份完整输入，再调用同一纯内容编译器。
///
/// 只读取有效定义实际引用的 PNG。资源先解析到提供包内的规范文件位置，
/// 不沿符号链接访问包外内容。读取完成后的编译结果不再依赖文件或加载器。
///
/// # Errors
///
/// 路径、文件、PNG、输入预算或内容规则不合法时拒绝整个候选。
pub fn load_packs(paths: &[PathBuf], limits: LoadLimits) -> Result<CompiledContent, LoadError> {
    if paths.len() > limits.max_packs {
        return Err(LoadError::Limit {
            kind: LoadLimit::Packs,
            path: None,
            required: u64::try_from(paths.len()).ok(),
            limit: as_limit(limits.max_packs),
        });
    }
    let mut input = InputReader { limits, used: 0 };
    let mut sources = Vec::with_capacity(paths.len());
    let mut directories = BTreeMap::new();
    for directory in paths {
        let root = at(directory, fs::canonicalize(directory))?;
        let manifest_path = root.join("manifest.json");
        let definitions_path = root.join("definitions.json");
        let manifest = input.text(&manifest_path)?;
        let definitions = input.text(&definitions_path)?;
        let source = PackSource::parse(&manifest, &definitions).map_err(|source| {
            let path = match &source {
                ParseError::Manifest(_) => manifest_path,
                ParseError::Definitions(_) => definitions_path,
            };
            LoadError::Parse { path, source }
        })?;
        // 重复包由核心在发起任何资源请求之前拒绝，这里不自行选择覆盖赢家。
        directories.insert(source.manifest.id.clone(), root);
        sources.push(source);
    }
    compile_with_resources_and_limits(&sources, limits.content, |pack, resource| {
        let root = directories
            .get(pack.as_str())
            .ok_or_else(|| LoadError::UnboundProvider(pack.to_string()))?;
        input.png(root, resource)
    })
    .map_err(LoadError::Compile)
}

/// 有界读取并校验单文件编译产物，不重新访问源包或纹理路径。
///
/// # Errors
///
/// 读取超限、版本、引用、像素结构或内容摘要不符时拒绝。
pub fn load_artifact(path: &Path, limits: ContentLimits) -> Result<CompiledContent, LoadError> {
    let bytes = read_file(path, limits.max_artifact_bytes, LoadLimit::ArtifactFile)?;
    CompiledContent::from_artifact_json_with_limits(&bytes, limits).map_err(LoadError::Compile)
}

struct InputReader {
    limits: LoadLimits,
    used: usize,
}

impl InputReader {
    fn read(&mut self, path: &Path, limit: usize, kind: LoadLimit) -> Result<Vec<u8>, LoadError> {
        let remaining = self.limits.max_total_input_bytes.saturating_sub(self.used);
        let (limit, kind) = if remaining < limit {
            (remaining, LoadLimit::TotalInput)
        } else {
            (limit, kind)
        };
        let bytes = read_file(path, limit, kind).map_err(|error| {
            if let LoadError::Limit {
                kind: LoadLimit::TotalInput,
                path,
                required,
                ..
            } = error
            {
                LoadError::Limit {
                    kind: LoadLimit::TotalInput,
                    path,
                    required: required.and_then(|bytes| as_limit(self.used).checked_add(bytes)),
                    limit: as_limit(self.limits.max_total_input_bytes),
                }
            } else {
                error
            }
        })?;
        self.used = self.used.checked_add(bytes.len()).ok_or(LoadError::Limit {
            kind: LoadLimit::TotalInput,
            path: Some(path.to_owned()),
            required: None,
            limit: as_limit(self.limits.max_total_input_bytes),
        })?;
        Ok(bytes)
    }

    fn text(&mut self, path: &Path) -> Result<String, LoadError> {
        let bytes = self.read(
            path,
            self.limits.max_source_file_bytes,
            LoadLimit::SourceFile,
        )?;
        String::from_utf8(bytes).map_err(|source| LoadError::Utf8 {
            path: path.to_owned(),
            source,
        })
    }

    fn png(&mut self, root: &Path, resource: &ResourcePath) -> Result<TexturePixels, LoadError> {
        let requested = root.join(resource.as_str());
        let path = at(&requested, fs::canonicalize(&requested))?;
        if !path.starts_with(root) {
            return Err(LoadError::OutsidePack {
                root: root.to_owned(),
                resolved: path,
            });
        }
        let bytes = self.read(
            &path,
            self.limits.max_resource_file_bytes,
            LoadLimit::ResourceFile,
        )?;
        let mut reader = ImageReader::with_format(Cursor::new(bytes), ImageFormat::Png);
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(self.limits.content.max_texture_dimension);
        limits.max_image_height = Some(self.limits.content.max_texture_dimension);
        limits.max_alloc = Some(as_limit(self.limits.content.max_compiled_bytes));
        reader.limits(limits);
        let pixels = reader
            .decode()
            .map_err(|source| LoadError::Image {
                path: path.clone(),
                source,
            })?
            .into_rgba8();
        TexturePixels::new(pixels.width(), pixels.height(), pixels.into_raw())
            .map_err(|source| LoadError::Pixels { path, source })
    }
}

fn read_file(path: &Path, limit: usize, kind: LoadLimit) -> Result<Vec<u8>, LoadError> {
    let file = at(path, File::open(path))?;
    let metadata = at(path, file.metadata())?;
    if !metadata.is_file() {
        return Err(LoadError::NotFile {
            path: path.to_owned(),
        });
    }
    let limit_u64 = as_limit(limit);
    if metadata.len() > limit_u64 {
        return Err(LoadError::Limit {
            kind,
            path: Some(path.to_owned()),
            required: Some(metadata.len()),
            limit: limit_u64,
        });
    }
    let cap = limit_u64.checked_add(1).ok_or_else(|| LoadError::Io {
        path: path.to_owned(),
        source: io::Error::new(
            io::ErrorKind::InvalidInput,
            "读取预算无法表达额外一个检测字节",
        ),
    })?;
    let mut bytes = Vec::new();
    at(path, file.take(cap).read_to_end(&mut bytes))?;
    if bytes.len() > limit {
        return Err(LoadError::Limit {
            kind,
            path: Some(path.to_owned()),
            required: u64::try_from(bytes.len()).ok(),
            limit: limit_u64,
        });
    }
    Ok(bytes)
}

fn as_limit(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

fn at<T>(path: &Path, result: io::Result<T>) -> Result<T, LoadError> {
    result.map_err(|source| LoadError::Io {
        path: path.to_owned(),
        source,
    })
}
