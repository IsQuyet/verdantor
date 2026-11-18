use std::{
    error::Error,
    fmt,
    fs::OpenOptions,
    io::{self, Cursor, Write},
    path::{Path, PathBuf},
};

use bevy::{image::IntoDynamicImageError, prelude::Image};

#[derive(Debug)]
pub(crate) enum CaptureError {
    Convert(IntoDynamicImageError),
    Encode(image::ImageError),
    Create { path: PathBuf, source: io::Error },
    Write { path: PathBuf, source: io::Error },
}

impl fmt::Display for CaptureError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Convert(error) => write!(formatter, "GPU 截图不能转换为 PNG 像素：{error}"),
            Self::Encode(error) => write!(formatter, "GPU 截图 PNG 编码失败：{error}"),
            Self::Create { path, source } => {
                write!(formatter, "不能新建诊断 PNG {}：{source}", path.display())
            }
            Self::Write { path, source } => {
                write!(formatter, "诊断 PNG {} 写入失败：{source}", path.display())
            }
        }
    }
}

impl Error for CaptureError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Convert(source) => Some(source),
            Self::Encode(source) => Some(source),
            Self::Create { source, .. } | Self::Write { source, .. } => Some(source),
        }
    }
}

/// 先完成转换与 PNG 编码，再独占创建目标，不覆盖已有文件或创建父目录。
pub(crate) fn save_png(image: &Image, path: &Path) -> Result<(), CaptureError> {
    let dynamic = image
        .clone()
        .try_into_dynamic()
        .map_err(CaptureError::Convert)?;
    let mut encoded = Cursor::new(Vec::new());
    dynamic
        .write_to(&mut encoded, image::ImageFormat::Png)
        .map_err(CaptureError::Encode)?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|source| CaptureError::Create {
            path: path.to_path_buf(),
            source,
        })?;
    write_encoded(&mut file, encoded.get_ref(), path)
}

fn write_encoded(output: &mut impl Write, encoded: &[u8], path: &Path) -> Result<(), CaptureError> {
    output
        .write_all(encoded)
        .and_then(|()| output.flush())
        .map_err(|source| CaptureError::Write {
            path: path.to_path_buf(),
            source,
        })
}

#[cfg(test)]
mod tests {
    use bevy::{
        asset::RenderAssetUsages,
        render::render_resource::{Extent3d, TextureDimension, TextureFormat},
    };

    use super::*;

    fn sample_image() -> Image {
        Image::new(
            Extent3d {
                width: 2,
                height: 1,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            vec![10, 20, 30, 255, 40, 50, 60, 77],
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::MAIN_WORLD,
        )
    }

    // PNG 往返保留实际尺寸、RGBA 像素与透明度，不依赖窗口或外部截屏。
    #[test]
    fn png_round_trip_preserves_rgba_pixels() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("GPU 证据.PNG");
        let image = sample_image();
        save_png(&image, &path).unwrap();
        let bytes = std::fs::read(path).unwrap();
        let decoded = image::load_from_memory_with_format(&bytes, image::ImageFormat::Png)
            .unwrap()
            .into_rgba8();
        assert_eq!(decoded.dimensions(), (2, 1));
        assert_eq!(decoded.into_raw(), image.data.unwrap());
    }

    // 交换链常用 BGRA，文件应保存它实际表示的颜色而不是照抄通道顺序。
    #[test]
    fn bgra_capture_preserves_displayed_colors() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("bgra.png");
        let mut image = sample_image();
        image.texture_descriptor.format = TextureFormat::Bgra8UnormSrgb;
        save_png(&image, &path).unwrap();
        let decoded = image::open(path).unwrap().into_rgba8();
        assert_eq!(decoded.into_raw(), vec![30, 20, 10, 255, 60, 50, 40, 77]);
        assert_eq!(image.data.unwrap(), vec![10, 20, 30, 255, 40, 50, 60, 77]);
    }

    // 目标已存在时必须由 create_new 原子拒绝，原字节不能被截断或覆盖。
    #[test]
    fn existing_file_keeps_original_bytes() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("existing.png");
        let original = b"existing evidence must remain unchanged";
        std::fs::write(&path, original).unwrap();
        let error = save_png(&sample_image(), &path).unwrap_err();
        assert!(matches!(error, CaptureError::Create { source, .. }
            if source.kind() == io::ErrorKind::AlreadyExists));
        assert_eq!(std::fs::read(path).unwrap(), original);
    }

    // 未取得图像数据时在文件创建前失败，不能留下冒充证据的空文件。
    #[test]
    fn invalid_image_does_not_create_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("invalid.png");
        let mut image = sample_image();
        image.data = None;
        assert!(matches!(
            save_png(&image, &path),
            Err(CaptureError::Convert(_))
        ));
        assert!(!path.exists());
    }

    // PNG 编码失败同样发生在创建目标之前，零尺寸不能生成假文件。
    #[test]
    fn encoding_failure_does_not_create_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("empty.png");
        let mut image = sample_image();
        image.texture_descriptor.size.width = 0;
        image.texture_descriptor.size.height = 0;
        image.data = Some(Vec::new());
        assert!(matches!(
            save_png(&image, &path),
            Err(CaptureError::Encode(_))
        ));
        assert!(!path.exists());
    }

    // 不自动创建缺失的父目录，I/O 错误保留路径与系统错误性质。
    #[test]
    fn missing_parent_is_reported_without_creating_directories() {
        let directory = tempfile::tempdir().unwrap();
        let parent = directory.path().join("missing");
        let path = parent.join("capture.png");
        let error = save_png(&sample_image(), &path).unwrap_err();
        assert!(error.to_string().contains("不能新建诊断 PNG"));
        assert!(matches!(error, CaptureError::Create { source, .. }
            if source.kind() == io::ErrorKind::NotFound));
        assert!(!parent.exists());
    }

    // 写入拒绝必须返回错误，不能把只完成编码当作截图保存成功。
    #[test]
    fn write_failure_is_reported() {
        let mut storage = [0_u8; 0];
        let mut output = Cursor::new(storage.as_mut_slice());
        let error =
            write_encoded(&mut output, b"encoded png", Path::new("capture.png")).unwrap_err();
        assert!(error.to_string().contains("写入失败"));
        assert!(matches!(error, CaptureError::Write { source, .. }
            if source.kind() == io::ErrorKind::WriteZero));
    }

    struct FlushFailure;

    impl Write for FlushFailure {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            Ok(buffer.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Err(io::Error::other("模拟刷新失败"))
        }
    }

    // 即使全部字节已交给 writer，刷新失败仍不能宣布保存完成。
    #[test]
    fn flush_failure_is_reported() {
        let error =
            write_encoded(&mut FlushFailure, b"encoded png", Path::new("capture.png")).unwrap_err();
        assert!(matches!(error, CaptureError::Write { source, .. }
            if source.to_string().contains("模拟刷新失败")));
    }
}
