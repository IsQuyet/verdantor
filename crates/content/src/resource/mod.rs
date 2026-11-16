//! 包内资源定位、可信像素和确定性纹理处理，不持有外部文件或 GPU 资源。

mod mip;
mod path;
mod pixels;
mod procedural;
mod srgb;

pub use path::{ResourcePath, ResourcePathError};
pub use pixels::{TextureError, TexturePixels};

pub(crate) use mip::{mip_chain, validate_mips};
pub(crate) use pixels::{byte_length, mip_texels};
pub(crate) use procedural::{checker, solid};
