//! 同一冻结自然场的显示材料分布，不改变几何或体素身份。

mod error;
mod mixtures;
mod sample;

pub use error::AppearanceError;
pub(crate) use mixtures::MixtureResult;
pub use mixtures::{MaterialInfluence, MaterialMixtures};
pub(crate) use sample::AppearanceScratch;
