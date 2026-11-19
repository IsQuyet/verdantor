use std::sync::Arc;

use content::{CompiledContent, PackSource, compile};
use worldgen::{TerrainBindings, TerrainGenerator, TerrainParameters};

pub(super) fn content() -> Arc<CompiledContent> {
    let source = PackSource::parse(
        include_str!("../../../../content/verdantor.base/manifest.json"),
        include_str!("../../../../content/verdantor.base/definitions.json"),
    )
    .unwrap();
    Arc::new(compile(&[source]).unwrap())
}

pub(super) fn generator(parameters: TerrainParameters) -> TerrainGenerator {
    TerrainGenerator::new(content(), parameters, &TerrainBindings::default()).unwrap()
}
