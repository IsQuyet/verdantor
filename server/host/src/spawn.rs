use character::{LandingOutcome, MoveError, Pose, Walker};
use density_sampling::{DensityResult, DensitySamplingError, sample_density};
use query::{QueryError, TerrainChunk};
use space::ChunkKey;
use voxel::{Lookup, NaturalSample};
use world::Residency;
use worldgen::Generator;

const HORIZONTAL_OFFSETS: [[f64; 2]; 9] = [
    [0.0, 0.0],
    [2.0, 0.0],
    [-2.0, 0.0],
    [0.0, 2.0],
    [0.0, -2.0],
    [2.0, 2.0],
    [-2.0, 2.0],
    [2.0, -2.0],
    [-2.0, -2.0],
];
const HEIGHT_OFFSETS: [f64; 3] = [0.0, 4.0, -4.0];
const SEARCH_DEPTH: f64 = 12.0;

pub(crate) enum Search {
    Found(Pose),
    Missing(ChunkKey),
    Exhausted,
}

pub(crate) fn choose<'a, G: Generator + 'static>(
    world: &Residency<G>,
    walker: &Walker,
    preferred: Pose,
    allows: &dyn Fn(ChunkKey) -> bool,
    mut terrain: impl FnMut(ChunkKey) -> Option<&'a TerrainChunk>,
) -> Result<Search, MoveError> {
    #[cfg(feature = "profiling")]
    let _search =
        tracing::info_span!(target: "verdantor::profiling", "host.motion.spawn").entered();
    let [x, y, z] = preferred.center();
    for [dx, dz] in HORIZONTAL_OFFSETS {
        for dy in HEIGHT_OFFSETS {
            let candidate = match Pose::new(preferred.frame(), [x + dx, y + dy, z + dz]) {
                Ok(pose) => pose,
                Err(MoveError::Space(_)) => continue,
                Err(error) => return Err(error),
            };
            match probe(world, walker, candidate, allows, &mut terrain) {
                Ok(Some(result)) => return Ok(result),
                Ok(None) | Err(MoveError::Space(_) | MoveError::Terrain(QueryError::Space(_))) => {}
                Err(error) => return Err(error),
            }
        }
    }
    Ok(Search::Exhausted)
}

fn probe<'a, G: Generator + 'static>(
    world: &Residency<G>,
    walker: &Walker,
    start: Pose,
    allows: &dyn Fn(ChunkKey) -> bool,
    terrain: impl FnMut(ChunkKey) -> Option<&'a TerrainChunk>,
) -> Result<Option<Search>, MoveError> {
    // 胶囊完全包在自然实体内时可能没有曲面接触，先验证探测起点所在的连续自然场。
    match density(world, &start, allows)? {
        DensityResult::Sampled { density, .. } if density >= f64::from(NaturalSample::SURFACE) => {}
        DensityResult::Sampled { .. } => return Ok(None),
        DensityResult::NotReady(missing) => {
            return Ok(Some(Search::Missing(ChunkKey::containing(missing.source))));
        }
    }
    let landed = match walker.landing(start, SEARCH_DEPTH, terrain)? {
        LandingOutcome::Supported(pose) => pose,
        LandingOutcome::Unavailable => return Ok(None),
        LandingOutcome::NotReady { key } => return Ok(Some(Search::Missing(key))),
    };
    match density(world, &landed, allows)? {
        DensityResult::Sampled { density, .. } => {
            Ok((density >= f64::from(NaturalSample::SURFACE)).then_some(Search::Found(landed)))
        }
        DensityResult::NotReady(missing) => {
            Ok(Some(Search::Missing(ChunkKey::containing(missing.source))))
        }
    }
}

fn density<G: Generator + 'static>(
    world: &Residency<G>,
    pose: &Pose,
    allows: &dyn Fn(ChunkKey) -> bool,
) -> Result<DensityResult, MoveError> {
    sample_density(pose.frame(), pose.center(), |pos| {
        if !allows(ChunkKey::containing(pos)) {
            return Lookup::NotResident;
        }
        match world.sample(pos) {
            Lookup::Known(sample) => Lookup::Known(sample.sample().natural),
            Lookup::NotResident => Lookup::NotResident,
        }
    })
    .map_err(|error| match error {
        DensitySamplingError::InvalidInput => MoveError::Terrain(QueryError::InvalidInput),
        DensitySamplingError::Space(error) => MoveError::Terrain(QueryError::Space(error)),
    })
}
