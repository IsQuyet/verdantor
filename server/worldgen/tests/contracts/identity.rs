use space::{SpaceId, WorldPos};
use worldgen::{Generator, TerrainBindings, TerrainGenerator, TerrainParameters};

use super::fixtures::{content, generator};

// 输入身份区分参数、种子、空间与内容绑定，点查询不依赖调用顺序。
#[test]
fn input_identity_distinguishes_inputs_and_sampling_is_stateless() {
    let original = TerrainParameters::default();
    let first = generator(original);
    let baseline = first.input_id(SpaceId(0));
    for parameters in [
        TerrainParameters {
            seed: 1,
            ..original
        },
        TerrainParameters {
            base_height: 1,
            ..original
        },
        TerrainParameters {
            sea_level: 1,
            ..original
        },
        TerrainParameters {
            relief: 1,
            ..original
        },
        TerrainParameters {
            caves: false,
            ..original
        },
    ] {
        assert_ne!(generator(parameters).input_id(SpaceId(0)), baseline);
    }
    assert_ne!(first.input_id(SpaceId(1)), baseline);
    let mut bindings = TerrainBindings::default();
    std::mem::swap(&mut bindings.rock, &mut bindings.soil);
    assert_ne!(
        TerrainGenerator::new(content(), original, &bindings)
            .unwrap()
            .input_id(SpaceId(0)),
        baseline
    );
    let pos = WorldPos::new(SpaceId(0), [17, -7, 29]);
    let expected = first.point(pos);
    for x in -10..10 {
        let _ = first.point(WorldPos::new(SpaceId(7), [x, 10, -x]));
    }
    assert_eq!(first.point(pos), expected);
    assert_eq!(first.point(pos), generator(original).point(pos));
}

// 固定输入的黄金摘要覆盖生成身份、自然材料、密度、方块与液体状态。
#[test]
fn fixed_inputs_preserve_generation_and_sample_digest() {
    let generator = generator(TerrainParameters {
        seed: 20_261_114,
        ..TerrainParameters::default()
    });
    let mut hash = blake3::Hasher::new();
    hash.update(&generator.input_id(SpaceId(7)).bytes());
    for base in [
        [-17, -70, 31],
        [0; 3],
        [i64::MIN, -8, i64::MAX - 31],
        [i64::MAX - 31, -128, i64::MIN],
    ] {
        for delta in 0..32 {
            let pos = WorldPos::new(SpaceId(7), [base[0] + delta, base[1], base[2]]);
            let sample = generator.point(pos);
            hash.update(&sample.natural.material().0.to_le_bytes());
            hash.update(&[sample.natural.density()]);
            hash.update(&sample.block.0.to_le_bytes());
            hash.update(&sample.liquid.0.to_le_bytes());
        }
    }
    assert_eq!(
        hash.finalize().to_hex().as_str(),
        "2a8c42304fce3608ea7e2fa17e4672b1a7794b3731c20f151946dfce6cb8c529"
    );
}
