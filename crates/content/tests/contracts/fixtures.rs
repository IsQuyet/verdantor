use std::num::{NonZeroU8, NonZeroU16, NonZeroU32};

use content::{
    BlockState, Coexistence, CompileError, CompiledBlock, CompiledContent, CompiledTemplate,
    DefinitionBody, DefinitionChange, Manifest, NaturalAppearanceSource, PackSource, QuarterTurn,
    ResourcePath, SOURCE_FORMAT_VERSION, ShapeBox, ShapePatch, StableName, SurfaceParameters,
    TexturePeriod, TexturePixels, TextureSource, TransitionMode,
};

pub(super) const TURNS: [QuarterTurn; 4] = [
    QuarterTurn::R0,
    QuarterTurn::R90,
    QuarterTurn::R180,
    QuarterTurn::R270,
];

pub(super) const FACES: [&str; 6] = [
    "base:west",
    "base:east",
    "base:bottom",
    "base:top",
    "base:north",
    "base:south",
];

pub(super) fn pack(
    id: &str,
    dependencies: &[&str],
    definitions: Vec<DefinitionChange>,
) -> PackSource {
    PackSource {
        manifest: Manifest {
            format_version: SOURCE_FORMAT_VERSION,
            id: id.to_owned(),
            dependencies: dependencies
                .iter()
                .map(|value| (*value).to_owned())
                .collect(),
        },
        definitions,
    }
}

pub(super) fn define(id: &str, definition: DefinitionBody) -> DefinitionChange {
    DefinitionChange::Define {
        id: id.to_owned(),
        definition,
    }
}

pub(super) fn water(max_level: u8) -> DefinitionBody {
    DefinitionBody::Liquid {
        max_level: NonZeroU8::new(max_level).unwrap(),
    }
}

pub(super) fn base_pack() -> PackSource {
    pack(
        "base",
        &[],
        vec![
            natural("base:rock", None),
            natural("base:soil", None),
            define("base:water", water(8)),
        ],
    )
}

pub(super) fn replacement(id: &str, after: &str, max_level: u8) -> PackSource {
    pack(
        id,
        &[after],
        vec![DefinitionChange::Replace {
            id: "base:water".to_owned(),
            after: after.to_owned(),
            definition: water(max_level),
        }],
    )
}

pub(super) fn solid(id: &str, size: [u16; 2], color: [u8; 4]) -> DefinitionChange {
    define(
        id,
        DefinitionBody::Texture {
            source: TextureSource::Solid { size, color },
        },
    )
}

pub(super) fn png(id: &str, path: &str) -> DefinitionChange {
    define(
        id,
        DefinitionBody::Texture {
            source: TextureSource::Png {
                path: ResourcePath::new(path).unwrap(),
            },
        },
    )
}

pub(super) fn surface(id: &str, albedo: &str) -> DefinitionChange {
    let defaults = SurfaceParameters::default();
    define(
        id,
        DefinitionBody::Surface {
            albedo: albedo.to_owned(),
            tint: defaults.tint(),
            roughness: defaults.roughness(),
            metallic: defaults.metallic(),
        },
    )
}

pub(super) fn appearance(sides: &str) -> NaturalAppearanceSource {
    NaturalAppearanceSource {
        sides: sides.to_owned(),
        top: None,
        bottom: None,
        period: TexturePeriod {
            cells: NonZeroU32::new(32).unwrap(),
            repeats: NonZeroU16::MIN,
        },
        projection_sharpness: 4.0,
    }
}

pub(super) fn natural(id: &str, sides: Option<&str>) -> DefinitionChange {
    define(
        id,
        DefinitionBody::Natural {
            appearance: sides.map(appearance),
        },
    )
}

pub(super) fn transition(id: &str, materials: [&str; 2], mode: TransitionMode) -> DefinitionChange {
    define(
        id,
        DefinitionBody::Transition {
            materials: materials.map(str::to_owned),
            mode,
        },
    )
}

pub(super) fn period() -> TexturePeriod {
    TexturePeriod {
        cells: NonZeroU32::new(8).unwrap(),
        repeats: NonZeroU16::new(3).unwrap(),
    }
}

pub(super) fn cube(id: &str, faces: [&str; 6]) -> DefinitionChange {
    define(
        id,
        DefinitionBody::Cube {
            faces: faces.map(str::to_owned),
            period: period(),
        },
    )
}

pub(super) fn painted(size: [u16; 2]) -> PackSource {
    pack(
        "base",
        &[],
        vec![
            solid("base:paint", size, [32, 64, 128, 255]),
            surface("base:surface", "base:paint"),
            natural("base:rock", Some("base:surface")),
        ],
    )
}

pub(super) fn cubed() -> PackSource {
    let mut source = painted([1, 1]);
    source
        .definitions
        .push(cube("base:brick", ["base:surface"; 6]));
    source
}

pub(super) fn pixels(width: u32, height: u32, color: [u8; 4]) -> TexturePixels {
    let count = usize::try_from(width * height).unwrap();
    TexturePixels::new(width, height, color.repeat(count)).unwrap()
}

pub(super) fn texture_mips<'a>(content: &'a CompiledContent, name: &str) -> &'a [TexturePixels] {
    let texture = content.texture(content.texture_id(name).unwrap()).unwrap();
    content.texture_arrays()[texture.array().index()].layers()
        [usize::try_from(texture.layer()).unwrap()]
    .mips()
}

pub(super) fn artifact(content: &CompiledContent) -> serde_json::Value {
    serde_json::from_slice(&content.artifact_json().unwrap()).unwrap()
}

pub(super) fn load(value: &serde_json::Value) -> Result<CompiledContent, CompileError> {
    CompiledContent::from_artifact_json(&serde_json::to_vec(value).unwrap())
}

pub(super) fn shape_box(min: [f64; 3], max: [f64; 3]) -> ShapeBox {
    ShapeBox { min, max }
}

pub(super) fn unit_box() -> ShapeBox {
    shape_box([0.0; 3], [1.0; 3])
}

pub(super) fn template(
    shape: &str,
    rotations: Vec<QuarterTurn>,
    coexistence: Coexistence,
) -> DefinitionBody {
    DefinitionBody::Template {
        shape: shape.to_owned(),
        faces: FACES.map(str::to_owned),
        period: period(),
        rotations,
        coexistence,
    }
}

pub(super) fn template_source(
    boxes: Vec<ShapeBox>,
    rotations: Vec<QuarterTurn>,
    coexistence: Coexistence,
) -> PackSource {
    let mut definitions = vec![
        define("base:shape", DefinitionBody::Shape { boxes }),
        define(
            "base:template",
            template("base:shape", rotations, coexistence),
        ),
        solid("base:texture", [1, 1], [255; 4]),
        natural("base:rock", None),
        define("base:water", water(1)),
    ];
    definitions.extend(FACES.map(|name| surface(name, "base:texture")));
    pack("base", &[], definitions)
}

pub(super) fn exclusive() -> Coexistence {
    Coexistence {
        natural: false,
        liquid: false,
    }
}

pub(super) fn state(kind: &str, rotation: QuarterTurn) -> BlockState {
    BlockState {
        kind: StableName::new(kind).unwrap(),
        rotation,
    }
}

pub(super) fn template_at(content: &CompiledContent, rotation: QuarterTurn) -> &CompiledTemplate {
    let id = content
        .block_state_id(&state("base:template", rotation))
        .unwrap();
    match content.block(id).unwrap() {
        CompiledBlock::Template(value) => value,
        CompiledBlock::Cube(_) => panic!("应编译为 Template"),
    }
}

pub(super) fn definition_mut<'a>(
    artifact: &'a mut serde_json::Value,
    id: &str,
) -> &'a mut serde_json::Value {
    &mut artifact["definitions"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|entry| entry["id"] == id)
        .unwrap()["definition"]
}

pub(super) fn area(patch: &ShapePatch) -> f64 {
    (0..3)
        .filter(|&axis| axis != patch.axis)
        .map(|axis| patch.max[axis] - patch.min[axis])
        .product()
}

pub(super) fn contains(boxes: &[ShapeBox], point: [f64; 3]) -> bool {
    boxes.iter().any(|value| {
        (0..3).all(|axis| point[axis] >= value.min[axis] && point[axis] <= value.max[axis])
    })
}
