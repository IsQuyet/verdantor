use std::sync::Arc;

use content::{CompiledContent, PackSource, compile};
use voxel::{BlockId, NaturalId};

pub(super) fn texture_definition(id: &str, size: [u16; 2], color: [u8; 4]) -> serde_json::Value {
    serde_json::json!({
        "operation": "define",
        "id": id,
        "definition": {
            "kind": "texture",
            "source": {"kind": "solid", "size": size, "color": color}
        }
    })
}

pub(super) fn surface_definition(id: &str, texture: &str) -> serde_json::Value {
    serde_json::json!({
        "operation": "define",
        "id": id,
        "definition": {"kind": "surface", "albedo": texture}
    })
}

pub(super) fn natural_definition(
    id: &str,
    sides: &str,
    top: Option<&str>,
    bottom: Option<&str>,
    cells: u32,
) -> serde_json::Value {
    let mut appearance = serde_json::json!({
        "sides": sides,
        "period": {"cells": cells, "repeats": 1},
        "projection_sharpness": 4.0
    });
    if let Some(top) = top {
        appearance["top"] = serde_json::Value::String(top.to_owned());
    }
    if let Some(bottom) = bottom {
        appearance["bottom"] = serde_json::Value::String(bottom.to_owned());
    }
    serde_json::json!({
        "operation": "define",
        "id": id,
        "definition": {"kind": "natural", "appearance": appearance}
    })
}

pub(super) fn compile_content(definitions: &[serde_json::Value]) -> Arc<CompiledContent> {
    let definition_text = serde_json::to_string(definitions).unwrap();
    let source = PackSource::parse(
        r#"{"format_version":4,"id":"test","dependencies":[]}"#,
        &definition_text,
    )
    .unwrap();
    Arc::new(compile(&[source]).unwrap())
}

pub(super) fn tri_material_content(hard_ab: bool) -> Arc<CompiledContent> {
    let mut definitions = vec![
        natural_definition("test:c", "test:blue_surface", None, None, 32),
        texture_definition("test:red_texture", [3, 5], [255, 0, 0, 255]),
        surface_definition("test:green_surface", "test:green_texture"),
        natural_definition("test:a", "test:red_surface", None, None, 32),
        texture_definition("test:blue_texture", [1, 1], [0, 0, 255, 255]),
        surface_definition("test:red_surface", "test:red_texture"),
        natural_definition("test:b", "test:green_surface", None, None, 32),
        texture_definition("test:green_texture", [7, 2], [0, 255, 0, 255]),
        surface_definition("test:blue_surface", "test:blue_texture"),
    ];
    if hard_ab {
        definitions.push(serde_json::json!({
            "operation": "define",
            "id": "test:ab_hard",
            "definition": {
                "kind": "transition",
                "materials": ["test:a", "test:b"],
                "mode": "hard"
            }
        }));
    }
    compile_content(&definitions)
}

pub(super) fn face_material_content() -> Arc<CompiledContent> {
    compile_content(&[
        natural_definition(
            "test:a",
            "test:red_surface",
            Some("test:green_surface"),
            Some("test:blue_surface"),
            32,
        ),
        texture_definition("test:blue_texture", [1, 1], [0, 0, 255, 255]),
        surface_definition("test:red_surface", "test:red_texture"),
        texture_definition("test:green_texture", [7, 2], [0, 255, 0, 255]),
        surface_definition("test:blue_surface", "test:blue_texture"),
        texture_definition("test:red_texture", [3, 5], [255, 0, 0, 255]),
        surface_definition("test:green_surface", "test:green_texture"),
    ])
}

pub(super) fn cube_face_content() -> (Arc<CompiledContent>, BlockId) {
    let faces = [
        ("nx", [210, 32, 180, 255]),
        ("px", [240, 20, 20, 255]),
        ("ny", [240, 180, 24, 255]),
        ("py", [32, 64, 240, 255]),
        ("nz", [24, 210, 72, 255]),
        ("pz", [24, 190, 210, 255]),
    ];
    let mut definitions = Vec::with_capacity(13);
    for (face, color) in faces {
        definitions.push(texture_definition(
            &format!("test:texture_{face}"),
            [1, 1],
            color,
        ));
        definitions.push(surface_definition(
            &format!("test:surface_{face}"),
            &format!("test:texture_{face}"),
        ));
    }
    definitions.push(natural_definition(
        "test:rock",
        "test:surface_py",
        None,
        None,
        32,
    ));
    let face_names = faces.map(|(face, _)| format!("test:surface_{face}"));
    definitions.push(serde_json::json!({
        "operation":"define",
        "id":"test:cube",
        "definition":{
            "kind":"cube",
            "faces":face_names,
            "period":{"cells":7,"repeats":1}
        }
    }));
    let content = compile_content(&definitions);
    let block = content.block_id("test:cube").unwrap();
    (content, block)
}

pub(super) fn cube_checker_content() -> (Arc<CompiledContent>, BlockId) {
    let content = compile_content(&[
        serde_json::json!({
            "operation":"define",
            "id":"test:checker_texture",
            "definition":{
                "kind":"texture",
                "source":{
                    "kind":"checker",
                    "size":[8,8],
                    "cell_size":2,
                    "colors":[[16,32,240,255],[250,220,8,255]]
                }
            }
        }),
        surface_definition("test:checker_surface", "test:checker_texture"),
        natural_definition("test:rock", "test:checker_surface", None, None, 32),
        serde_json::json!({
            "operation":"define",
            "id":"test:cube",
            "definition":{
                "kind":"cube",
                "faces":vec!["test:checker_surface"; 6],
                "period":{"cells":2,"repeats":1}
            }
        }),
    ]);
    let block = content.block_id("test:cube").unwrap();
    (content, block)
}

pub(super) fn checker_content() -> Arc<CompiledContent> {
    compile_content(&[
        natural_definition("test:rock", "test:checker_surface", None, None, 7),
        surface_definition("test:checker_surface", "test:checker_texture"),
        serde_json::json!({
            "operation": "define",
            "id": "test:checker_texture",
            "definition": {
                "kind": "texture",
                "source": {
                    "kind": "checker",
                    "size": [14, 14],
                    "cell_size": 2,
                    "colors": [[16, 32, 240, 255], [250, 220, 8, 255]]
                }
            }
        }),
    ])
}

pub(super) fn template_content() -> Arc<CompiledContent> {
    compile_content(&[
        texture_definition("test:template_texture", [1, 1], [240, 20, 20, 255]),
        surface_definition("test:template_surface", "test:template_texture"),
        natural_definition("test:rock", "test:template_surface", None, None, 32),
        serde_json::json!({
            "operation":"define",
            "id":"test:frame_shape",
            "definition":{
                "kind":"shape",
                "boxes":[
                    {"min":[0.0,0.0,0.4375],"max":[0.125,1.0,0.5625]},
                    {"min":[0.875,0.0,0.4375],"max":[1.0,1.0,0.5625]},
                    {"min":[0.0,0.0,0.4375],"max":[1.0,0.125,0.5625]},
                    {"min":[0.0,0.875,0.4375],"max":[1.0,1.0,0.5625]}
                ]
            }
        }),
        serde_json::json!({
            "operation":"define",
            "id":"test:frame",
            "definition":{
                "kind":"template",
                "shape":"test:frame_shape",
                "faces":vec!["test:template_surface";6],
                "period":{"cells":1,"repeats":1},
                "rotations":["r0","r90","r180","r270"],
                "coexistence":{"natural":true,"liquid":true}
            }
        }),
    ])
}

fn assert_native_texture_mapping(
    content: &CompiledContent,
    natural_name: &str,
    surface_name: &str,
    texture_name: &str,
    size: [u32; 2],
    rgba: [u8; 4],
) {
    let natural = content.natural_id(natural_name).expect("typed NaturalId");
    let appearance = content
        .natural_appearance(natural)
        .expect("natural appearance");
    let surface_id = content.surface_id(surface_name).expect("typed SurfaceId");
    assert_eq!(appearance.sides(), surface_id);
    let surface = content.surface(surface_id).expect("surface lookup");
    let texture_id = content.texture_id(texture_name).expect("typed TextureId");
    assert_eq!(surface.albedo(), texture_id);
    let texture = content.texture(texture_id).expect("texture lookup");
    let array = &content.texture_arrays()[texture.array().index()];
    assert_eq!([array.width(), array.height()], size);
    let layer = &array.layers()[usize::try_from(texture.layer()).unwrap()];
    assert!(
        layer
            .mips()
            .iter()
            .all(|mip| { mip.rgba().chunks_exact(4).all(|pixel| pixel == rgba) }),
        "{texture_name} 的原生 mip 颜色应由实际 TextureId→数组层引用"
    );
}

pub(super) fn assert_tri_texture_mappings(content: &CompiledContent) {
    assert_native_texture_mapping(
        content,
        "test:a",
        "test:red_surface",
        "test:red_texture",
        [3, 5],
        [255, 0, 0, 255],
    );
    assert_native_texture_mapping(
        content,
        "test:b",
        "test:green_surface",
        "test:green_texture",
        [7, 2],
        [0, 255, 0, 255],
    );
    assert_native_texture_mapping(
        content,
        "test:c",
        "test:blue_surface",
        "test:blue_texture",
        [1, 1],
        [0, 0, 255, 255],
    );
}

pub(super) fn tri_materials(content: &CompiledContent) -> [NaturalId; 3] {
    [
        content.natural_id("test:a").unwrap(),
        content.natural_id("test:b").unwrap(),
        content.natural_id("test:c").unwrap(),
    ]
}
