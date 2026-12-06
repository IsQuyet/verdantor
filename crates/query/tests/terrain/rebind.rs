//! 选取索引重绑定合同。

use std::{num::NonZeroU16, sync::Arc};

use content::{BlockState, QuarterTurn, StableName};
use query::{Query, Surface};
use space::Frame;
use voxel::{BlockId, ChunkIndex, Lookup, NaturalSample, VoxelSample};

use super::fixture::{hit, prepare_scene, root, snapshots};

// 同形重绑定读取新方块状态并保留自然采样边；形状变化的绑定保持原状。
#[test]
fn equivalent_rebind_updates_block_state_and_keeps_natural_faces() {
    let key = root();
    let frame = Frame::from(key);
    let block_ray = Query::ray(frame, [12.0625, 12.5, 10.0], [0.0, 0.0, 4.0]).unwrap();
    let natural_ray = Query::ray(frame, [18.25, 18.125, 24.0], [0.0, 0.0, -8.0]).unwrap();
    let roots: Vec<_> = block_ray.required_chunks().collect();
    let content = Arc::clone(
        snapshots(&[key], |_| VoxelSample::AIR)[&key]
            .data()
            .content(),
    );
    let rock = NonZeroU16::new(content.natural_id("verdantor:rock").unwrap().0).unwrap();
    let block = |rotation| {
        content
            .block_state_id(&BlockState {
                kind: StableName::new("verdantor:stone_window_frame").unwrap(),
                rotation,
            })
            .unwrap()
    };
    let original = block(QuarterTurn::R0);
    let equivalent = block(QuarterTurn::R180);
    assert_ne!(original, equivalent);
    assert_eq!(
        content.block_shape(original),
        content.block_shape(equivalent)
    );
    let inputs = |window| {
        snapshots(&roots, |at| VoxelSample {
            natural: NaturalSample::from_density(if at[2] < 20 { 32 } else { 160 }, rock),
            block: if at == [12; 3] { window } else { BlockId(0) },
            ..VoxelSample::AIR
        })
    };
    let initial = inputs(original);
    let mut prepared = prepare_scene(&roots, &initial);
    let original_hit = hit(&block_ray, &prepared);
    let natural = hit(&natural_ray, &prepared);
    assert!(natural.natural_face_samples().is_some());

    let updated = inputs(equivalent);
    let lookup = |key| updated.get(&key).map_or(Lookup::NotResident, Lookup::Known);
    let terrain = prepared.get_mut(&key).unwrap();
    assert!(!terrain.matches_payload(lookup));
    assert!(terrain.rebind_equivalent_shape(lookup));
    assert!(terrain.matches_payload(lookup));
    assert_eq!(hit(&natural_ray, &prepared), natural);
    let updated_hit = hit(&block_ray, &prepared);
    assert_eq!(updated_hit.contact, original_hit.contact);
    assert_eq!(
        updated_hit.surface,
        Surface::Block {
            cell: ChunkIndex::from_coords([12; 3]).unwrap(),
            id: equivalent,
        }
    );

    let changed = inputs(block(QuarterTurn::R90));
    let terrain = prepared.get_mut(&key).unwrap();
    assert!(!terrain.rebind_equivalent_shape(|key| {
        changed.get(&key).map_or(Lookup::NotResident, Lookup::Known)
    }));
    assert_eq!(hit(&block_ray, &prepared), updated_hit);
}
