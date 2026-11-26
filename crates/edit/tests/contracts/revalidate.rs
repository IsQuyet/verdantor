use std::sync::Arc;

use content::{PackSource, compile};
use edit::{
    EditCommand, EditContent, EditPreparation, OpId, Precondition, RevalidateError,
    evaluate_command,
};
use space::ChunkKey;
use voxel::{ColumnKind, VoxelSample};

use super::fixtures::{TestWorld, pos};

// 同 Chunk 内不同 Brick 被并发修改时，细粒度复核通过且写集合并保留另一 Brick 的修改。
#[test]
fn concurrent_edit_to_disjoint_brick_in_same_chunk_merges_without_overwrite() {
    let mut world = TestWorld::new();
    let pos_a = pos(1, 1, 1);
    let pos_b = pos(25, 25, 25);
    let key = ChunkKey::containing(pos_a);
    assert_eq!(key, ChunkKey::containing(pos_b));
    world.insert_air(key);

    let cmd_a = EditCommand::place_voxel(
        OpId::FIRST,
        pos_a,
        EditContent::Block(world.stone()),
        Precondition::None,
    );
    let EditPreparation::Candidate(candidate_a) =
        evaluate_command(&cmd_a, &world.content, &world).expect("候选 A 计算成功")
    else {
        panic!("应产生候选");
    };

    // 在候选 A 等待提交期间，同一 Chunk 的无关 Brick B 被另一笔提交修改。
    world.set_sample(
        pos_b,
        VoxelSample {
            block: world.stair(),
            ..VoxelSample::AIR
        },
    );

    let merged = candidate_a
        .verify_and_merge(&world.content, &world)
        .expect("读写集与 Brick B 不相交，复核应通过");
    assert_eq!(merged.len(), 1);
    world.chunks.insert(merged[0].key, merged[0].data.clone());

    assert_eq!(world.sample(pos_a).block, world.stone());
    assert_eq!(world.sample(pos_b).block, world.stair());
}

// 跨 Chunk 前置条件自动进入读集：前置 Brick 并发变化时复核拒绝。
#[test]
fn cross_chunk_precondition_conflict_is_rejected_on_revalidate() {
    let mut world = TestWorld::new();
    let support = pos(31, 4, 4);
    let target = pos(32, 4, 4);
    let support_key = ChunkKey::containing(support);
    let target_key = ChunkKey::containing(target);
    assert_ne!(support_key, target_key);
    world.insert_air(support_key);
    world.insert_air(target_key);
    world.set_sample(
        support,
        VoxelSample {
            block: world.stone(),
            ..VoxelSample::AIR
        },
    );

    let cmd = EditCommand::place_voxel(
        OpId::FIRST,
        target,
        EditContent::Block(world.stone()),
        Precondition::Expect {
            pos: support,
            content: EditContent::Block(world.stone()),
        },
    );
    let EditPreparation::Candidate(candidate) =
        evaluate_command(&cmd, &world.content, &world).expect("前置满足时候选计算成功")
    else {
        panic!("应产生候选");
    };
    assert_ne!(candidate.read_masks(support_key), [0; 3]);
    assert!(candidate.write_patch(support_key).is_none());
    assert!(candidate.write_patch(target_key).is_some());

    world.set_sample(support, VoxelSample::AIR);
    let err = candidate
        .verify_and_merge(&world.content, &world)
        .expect_err("跨 Chunk 前置 Brick 变化后复核必须失败");
    assert!(matches!(
        err,
        RevalidateError::BrickConflict {
            key,
            column: ColumnKind::Block,
            ..
        } if key == support_key
    ));
}

// 内容解释身份在复核前发生变化时，即使 Brick 未变也必须拒绝旧候选。
#[test]
fn content_id_change_rejects_candidate_on_revalidate() {
    let mut world = TestWorld::new();
    let p = pos(4, 4, 4);
    world.insert_air(ChunkKey::containing(p));

    let cmd = EditCommand::place_voxel(
        OpId::FIRST,
        p,
        EditContent::Block(world.stone()),
        Precondition::None,
    );
    let EditPreparation::Candidate(candidate) =
        evaluate_command(&cmd, &world.content, &world).expect("候选计算成功")
    else {
        panic!("应产生候选");
    };

    let other_pack = PackSource::parse(
        r#"{"format_version":4,"id":"other","dependencies":[]}"#,
        r#"[{"operation":"define","id":"other:rock","definition":{"kind":"natural"}}]"#,
    )
    .expect("另一内容包有效");
    let other_content = Arc::new(compile(&[other_pack]).expect("另一内容包可编译"));
    assert_ne!(other_content.id(), world.content.id());

    let err = candidate
        .verify_and_merge(&other_content, &world)
        .expect_err("内容身份变更后复核必须拒绝");
    assert_eq!(
        err,
        RevalidateError::ContentChanged {
            expected: world.content.id(),
            actual: other_content.id(),
        }
    );
}
