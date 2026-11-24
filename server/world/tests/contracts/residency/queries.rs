use std::sync::Arc;

use bevy_ecs::world::World as EcsWorld;
use space::{SpaceId, WorldPos};
use voxel::{Lookup, VoxelSample};
use world::{GenerationJob, InstallOutcome, InterestId, InterestOrder, Residency};
use worldgen::{Generator, Scratch, TerrainGenerator};

use crate::fixtures::{
    accounting_bounds as bounds, accounting_key as key, drain, generator, limits, run,
};

// 内容解释身份由生成器提供，空驻留和实际载入使用同一上下文。
#[test]
fn content_identity_is_available_before_any_chunk_becomes_resident() {
    let generator = generator();
    let expected = generator.content().id();
    let mut residency = Residency::new(run(), generator, limits(16, 4, 8, 4096));
    assert_eq!(residency.stats().resident, 0);
    assert_eq!(residency.content_id(), expected);
    residency
        .set_interest(
            InterestId(1),
            bounds(0, 0),
            bounds(0, 0),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    drain(&mut residency);
    assert_eq!(residency.stats().resident, 1);
    assert_eq!(residency.content_id(), expected);
}

// 借用与拥有查询复用驻留判定，借用稳定指向事实且拥有值保留相同身份。
#[test]
fn borrowed_snapshot_refers_to_the_owned_snapshot_fact() {
    let mut residency = Residency::new(run(), generator(), limits(16, 4, 8, 4096));
    for chunk in [key(0), key(1)] {
        assert!(matches!(residency.snapshot_ref(chunk), Lookup::NotResident));
        assert!(matches!(residency.snapshot(chunk), Lookup::NotResident));
    }

    residency
        .set_interest(
            InterestId(1),
            bounds(0, 0),
            bounds(0, 0),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    drain(&mut residency);

    let Lookup::Known(borrowed) = residency.snapshot_ref(key(0)) else {
        panic!("已驻留快照借用");
    };
    let Lookup::Known(borrowed_again) = residency.snapshot_ref(key(0)) else {
        panic!("重复借用同一驻留快照");
    };
    let Lookup::Known(owned) = residency.snapshot(key(0)) else {
        panic!("已驻留快照拥有值");
    };
    assert!(std::ptr::eq(borrowed, borrowed_again));
    assert_eq!(borrowed.key(), owned.key());
    assert_eq!(borrowed.generation(), owned.generation());
    assert_eq!(borrowed.column_versions(), owned.column_versions());
    assert_eq!(borrowed.brick_changes(), owned.brick_changes());
    assert_eq!(borrowed.changed_at(), owned.changed_at());
    assert_eq!(borrowed.content_id(), owned.content_id());
    assert_eq!(borrowed.revision_id(), owned.revision_id());
    assert!(Arc::ptr_eq(
        borrowed.data().content(),
        owned.data().content()
    ));
    assert_eq!(
        borrowed.data().data().differing_bricks(owned.data().data()),
        [0; 3],
    );
    assert!(matches!(
        residency.snapshot_ref(key(1)),
        Lookup::NotResident
    ));
    assert!(matches!(residency.snapshot(key(1)), Lookup::NotResident));
}

// 真实 ECS Resource 合并兴趣，并按优先级和距离派发。
#[test]
fn ecs_resource_merges_interests_and_dispatches_by_priority_and_distance() {
    let generator = generator();
    let mut ecs = EcsWorld::new();
    ecs.insert_resource(Residency::new(
        run(),
        Arc::clone(&generator),
        limits(16, 4, 8, 4096),
    ));
    let mut residency = ecs.resource_mut::<Residency<TerrainGenerator>>();
    residency
        .set_interest(
            InterestId(1),
            bounds(0, 2),
            bounds(-1, 3),
            1,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    residency
        .set_interest(
            InterestId(2),
            bounds(1, 3),
            bounds(1, 3),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    assert_eq!(residency.stats().desired, 4);
    let jobs = residency.load_requests(10).unwrap();
    assert_eq!(
        jobs.iter().map(GenerationJob::key).collect::<Vec<_>>(),
        [key(2), key(1), key(3), key(0)]
    );
    assert!(residency.load_requests(10).unwrap().is_empty());
    for job in jobs {
        assert_eq!(job.input_id(), generator.input_id(SpaceId(1)));
        assert_eq!(
            residency
                .complete(job.run(&mut Scratch::default()))
                .unwrap(),
            InstallOutcome::Installed
        );
    }
    assert_eq!(residency.stats().resident, 4);
    let Lookup::Known(sample) = residency.sample(key(0).origin()) else {
        panic!("已驻留采样");
    };
    assert_eq!(sample.sample(), VoxelSample::AIR);
    assert!(Arc::ptr_eq(sample.content(), generator.content()));
    assert_eq!(sample.source().changed_at().run(), run());
    assert_eq!(sample.source().generation(), generator.input_id(SpaceId(1)));
    assert!(matches!(
        residency.sample(WorldPos::new(SpaceId(9), [0; 3])),
        Lookup::NotResident
    ));
}
