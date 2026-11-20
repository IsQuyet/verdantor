//! 持有账元数据的规范顺序、上下文绑定和跨页摘要合同。

use content::ContentId;
use net::{HoldingBoundary, HoldingDigest, HoldingDigestBuilder, HoldingEntry, HoldingError};
use world_state::{ChunkRevisionId, CommitPoint, CommitSeq, WorldRun};

use super::fixtures::{batch, key, run};

fn content_id() -> ContentId {
    content::compile(&[]).unwrap().id()
}

fn boundary() -> HoldingBoundary {
    HoldingBoundary::new(batch(2), CommitPoint::new(run(), CommitSeq::new(5)))
}

fn entry(x: i64, seq: u64) -> HoldingEntry {
    HoldingEntry {
        key: key(x),
        revision: ChunkRevisionId::from_hash(blake3::hash(b"installed revision")),
        observed: CommitPoint::new(run(), CommitSeq::new(seq)),
    }
}

fn digest(entries: &[HoldingEntry]) -> HoldingDigest {
    let mut builder = HoldingDigestBuilder::new(content_id(), boundary());
    for &entry in entries {
        builder.push(entry).unwrap();
    }
    builder.finish()
}

// 摘要可按任意页大小推进，空集合和全部条目各有确定且不同的摘要。
#[test]
fn digest_is_independent_of_page_boundaries_and_counts_every_entry() {
    let entries = [entry(-2, 0), entry(-1, 2), entry(0, 5), entry(1, 5)];
    let expected = digest(&entries);
    assert_eq!(expected.count(), 4);
    for size in 1..=entries.len() {
        let mut builder = HoldingDigestBuilder::new(content_id(), boundary());
        for page in entries.chunks(size) {
            for &entry in page {
                builder.push(entry).unwrap();
            }
        }
        assert_eq!(builder.finish(), expected);
    }
    assert_eq!(digest(&[]).count(), 0);
    assert_eq!(digest(&[]), digest(&[]));
    assert_ne!(digest(&[]), expected);
    for len in 0..entries.len() {
        assert_ne!(digest(&entries[..len]), expected);
    }
}

// 重复、逆序、跨运行和未来观察均在写入哈希前被拒绝，失败后可继续正确条目。
#[test]
fn invalid_entries_leave_the_builder_unchanged() {
    let first = entry(0, 0);
    let next = entry(1, 5);
    let mut builder = HoldingDigestBuilder::new(content_id(), boundary());
    builder.push(first).unwrap();
    assert_eq!(builder.push(first), Err(HoldingError::InvalidOrder));
    assert_eq!(builder.push(entry(-1, 0)), Err(HoldingError::InvalidOrder));
    let other_run = WorldRun {
        epoch: run().epoch.next().unwrap(),
        ..run()
    };
    assert_eq!(
        builder.push(HoldingEntry {
            observed: CommitPoint::baseline(other_run),
            ..next
        }),
        Err(HoldingError::RunMismatch)
    );
    assert_eq!(
        builder.push(entry(1, 6)),
        Err(HoldingError::FutureObservation)
    );
    builder.push(next).unwrap();
    assert_eq!(builder.finish(), digest(&[first, next]));
}

// 每个持有字段及采用上下文参与摘要，合法但不同的声明不会沿用原摘要。
#[test]
fn digest_binds_entries_and_the_exact_adopted_boundary() {
    let original = entry(0, 2);
    let expected = digest(&[original]);
    for changed in [
        entry(1, 2),
        entry(0, 3),
        HoldingEntry {
            revision: ChunkRevisionId::from_hash(blake3::hash(b"other revision")),
            ..original
        },
    ] {
        assert_ne!(digest(&[changed]), expected);
    }
    let other_subscription = net::SubscriptionId::new(
        batch(2).subscription().session(),
        std::num::NonZeroU64::new(2).unwrap(),
    );
    let other_session = net::SubscriptionId::new(
        net::SessionId::new(uuid::Uuid::from_u128(3)),
        std::num::NonZeroU64::MIN,
    );
    for changed in [
        HoldingBoundary::new(
            net::BatchId::new(other_subscription, batch(2).serial()),
            boundary().at(),
        ),
        HoldingBoundary::new(
            net::BatchId::new(other_session, batch(2).serial()),
            boundary().at(),
        ),
        HoldingBoundary::new(batch(3), boundary().at()),
        HoldingBoundary::new(batch(2), CommitPoint::new(run(), CommitSeq::new(6))),
    ] {
        let mut builder = HoldingDigestBuilder::new(content_id(), changed);
        builder.push(original).unwrap();
        assert_ne!(builder.finish(), expected);
    }
    let other_content = content::compile(&[content::PackSource {
        manifest: content::Manifest {
            format_version: content::SOURCE_FORMAT_VERSION,
            id: "holding".to_owned(),
            dependencies: Vec::new(),
        },
        definitions: vec![content::DefinitionChange::Define {
            id: "holding:rock".to_owned(),
            definition: content::DefinitionBody::Natural { appearance: None },
        }],
    }])
    .unwrap();
    let mut builder = HoldingDigestBuilder::new(other_content.id(), boundary());
    builder.push(original).unwrap();
    assert_ne!(builder.finish(), expected);
    for other_run in [
        WorldRun {
            epoch: run().epoch.next().unwrap(),
            ..run()
        },
        WorldRun {
            world: world_state::WorldId::new(uuid::Uuid::from_u128(9)),
            ..run()
        },
    ] {
        assert_ne!(
            HoldingDigestBuilder::new(
                content_id(),
                HoldingBoundary::new(batch(2), CommitPoint::new(other_run, boundary().at().seq())),
            )
            .finish(),
            digest(&[])
        );
    }
}

// 数值序跨越负坐标与空间编号，持久 Morton 编码顺序不参与持有清单排序。
#[test]
fn ordering_uses_space_then_numeric_xyz_coordinates() {
    let mut entries = Vec::new();
    for (space, coords) in [
        (1, [-1, 0, 0]),
        (1, [0, -1, 0]),
        (1, [0, 0, -1]),
        (1, [0, 0, 0]),
        (1, [0, 0, 1]),
        (1, [0, 1, 0]),
        (1, [1, 0, 0]),
        (2, [-10, 0, 0]),
    ] {
        entries.push(HoldingEntry {
            key: space::ChunkKey::new(space::SpaceId(space), coords).unwrap(),
            ..entry(0, 0)
        });
    }
    assert_eq!(
        digest(&entries).count(),
        u64::try_from(entries.len()).unwrap()
    );
    for pair in entries.windows(2) {
        let mut builder = HoldingDigestBuilder::new(content_id(), boundary());
        builder.push(pair[1]).unwrap();
        assert_eq!(builder.push(pair[0]), Err(HoldingError::InvalidOrder));
    }
}
