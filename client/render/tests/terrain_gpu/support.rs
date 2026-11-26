use std::num::NonZeroU64;

use net::{InterestApproval, InterestCapacity, InterestRequest, InterestVersion, SubscriptionId};
use space::ChunkKey;
use world_state::{BrickChanges, ColumnVersion, CommitSeq};

/// 为测试订阅构造稳定的冻结批准，供其所有清单复用。
pub(super) fn approval(subscription: SubscriptionId, center: ChunkKey) -> InterestApproval {
    let request = InterestRequest::new(
        InterestVersion::new(NonZeroU64::MIN),
        center,
        8,
        2,
        4,
        3,
        InterestCapacity::new(128, 64, 256),
    );
    InterestApproval::from_request(subscription, request, 8, 4).unwrap()
}

// 列版本只用于构造夹具明确指定的各列最后变化，不让液体更新伪造自然变化。
pub(super) fn column_changes(versions: [ColumnVersion; 3]) -> BrickChanges {
    let mut sequences = versions
        .map(ColumnVersion::value)
        .into_iter()
        .filter(|&sequence| sequence != 0)
        .collect::<Vec<_>>();
    sequences.sort_unstable();
    sequences.dedup();
    let mut changes = BrickChanges::BASELINE;
    for sequence in sequences {
        changes = changes
            .advanced(
                CommitSeq::new(sequence),
                versions.map(|version| {
                    if version.value() == sequence {
                        u64::MAX
                    } else {
                        0
                    }
                }),
            )
            .unwrap();
    }
    changes
}
