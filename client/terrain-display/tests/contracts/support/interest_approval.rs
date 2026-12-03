use std::num::NonZeroU64;

use net::{InterestApproval, InterestCapacity, InterestRequest, InterestVersion, SubscriptionId};
use space::ChunkKey;

/// 为测试订阅构造稳定的冻结批准，供其所有清单复用。
pub(crate) fn approval(subscription: SubscriptionId, center: ChunkKey) -> InterestApproval {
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
