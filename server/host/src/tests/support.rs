use std::num::{NonZeroU64, NonZeroUsize};

use net::{InterestApproval, InterestCapacity, InterestRequest, InterestVersion, SubscriptionId};
use space::{ChunkKey, ChunkRange, VoxelBox};

// 测试传输显式采用有界输入合同，覆盖现有最大批量夹具所需的单条对象。
pub(crate) const RECEIVE_LIMITS: net::ReceiveLimits = net::ReceiveLimits {
    owned_bytes: NonZeroUsize::new(64_000_000).unwrap(),
    construction_extra_bytes: 0,
};

pub(crate) const INTEREST_LIMITS: crate::HostInterestLimits = crate::HostInterestLimits {
    max_display_radius: 32,
    max_retention_extra: 32,
    max_input_halo: 32,
};

pub(crate) fn request(bounds: VoxelBox, priority: u8, version: u64) -> InterestRequest {
    let range = ChunkRange::from_box(bounds);
    let min = range.min().coords();
    let max = range.max_inclusive().coords();
    let center = std::array::from_fn(|axis| min[axis] + (max[axis] - min[axis]) / 2);
    let radius = (0..3).map(|axis| max[axis] - center[axis]).max().unwrap();
    InterestRequest::new(
        InterestVersion::new(NonZeroU64::new(version).unwrap()),
        ChunkKey::new(range.min().space(), center).unwrap(),
        u32::try_from(radius).unwrap(),
        0,
        0,
        priority,
        InterestCapacity::new(128, 128, 128),
    )
}

pub(crate) fn approval(id: SubscriptionId) -> InterestApproval {
    let center = ChunkKey::new(space::SpaceId(1), [0, 0, 0]).unwrap();
    InterestApproval::from_request(
        id,
        InterestRequest::new(
            InterestVersion::new(NonZeroU64::MIN),
            center,
            32,
            0,
            0,
            0,
            InterestCapacity::new(u64::MAX, u64::MAX, u64::MAX),
        ),
        32,
        0,
    )
    .unwrap()
}
