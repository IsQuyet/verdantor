use std::num::NonZeroUsize;

// 测试传输显式采用有界输入合同，覆盖现有最大批量夹具所需的单条对象。
pub(crate) const RECEIVE_LIMITS: net::ReceiveLimits = net::ReceiveLimits {
    owned_bytes: NonZeroUsize::new(64_000_000).unwrap(),
    construction_extra_bytes: 0,
};
