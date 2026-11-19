/// 客户端观察来源的本地组身份，不充当会话、世界或持久身份。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GroupId(pub u64);
