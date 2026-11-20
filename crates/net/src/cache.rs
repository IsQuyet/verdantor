use space::ChunkKey;
use world_state::ChunkContentId;

/// 一项缓存候选的区域定位与规范逻辑载荷身份，不包含旧运行的确认资格。
///
/// 世界和编译内容解释上下文由连接级报价声明。报价仅用于选择交付方式，
/// 命中后仍须按本批冻结目标验证实际载荷，并随完整批次共同采用。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheEntry {
    /// 缓存候选的稳定区域身份，完整清单中每个键只出现一次。
    pub key: ChunkKey,
    /// 该候选按区域格式计算的规范逻辑载荷身份。
    pub content: ChunkContentId,
}
