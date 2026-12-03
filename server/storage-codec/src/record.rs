use voxel::{BRICK_VOLUME, BRICKS_PER_CHUNK};

use super::{CodecError, Result};

const HASH_BYTES: usize = blake3::OUT_LEN;
const MAX_CANONICAL: usize =
    BRICKS_PER_CHUNK * (3 * (2 + 4 * BRICK_VOLUME) + 4 + BRICK_VOLUME) + 27;

/// 以指定 Zstandard 压缩级别封装规范载荷，并附加 BLAKE3 摘要。
///
/// # Errors
///
/// 压缩器拒绝输入或压缩级别时返回错误。
pub fn seal(canonical: &[u8], level: i32) -> Result<Vec<u8>> {
    let hash = blake3::hash(canonical);
    let frame = zstd::bulk::compress(canonical, level)?;
    let mut record = Vec::with_capacity(HASH_BYTES + frame.len());
    record.extend_from_slice(hash.as_bytes());
    record.extend_from_slice(&frame);
    Ok(record)
}

/// 解压带摘要记录，并将展开后的规范载荷限制在格式最大预算内。
///
/// # Errors
///
/// 记录截断、压缩帧无效、展开载荷超限或摘要不匹配时返回错误。
pub fn unseal(record: &[u8]) -> Result<Vec<u8>> {
    let (hash, frame) = record
        .split_at_checked(HASH_BYTES)
        .ok_or(CodecError::Truncated)?;
    let canonical = zstd::bulk::decompress(frame, MAX_CANONICAL)?;
    if hash != blake3::hash(&canonical).as_bytes() {
        return Err(CodecError::Hash);
    }
    Ok(canonical)
}

#[cfg(test)]
mod tests {
    use super::*;

    // 解压后超过单个规范差异记录的最大预算时必须拒绝。
    #[test]
    fn unseal_rejects_payload_over_canonical_budget() {
        let canonical = vec![0; MAX_CANONICAL + 1];
        let record = seal(&canonical, 3).unwrap();

        assert!(unseal(&record).is_err());
    }
}
