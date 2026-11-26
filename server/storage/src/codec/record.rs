use voxel::{BRICK_VOLUME, BRICKS_PER_CHUNK};

use super::{CodecError, Result};

const HASH_BYTES: usize = blake3::OUT_LEN;
const MAX_CANONICAL: usize =
    BRICKS_PER_CHUNK * (3 * (2 + 4 * BRICK_VOLUME) + 4 + BRICK_VOLUME) + 27;

pub(crate) fn seal(canonical: &[u8], level: i32) -> Result<Vec<u8>> {
    let hash = blake3::hash(canonical);
    let frame = zstd::bulk::compress(canonical, level)?;
    let mut record = Vec::with_capacity(HASH_BYTES + frame.len());
    record.extend_from_slice(hash.as_bytes());
    record.extend_from_slice(&frame);
    Ok(record)
}

pub(crate) fn unseal(record: &[u8]) -> Result<Vec<u8>> {
    let (hash, frame) = record
        .split_at_checked(HASH_BYTES)
        .ok_or(CodecError::Truncated)?;
    let canonical = zstd::bulk::decompress(frame, MAX_CANONICAL)?;
    if hash != blake3::hash(&canonical).as_bytes() {
        return Err(CodecError::Hash);
    }
    Ok(canonical)
}
