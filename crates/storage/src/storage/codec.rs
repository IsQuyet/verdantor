use std::io;

use voxel::{ChunkCoord, ChunkData};

use super::redb_io::PLAYER_STATE_KEY;

const CHUNK_RECORD_MAGIC: &[u8; 4] = b"VDCK";
const CHUNK_RECORD_HEADER_SIZE: usize = 8;

pub(super) const PLAYER_RECORD_MAGIC: &[u8; 4] = b"VDPR";
pub(super) const PLAYER_FORMAT_VERSION: u32 = 1;
pub(super) const PLAYER_RECORD_HEADER_SIZE: usize = 12;

const fn build_crc32_table() -> [u32; 256] {
    let mut table = [0_u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

const CRC32_TABLE: [u32; 256] = build_crc32_table();

#[inline]
pub(super) fn crc32_update(mut crc: u32, bytes: &[u8]) -> u32 {
    crc = !crc;
    for &b in bytes {
        crc = CRC32_TABLE[((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

/// 计算 IEEE 802.3 CRC32 校验和。
#[inline]
pub fn crc32(bytes: &[u8]) -> u32 {
    crc32_update(0, bytes)
}

/// 将结构化玩家状态编码为 `VDPR` 头 + 版本号 + CRC32 + TOML 字节记录。
pub(super) fn encode_player_record(state: &crate::PersistedPlayerState) -> io::Result<Vec<u8>> {
    let payload = state.encode_toml()?;
    Ok(wrap_player_record_bytes(&payload))
}

#[cfg(test)]
pub(super) fn wrap_player_record_bytes(payload: &[u8]) -> Vec<u8> {
    wrap_player_record_bytes_inner(payload)
}

#[cfg(not(test))]
fn wrap_player_record_bytes(payload: &[u8]) -> Vec<u8> {
    wrap_player_record_bytes_inner(payload)
}

fn wrap_player_record_bytes_inner(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(PLAYER_RECORD_HEADER_SIZE + payload.len());
    out.extend_from_slice(PLAYER_RECORD_MAGIC);
    out.extend_from_slice(&PLAYER_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&[0_u8; 4]);
    out.extend_from_slice(payload);
    let crc = crc32_update(
        crc32_update(crc32(PLAYER_STATE_KEY.as_bytes()), &out[0..8]),
        payload,
    );
    out[8..12].copy_from_slice(&crc.to_le_bytes());
    out
}

/// 校验 `VDPR` 包头、版本号与 CRC32，并解码校验结构化玩家状态模型。
pub(super) fn decode_player_record(bytes: &[u8]) -> io::Result<crate::PersistedPlayerState> {
    if bytes.len() < PLAYER_RECORD_HEADER_SIZE || &bytes[0..4] != PLAYER_RECORD_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid player_state record header",
        ));
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().expect("4 bytes"));
    if version != PLAYER_FORMAT_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported player_state record version",
        ));
    }
    let stored_crc = u32::from_le_bytes(bytes[8..12].try_into().expect("4 bytes"));
    let payload = &bytes[PLAYER_RECORD_HEADER_SIZE..];
    let expected_crc = crc32_update(
        crc32_update(crc32(PLAYER_STATE_KEY.as_bytes()), &bytes[0..8]),
        payload,
    );
    if expected_crc != stored_crc {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "player_state record CRC32 mismatch",
        ));
    }
    crate::PersistedPlayerState::decode_toml(payload)
}

#[inline]
pub(super) fn encode_chunk_key(coord: ChunkCoord) -> [u8; 24] {
    let mut key = [0_u8; 24];
    key[0..8].copy_from_slice(&(coord.x as u64 ^ (1_u64 << 63)).to_be_bytes());
    key[8..16].copy_from_slice(&(coord.y as u64 ^ (1_u64 << 63)).to_be_bytes());
    key[16..24].copy_from_slice(&(coord.z as u64 ^ (1_u64 << 63)).to_be_bytes());
    key
}

#[inline]
pub(super) fn decode_chunk_key(key: &[u8; 24]) -> ChunkCoord {
    let x = (u64::from_be_bytes(key[0..8].try_into().expect("8 bytes")) ^ (1_u64 << 63)) as i64;
    let y = (u64::from_be_bytes(key[8..16].try_into().expect("8 bytes")) ^ (1_u64 << 63)) as i64;
    let z = (u64::from_be_bytes(key[16..24].try_into().expect("8 bytes")) ^ (1_u64 << 63)) as i64;
    ChunkCoord::new(x, y, z)
}

pub(super) fn encode_chunk_record(key: &[u8; 24], chunk: &ChunkData, out: &mut Vec<u8>) {
    out.clear();
    out.extend_from_slice(CHUNK_RECORD_MAGIC);
    out.extend_from_slice(&[0_u8; 4]);
    chunk.encode_bytes(out);
    let crc = crc32_update(crc32(key), &out[CHUNK_RECORD_HEADER_SIZE..]);
    out[4..8].copy_from_slice(&crc.to_le_bytes());
}

pub(super) fn validate_chunk_record(coord: ChunkCoord, bytes: &[u8]) -> io::Result<&[u8]> {
    if bytes.len() < CHUNK_RECORD_HEADER_SIZE || &bytes[0..4] != CHUNK_RECORD_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid chunk_diffs record header",
        ));
    }
    let stored_crc = u32::from_le_bytes(bytes[4..8].try_into().expect("4 bytes"));
    let key = encode_chunk_key(coord);
    let payload = &bytes[CHUNK_RECORD_HEADER_SIZE..];
    if crc32_update(crc32(&key), payload) != stored_crc {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "chunk_diffs record CRC32 mismatch",
        ));
    }
    Ok(payload)
}

pub(super) fn decode_chunk_record(coord: ChunkCoord, bytes: &[u8]) -> io::Result<ChunkData> {
    let payload = validate_chunk_record(coord, bytes)?;
    ChunkData::decode_bytes(payload)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_ieee_standard_vector() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn player_record_roundtrips_structured_state_and_rejects_corruption() {
        let state = crate::PersistedPlayerState {
            play_mode: crate::PersistedPlayMode::Creative,
            next_instance_id: 2,
            instances: vec![crate::PersistedItemInstance {
                instance_id: 1,
                item_id: "core:rock".to_owned(),
                count: 5,
                x: 1,
                y: 2,
                rotated: false,
            }],
            ..crate::PersistedPlayerState::default()
        };
        let encoded = encode_player_record(&state).unwrap();
        assert_eq!(decode_player_record(&encoded).unwrap(), state);

        let mut bad_crc = encoded.clone();
        *bad_crc.last_mut().unwrap() ^= 0x01;
        assert_eq!(
            decode_player_record(&bad_crc).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );

        let mut bad_ver = encoded;
        bad_ver[4..8].copy_from_slice(&2_u32.to_le_bytes());
        assert_eq!(
            decode_player_record(&bad_ver).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );

        let bad_toml = wrap_player_record_bytes(b"not valid player_state");
        assert_eq!(
            decode_player_record(&bad_toml).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }
}
