use voxel::{BRICKS_PER_CHUNK, BrickPosition};
use world_state::{BrickChanges, CommitSeq};

use super::{COLUMNS, CodecError, Result, wire::Reader};

pub(super) const SCHEMA: &[u8] =
    b"history:min-u64le,three-u64le-masks,selected-u64le-column-slot-order";

/// 将逐列 Brick 提交历史编码为规范字节。
pub fn encode(changes: &BrickChanges) -> Vec<u8> {
    let values = COLUMNS.map(|column| {
        let mut values = [0; BRICKS_PER_CHUNK];
        for (value, brick) in values.iter_mut().zip(BrickPosition::all()) {
            *value = changes.at(column, brick).value();
        }
        values
    });
    let minimum = values.iter().flatten().copied().fold(u64::MAX, u64::min);
    let masks = values.each_ref().map(|column| {
        column.iter().enumerate().fold(0_u64, |mask, (i, &value)| {
            if value == minimum {
                mask
            } else {
                mask | (1 << i)
            }
        })
    });
    let present: u32 = masks.into_iter().map(u64::count_ones).sum();
    let mut bytes = Vec::with_capacity((4 + present as usize) * size_of::<u64>());
    bytes.extend_from_slice(&minimum.to_le_bytes());
    bytes.extend(masks.into_iter().flat_map(u64::to_le_bytes));
    bytes.extend(
        values
            .into_iter()
            .flatten()
            .filter(|&value| value != minimum)
            .flat_map(u64::to_le_bytes),
    );
    bytes
}

/// 解码历史并校验其所有序号均不超过已确认的变化切点。
///
/// # Errors
///
/// 输入截断、尾随字节、非规范掩码或超出切点的序号会返回错误。
pub fn decode(bytes: &[u8], changed: u64) -> Result<BrickChanges> {
    let mut reader = Reader::new(bytes);
    let minimum = u64::from_le_bytes(reader.array()?);
    let mut masks = [0; 3];
    for mask in &mut masks {
        *mask = u64::from_le_bytes(reader.array()?);
    }
    if minimum > changed || masks == [u64::MAX; 3] {
        return Err(CodecError::Noncanonical);
    }
    let mut values = [[CommitSeq::new(minimum); BRICKS_PER_CHUNK]; 3];
    for (column, mask) in values.iter_mut().zip(masks) {
        for (i, value) in column.iter_mut().enumerate() {
            if mask & (1 << i) == 0 {
                continue;
            }
            let sequence = u64::from_le_bytes(reader.array()?);
            if sequence <= minimum || sequence > changed {
                return Err(CodecError::Noncanonical);
            }
            *value = CommitSeq::new(sequence);
        }
    }
    reader.end()?;
    Ok(BrickChanges::from_sequences(values))
}

#[cfg(test)]
mod tests {
    use super::*;

    // 默认序号和逐列槽位覆盖有稳定字节顺序，超切点、截断和多余字节拒绝。
    #[test]
    fn history_has_golden_bytes_and_bounded_decode() {
        let changes = BrickChanges::uniform(CommitSeq::new(9))
            .advanced(CommitSeq::new(12), [1, 0, 128])
            .unwrap();
        let golden = [
            9, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 128, 0, 0, 0,
            0, 0, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0,
        ];
        assert_eq!(encode(&changes), golden);
        assert_eq!(decode(&golden, 12).unwrap(), changes);
        assert!(decode(&golden, 11).is_err());
        assert!(decode(&golden[..golden.len() - 1], 12).is_err());
        let mut appended = golden.to_vec();
        appended.push(0);
        assert!(decode(&appended, 12).is_err());
    }
}
