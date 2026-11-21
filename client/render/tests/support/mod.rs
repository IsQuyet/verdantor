//! 显示黑盒目标共用的来源历史构造，不封装测试动作和关键断言。

mod interest_approval;

pub(crate) use interest_approval::approval;

use world_state::{BrickChanges, ColumnVersion, CommitSeq};

// 列版本只用于构造夹具明确指定的各列最后变化，不让液体更新伪造自然变化。
pub(crate) fn column_changes(versions: [ColumnVersion; 3]) -> BrickChanges {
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
