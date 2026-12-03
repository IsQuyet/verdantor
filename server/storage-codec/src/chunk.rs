use voxel::{
    BRICK_VOLUME, BlockId, BrickPosition, BrickView, ChunkData, ChunkEditor, ColumnId, ColumnKind,
    LiquidId, NaturalBrick, NaturalId, NaturalSample, PaletteBrick,
};

use super::{CodecError, Result, density, palette, wire::Reader};

const VERSION: u8 = 1;
/// 存档中按固定顺序编码的三种差异列。
pub const COLUMNS: [ColumnKind; 3] = [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid];

/// 将差异列编码规则纳入存档格式指纹。
///
/// 调用方应在格式指纹中保持固定调用顺序，并负责其余存档模式的版本管理。
pub fn update_schema(hash: &mut blake3::Hasher) {
    hash.update(b"chunk-column:version-u8,mask-u64le,brick-xyz-fastest;natural-only-density;record:blake3,zstd\0");
    hash.update(&[VERSION, space::CHUNK_LEVEL, space::BRICK_LEVEL]);
    for column in COLUMNS {
        hash.update(&(column.index() as u64).to_le_bytes());
    }
    palette::update_schema(hash);
    density::update_schema(hash);
    hash.update(super::history::SCHEMA);
}

/// 在运行时列编号与持久化编号之间转换。
pub trait Numbering {
    /// 返回运行时编号对应的持久化编号。
    fn persistent(&self, column: ColumnKind, runtime: u16) -> Option<u32>;

    /// 返回持久化编号对应的运行时编号。
    fn runtime(&self, column: ColumnKind, persistent: u32) -> Option<u16>;
}

/// 基线与当前区块之间的三列差异视图。
pub struct Delta<'a> {
    masks: [u64; 3],
    after: &'a ChunkData,
}

impl<'a> Delta<'a> {
    /// 根据当前数据相对于基线计算差异列掩码。
    #[must_use]
    pub fn between(base: &ChunkData, after: &'a ChunkData) -> Self {
        Self {
            masks: after.differing_bricks(base),
            after,
        }
    }

    /// 返回自然、方块、液体三列各自的差异 Brick 位图。
    #[must_use]
    pub const fn masks(&self) -> [u64; 3] {
        self.masks
    }

    #[cfg(test)]
    fn chunk(&self, numbering: &impl Numbering) -> Result<Vec<u8>> {
        let bodies = [
            self.body(COLUMNS[0], numbering)?,
            self.body(COLUMNS[1], numbering)?,
            self.body(COLUMNS[2], numbering)?,
        ];
        let mut out = vec![VERSION];
        out.extend(bodies.into_iter().flatten());
        out.extend_from_slice(&[0, 0]);
        Ok(out)
    }

    fn body(&self, column: ColumnKind, numbering: &impl Numbering) -> Result<Vec<u8>> {
        encode_column(self.after, column, self.masks[column.index()], numbering)
    }

    /// 编码指定列的差异载荷；该列与基线相同时返回 `None`。
    ///
    /// 编码字节包含版本前缀，编号不可映射时返回相应错误。
    ///
    /// # Errors
    ///
    /// 当前区块中的编号无法映射为持久化编号时返回错误。
    pub fn column(
        &self,
        column: ColumnKind,
        numbering: &impl Numbering,
    ) -> Result<Option<Vec<u8>>> {
        if self.masks[column.index()] == 0 {
            return Ok(None);
        }
        let body = self.body(column, numbering)?;
        let mut bytes = Vec::with_capacity(1 + body.len());
        bytes.push(VERSION);
        bytes.extend_from_slice(&body);
        Ok(Some(bytes))
    }
}

/// 将最多三列的差异载荷应用到基线，并拒绝非规范编码。
///
/// 每个载荷均须包含受支持的列版本。输入顺序固定为 [`COLUMNS`] 的顺序，
/// 缺失列保持基线内容。
///
/// # Errors
///
/// 当载荷截断、字段多余、版本不受支持、编号缺失或编码不规范时返回错误。
pub fn apply_columns(
    base: &ChunkData,
    columns: [Option<&[u8]>; 3],
    numbering: &impl Numbering,
) -> Result<ChunkData> {
    let mut editor = base.edit();
    for (column, bytes) in COLUMNS.into_iter().zip(columns) {
        if let Some(bytes) = bytes {
            let mut reader = open(bytes)?;
            decode_column(&mut reader, &mut editor, column, numbering)?;
            reader.end()?;
        }
    }
    let after = editor.finish();
    let canonical = Delta::between(base, &after);
    for (column, bytes) in COLUMNS.into_iter().zip(columns) {
        if canonical.column(column, numbering)?.as_deref() != bytes {
            return Err(CodecError::Noncanonical);
        }
    }
    Ok(after)
}

fn open(bytes: &[u8]) -> Result<Reader<'_>> {
    let mut reader = Reader::new(bytes);
    let found = reader.byte()?;
    if found == VERSION {
        Ok(reader)
    } else {
        Err(CodecError::Version { found })
    }
}

fn decode_column(
    reader: &mut Reader<'_>,
    editor: &mut ChunkEditor,
    column: ColumnKind,
    numbering: &impl Numbering,
) -> Result<()> {
    let mask = u64::from_le_bytes(reader.array()?);
    for position in positions(mask) {
        decode_brick(reader, editor, column, position, numbering)?;
    }
    Ok(())
}

#[cfg(test)]
fn apply(base: &ChunkData, bytes: &[u8], numbering: &impl Numbering) -> Result<ChunkData> {
    let mut reader = open(bytes)?;
    let mut editor = base.edit();
    for column in COLUMNS {
        decode_column(&mut reader, &mut editor, column, numbering)?;
    }
    if reader.varint()? != 0 || reader.varint()? != 0 {
        return Err(CodecError::Extension);
    }
    reader.end()?;
    let after = editor.finish();
    // 从可信格值重新导出编码，统一核查档位、调色板次序和冗余覆盖。
    if Delta::between(base, &after).chunk(numbering)? != bytes {
        return Err(CodecError::Noncanonical);
    }
    Ok(after)
}

fn positions(mask: u64) -> impl Iterator<Item = BrickPosition> {
    BrickPosition::all().filter(move |position| mask & (1 << position.linear()) != 0)
}

fn encode_column(
    data: &ChunkData,
    column: ColumnKind,
    mask: u64,
    numbering: &impl Numbering,
) -> Result<Vec<u8>> {
    let mut out = Vec::from(mask.to_le_bytes());
    let mut runtime = [0; BRICK_VOLUME];
    let mut persistent = [0; BRICK_VOLUME];
    let mut samples = [NaturalSample::AIR; BRICK_VOLUME];
    for position in positions(mask) {
        match column {
            ColumnKind::Natural => {
                match data.natural_brick(position) {
                    BrickView::Uniform(value) => samples.fill(value),
                    BrickView::Mixed(brick) => brick.decode_into(&mut samples),
                }
                for (id, sample) in runtime.iter_mut().zip(samples) {
                    *id = sample.material().0;
                }
            }
            ColumnKind::Block => read_ids(&data.block_brick(position), &mut runtime),
            ColumnKind::Liquid => read_ids(&data.liquid_brick(position), &mut runtime),
        }
        for (stored, id) in persistent.iter_mut().zip(runtime) {
            *stored = numbering.persistent(column, id).ok_or(CodecError::Number {
                column,
                number: u32::from(id),
            })?;
        }
        palette::encode(&mut out, &persistent);
        if column == ColumnKind::Natural {
            density::encode(&mut out, &samples);
        }
    }
    Ok(out)
}

fn read_ids<Id: ColumnId>(
    brick: &BrickView<'_, Id, PaletteBrick<Id>>,
    out: &mut [u16; BRICK_VOLUME],
) {
    match brick {
        BrickView::Uniform(value) => out.fill(value.raw()),
        BrickView::Mixed(brick) => {
            let mut values = [Id::NONE; BRICK_VOLUME];
            brick.decode_into(&mut values);
            for (dst, id) in out.iter_mut().zip(values) {
                *dst = id.raw();
            }
        }
    }
}

fn decode_brick(
    reader: &mut Reader<'_>,
    editor: &mut ChunkEditor,
    column: ColumnKind,
    position: BrickPosition,
    numbering: &impl Numbering,
) -> Result<()> {
    let mut ids = [0; BRICK_VOLUME];
    for (id, number) in ids.iter_mut().zip(palette::decode(reader)?) {
        *id = numbering
            .runtime(column, number)
            .ok_or(CodecError::Number { column, number })?;
    }
    match column {
        ColumnKind::Natural => {
            let samples = density::decode(reader, &ids.map(NaturalId))?;
            editor.replace_natural_brick(position, NaturalBrick::from_array(&samples));
        }
        ColumnKind::Block => {
            editor.replace_block_brick(position, PaletteBrick::from_array(&ids.map(BlockId)));
        }
        ColumnKind::Liquid => {
            editor.replace_liquid_brick(position, PaletteBrick::from_array(&ids.map(LiquidId)));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{seal, unseal};
    use voxel::{BrickIndex, ChunkIndex, IdEncoding, VoxelSample};

    struct Numbers;

    impl Numbering for Numbers {
        fn persistent(&self, _: ColumnKind, runtime: u16) -> Option<u32> {
            Some(u32::MAX - u32::from(runtime))
        }

        fn runtime(&self, _: ColumnKind, persistent: u32) -> Option<u16> {
            u16::try_from(u32::MAX - persistent).ok()
        }
    }

    // 同一采样从编辑历史或逐格重建得到同一规范字节、摘要和跨粒度恢复结果。
    #[test]
    fn equivalent_histories_and_layouts_have_the_same_canonical_chunk() {
        let base = ChunkData::uniform(VoxelSample::AIR);
        let mut history = base.edit();
        let first = BrickPosition::new(0).unwrap();
        for i in (0..255).rev() {
            history.set_block(
                ChunkIndex::from_brick(first, BrickIndex::new(i).unwrap()),
                BlockId(i + 1),
            );
        }
        for i in 0..255 {
            history.set_block(
                ChunkIndex::from_brick(first, BrickIndex::new(i).unwrap()),
                BlockId(0),
            );
        }
        let position = BrickPosition::new(63).unwrap();
        for index in BrickIndex::all() {
            let pos = ChunkIndex::from_brick(position, index);
            history.set_natural(
                pos,
                NaturalSample::new(NaturalId(0), 140 + u8::from(index.linear() % 2 == 0)).unwrap(),
            );
        }
        let p = ChunkIndex::new(0).unwrap();
        history.set_block(p, BlockId(7));
        history.set_liquid(ChunkIndex::new(31).unwrap(), LiquidId(3));
        let history = history.finish();
        let rebuilt = ChunkData::from_fn(|i| history.get(i));
        let BrickView::Mixed(history_brick) = history.block_brick(BrickPosition::new(0).unwrap())
        else {
            panic!("历史应保留详细编码")
        };
        assert_eq!(history_brick.encoding(), IdEncoding::Direct);
        let delta = Delta::between(&base, &history);
        let canonical = delta.chunk(&Numbers).unwrap();
        assert_eq!(
            canonical,
            Delta::between(&base, &rebuilt).chunk(&Numbers).unwrap()
        );
        let columns = COLUMNS.map(|c| delta.column(c, &Numbers).unwrap());
        let mut reconstructed = vec![VERSION];
        for segment in &columns {
            reconstructed.extend_from_slice(&segment.as_ref().unwrap()[1..]);
        }
        reconstructed.extend([0, 0]);
        assert_eq!(canonical, reconstructed);
        let restored =
            apply_columns(&base, columns.each_ref().map(Option::as_deref), &Numbers).unwrap();
        assert_eq!(restored.differing_bricks(&history), [0; 3]);
        let [Some(mut natural), Some(mut block), Some(liquid)] = columns else {
            panic!("三个差异列")
        };
        natural.push(block.remove(1));
        assert!(matches!(
            apply_columns(
                &base,
                [Some(&natural), Some(&block), Some(&liquid)],
                &Numbers
            ),
            Err(CodecError::Trailing)
        ));
        for level in [1, 3, 9] {
            let record = seal(&canonical, level).unwrap();
            assert_eq!(
                &record[..blake3::OUT_LEN],
                blake3::hash(&canonical).as_bytes()
            );
            let restored = apply(&base, &unseal(&record).unwrap(), &Numbers).unwrap();
            assert_eq!(restored.differing_bricks(&history), [0; 3]);
        }
    }

    // 独立字节样例固定空段、掩码、持久编号、索引顺序和密度段的布局。
    #[test]
    fn canonical_bytes_match_independent_fixture() {
        struct Identity;
        impl Numbering for Identity {
            fn persistent(&self, _: ColumnKind, runtime: u16) -> Option<u32> {
                Some(runtime.into())
            }
            fn runtime(&self, _: ColumnKind, persistent: u32) -> Option<u16> {
                persistent.try_into().ok()
            }
        }
        let base = ChunkData::uniform(VoxelSample::AIR);
        let mut editor = base.edit();
        editor.set_natural(
            ChunkIndex::new(0).unwrap(),
            NaturalSample::new(NaturalId(0), 150).unwrap(),
        );
        editor.set_block(ChunkIndex::new(1).unwrap(), BlockId(7));
        let edited = editor.finish();
        let delta = Delta::between(&base, &edited);
        let actual = delta.chunk(&Identity).unwrap();
        let natural = [VERSION, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 2, 3, 0, 0, 150];
        let mut block = vec![VERSION, 1, 0, 0, 0, 0, 0, 0, 0, 1, 2, 0, 7, 2];
        block.extend([0; 63]);
        assert_eq!(
            delta
                .column(ColumnKind::Natural, &Identity)
                .unwrap()
                .unwrap(),
            natural
        );
        assert_eq!(
            delta.column(ColumnKind::Block, &Identity).unwrap().unwrap(),
            block
        );
        assert_eq!(delta.column(ColumnKind::Liquid, &Identity).unwrap(), None);
        let mut liquid_editor = base.edit();
        liquid_editor.replace_liquid_brick(
            BrickPosition::new(63).unwrap(),
            PaletteBrick::from_array(&[LiquidId(300); BRICK_VOLUME]),
        );
        let wet = liquid_editor.finish();
        let encoded = Delta::between(&base, &wet)
            .column(ColumnKind::Liquid, &Identity)
            .unwrap()
            .unwrap();
        let liquid = [VERSION, 0, 0, 0, 0, 0, 0, 0, 128, 0, 1, 172, 2];
        assert_eq!(encoded, liquid);
        for (column, fixture, want) in [
            (ColumnKind::Natural, natural.as_slice(), &edited),
            (ColumnKind::Block, block.as_slice(), &edited),
            (ColumnKind::Liquid, liquid.as_slice(), &wet),
        ] {
            let mut columns = [None; 3];
            columns[column.index()] = Some(fixture);
            let restored = apply_columns(&base, columns, &Identity).unwrap();
            assert_eq!(want.differing_bricks(&restored)[column.index()], 0);
            for length in 0..fixture.len() {
                columns[column.index()] = Some(&fixture[..length]);
                assert!(apply_columns(&base, columns, &Identity).is_err());
            }
        }
        let mut expected = vec![VERSION];
        expected.extend([1, 0, 0, 0, 0, 0, 0, 0]);
        expected.extend([0, 1, 0, 2, 3, 0, 0, 150]);
        expected.extend([1, 0, 0, 0, 0, 0, 0, 0]);
        expected.extend([1, 2, 0, 7, 2]);
        expected.extend([0; 63]);
        expected.extend([0; 10]);
        assert_eq!(actual, expected);
        let mut tampered = seal(&actual, 3).unwrap();
        tampered[0] ^= 1;
        assert!(matches!(unseal(&tampered), Err(CodecError::Hash)));
        for i in 0..expected.len() {
            assert!(
                apply(&base, &expected[..i], &Identity).is_err(),
                "截断位置 {i}"
            );
        }
        // 可解出的重复/死调色板条目仍须拒绝。
        expected[28] = 0;
        assert!(matches!(
            apply(&base, &expected, &Identity),
            Err(CodecError::Noncanonical)
        ));
    }
}
