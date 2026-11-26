use std::{
    collections::{BTreeMap, HashMap},
    num::NonZeroU8,
};

use content::{BlockState, CompiledContent, LiquidForm, LiquidState, QuarterTurn, StableName};
use rusqlite::{Transaction, params};
use voxel::{ColumnKind, LiquidId};

use crate::{
    StorageError,
    codec::{COLUMNS, Numbering},
};

const TURNS: [QuarterTurn; 4] = [
    QuarterTurn::R0,
    QuarterTurn::R90,
    QuarterTurn::R180,
    QuarterTurn::R270,
];
const FLOW: u16 = 0x100;
const FINITE: u16 = 0x200;

#[derive(Default)]
struct Mapping {
    encode: HashMap<u16, u32>,
    decode: HashMap<u32, u16>,
}

pub(crate) struct Numbers([Mapping; 3]);

impl Numbering for Numbers {
    fn persistent(&self, column: ColumnKind, runtime: u16) -> Option<u32> {
        if runtime == 0 {
            Some(0)
        } else {
            self.0[column.index()].encode.get(&runtime).copied()
        }
    }

    fn runtime(&self, column: ColumnKind, persistent: u32) -> Option<u16> {
        if persistent == 0 {
            Some(0)
        } else {
            self.0[column.index()].decode.get(&persistent).copied()
        }
    }
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct StableState {
    name: StableName,
    variant: u16,
}

pub(super) fn reconcile(
    tx: &Transaction<'_>,
    content: &CompiledContent,
) -> Result<Numbers, StorageError> {
    let mut maps = std::array::from_fn(|_| Mapping::default());
    for (column, map) in COLUMNS.into_iter().zip(&mut maps) {
        let mut states = stable_states(content, column)?;
        let (select, insert) = queries(column);
        let mut stmt = tx.prepare(select)?;
        let mut rows = stmt.query([])?;
        let mut max = 0_u32;
        while let Some(row) = rows.next()? {
            let number = row.get::<_, u32>(0)?;
            let name = StableName::new(row.get::<_, String>(1)?)
                .map_err(|_| StorageError::Invalid("状态稳定名"))?;
            let key = StableState {
                name,
                variant: row.get(2)?,
            };
            let runtime =
                states
                    .remove(&key)
                    .ok_or_else(|| StorageError::MissingPersistentState {
                        column,
                        number,
                        name: key.name.as_str().to_owned(),
                    })?;
            if number == 0
                || map.decode.insert(number, runtime).is_some()
                || map.encode.insert(runtime, number).is_some()
            {
                return Err(StorageError::Invalid("重复或空持久编号"));
            }
            max = max.max(number);
        }
        let mut stmt = tx.prepare(insert)?;
        for (stable, runtime) in states {
            max = max
                .checked_add(1)
                .ok_or(StorageError::Invalid("持久状态编号耗尽"))?;
            stmt.execute(params![max, stable.name.as_str(), stable.variant])?;
            map.encode.insert(runtime, max);
            map.decode.insert(max, runtime);
        }
    }
    Ok(Numbers(maps))
}

fn stable_states(
    content: &CompiledContent,
    column: ColumnKind,
) -> Result<BTreeMap<StableState, u16>, StorageError> {
    match column {
        ColumnKind::Natural => Ok(content
            .natural_materials()
            .map(|(runtime, name)| {
                (
                    StableState {
                        name: name.clone(),
                        variant: 0,
                    },
                    runtime.0,
                )
            })
            .collect()),
        ColumnKind::Block => content
            .blocks()
            .map(|(runtime, _)| {
                let BlockState { kind, rotation } = content
                    .block_state(runtime)
                    .ok_or(StorageError::Invalid("方块状态表不完整"))?;
                let variant = match rotation {
                    QuarterTurn::R0 => 0,
                    QuarterTurn::R90 => 1,
                    QuarterTurn::R180 => 2,
                    QuarterTurn::R270 => 3,
                };
                debug_assert_eq!(TURNS[usize::from(variant)], *rotation);
                Ok((
                    StableState {
                        name: kind.clone(),
                        variant,
                    },
                    runtime.0,
                ))
            })
            .collect(),
        ColumnKind::Liquid => Ok((1..=u16::MAX)
            .map_while(|runtime| {
                let LiquidState { kind, form } = content.liquid_state(LiquidId(runtime))?;
                let variant = match form {
                    LiquidForm::Source => 0,
                    LiquidForm::Flowing(level) => FLOW + from_level(*level),
                    LiquidForm::Finite(level) => FINITE + from_level(*level),
                };
                Some((
                    StableState {
                        name: kind.clone(),
                        variant,
                    },
                    runtime,
                ))
            })
            .collect()),
    }
}

fn from_level(level: NonZeroU8) -> u16 {
    u16::from(level.get())
}

const fn queries(column: ColumnKind) -> (&'static str, &'static str) {
    macro_rules! statements {
        ($name:literal) => {
            (
                concat!(
                    "SELECT number, name, variant FROM ",
                    $name,
                    " ORDER BY number"
                ),
                concat!("INSERT INTO ", $name, " VALUES (?1, ?2, ?3)"),
            )
        };
    }
    match column {
        ColumnKind::Natural => statements!("natural_table"),
        ColumnKind::Block => statements!("block_table"),
        ColumnKind::Liquid => statements!("liquid_table"),
    }
}
