use std::{
    fs::{self, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
};
#[cfg(windows)]
use std::{thread, time::Duration};

use super::codec::crc32;

/// 持久化层默认世界种子（与 `worldgen::TerrainConfig::default().seed` 数值一致，避免反向依赖）。
pub const DEFAULT_WORLD_SEED: u64 = 0x5645_5244_414E_5431;
/// 持久化层默认地形预设标识符（与 `worldgen::TerrainPreset::ClassicHills.as_str()` 一致）。
pub const DEFAULT_GENERATOR_PRESET: &str = "classic_hills";
/// 持久化层默认生成器版本号（与 `worldgen::GENERATOR_VERSION` 一致）。
pub const DEFAULT_GENERATOR_VERSION: u32 = 1;

/// 旁侧快读元数据文件名。
pub const META_FILE: &str = "world.meta";
pub(super) const META_TMP_FILE: &str = "world.meta.tmp";
/// 主事务库文件名。
pub const REDB_FILE: &str = "world.redb";
pub(crate) const WORLD_ARTIFACT_FILES: [&str; 3] = [META_TMP_FILE, REDB_FILE, "world.redb.tmp"];

const META_MAGIC: &[u8; 4] = b"VDMT";
const PALETTE_MAGIC: &[u8; 4] = b"VDPL";
/// 当前 `world.meta` 与 `world_meta` 表格式版本号。
pub const META_FORMAT_VERSION: u32 = 3;
pub(super) const META_SIZE: usize = 41;
pub(crate) const MAX_WORLD_DISPLAY_NAME_BYTES: usize = 256;
pub(crate) const MAX_GENERATOR_PRESET_BYTES: usize = 64;
const MIN_TRAILER_SIZE: usize = 24; // VDPL(4) + nat_count(4) + blk_count(4) + display_name_len(2) + gen_ver(4) + preset_len(2) + crc32(4)

/// 世界元数据（种子、生成器预设与版本、玩家位置/朝向、移动模式、显示名与世界调色板）。
#[derive(Debug, Clone, PartialEq)]
pub struct WorldMeta {
    pub format_version: u32,
    pub seed: u64,
    pub generator_preset: String,
    pub generator_version: u32,
    pub player_pos: [f32; 3],
    pub player_yaw_pitch: [f32; 2],
    pub walk_mode: bool,
    pub display_name: String,
    pub natural_palette: Vec<(u16, String)>,
    pub block_palette: Vec<(u16, String)>,
}

impl Default for WorldMeta {
    fn default() -> Self {
        Self {
            format_version: META_FORMAT_VERSION,
            seed: DEFAULT_WORLD_SEED,
            generator_preset: DEFAULT_GENERATOR_PRESET.to_owned(),
            generator_version: DEFAULT_GENERATOR_VERSION,
            player_pos: [8.0, 15.5, 8.0],
            player_yaw_pitch: [-0.25, -0.22],
            walk_mode: false,
            display_name: String::new(),
            natural_palette: Vec::new(),
            block_palette: Vec::new(),
        }
    }
}

pub(crate) enum MetaReadOutcome {
    Valid(WorldMeta),
    UnsupportedVersion(u32),
    Invalid(io::Error),
}

impl WorldMeta {
    #[must_use]
    pub fn with_seed(seed: u64) -> Self {
        Self {
            seed,
            ..Self::default()
        }
    }

    #[must_use]
    pub fn with_seed_and_preset(
        seed: u64,
        generator_preset: impl Into<String>,
        generator_version: u32,
    ) -> Self {
        Self {
            seed,
            generator_preset: generator_preset.into(),
            generator_version,
            ..Self::default()
        }
    }

    pub(super) fn encode(&self) -> io::Result<Vec<u8>> {
        if self.format_version != META_FORMAT_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "unsupported world meta format_version",
            ));
        }
        if self.generator_version == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "world meta generator_version must be non-zero",
            ));
        }
        validate_generator_preset(&self.generator_preset, io::ErrorKind::InvalidInput)?;
        if !self.player_pos.iter().all(|v| v.is_finite())
            || !self.player_yaw_pitch.iter().all(|v| v.is_finite())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "world meta contains non-finite camera/player coordinates",
            ));
        }
        validate_display_name(&self.display_name, io::ErrorKind::InvalidInput)?;

        let mut buf = vec![0_u8; META_SIZE];
        buf[0..4].copy_from_slice(META_MAGIC);
        buf[4..8].copy_from_slice(&self.format_version.to_le_bytes());
        buf[8..16].copy_from_slice(&self.seed.to_le_bytes());
        for (i, &val) in self.player_pos.iter().enumerate() {
            buf[16 + i * 4..20 + i * 4].copy_from_slice(&val.to_le_bytes());
        }
        for (i, &val) in self.player_yaw_pitch.iter().enumerate() {
            buf[28 + i * 4..32 + i * 4].copy_from_slice(&val.to_le_bytes());
        }
        buf[36] = u8::from(self.walk_mode);
        let sum = crc32(&buf[0..37]);
        buf[37..41].copy_from_slice(&sum.to_le_bytes());

        buf.extend_from_slice(PALETTE_MAGIC);
        encode_palette_section(&self.natural_palette, &mut buf)?;
        encode_palette_section(&self.block_palette, &mut buf)?;
        encode_display_name(&self.display_name, &mut buf)?;
        buf.extend_from_slice(&self.generator_version.to_le_bytes());
        encode_generator_preset(&self.generator_preset, &mut buf)?;
        let trailer_crc = crc32(&buf[META_SIZE..]);
        buf.extend_from_slice(&trailer_crc.to_le_bytes());
        Ok(buf)
    }

    pub(super) fn decode(bytes: &[u8]) -> io::Result<Self> {
        let format_version = validate_header_and_version(bytes)?;
        let seed = u64::from_le_bytes(bytes[8..16].try_into().expect("8 bytes"));
        let player_pos = [
            f32::from_le_bytes(bytes[16..20].try_into().expect("4 bytes")),
            f32::from_le_bytes(bytes[20..24].try_into().expect("4 bytes")),
            f32::from_le_bytes(bytes[24..28].try_into().expect("4 bytes")),
        ];
        let player_yaw_pitch = [
            f32::from_le_bytes(bytes[28..32].try_into().expect("4 bytes")),
            f32::from_le_bytes(bytes[32..36].try_into().expect("4 bytes")),
        ];
        if !player_pos.iter().all(|v| v.is_finite())
            || !player_yaw_pitch.iter().all(|v| v.is_finite())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "world.meta contains non-finite floats",
            ));
        }
        let walk_mode = match bytes[36] {
            0 => false,
            1 => true,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid world.meta walk_mode flag",
                ));
            }
        };

        if bytes.len() < META_SIZE + MIN_TRAILER_SIZE
            || &bytes[META_SIZE..META_SIZE + 4] != PALETTE_MAGIC
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "missing or invalid world.meta VDPL trailer section",
            ));
        }
        let crc_off = bytes.len() - 4;
        let stored_trailer_crc = u32::from_le_bytes(
            bytes[crc_off..bytes.len()]
                .try_into()
                .expect("4 bytes trailer crc"),
        );
        if crc32(&bytes[META_SIZE..crc_off]) != stored_trailer_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "world.meta trailer CRC32 mismatch",
            ));
        }
        let mut cursor = &bytes[META_SIZE + 4..crc_off];
        let natural_palette = decode_palette_section(&mut cursor)?;
        let block_palette = decode_palette_section(&mut cursor)?;
        let display_name = decode_display_name(&mut cursor)?;
        if cursor.len() < 4 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated world.meta generator_version",
            ));
        }
        let generator_version = u32::from_le_bytes(cursor[..4].try_into().expect("4 bytes"));
        cursor = &cursor[4..];
        if generator_version == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid world.meta generator_version 0",
            ));
        }
        let generator_preset = decode_generator_preset(&mut cursor)?;
        if !cursor.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "world.meta trailer has trailing bytes",
            ));
        }

        Ok(Self {
            format_version,
            seed,
            generator_preset,
            generator_version,
            player_pos,
            player_yaw_pitch,
            walk_mode,
            display_name,
            natural_palette,
            block_palette,
        })
    }
}

fn decode_header_version(bytes: &[u8]) -> io::Result<u32> {
    if bytes.len() < META_SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid world.meta byte length",
        ));
    }
    if &bytes[0..4] != META_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid world.meta magic",
        ));
    }
    let stored_crc = u32::from_le_bytes([bytes[37], bytes[38], bytes[39], bytes[40]]);
    if crc32(&bytes[0..37]) != stored_crc {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "world.meta CRC32 mismatch",
        ));
    }
    Ok(u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]))
}

fn validate_header_and_version(bytes: &[u8]) -> io::Result<u32> {
    let format_version = decode_header_version(bytes)?;
    if format_version != META_FORMAT_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "unsupported world.meta format version v{format_version} (expected v{META_FORMAT_VERSION})"
            ),
        ));
    }
    Ok(format_version)
}

pub(crate) fn read_meta_outcome(dir: &Path) -> MetaReadOutcome {
    let bytes = match fs::read(dir.join(META_FILE)) {
        Ok(b) => b,
        Err(err) => return MetaReadOutcome::Invalid(err),
    };
    match WorldMeta::decode(&bytes) {
        Ok(meta) => MetaReadOutcome::Valid(meta),
        Err(err) => match decode_header_version(&bytes) {
            Ok(version) if version != META_FORMAT_VERSION => {
                MetaReadOutcome::UnsupportedVersion(version)
            }
            _ => MetaReadOutcome::Invalid(err),
        },
    }
}

fn validate_display_name(name: &str, err_kind: io::ErrorKind) -> io::Result<()> {
    if name.len() > MAX_WORLD_DISPLAY_NAME_BYTES {
        return Err(io::Error::new(
            err_kind,
            "world.meta display_name exceeds byte limit",
        ));
    }
    if name.chars().any(char::is_control) {
        return Err(io::Error::new(
            err_kind,
            "world.meta display_name contains control characters",
        ));
    }
    Ok(())
}

fn encode_display_name(name: &str, out: &mut Vec<u8>) -> io::Result<()> {
    validate_display_name(name, io::ErrorKind::InvalidInput)?;
    let len = u16::try_from(name.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "display_name too long"))?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(name.as_bytes());
    Ok(())
}

fn decode_display_name(cursor: &mut &[u8]) -> io::Result<String> {
    if cursor.len() < 2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "truncated world.meta display_name length",
        ));
    }
    let len = usize::from(u16::from_le_bytes([cursor[0], cursor[1]]));
    *cursor = &cursor[2..];
    if len > MAX_WORLD_DISPLAY_NAME_BYTES || cursor.len() < len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid world.meta display_name length",
        ));
    }
    let name = std::str::from_utf8(&cursor[..len])
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid display_name UTF-8"))?
        .to_owned();
    validate_display_name(&name, io::ErrorKind::InvalidData)?;
    *cursor = &cursor[len..];
    Ok(name)
}

fn validate_generator_preset(preset: &str, err_kind: io::ErrorKind) -> io::Result<()> {
    if preset.is_empty() || preset.len() > MAX_GENERATOR_PRESET_BYTES {
        return Err(io::Error::new(
            err_kind,
            "world.meta generator_preset must be 1..=64 bytes",
        ));
    }
    if !preset
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(io::Error::new(
            err_kind,
            "world.meta generator_preset contains invalid characters",
        ));
    }
    Ok(())
}

fn encode_generator_preset(preset: &str, out: &mut Vec<u8>) -> io::Result<()> {
    validate_generator_preset(preset, io::ErrorKind::InvalidInput)?;
    let len = u16::try_from(preset.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "generator_preset too long"))?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(preset.as_bytes());
    Ok(())
}

fn decode_generator_preset(cursor: &mut &[u8]) -> io::Result<String> {
    if cursor.len() < 2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "truncated world.meta generator_preset length",
        ));
    }
    let len = usize::from(u16::from_le_bytes([cursor[0], cursor[1]]));
    *cursor = &cursor[2..];
    if len == 0 || len > MAX_GENERATOR_PRESET_BYTES || cursor.len() < len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid world.meta generator_preset length",
        ));
    }
    let preset = std::str::from_utf8(&cursor[..len])
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid generator_preset UTF-8"))?
        .to_owned();
    validate_generator_preset(&preset, io::ErrorKind::InvalidData)?;
    *cursor = &cursor[len..];
    Ok(preset)
}

fn encode_palette_section(entries: &[(u16, String)], out: &mut Vec<u8>) -> io::Result<()> {
    let count = u32::try_from(entries.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "palette too large"))?;
    out.extend_from_slice(&count.to_le_bytes());
    for (id, name) in entries {
        if *id == 0 || name.trim().is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "world.meta palette contains zero id or empty name",
            ));
        }
        let name_len = u16::try_from(name.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "palette name too long"))?;
        out.extend_from_slice(&id.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
    }
    Ok(())
}

fn decode_palette_section(cursor: &mut &[u8]) -> io::Result<Vec<(u16, String)>> {
    if cursor.len() < 4 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "truncated world.meta palette count",
        ));
    }
    let count = u32::from_le_bytes(cursor[..4].try_into().expect("4 bytes")) as usize;
    *cursor = &cursor[4..];
    if count > u16::MAX as usize {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "world.meta palette count out of bounds",
        ));
    }
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        if cursor.len() < 4 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated world.meta palette entry",
            ));
        }
        let id = u16::from_le_bytes([cursor[0], cursor[1]]);
        let name_len = usize::from(u16::from_le_bytes([cursor[2], cursor[3]]));
        *cursor = &cursor[4..];
        if id == 0 || name_len == 0 || cursor.len() < name_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid world.meta palette entry",
            ));
        }
        let name = std::str::from_utf8(&cursor[..name_len])
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid palette UTF-8"))?
            .to_owned();
        if name.trim().is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "empty world.meta palette name",
            ));
        }
        *cursor = &cursor[name_len..];
        entries.push((id, name));
    }
    Ok(entries)
}

pub(super) fn has_existing_world_files(dir: &Path) -> io::Result<bool> {
    for name in std::iter::once(META_FILE).chain(WORLD_ARTIFACT_FILES) {
        match fs::symlink_metadata(dir.join(name)) {
            Ok(_) => return Ok(true),
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(err),
        }
    }
    Ok(false)
}

pub(super) fn write_initial_meta_exclusive(
    meta_path: &Path,
    encoded: &[u8],
) -> Result<(), (io::Error, bool)> {
    write_initial_meta_exclusive_with(meta_path, encoded, |file, bytes| {
        file.write_all(bytes)?;
        file.sync_all()
    })
}

pub(super) fn write_initial_meta_exclusive_with<F>(
    meta_path: &Path,
    encoded: &[u8],
    write_and_sync: F,
) -> Result<(), (io::Error, bool)>
where
    F: FnOnce(&mut fs::File, &[u8]) -> io::Result<()>,
{
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(meta_path)
        .map_err(|err| (err, false))?;
    if let Err(err) = write_and_sync(&mut file, encoded) {
        drop(file);
        return Err((err, true));
    }
    Ok(())
}

pub(super) fn rollback_created_files(
    primary: io::Error,
    created_db: &Path,
    created_meta: Option<&Path>,
) -> io::Error {
    let mut cleanup_errors = Vec::new();
    if let Err(err) = fs::remove_file(created_db)
        && err.kind() != io::ErrorKind::NotFound
    {
        cleanup_errors.push(format!("remove {}: {err}", created_db.display()));
    }
    if let Some(meta_path) = created_meta
        && let Err(err) = fs::remove_file(meta_path)
        && err.kind() != io::ErrorKind::NotFound
    {
        cleanup_errors.push(format!("remove {}: {err}", meta_path.display()));
    }
    if cleanup_errors.is_empty() {
        primary
    } else {
        io::Error::new(
            primary.kind(),
            format!(
                "{primary} (rollback cleanup failed: {})",
                cleanup_errors.join("; ")
            ),
        )
    }
}

pub(super) fn write_synced_temp_file(
    dir: &Path,
    tmp_name: &str,
    bytes: &[u8],
) -> io::Result<PathBuf> {
    let tmp_path = dir.join(tmp_name);
    let mut tmp = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&tmp_path)?;
    if let Err(err) = tmp.write_all(bytes).and_then(|()| tmp.sync_all()) {
        drop(tmp);
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(tmp_path)
}

pub(super) fn write_atomic_bytes(
    dir: &Path,
    tmp_name: &str,
    dst_name: &str,
    bytes: &[u8],
) -> io::Result<()> {
    let tmp_path = write_synced_temp_file(dir, tmp_name, bytes)?;
    let dst_path = dir.join(dst_name);
    replace_file(&tmp_path, &dst_path)
}

pub(super) fn write_meta_atomic(dir: &Path, meta: &WorldMeta) -> io::Result<()> {
    let encoded = meta.encode()?;
    write_atomic_bytes(dir, META_TMP_FILE, META_FILE, &encoded)
}

pub(super) fn replace_file(tmp: &Path, dst: &Path) -> io::Result<()> {
    #[cfg(windows)]
    {
        for attempt in 0..8 {
            match fs::rename(tmp, dst) {
                Ok(()) => return Ok(()),
                Err(err) if err.kind() == io::ErrorKind::PermissionDenied && attempt < 7 => {
                    thread::sleep(Duration::from_millis(2));
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                    fs::remove_file(dst)?;
                }
                Err(err) => return Err(err),
            }
        }
        fs::rename(tmp, dst)
    }
    #[cfg(not(windows))]
    {
        fs::rename(tmp, dst)
    }
}

pub(super) fn cleanup_stale_tmp(dir: &Path) {
    let _ = fs::remove_file(dir.join(META_TMP_FILE));
}
