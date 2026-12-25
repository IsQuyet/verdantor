use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use voxel::{BlockId, ChunkData, ChunkIndex};

use super::super::META_FILE;
use crate::ContentRegistry;

pub(super) fn brick_id() -> BlockId {
    ContentRegistry::builtin_core()
        .block_id_by_name("core:brick")
        .expect("core:brick")
}

pub(super) struct TempWorldDir {
    pub(super) path: PathBuf,
}

impl TempWorldDir {
    pub(super) fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("verdantor_storage_wb_{label}_{pid}_{id}"));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempWorldDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub(super) fn edit_single_block(
    base: &ChunkData,
    idx: ChunkIndex,
    block: BlockId,
) -> Arc<ChunkData> {
    let mut edit = base.edit();
    edit.set_block(idx, block);
    Arc::new(edit.finish())
}

pub(super) fn assert_meta_sidecar_unchanged(dir: &Path, expected: &[u8]) {
    assert_eq!(fs::read(dir.join(META_FILE)).unwrap(), expected);
}
