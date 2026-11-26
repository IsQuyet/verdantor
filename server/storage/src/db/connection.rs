use std::{
    fs::{self, File, OpenOptions, TryLockError},
    path::{Path, PathBuf},
    time::Duration,
};

use rusqlite::{Connection, OpenFlags};

use crate::StorageError;

const APP_ID: i64 = i64::from_be_bytes(*b"\0\0\0\0VDSW");
const PAGE_BYTES: i64 = 4096;
const WAIT_BUSY: Duration = Duration::from_secs(1);

pub(crate) fn open_writer(
    directory: &Path,
    create: bool,
) -> Result<(File, PathBuf, Connection, bool), StorageError> {
    if create {
        fs::create_dir_all(directory)?;
    }
    // 单独锁住运行所有权；不占用 SQLite 自身的文件锁字节。锁文件可跨进程复用，不持久化事实。
    let guard = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(directory.join(".store.lock"))?;
    match guard.try_lock() {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => return Err(StorageError::InUse),
        Err(TryLockError::Error(error)) => return Err(error.into()),
    }
    let path = directory.join("world.store");
    let mut flags = OpenFlags::SQLITE_OPEN_READ_WRITE;
    if create {
        flags |= OpenFlags::SQLITE_OPEN_CREATE;
    }
    let connection = Connection::open_with_flags(&path, flags)?;
    connection.busy_timeout(WAIT_BUSY)?;
    let id: i64 = connection.pragma_query_value(None, "application_id", |row| row.get(0))?;
    let fresh = if id == APP_ID {
        false
    } else if id == 0
        && create
        && connection.query_row(
            "SELECT NOT EXISTS(SELECT 1 FROM sqlite_schema)",
            [],
            |row| row.get::<_, bool>(0),
        )?
    {
        true
    } else {
        return Err(StorageError::FormatIdentity);
    };
    if fresh {
        connection.pragma_update(None, "page_size", PAGE_BYTES)?;
    }
    let size: i64 = connection.pragma_query_value(None, "page_size", |row| row.get(0))?;
    if size != PAGE_BYTES {
        return Err(StorageError::Invalid("SQLite 页大小"));
    }
    let mode: String = connection.query_row("PRAGMA journal_mode=WAL", [], |row| row.get(0))?;
    if !mode.eq_ignore_ascii_case("wal") {
        return Err(StorageError::Invalid("SQLite WAL 未启用"));
    }
    connection.pragma_update(None, "synchronous", "FULL")?;
    connection.pragma_update(None, "foreign_keys", true)?;
    connection.pragma_update(None, "wal_autocheckpoint", 0)?;
    Ok((guard, path, connection, fresh))
}

pub(super) fn create_schema(tx: &rusqlite::Transaction<'_>) -> Result<(), StorageError> {
    tx.execute_batch(include_str!("schema.sql"))?;
    tx.pragma_update(None, "application_id", APP_ID)?;
    Ok(())
}

pub(crate) fn open_reader(path: &Path) -> Result<Connection, StorageError> {
    let connection = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    connection.busy_timeout(WAIT_BUSY)?;
    Ok(connection)
}

#[derive(Clone, Copy)]
pub(crate) enum Checkpoint {
    Passive,
    Truncate,
}

pub(crate) fn checkpoint(db: &Connection, mode: Checkpoint) -> Result<(), StorageError> {
    let sql = match mode {
        Checkpoint::Passive => "PRAGMA wal_checkpoint(PASSIVE)",
        Checkpoint::Truncate => "PRAGMA wal_checkpoint(TRUNCATE)",
    };
    let busy: i64 = db.query_row(sql, [], |row| row.get(0))?;
    if busy != 0 && matches!(mode, Checkpoint::Truncate) {
        return Err(StorageError::CheckpointBusy);
    }
    Ok(())
}
