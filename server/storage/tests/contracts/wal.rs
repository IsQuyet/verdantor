use rusqlite::Connection;
use storage::StorageError;

use super::fixtures::{WAIT, compiled, open, publish};

// 外部读事务固定旧水位时，周期 checkpoint 仍允许耐久写入；释放读取后优雅关闭回收 WAL。
#[test]
fn passive_progresses_with_a_reader_and_truncate_waits_for_release() {
    let temp = tempfile::tempdir().unwrap();
    let content = compiled(false);
    let mut world = open(temp.path(), true, &content);
    let mut reader = Connection::open(temp.path().join("world.store")).unwrap();
    let snapshot = reader.transaction().unwrap();
    let read_watermark = || -> u64 {
        let bytes = snapshot
            .query_row("SELECT saved FROM meta", [], |row| row.get(0))
            .unwrap();
        u64::from_le_bytes(bytes)
    };
    let mut point = world.published;
    assert_eq!(read_watermark(), point.seq().value());
    // 逐次等待保证每包各成一批，超过周期阈值。
    for _ in 0..40 {
        point = point.next().unwrap();
        publish(&world, point, Vec::new());
        assert!(world.save.wait_for(point, WAIT).unwrap());
    }
    assert_eq!(read_watermark(), world.published.seq().value());
    assert!(matches!(
        world.store.shutdown(),
        Err(StorageError::CheckpointBusy)
    ));
    assert_eq!(world.save.status().saved.point(), point);
    snapshot.commit().unwrap();
    drop(reader);
    world.store.shutdown().unwrap();
    let wal = temp.path().join("world.store-wal");
    assert!(wal.metadata().map_or_else(
        |e| e.kind() == std::io::ErrorKind::NotFound,
        |m| m.len() == 0
    ));
}
