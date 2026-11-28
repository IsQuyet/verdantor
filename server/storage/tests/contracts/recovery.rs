use rusqlite::Connection;
use storage::{FORMAT_VERSION, SaveLimits, StorageError, WorldStore};
use voxel::{ChunkData, ChunkIndex, VoxelSample};
use world_state::{BrickChanges, ChunkSnapshot, ColumnVersion, RunEpoch};

use super::fixtures::{
    SPACE_A, SPACE_B, WAIT, baseline, bind, compiled, count, creation, edit, key, load, open,
    publish,
};

// 冷启继承耐久序号；一个跨空间批次的差异列及其状态同水位提交。
#[test]
fn two_spaces_reopen_at_one_confirmed_prefix_and_clean_wal() {
    let directory = tempfile::tempdir().unwrap();
    let content = compiled(false);
    let mut world = open(directory.path(), true, &content);
    let point = world.published.next().unwrap();
    let keys = [key(SPACE_A), key(SPACE_B)];
    let snapshots = keys.map(|key| edit(&world, &content, key, point));
    publish(&world, point, snapshots.to_vec());
    assert!(world.save.wait_for(point, WAIT).unwrap());
    let result = WorldStore::open_or_create(
        directory.path(),
        None,
        content.clone(),
        SaveLimits::default(),
        bind,
    );
    assert!(matches!(result, Err(StorageError::InUse)));
    world.store.shutdown().unwrap();
    let wal = directory.path().join("world.store-wal");
    assert!(wal.metadata().map_or_else(
        |e| e.kind() == std::io::ErrorKind::NotFound,
        |m| m.len() == 0
    ));
    let read = Connection::open(directory.path().join("world.store")).unwrap();
    assert_eq!(count(&read, "PRAGMA page_size"), 4096);
    assert_eq!(
        read.query_row("PRAGMA journal_mode", [], |row| row.get::<_, String>(0))
            .unwrap(),
        "wal"
    );
    assert_eq!(count(&read, "SELECT count(*) FROM chunk_state"), 2);
    assert_eq!(count(&read, "SELECT count(*) FROM chunk_delta"), 6);
    drop(read);
    let mut reopened = open(directory.path(), false, &content);
    assert_eq!(world.run.epoch, RunEpoch::FIRST);
    assert_eq!(reopened.run.epoch, world.run.epoch.next().unwrap());
    assert_eq!(reopened.saved.point().seq(), point.seq());
    assert_eq!(reopened.published, reopened.saved.point());
    assert_eq!(reopened.generator(), &creation().generator);
    for expected in snapshots {
        let actual = load(&reopened, &content, expected.key());
        assert_eq!(
            actual
                .data()
                .data()
                .differing_bricks(expected.data().data()),
            [0; 3]
        );
        assert_eq!(actual.column_versions(), expected.column_versions());
        assert_eq!(actual.changed_at().run(), reopened.run);
        assert_eq!(actual.changed_at().seq(), expected.changed_at().seq());
    }
    assert!(matches!(
        world.load.load(
            keys[0],
            world.load.generation(SPACE_A).unwrap(),
            baseline(&content)
        ),
        Err(StorageError::Closed)
    ));
    reopened.store.shutdown().unwrap();
}

// 消除全部差异后从物理差异表删除覆盖，并持续保留改变的耐久提交号。
#[test]
fn returning_to_baseline_removes_delta_and_retains_state() {
    let temp = tempfile::tempdir().unwrap();
    let content = compiled(false);
    let mut world = open(temp.path(), true, &content);
    let key = key(SPACE_B);
    let first = world.published.next().unwrap();
    let payload = edit(&world, &content, key, first);
    let base = baseline(&content);
    let masks = base.data().differing_bricks(payload.data().data());
    let history = BrickChanges::BASELINE.advanced(first.seq(), masks).unwrap();
    let changed = ChunkSnapshot::new(
        key,
        payload.generation(),
        payload.data().clone(),
        payload.column_versions(),
        first,
        history.clone(),
    )
    .unwrap();
    publish(&world, first, vec![changed.clone()]);
    assert!(world.save.wait_for(first, WAIT).unwrap());
    assert_eq!(
        load(&world, &content, key).revision_id(),
        changed.revision_id()
    );

    let second = first.next().unwrap();
    let restored = ChunkSnapshot::new(
        key,
        payload.generation(),
        base,
        [ColumnVersion::from_commit(second.seq()); 3],
        second,
        history.advanced(second.seq(), masks).unwrap(),
    )
    .unwrap();
    publish(&world, second, vec![restored.clone()]);
    assert!(world.save.wait_for(second, WAIT).unwrap());
    let actual = load(&world, &content, key);
    assert_eq!(actual.column_versions(), restored.column_versions());
    assert_eq!(actual.brick_changes(), restored.brick_changes());
    assert_eq!(actual.revision_id(), restored.revision_id());
    world.store.shutdown().unwrap();
    let read = Connection::open(temp.path().join("world.store")).unwrap();
    assert_eq!(count(&read, "SELECT count(*) FROM chunk_state"), 1);
    assert_eq!(count(&read, "SELECT count(*) FROM chunk_delta"), 0);
    drop(read);
    let mut world = open(temp.path(), false, &content);
    let actual = load(&world, &content, key);
    assert_eq!(actual.column_versions(), restored.column_versions());
    assert_eq!(actual.changed_at().seq(), second.seq());
    assert_eq!(*actual.brick_changes(), BrickChanges::uniform(second.seq()));
    assert_eq!(
        actual
            .data()
            .data()
            .differing_bricks(baseline(&content).data()),
        [0; 3]
    );
    world.store.shutdown().unwrap();
}

// 物理差异列少于或多于状态声明时，同世代读取与保存前置校验均拒绝。
#[test]
fn missing_or_unexpected_delta_rejects_reads_and_writes() {
    for unexpected in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let content = compiled(false);
        let mut world = open(temp.path(), true, &content);
        let key = key(SPACE_A);
        let first = world.published.next().unwrap();
        let changed = edit(&world, &content, key, first);
        publish(&world, first, vec![changed.clone()]);
        assert!(world.save.wait_for(first, WAIT).unwrap());
        let db = Connection::open(temp.path().join("world.store")).unwrap();
        let previous = if unexpected {
            let record: Vec<u8> = db
                .query_row(
                    "SELECT record FROM chunk_delta WHERE column_kind=0",
                    [],
                    |row| row.get(0),
                )
                .unwrap();
            let second = first.next().unwrap();
            let restored = ChunkSnapshot::new(
                key,
                changed.generation(),
                baseline(&content),
                [ColumnVersion::from_commit(second.seq()); 3],
                second,
                BrickChanges::uniform(second.seq()),
            )
            .unwrap();
            publish(&world, second, vec![restored]);
            assert!(world.save.wait_for(second, WAIT).unwrap());
            db.execute(
                "INSERT INTO chunk_delta SELECT space_id,cx,cy,cz,0,?1 FROM chunk_state",
                [record],
            )
            .unwrap();
            second
        } else {
            assert_eq!(
                db.execute("DELETE FROM chunk_delta WHERE column_kind=0", [])
                    .unwrap(),
                1
            );
            first
        };
        assert!(matches!(
            world
                .load
                .load(key, changed.generation(), baseline(&content)),
            Err(StorageError::Invalid("差异列存在位图不匹配"))
        ));
        let next = previous.next().unwrap();
        publish(&world, next, vec![edit(&world, &content, key, next)]);
        assert!(world.save.wait_for(next, WAIT).is_err());
        let status = world.save.status();
        assert_eq!(status.saved.point(), previous);
        assert!(matches!(
            status.fault.unwrap().source,
            StorageError::Invalid("差异列存在位图不匹配")
        ));
        drop(db);
        world.store.shutdown().unwrap_err();
    }
}

// 只交换已编码历史的槽位掩码，保留长度与所有序号，摘要仍能识别损坏。
#[test]
fn valid_width_history_with_the_wrong_brick_slot_is_rejected() {
    let temp = tempfile::tempdir().unwrap();
    let content = compiled(false);
    let mut world = open(temp.path(), true, &content);
    let key = key(SPACE_A);
    let first = world.published.next().unwrap();
    let payload = edit(&world, &content, key, first);
    let history = BrickChanges::BASELINE
        .advanced(first.seq(), [1; 3])
        .unwrap();
    let changed = ChunkSnapshot::new(
        key,
        payload.generation(),
        payload.data().clone(),
        payload.column_versions(),
        first,
        history,
    )
    .unwrap();
    publish(&world, first, vec![changed]);
    assert!(world.save.wait_for(first, WAIT).unwrap());
    let db = Connection::open(temp.path().join("world.store")).unwrap();
    let mut bytes: Vec<u8> = db
        .query_row("SELECT brick_history FROM chunk_state", [], |row| {
            row.get(0)
        })
        .unwrap();
    assert_eq!(bytes[8], 1);
    bytes[8] = 2;
    db.execute("UPDATE chunk_state SET brick_history=?1", [bytes])
        .unwrap();
    drop(db);
    assert!(matches!(
        world
            .load
            .load(key, payload.generation(), baseline(&content)),
        Err(StorageError::Invalid("Chunk 状态完整性摘要不匹配"))
    ));
    world.store.shutdown().unwrap();
}

// 新内容改变运行时编号，已有覆盖仍解析到相同稳定状态，新增编号从持久表尾部追加。
#[test]
fn new_content_appends_without_reinterpreting_existing_numbers() {
    let temp = tempfile::tempdir().unwrap();
    let old = compiled(false);
    let new = compiled(true);
    let mut world = open(temp.path(), true, &old);
    let key = key(SPACE_A);
    let point = world.published.next().unwrap();
    publish(&world, point, vec![edit(&world, &old, key, point)]);
    world.store.shutdown().unwrap();
    let ids_before = persistent_ids(temp.path());
    let mut world = open(temp.path(), false, &new);
    let actual = load(&world, &new, key);
    let sample = |i| actual.data().data().get(ChunkIndex::new(i).unwrap());
    let old_natural = old.natural_id("test:rock").unwrap();
    let new_natural = new.natural_id("test:rock").unwrap();
    assert_ne!(old_natural, new_natural);
    assert_eq!(sample(0).natural.material(), new_natural);
    assert_eq!(sample(0).natural.density(), 56);
    assert_eq!(
        new.block_name(sample(1).block).unwrap().as_str(),
        "test:stone"
    );
    assert_eq!(
        new.liquid_state(sample(2).liquid).unwrap().kind.as_str(),
        "test:water"
    );
    let wrong = content::ContentChunk::new(
        new.clone(),
        ChunkData::from_fn(|i| {
            if i.linear() == 0 {
                VoxelSample {
                    natural: voxel::NaturalSample::saturated(new_natural),
                    ..VoxelSample::AIR
                }
            } else {
                VoxelSample::AIR
            }
        }),
    )
    .unwrap();
    assert!(
        matches!(world.load.load(key, world.load.generation(SPACE_A).unwrap(), wrong), Err(StorageError::SourceMismatch(found)) if found == key)
    );
    world.store.shutdown().unwrap();
    assert_eq!(persistent_ids(temp.path()), ids_before);
    let read = Connection::open(temp.path().join("world.store")).unwrap();
    assert_eq!(count(&read, "SELECT count(*) FROM natural_table"), 2);
    assert_eq!(count(&read, "SELECT count(*) FROM block_table"), 2);
    assert!(
        count(
            &read,
            "SELECT count(*) FROM liquid_table WHERE name='test:acid'"
        ) > 0
    );
    drop(read);
    let columns = [
        voxel::ColumnKind::Natural,
        voxel::ColumnKind::Block,
        voxel::ColumnKind::Liquid,
    ];
    for (i, expected) in columns.into_iter().enumerate() {
        let mut include = [true; 3];
        include[i] = false;
        let error = WorldStore::open_or_create(
            temp.path(),
            None,
            super::fixtures::with_additions(include),
            SaveLimits::default(),
            bind,
        );
        assert!(
            matches!(error, Err(StorageError::MissingPersistentState { column, .. }) if column == expected)
        );
    }
    let mut world = open(temp.path(), false, &new);
    assert_eq!(world.run.epoch.value(), 3);
    world.store.shutdown().unwrap();
}

fn persistent_ids(directory: &std::path::Path) -> [u32; 3] {
    let read = Connection::open(directory.join("world.store")).unwrap();
    [
        count(
            &read,
            "SELECT number FROM natural_table WHERE name='test:rock'",
        ),
        count(
            &read,
            "SELECT number FROM block_table WHERE name='test:stone'",
        ),
        count(
            &read,
            "SELECT min(number) FROM liquid_table WHERE name='test:water'",
        ),
    ]
}

// 先检查旧格式的版本号，即使旧表中没有新格式的指纹字段也明确拒绝。
#[test]
fn version_one_without_fingerprint_is_rejected() {
    let temp = tempfile::tempdir().unwrap();
    let content = compiled(false);
    let db = Connection::open(temp.path().join("world.store")).unwrap();
    db.execute_batch(
        "PRAGMA application_id=1447318359;
         PRAGMA page_size=4096;
         CREATE TABLE meta (singleton INTEGER PRIMARY KEY, format_version INTEGER NOT NULL);
         INSERT INTO meta VALUES (1,1);",
    )
    .unwrap();
    drop(db);
    let result =
        WorldStore::open_or_create(temp.path(), None, content, SaveLimits::default(), bind);
    assert!(matches!(
        result,
        Err(StorageError::UnsupportedVersion { found: 1 })
    ));
}

// 版本号相同也须校验格式指纹；拒绝时保留冷启世代。
#[test]
fn mismatched_format_fingerprint_is_rejected_without_advancing_epoch() {
    let temp = tempfile::tempdir().unwrap();
    let content = compiled(false);
    let mut world = open(temp.path(), true, &content);
    world.store.shutdown().unwrap();
    let db = Connection::open(temp.path().join("world.store")).unwrap();
    let fingerprint: [u8; 32] = db
        .query_row("SELECT format_fingerprint FROM meta", [], |row| row.get(0))
        .unwrap();
    let mut wrong = fingerprint;
    wrong[0] ^= 1;
    db.execute("UPDATE meta SET format_fingerprint=?1", [wrong])
        .unwrap();
    let result = WorldStore::open_or_create(
        temp.path(),
        None,
        content.clone(),
        SaveLimits::default(),
        bind,
    );
    assert!(matches!(
        result,
        Err(StorageError::Invalid("存档格式模式指纹不匹配"))
    ));
    db.execute("UPDATE meta SET format_fingerprint=?1", [fingerprint])
        .unwrap();
    drop(db);
    let mut world = open(temp.path(), false, &content);
    assert_eq!(world.run.epoch, RunEpoch::FIRST.next().unwrap());
    world.store.shutdown().unwrap();
}

// 拒绝未知的世界格式版本，且拒绝不推进元数据的运行世代。
#[test]
fn unknown_version_is_rejected_without_advancing_epoch() {
    let temp = tempfile::tempdir().unwrap();
    let content = compiled(false);
    let mut world = open(temp.path(), true, &content);
    world.store.shutdown().unwrap();
    let read = Connection::open(temp.path().join("world.store")).unwrap();
    let unknown = FORMAT_VERSION + 1;
    read.execute("UPDATE meta SET format_version=?1", [unknown])
        .unwrap();
    let error = WorldStore::open_or_create(
        temp.path(),
        None,
        content.clone(),
        SaveLimits::default(),
        bind,
    );
    assert!(matches!(error, Err(StorageError::UnsupportedVersion { found }) if found == unknown));
    read.execute("UPDATE meta SET format_version=?1", [FORMAT_VERSION])
        .unwrap();
    drop(read);
    let mut world = open(temp.path(), false, &content);
    assert_eq!(world.run.epoch, RunEpoch::FIRST.next().unwrap());
    world.store.shutdown().unwrap();
}
