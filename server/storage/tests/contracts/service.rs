use std::{
    num::NonZeroUsize,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
};

use rusqlite::Connection;
use storage::{
    CommitPackage, ReserveError, SaveLimits, SaveProbe, SaveProbePoint, StorageError, WorldStore,
};
use world_state::CommitPoint;

use super::fixtures::{
    SPACE_A, SPACE_B, WAIT, baseline, bind, compiled, count, creation, edit, key, load, open,
    publish, snapshot,
};

// 预留与已移交共用预算，退票恢复额度；持票时关闭不会吞掉将来的发布。
#[test]
fn reservations_return_unused_capacity_and_shutdown_drains_published_items() {
    let temp = tempfile::tempdir().unwrap();
    let content = compiled(false);
    let limits = SaveLimits {
        packages: NonZeroUsize::MIN,
        chunks: NonZeroUsize::MIN,
        bytes: NonZeroUsize::new(32 * 1024).unwrap(),
    };
    let mut world =
        WorldStore::open_or_create(temp.path(), Some(creation()), content.clone(), limits, bind)
            .unwrap();
    assert!(matches!(
        world.save.try_reserve(2, 0),
        Err(ReserveError::Backpressure)
    ));
    assert!(matches!(
        world.save.try_reserve(1, usize::MAX),
        Err(ReserveError::Backpressure)
    ));
    let first = world.save.try_reserve(1, 0).unwrap();
    assert!(matches!(
        world.save.try_reserve(0, 0),
        Err(ReserveError::Backpressure)
    ));
    assert!(matches!(
        world.store.shutdown(),
        Err(StorageError::OutstandingTickets(1))
    ));
    drop(first);
    let pos = world.published.next().unwrap();
    publish(&world, pos, vec![edit(&world, &content, key(SPACE_A), pos)]);
    world.store.shutdown().unwrap();
    assert_eq!(world.save.status().saved.point(), pos);
    assert!(matches!(
        world.save.try_reserve(0, 0),
        Err(ReserveError::Closed)
    ));
}

struct Once {
    event: SaveProbePoint,
    hit: AtomicBool,
    cuts: Mutex<Vec<CommitPoint>>,
}

impl SaveProbe for Once {
    fn at(&self, event: SaveProbePoint, through: CommitPoint) -> Result<(), StorageError> {
        if event == self.event {
            self.cuts.lock().unwrap().push(through);
            if !self.hit.swap(true, Ordering::SeqCst) {
                return Err(std::io::Error::other("模拟写入或确认故障").into());
            }
        }
        Ok(())
    }
}

// 写事务中止或刷新结果未知均停写，原批重试与已获票的后续包按序确认。
#[test]
fn both_failure_boundaries_retain_original_batch_until_durable_retry() {
    for event in [
        SaveProbePoint::BeforeCommit,
        SaveProbePoint::BeforeConfirmation,
    ] {
        let temp = tempfile::tempdir().unwrap();
        let content = compiled(false);
        let probe = Arc::new(Once {
            event,
            hit: AtomicBool::new(false),
            cuts: Mutex::new(Vec::new()),
        });
        let mut world = WorldStore::open_with_probe(
            temp.path(),
            Some(creation()),
            content.clone(),
            SaveLimits::default(),
            bind,
            probe.clone(),
        )
        .unwrap();
        let first = world.published.next().unwrap();
        let keys = [key(SPACE_A), key(SPACE_B)];
        let chunks = keys.map(|key| edit(&world, &content, key, first));
        let next = first.next().unwrap();
        let next_chunks = [snapshot(&world, keys[1], next, baseline(&content))];
        let previously_accepted = world
            .save
            .try_reserve(1, CommitPackage::voxel_bytes(&next_chunks))
            .unwrap();
        publish(&world, first, chunks.to_vec());
        assert!(
            matches!(world.save.wait_for(first, WAIT), Err(StorageError::SaveFault(fault)) if fault.through == first)
        );
        assert_eq!(world.save.status().saved, world.saved);
        assert!(matches!(
            world.save.try_reserve(0, 0),
            Err(ReserveError::SaveFault(_))
        ));
        let first_read = world.load.load(
            keys[0],
            world.load.generation(SPACE_A).unwrap(),
            baseline(&content),
        );
        if event == SaveProbePoint::BeforeCommit {
            assert_eq!(
                first_read.unwrap().changed_at().seq(),
                world.published.seq()
            );
        } else {
            assert!(matches!(first_read, Err(StorageError::UnconfirmedRead)));
        }
        previously_accepted.commit(CommitPackage::new(next, Box::new(next_chunks)));
        assert!(matches!(
            world.store.shutdown(),
            Err(StorageError::SaveFault(_))
        ));
        assert!(world.save.retry());
        assert!(world.save.wait_for(next, WAIT).unwrap());
        assert!(world.save.status().fault.is_none());
        assert_eq!(*probe.cuts.lock().unwrap(), [first, first, next]);
        world.store.shutdown().unwrap();
        let mut reopened = open(temp.path(), false, &content);
        assert_eq!(reopened.published.seq(), next.seq());
        assert_eq!(
            load(&reopened, &content, keys[0])
                .data()
                .data()
                .differing_bricks(chunks[0].data().data()),
            [0; 3]
        );
        assert_eq!(
            load(&reopened, &content, keys[1])
                .data()
                .data()
                .differing_bricks(baseline(&content).data()),
            [0; 3]
        );
        reopened.store.shutdown().unwrap();
    }
}

struct HoldFirst {
    started: mpsc::SyncSender<()>,
    release: Mutex<mpsc::Receiver<()>>,
    cuts: Mutex<Vec<CommitPoint>>,
}

impl SaveProbe for HoldFirst {
    fn at(&self, event: SaveProbePoint, through: CommitPoint) -> Result<(), StorageError> {
        if event == SaveProbePoint::BeforeCommit {
            let mut cuts = self.cuts.lock().unwrap();
            cuts.push(through);
            let first = cuts.len() == 1;
            drop(cuts);
            if first {
                self.started
                    .send(())
                    .map_err(|_| StorageError::Invalid("夹具收不到首批"))?;
                self.release
                    .lock()
                    .unwrap()
                    .recv_timeout(WAIT)
                    .map_err(|_| StorageError::Invalid("夹具未释放首批"))?;
            }
        }
        Ok(())
    }
}

// 已排队的多个提交合并到最近发布边界，只保存同一区域的最终快照。
#[test]
fn group_commit_coalesces_to_latest_snapshot_and_keeps_return_to_baseline_state() {
    let temp = tempfile::tempdir().unwrap();
    let content = compiled(false);
    let (start_send, start_recv) = mpsc::sync_channel(0);
    let (release, held) = mpsc::channel();
    let probe = Arc::new(HoldFirst {
        started: start_send,
        release: Mutex::new(held),
        cuts: Mutex::new(Vec::new()),
    });
    let mut world = WorldStore::open_with_probe(
        temp.path(),
        Some(creation()),
        content.clone(),
        SaveLimits::default(),
        bind,
        probe.clone(),
    )
    .unwrap();
    let first = world.published.next().unwrap();
    publish(&world, first, Vec::new());
    start_recv.recv_timeout(WAIT).unwrap();
    let key = key(SPACE_A);
    let second = first.next().unwrap();
    publish(&world, second, vec![edit(&world, &content, key, second)]);
    let third = second.next().unwrap();
    publish(
        &world,
        third,
        vec![snapshot(&world, key, third, baseline(&content))],
    );
    release.send(()).unwrap();
    assert!(world.save.wait_for(third, WAIT).unwrap());
    assert_eq!(*probe.cuts.lock().unwrap(), [first, third]);
    assert_eq!(load(&world, &content, key).changed_at(), third);
    let read = Connection::open(temp.path().join("world.store")).unwrap();
    assert_eq!(count(&read, "SELECT count(*) FROM chunk_delta"), 0);
    drop(read);
    world.store.shutdown().unwrap();
}

// 同一线程仍持有容量票时先析构 WorldStore 不会死锁，会立即释放目录锁，后续交票或退票安全结束。
#[test]
fn dropping_store_while_holding_tickets_exits_without_deadlock_and_releases_lock() {
    let temp = tempfile::tempdir().unwrap();
    let content = compiled(false);
    let world = WorldStore::open_or_create(
        temp.path(),
        Some(creation()),
        content.clone(),
        SaveLimits::default(),
        bind,
    )
    .unwrap();
    let ticket_to_drop = world.save.try_reserve(1, 0).unwrap();
    let ticket_to_commit = world.save.try_reserve(1, 0).unwrap();
    let point = world.published.next().unwrap();

    // 显式先析构 WorldStore，再释放或提交仍持有的容量票。
    drop(world.store);
    ticket_to_commit.commit(CommitPackage::new(point, Box::new([])));
    drop(ticket_to_drop);
    assert!(matches!(
        world.save.try_reserve(0, 0),
        Err(ReserveError::Closed)
    ));

    // 目录锁已在析构返回前释放，立即重开同一存档目录必须成功。
    let mut reopened = open(temp.path(), false, &content);
    reopened.store.shutdown().unwrap();
}
