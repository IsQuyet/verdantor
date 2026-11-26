use std::{
    env,
    path::Path,
    process::{self, Command},
    sync::Arc,
};

use storage::{SaveLimits, SaveProbe, SaveProbePoint, StorageError, WorldStore};
use world_state::CommitPoint;

use super::fixtures::{
    SPACE_A, SPACE_B, WAIT, baseline, bind, compiled, edit, key, load, open, publish, snapshot,
};

const DIRECTORY: &str = "VERDANTOR_STORAGE_CRASH_PATH";
const MODE: &str = "VERDANTOR_STORAGE_CRASH_MODE";
const BEFORE: i32 = 73;
const AFTER: i32 = 74;

struct Exit(SaveProbePoint, i32);

impl SaveProbe for Exit {
    fn at(&self, event: SaveProbePoint, _: CommitPoint) -> Result<(), StorageError> {
        if event == self.0 {
            process::exit(self.1);
        }
        Ok(())
    }
}

// 子进程在指定事务边界退出，跳过 SQLite 连接和工作线程的析构。
#[test]
fn child_exits_without_closing_sqlite() {
    let Some(path) = env::var_os(DIRECTORY) else {
        return;
    };
    let (event, code) = match env::var(MODE).unwrap().as_str() {
        "before" => (SaveProbePoint::BeforeCommit, BEFORE),
        "after" => (SaveProbePoint::BeforeConfirmation, AFTER),
        _ => panic!("未知退出注入模式"),
    };
    let content = compiled(false);
    let world = WorldStore::open_with_probe(
        Path::new(&path),
        None,
        content.clone(),
        SaveLimits::default(),
        bind,
        Arc::new(Exit(event, code)),
    )
    .unwrap();
    let pos = world.published.next().unwrap();
    publish(
        &world,
        pos,
        vec![
            snapshot(&world, key(SPACE_A), pos, baseline(&content)),
            edit(&world, &content, key(SPACE_B), pos),
        ],
    );
    world.save.wait_for(pos, WAIT).unwrap();
    panic!("没有命中退出探针");
}

// 真正的进程退出后打开 SQLite WAL，只能看见两空间与水位的完整旧前缀或完整新前缀。
#[test]
fn process_exit_replays_an_atomic_cross_space_prefix() {
    let temp = tempfile::tempdir().unwrap();
    let content = compiled(false);
    let mut world = open(temp.path(), true, &content);
    let original = world.published.next().unwrap();
    let [first, second] = [key(SPACE_A), key(SPACE_B)];
    publish(
        &world,
        original,
        vec![edit(&world, &content, first, original)],
    );
    world.store.shutdown().unwrap();

    run_child(temp.path(), "before", BEFORE);
    let mut previous = open(temp.path(), false, &content);
    assert_eq!(previous.published.seq(), original.seq());
    assert_eq!(
        load(&previous, &content, first).changed_at().seq(),
        original.seq()
    );
    assert_eq!(
        load(&previous, &content, second).changed_at().seq().value(),
        0
    );
    previous.store.shutdown().unwrap();

    run_child(temp.path(), "after", AFTER);
    let mut current = open(temp.path(), false, &content);
    let next = original.seq().next().unwrap();
    assert_eq!(current.published.seq(), next);
    let cleared = load(&current, &content, first);
    let edited = load(&current, &content, second);
    assert_eq!(cleared.changed_at().seq(), next);
    assert_eq!(
        cleared
            .data()
            .data()
            .differing_bricks(baseline(&content).data()),
        [0; 3]
    );
    assert_eq!(edited.changed_at().seq(), next);
    assert_ne!(
        edited
            .data()
            .data()
            .differing_bricks(baseline(&content).data()),
        [0; 3]
    );
    current.store.shutdown().unwrap();
}

fn run_child(path: &Path, mode: &str, expected: i32) {
    let output = Command::new(env::current_exe().unwrap())
        .args([
            "--exact",
            "crash::child_exits_without_closing_sqlite",
            "--nocapture",
        ])
        .env(DIRECTORY, path)
        .env(MODE, mode)
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(expected),
        "stdout: {}; stderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
