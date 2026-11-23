use std::{
    fs,
    path::PathBuf,
    process::{Child, Output, Stdio},
    thread,
    time::{Duration, Instant},
};

use super::support::{Fixture, stderr};

struct Running {
    child: Option<Child>,
    release: PathBuf,
}

impl Running {
    fn finish(mut self) -> Output {
        self.child.take().unwrap().wait_with_output().unwrap()
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        let _ = fs::write(&self.release, "release on cleanup");
        if let Some(child) = &mut self.child {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn wait_until(mut predicate: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(15);
    while !predicate() {
        assert!(Instant::now() < deadline, "受控进程未在期限内进入目标状态");
        thread::sleep(Duration::from_millis(10));
    }
}

// 同 note 锁覆盖远端发送并非阻塞拒绝第二次发送，独立 note 可同时进入 Publishing。
#[test]
fn publication_locks_are_per_note_and_nonblocking() {
    let fixture = Fixture::new("hold-create");
    let first = fixture.note();
    let second = fixture.note();
    let release = fixture.tools.join("release");
    let mut command = fixture.create_command(&first, "none", &[]);
    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    let first_run = Running {
        child: Some(command.spawn().unwrap()),
        release: release.clone(),
    };
    wait_until(|| fixture.tools.join("send-waiting").exists());
    assert_eq!(first.record()["state"]["status"], "publishing");
    let duplicate = fixture
        .create_command(&first, "none", &[])
        .output()
        .unwrap();
    assert!(!duplicate.status.success());
    assert!(stderr(&duplicate).contains("锁"));
    assert_eq!(
        fixture
            .calls()
            .iter()
            .filter(|args| args.get(1).is_some_and(|arg| arg == "create"))
            .count(),
        1
    );
    let mut command = fixture.create_command(&second, "none", &[]);
    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    let second_run = Running {
        child: Some(command.spawn().unwrap()),
        release: release.clone(),
    };
    wait_until(|| {
        fixture
            .calls()
            .iter()
            .filter(|args| args.get(1).is_some_and(|arg| arg == "create"))
            .count()
            == 2
    });
    assert_eq!(second.record()["state"]["status"], "publishing");
    fs::write(release, "finish both").unwrap();
    let first_output = first_run.finish();
    let second_output = second_run.finish();
    assert!(first_output.status.success(), "{}", stderr(&first_output));
    assert!(second_output.status.success(), "{}", stderr(&second_output));
    assert_eq!(first.record()["state"]["status"], "linked");
    assert_eq!(second.record()["state"]["status"], "linked");
}

// 发送期间或回读期间中断后，持久 Publishing 保留未知或已知身份并阻止重发。
#[test]
fn interrupted_publication_can_only_resume_through_the_recovery_contract() {
    for (mode, marker, identity_known) in [
        ("hold-create", "send-waiting", false),
        ("hold-readback", "readback-waiting", true),
    ] {
        let fixture = Fixture::new(mode);
        let note = fixture.note();
        let release = fixture.tools.join("release");
        let mut command = fixture.create_command(&note, "none", &[]);
        command.stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut running = Running {
            child: Some(command.spawn().unwrap()),
            release: release.clone(),
        };
        wait_until(|| fixture.tools.join(marker).exists());
        let before = note.record();
        assert_eq!(before["state"]["status"], "publishing");
        assert_eq!(!before["state"]["known"].is_null(), identity_known);
        running.child.as_mut().unwrap().kill().unwrap();
        let output = running.finish();
        assert!(!output.status.success());
        fs::write(&release, "end orphaned fake gh").unwrap();
        wait_until(|| fixture.tools.join("sender-released").exists());
        assert_eq!(note.record(), before);
        fs::write(fixture.tools.join("mode"), "ok").unwrap();
        let blocked = fixture.create_command(&note, "none", &[]).output().unwrap();
        assert!(!blocked.status.success());
        let linked = fixture.link(
            &note,
            "https://github.com/fixture-owner/fixture-repo/issues/17",
        );
        assert!(linked.status.success(), "{}", stderr(&linked));
        assert_eq!(note.record()["state"]["status"], "linked");
        assert_eq!(
            fixture
                .calls()
                .iter()
                .filter(|args| args.get(1).is_some_and(|arg| arg == "create"))
                .count(),
            1
        );
    }
}
