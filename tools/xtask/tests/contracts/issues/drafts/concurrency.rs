use std::{fs, path::PathBuf};

use fs2::FileExt;

use super::super::support::{Fixture, output_json, stderr};

// 导出和索引重建使用同一个非阻塞目录锁，争用期间不写入权威或派生文件。
#[test]
fn directory_lock_bounds_export_and_index_contention() {
    let fixture = Fixture::new("ok");
    let exported = output_json(&fixture.run_mode("export", "none", &[]));
    let directory = fixture.repository.join("issues");
    let original = fs::read(exported["index"].as_str().unwrap()).unwrap();
    let held = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(directory.join(".lock"))
        .unwrap();
    held.try_lock_exclusive().unwrap();
    let export = fixture.run_mode("export", "none", &[]);
    let index = fixture.command().args(["issue", "index"]).output().unwrap();
    for output in [&export, &index] {
        assert!(!output.status.success());
        assert!(stderr(output).contains("占用"));
    }
    assert_eq!(
        fs::read(exported["index"].as_str().unwrap()).unwrap(),
        original
    );
    drop(held);
    let output = fixture.command().args(["issue", "index"]).output().unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(output_json(&output)["count"], 1);
}

// 并发导出允许明确退还占用，重试后每份权威文件都出现在完整索引中。
#[test]
fn concurrent_exports_preserve_both_drafts_and_index_entries() {
    let fixture = Fixture::new("ok");
    let commands = (0..2)
        .map(|_| {
            let mut command = fixture.command();
            command
                .args(["issue", "export", "--input"])
                .arg(&fixture.input)
                .args(["--version-mode", "none"]);
            command
        })
        .collect::<Vec<_>>();
    let barrier = std::sync::Barrier::new(commands.len());
    let outputs = std::thread::scope(|scope| {
        let workers = commands
            .into_iter()
            .map(|mut command| {
                let barrier = &barrier;
                scope.spawn(move || {
                    barrier.wait();
                    command.output().unwrap()
                })
            })
            .collect::<Vec<_>>();
        workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .collect::<Vec<_>>()
    });
    let mut short_ids = Vec::new();
    for output in outputs {
        let output = if output.status.success() {
            output
        } else {
            assert!(stderr(&output).contains("占用"), "{}", stderr(&output));
            fixture.run_mode("export", "none", &[])
        };
        assert!(output.status.success(), "{}", stderr(&output));
        let exported = output_json(&output);
        assert!(PathBuf::from(exported["json"].as_str().unwrap()).is_file());
        short_ids.push(exported["short_id"].as_str().unwrap().to_owned());
    }
    let output = fixture.command().args(["issue", "index"]).output().unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(output_json(&output)["count"], 2);
    let index = fs::read_to_string(output_json(&output)["index"].as_str().unwrap()).unwrap();
    for short_id in short_ids {
        assert!(index.contains(&short_id));
    }
    assert!(!fixture.tools.join("calls").exists());
}
