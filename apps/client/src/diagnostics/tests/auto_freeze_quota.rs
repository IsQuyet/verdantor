use super::super::*;
use super::harness::{
    TempDiagDir, fast_auto_freeze_limits, make_auto_freeze_app, press_key_synthetic, read_toml,
    scanned_file_entry, scanned_meta_err_entry, step_synthetic_frame, step_synthetic_frames,
    wait_auto_freeze_idle,
};

fn freeze_dir_inventory(dir: &Path) -> (usize, u64, Vec<PathBuf>) {
    let mut files = Vec::new();
    let mut total_bytes = 0_u64;
    let Ok(entries) = fs::read_dir(dir) else {
        return (0, 0, files);
    };
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.starts_with("freeze-") || !(name.ends_with(".toml") || name.ends_with(".csv")) {
            continue;
        }
        if let Ok(meta) = fs::symlink_metadata(&path)
            && meta.is_file()
        {
            total_bytes = total_bytes.saturating_add(meta.len());
            files.push(path);
        }
    }
    files.sort();
    (files.len(), total_bytes, files)
}

#[test]
fn auto_freeze_burst_coalescing_queue_disk_caps_and_write_failure_isolation() {
    // 1. 尾段内连发停顿合并与优先级升级（150ms -> 410ms 合并为单个 priority_freeze）。
    {
        let dir_burst = TempDiagDir::new("auto_freeze_burst");
        let mut app = make_auto_freeze_app(
            dir_burst.path(),
            Arc::new(renderer::world_sync::RenderTelemetry::default()),
            true,
        );
        step_synthetic_frames(&mut app, 70, 5_000);
        step_synthetic_frame(&mut app, 150_000);
        step_synthetic_frames(&mut app, 20, 5_000);
        step_synthetic_frame(&mut app, 410_000);
        step_synthetic_frames(&mut app, 600, 5_000);
        wait_auto_freeze_idle(&app);
        let burst_tomls = dir_burst.list_freeze("freeze-", ".toml");
        assert_eq!(burst_tomls.len(), 1);
        assert!(burst_tomls[0].to_string_lossy().ends_with("-p.toml"));
        let burst_val = read_toml(&burst_tomls[0]);
        assert_eq!(
            burst_val["capture"]["severity"].as_str(),
            Some("priority_freeze")
        );
        assert_eq!(
            burst_val["capture"]["coalesced_stalls"].as_integer(),
            Some(1)
        );
        assert!(burst_val["capture"]["max_stall_ms"].as_float().unwrap() >= 410.0);
        assert_eq!(
            burst_val["capture"]["coalesced_events"]
                .as_array()
                .map(Vec::len),
            Some(1)
        );
    }

    // 2. 待写队列深度硬上限 + 高优先级置换低优先级 + 磁盘文件数/字节硬上限（不误删手动 diag-*）。
    {
        let dir_cap = TempDiagDir::new("auto_freeze_caps");
        let mut app_cap = make_auto_freeze_app(
            dir_cap.path(),
            Arc::new(renderer::world_sync::RenderTelemetry::default()),
            true,
        );
        let tight_limits = AutoFreezeLimits {
            pre_target_secs: 0.2,
            post_target_secs: 0.05,
            post_max_rows: 16,
            write_queue_cap: 2,
            disk_budget_bytes: 512 * 1024,
            disk_max_files: 4, // 至多保留 2 组 freeze-*（4 个文件）
            burst_window_ms: 60_000.0,
            burst_max_auto_preserve: 10,
            burst_max_priority: 10,
        };
        {
            let mut diag = app_cap.world_mut().resource_mut::<FrameDiagnostics>();
            diag.set_auto_freeze_limits(tight_limits);
            diag.auto_writer.set_worker_paused(true);
        }
        // 先写一份手动 F10，验证磁盘清理绝不会触碰 diag-* / ring-*。
        step_synthetic_frames(&mut app_cap, 70, 5_000);
        press_key_synthetic(&mut app_cap, KeyCode::F10, 5_000);
        step_synthetic_frame(&mut app_cap, 5_000);

        // 后台线程暂停期间连续完成 4 组捕获（2 个 AutoPreserve + 1 个 PriorityFreeze + 1 个 AutoPreserve）：
        // 队列上限为 2 -> 应丢弃 2 组，且 PriorityFreeze 挤掉 1 个 AutoPreserve。
        for stall_us in [120_000_u64, 130_000, 320_000, 140_000] {
            step_synthetic_frame(&mut app_cap, stall_us);
            step_synthetic_frames(&mut app_cap, 12, 5_000);
        }
        {
            let diag = app_cap.world().resource::<FrameDiagnostics>();
            assert_eq!(diag.auto_writer_stats().dropped_queue_full, 2);
            diag.auto_writer.set_worker_paused(false);
            assert!(diag.wait_auto_freeze_writes(Duration::from_secs(5)));
        }
        let after_queue = dir_cap.list_freeze("freeze-", ".toml");
        assert_eq!(after_queue.len(), 2);
        assert!(
            after_queue
                .iter()
                .any(|p| p.to_string_lossy().ends_with("-p.toml")),
            "priority freeze must survive queue cap eviction"
        );

        // 再触发 2 组 PriorityFreeze，验证磁盘硬上限 disk_max_files=4 自动淘汰旧 freeze-*，且手动 diag-* 完好。
        for _ in 0..2 {
            step_synthetic_frame(&mut app_cap, 350_000);
            step_synthetic_frames(&mut app_cap, 12, 5_000);
        }
        wait_auto_freeze_idle(&app_cap);
        let final_freeze_tomls = dir_cap.list_freeze("freeze-", ".toml");
        let final_freeze_csvs = dir_cap.list_freeze("freeze-", ".csv");
        assert!(dir_cap.list_diag("freeze-", ".toml").is_empty());
        assert!(final_freeze_tomls.len() + final_freeze_csvs.len() <= 4);
        assert_eq!(
            dir_cap.list_diag("diag-", ".toml").len(),
            1,
            "manual F10 diag must never be deleted by auto-freeze disk cap"
        );
    }

    // 3. 写盘失败隔离：在 <data_root>/diagnostics 放置同名普通文件阻断创建目录，
    //    客户端不得 panic 且同 <data_root>/saves 下世界存档 WorldStorage 读写完全不受影响！
    {
        let dir_fail = TempDiagDir::new("auto_freeze_fail_iso");
        fs::create_dir_all(dir_fail.path()).unwrap();
        fs::write(dir_fail.diag_dir(), b"not-a-directory").unwrap();

        let mut app_fail = make_auto_freeze_app(
            dir_fail.path(),
            Arc::new(renderer::world_sync::RenderTelemetry::default()),
            true,
        );
        app_fail
            .world_mut()
            .resource_mut::<FrameDiagnostics>()
            .set_auto_freeze_limits(AutoFreezeLimits {
                post_target_secs: 0.05,
                ..AutoFreezeLimits::default()
            });
        step_synthetic_frames(&mut app_fail, 70, 5_000);
        step_synthetic_frame(&mut app_fail, 310_000);
        step_synthetic_frames(&mut app_fail, 15, 5_000);
        wait_auto_freeze_idle(&app_fail);
        let fail_stats = app_fail
            .world()
            .resource::<FrameDiagnostics>()
            .auto_writer_stats();
        assert_eq!(fail_stats.failed_writes, 1);
        assert_eq!(fail_stats.completed_writes, 0);

        // 平级 saves/ 目录下真实 WorldStorage 存档保存与刷新必须 100% 正常。
        let world_dir = LocalDataPaths::from_root(dir_fail.path().to_path_buf())
            .saves_dir()
            .join("world-save-check");
        let storage =
            storage::WorldStorage::create_new(&world_dir, storage::WorldMeta::with_seed(42))
                .expect("create world storage");
        let meta = storage.meta();
        storage.save_meta(meta).expect("save world.meta unaffected");
        storage.close().expect("close world storage unaffected");
    }
}

#[test]
fn auto_freeze_isolates_subdir_and_quota_never_touches_parent_manual_or_legacy_files() {
    let dir = TempDiagDir::new("auto_freeze_subdir_iso");
    let mut app = make_auto_freeze_app(
        dir.path(),
        Arc::new(renderer::world_sync::RenderTelemetry::default()),
        true,
    );
    app.world_mut()
        .resource_mut::<FrameDiagnostics>()
        .set_auto_freeze_limits(AutoFreezeLimits {
            write_queue_cap: 8,
            disk_budget_bytes: 512 * 1024,
            disk_max_files: 4, // auto-freeze/ 至多保留 2 组（4 个文件）
            burst_max_auto_preserve: 10,
            burst_max_priority: 10,
            ..fast_auto_freeze_limits()
        });

    step_synthetic_frames(&mut app, 5, 5_000);

    // 在父目录 diagnostics/ 写入手动 F10（diag-*.toml + ring-*.csv）与 F9（trace-*.csv）。
    press_key_synthetic(&mut app, KeyCode::F10, 5_000);
    step_synthetic_frame(&mut app, 5_000);

    press_key_synthetic(&mut app, KeyCode::F9, 5_000);
    step_synthetic_frames(&mut app, 3, 5_000);
    press_key_synthetic(&mut app, KeyCode::F9, 5_000);
    step_synthetic_frame(&mut app, 5_000);

    // 在父目录 diagnostics/ 额外放置历史遗留 freeze-* 文件：配额逻辑绝不得迁移或删除子目录外文件。
    let legacy_toml = dir.diag_dir().join("freeze-1700000000000-s0000-a.toml");
    let legacy_csv = dir.diag_dir().join("freeze-1700000000000-s0000-a.csv");
    fs::write(&legacy_toml, b"legacy_freeze_toml = true\n").unwrap();
    fs::write(&legacy_csv, b"frame,frame_ms\n").unwrap();

    // 连续触发 4 次自动冻结（超出 disk_max_files = 4 触发多次淘汰）。
    for _ in 0..4 {
        step_synthetic_frame(&mut app, 320_000);
        step_synthetic_frames(&mut app, 12, 5_000);
        wait_auto_freeze_idle(&app);
    }

    // 所有新自动冻结产物均严格隔离在 diagnostics/auto-freeze/ 内且受配额约束。
    let af_tomls = dir.list_freeze("freeze-", ".toml");
    let af_csvs = dir.list_freeze("freeze-", ".csv");
    assert_eq!(af_tomls.len(), 2);
    assert_eq!(af_csvs.len(), 2);
    assert!(
        af_tomls
            .iter()
            .all(|p| p.parent() == Some(dir.freeze_dir().as_path()))
    );

    // 父目录中的手动 F9/F10 诊断包与历史遗留 freeze-* 文件全部原封不动。
    assert_eq!(dir.list_diag("diag-", ".toml").len(), 1);
    assert_eq!(dir.list_diag("ring-", ".csv").len(), 1);
    assert_eq!(dir.list_diag("trace-", ".csv").len(), 1);
    assert_eq!(dir.list_diag("freeze-", ".toml"), vec![legacy_toml]);
    assert_eq!(dir.list_diag("freeze-", ".csv"), vec![legacy_csv]);
}

#[test]
fn auto_freeze_quota_accounting_preserves_usage_on_delete_failure_without_infinite_loop() {
    let dir = TempDiagDir::new("auto_freeze_delete_fail");
    let freeze_dir = dir.freeze_dir();
    fs::create_dir_all(&freeze_dir).unwrap();

    // 构造 3 组旧到新的 freeze-* 产物（每组 300B toml + 700B csv = 1,000B，共 3,000B / 6 文件）。
    for (idx, ts) in [(1_u32, 1000_u64), (2, 2000), (3, 3000)] {
        let stem = format!("freeze-{ts}-s{idx:04}-a");
        fs::write(freeze_dir.join(format!("{stem}.toml")), vec![b't'; 300]).unwrap();
        fs::write(freeze_dir.join(format!("{stem}.csv")), vec![b'c'; 700]).unwrap();
    }
    let locked_csv = freeze_dir.join("freeze-1000-s0001-a.csv");

    // 1. 部分删除失败：第 1 组 .csv 无法删除（700B 不得被虚扣），算法自动推进至第 2 组且不重复重试失败文件。
    let mut attempts_partial: BTreeMap<PathBuf, usize> = BTreeMap::new();
    let mut evicted_partial = 0_usize;
    let mut failed_partial = 0_usize;
    let limits_partial = AutoFreezeLimits {
        disk_budget_bytes: 2_500,
        disk_max_files: 6,
        ..AutoFreezeLimits::default()
    };
    let report_partial = enforce_freeze_disk_budget_with(
        &freeze_dir,
        FreezeSeverity::AutoPreserve,
        500,
        limits_partial,
        |path| {
            *attempts_partial.entry(path.to_path_buf()).or_insert(0) += 1;
            if path == locked_csv.as_path() {
                failed_partial += 1;
                Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "simulated locked file",
                ))
            } else {
                evicted_partial += 1;
                fs::remove_file(path)
            }
        },
    );
    assert_eq!(report_partial.outcome, FreezeBudgetOutcome::Admitted);
    // 剩余：locked_csv (700B) + 第 3 组 (300B + 700B) = 1,700B / 3 文件。
    let (rem_files_partial, rem_bytes_partial, rem_paths_partial) =
        freeze_dir_inventory(&freeze_dir);
    assert_eq!(rem_bytes_partial, 1_700);
    assert_eq!(rem_files_partial, 3);
    assert_eq!(
        rem_paths_partial,
        vec![
            locked_csv.clone(),
            freeze_dir.join("freeze-3000-s0003-a.csv"),
            freeze_dir.join("freeze-3000-s0003-a.toml"),
        ]
    );
    assert_eq!(evicted_partial, 3);
    assert_eq!(failed_partial, 1);
    assert!(locked_csv.exists());
    assert!(
        attempts_partial.values().all(|&n| n == 1),
        "every candidate file must be attempted at most once (no infinite retry): {attempts_partial:?}"
    );

    // 2. 全部删除失败：剩余字节/文件数保持原值（零虚扣），安全返回 QuotaExceeded 且不死循环。
    let mut attempts_all_fail: BTreeMap<PathBuf, usize> = BTreeMap::new();
    let limits_tight = AutoFreezeLimits {
        disk_budget_bytes: 1_800,
        disk_max_files: 4,
        ..AutoFreezeLimits::default()
    };
    let report_denied = enforce_freeze_disk_budget_with(
        &freeze_dir,
        FreezeSeverity::PriorityFreeze,
        500,
        limits_tight,
        |path| {
            *attempts_all_fail.entry(path.to_path_buf()).or_insert(0) += 1;
            Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "simulated undeletable file",
            ))
        },
    );
    assert_eq!(report_denied.outcome, FreezeBudgetOutcome::QuotaExceeded);
    let (rem_files_denied, rem_bytes_denied, rem_paths_denied) = freeze_dir_inventory(&freeze_dir);
    assert_eq!(rem_bytes_denied, 1_700);
    assert_eq!(rem_files_denied, 3);
    assert_eq!(rem_paths_denied, rem_paths_partial);
    assert_eq!(attempts_all_fail.len(), 3);
    assert!(
        attempts_all_fail.values().all(|&n| n == 1),
        "undeletable files must never cause infinite retry loops: {attempts_all_fail:?}"
    );

    // 3. 端到端真实文件锁验证（Windows 下 share_mode(0) 使真实 fs::remove_file 失败）：
    //    配额不得因删除失败而被虚扣超写，主循环与后台写盘线程均无 panic / 卡死。
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;

        let dir_os = TempDiagDir::new("auto_freeze_os_lock");
        let mut app = make_auto_freeze_app(
            dir_os.path(),
            Arc::new(renderer::world_sync::RenderTelemetry::default()),
            true,
        );
        app.world_mut()
            .resource_mut::<FrameDiagnostics>()
            .set_auto_freeze_limits(AutoFreezeLimits {
                write_queue_cap: 4,
                disk_budget_bytes: 512 * 1024,
                disk_max_files: 4, // 最多保留 2 组（4 个文件）
                burst_max_auto_preserve: 10,
                burst_max_priority: 10,
                ..fast_auto_freeze_limits()
            });
        step_synthetic_frames(&mut app, 5, 5_000);
        for _ in 0..2 {
            step_synthetic_frame(&mut app, 300_000);
            step_synthetic_frames(&mut app, 12, 5_000);
            wait_auto_freeze_idle(&app);
        }
        let existing: Vec<PathBuf> = dir_os
            .list_freeze("freeze-", ".toml")
            .into_iter()
            .chain(dir_os.list_freeze("freeze-", ".csv"))
            .collect();
        assert_eq!(existing.len(), 4);

        // 独占锁定全部 4 个自动冻结文件，使真实 fs::remove_file 返回共享冲突错误。
        let locks: Vec<fs::File> = existing
            .iter()
            .map(|p| {
                fs::OpenOptions::new()
                    .read(true)
                    .share_mode(0)
                    .open(p)
                    .expect("open locked auto-freeze file")
            })
            .collect();

        // 触发第 3 次 PriorityFreeze：淘汰全部失败后必须准确计为 dropped_disk_cap，不超额写入也不阻塞主循环。
        step_synthetic_frame(&mut app, 350_000);
        step_synthetic_frames(&mut app, 12, 5_000);
        wait_auto_freeze_idle(&app);
        let stats = app
            .world()
            .resource::<FrameDiagnostics>()
            .auto_writer_stats();
        assert_eq!(stats.dropped_disk_cap, 1);
        assert_eq!(stats.completed_writes, 2);
        assert_eq!(
            dir_os.list_freeze("freeze-", ".toml").len()
                + dir_os.list_freeze("freeze-", ".csv").len(),
            4
        );

        drop(locks);
    }
}

#[test]
fn auto_freeze_rejects_symlink_or_junction_subdir_without_touching_parent_diagnostics() {
    let dir = TempDiagDir::new("auto_freeze_symlink_reject");
    let diag_dir = dir.diag_dir();
    let freeze_dir = dir.freeze_dir();
    fs::create_dir_all(&diag_dir).unwrap();

    // 父目录 diagnostics/ 预置手动 F10/F9 诊断包与历史遗留 freeze-* 文件。
    let manual_diag = diag_dir.join("diag-1700000000000-s0001.toml");
    let manual_ring = diag_dir.join("ring-1700000000000-s0001.csv");
    let manual_trace = diag_dir.join("trace-1700000000000-s0002.csv");
    let legacy_toml = diag_dir.join("freeze-1700000000000-s0000-a.toml");
    let legacy_csv = diag_dir.join("freeze-1700000000000-s0000-a.csv");
    fs::write(&manual_diag, b"manual_diag = true\n").unwrap();
    fs::write(&manual_ring, b"frame,frame_ms\n").unwrap();
    fs::write(&manual_trace, b"frame,frame_ms\n").unwrap();
    fs::write(&legacy_toml, b"legacy_freeze = true\n").unwrap();
    fs::write(&legacy_csv, b"frame,frame_ms\n").unwrap();

    // 将 diagnostics/auto-freeze 构造成指向父目录 diagnostics/ 的重解析点（Windows Junction / POSIX Symlink）。
    #[cfg(windows)]
    {
        let status = std::process::Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                freeze_dir.to_str().unwrap(),
                diag_dir.to_str().unwrap(),
            ])
            .output()
            .expect("spawn cmd mklink /J");
        assert!(
            status.status.success(),
            "mklink /J failed: stdout={} stderr={}",
            String::from_utf8_lossy(&status.stdout),
            String::from_utf8_lossy(&status.stderr)
        );
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&diag_dir, &freeze_dir).expect("create symlink");
    }

    // 1. 直接目录校验与配额扫描均必须 fail-closed 拒绝，绝不扫描或淘汰父目录文件。
    assert!(ensure_safe_auto_freeze_dir(&freeze_dir).is_err());
    let tight = AutoFreezeLimits {
        disk_budget_bytes: 16 * 1024,
        disk_max_files: 2,
        ..AutoFreezeLimits::default()
    };
    assert!(matches!(
        enforce_freeze_disk_budget(&freeze_dir, FreezeSeverity::PriorityFreeze, 500, tight),
        FreezeBudgetOutcome::RejectedUnsafeOrIncomplete(_)
    ));

    // 2. 端到端异步落盘路径同样拒绝写入与淘汰，计入 failed_writes，且父目录所有文件原封不动。
    {
        let mut app = make_auto_freeze_app(
            dir.path(),
            Arc::new(renderer::world_sync::RenderTelemetry::default()),
            true,
        );
        app.world_mut()
            .resource_mut::<FrameDiagnostics>()
            .set_auto_freeze_limits(AutoFreezeLimits {
                disk_budget_bytes: 16 * 1024,
                disk_max_files: 2,
                ..fast_auto_freeze_limits()
            });
        step_synthetic_frames(&mut app, 5, 5_000);
        step_synthetic_frame(&mut app, 320_000);
        step_synthetic_frames(&mut app, 12, 5_000);
        wait_auto_freeze_idle(&app);
        let stats = app
            .world()
            .resource::<FrameDiagnostics>()
            .auto_writer_stats();
        assert_eq!(stats.failed_writes, 1);
        assert_eq!(stats.completed_writes, 0);
        assert_eq!(stats.dropped_disk_cap, 0);

        // 父目录内所有 F9/F10 与历史文件完整存在，且没有新增任何 freeze-* 文件。
        assert_eq!(dir.list_diag("diag-", ".toml"), vec![manual_diag]);
        assert_eq!(dir.list_diag("ring-", ".csv"), vec![manual_ring]);
        assert_eq!(dir.list_diag("trace-", ".csv"), vec![manual_trace]);
        assert_eq!(dir.list_diag("freeze-", ".toml"), vec![legacy_toml]);
        assert_eq!(dir.list_diag("freeze-", ".csv"), vec![legacy_csv]);
    }

    // 先解除重解析点/符号链接本身再由 TempDiagDir 清理临时目录，避免递归穿透。
    #[cfg(windows)]
    let _ = fs::remove_dir(&freeze_dir);
    #[cfg(unix)]
    let _ = fs::remove_file(&freeze_dir);
}

#[test]
fn auto_freeze_quota_fails_closed_on_incomplete_scan_and_counts_metadata_failure_conservatively() {
    let dir = TempDiagDir::new("auto_freeze_incomplete_scan");
    let missing_dir = dir.freeze_dir();
    let limits = AutoFreezeLimits {
        disk_budget_bytes: 64 * 1024,
        disk_max_files: 4,
        ..AutoFreezeLimits::default()
    };

    // 1. 不存在/不可读目录：必须 fail-closed（不得当作 0 占用盲目放行）。
    assert!(matches!(
        enforce_freeze_disk_budget(&missing_dir, FreezeSeverity::PriorityFreeze, 500, limits),
        FreezeBudgetOutcome::RejectedUnsafeOrIncomplete(_)
    ));

    // 2. read_dir 枚举中途返回 Err：必须 fail-closed 且绝不执行任何盲目淘汰！
    let mut evicted_on_err = Vec::new();
    let incomplete_entries = vec![
        scanned_file_entry("freeze-1000-s0001-a.toml", 300),
        scanned_file_entry("freeze-1000-s0001-a.csv", 700),
        Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "simulated mid-scan directory entry error",
        )),
    ];
    let tight_for_evict = AutoFreezeLimits {
        disk_budget_bytes: 1_200,
        disk_max_files: 2,
        ..AutoFreezeLimits::default()
    };
    let report_incomplete = enforce_freeze_disk_budget_from_entries(
        incomplete_entries,
        FreezeSeverity::PriorityFreeze,
        500,
        tight_for_evict,
        |path| {
            evicted_on_err.push(path.to_path_buf());
            Ok(())
        },
    );
    assert!(matches!(
        report_incomplete.outcome,
        FreezeBudgetOutcome::RejectedUnsafeOrIncomplete(_)
    ));
    assert!(
        evicted_on_err.is_empty(),
        "incomplete directory scan must fail closed without running blind eviction: {evicted_on_err:?}"
    );

    // 3. 单文件 metadata() 失败：必须保守计为至少 1 个受管文件（不得按 0 丢弃导致超配额放行）。
    let entries_meta_fail = vec![
        scanned_file_entry("freeze-1000-s0001-p.toml", 300),
        scanned_meta_err_entry("freeze-1000-s0001-p.csv", "simulated metadata() failure"),
        scanned_file_entry("freeze-2000-s0002-p.toml", 300),
    ];
    // disk_max_files = 4，共 3 个 -p 文件（含 1 个 metadata 失败文件）-> 3 + 2 = 5 > 4，AutoPreserve 不可淘汰 -p -> 必须拒绝且零淘汰！
    let mut evicted_meta_fail = Vec::new();
    let report_meta_fail = enforce_freeze_disk_budget_from_entries(
        entries_meta_fail,
        FreezeSeverity::AutoPreserve,
        500,
        limits,
        |path| {
            evicted_meta_fail.push(path.to_path_buf());
            Ok(())
        },
    );
    assert_eq!(report_meta_fail.outcome, FreezeBudgetOutcome::QuotaExceeded);
    assert!(evicted_meta_fail.is_empty());

    // 已知字节总和（600B）同样不得因某文件 metadata() 失败而被清零：600 + 500 > 1000 -> 必须拒绝！
    let entries_meta_fail_bytes = vec![
        scanned_file_entry("freeze-1000-s0001-p.toml", 300),
        scanned_meta_err_entry("freeze-1000-s0001-p.csv", "simulated metadata() failure"),
        scanned_file_entry("freeze-2000-s0002-p.toml", 300),
    ];
    let report_meta_fail_bytes = enforce_freeze_disk_budget_from_entries(
        entries_meta_fail_bytes,
        FreezeSeverity::AutoPreserve,
        500,
        AutoFreezeLimits {
            disk_budget_bytes: 1_000,
            disk_max_files: 8,
            ..AutoFreezeLimits::default()
        },
        |_| Ok(()),
    );
    assert_eq!(
        report_meta_fail_bytes.outcome,
        FreezeBudgetOutcome::QuotaExceeded
    );

    // 4. metadata() 失败的可淘汰文件若同时 remove_file 失败：文件计数不虚扣且只尝试一次（无死循环）。
    let entries_unstat_undeletable = vec![
        scanned_meta_err_entry("freeze-1000-s0001-a.toml", "stat denied"),
        scanned_file_entry("freeze-2000-s0002-p.toml", 300),
        scanned_file_entry("freeze-2000-s0002-p.csv", 400),
    ];
    let mut attempted_undeletable = Vec::new();
    let report_undeletable = enforce_freeze_disk_budget_from_entries(
        entries_unstat_undeletable,
        FreezeSeverity::AutoPreserve,
        500,
        limits,
        |path| {
            attempted_undeletable.push(path.to_path_buf());
            Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "remove denied",
            ))
        },
    );
    assert_eq!(
        report_undeletable.outcome,
        FreezeBudgetOutcome::QuotaExceeded
    );
    assert_eq!(
        attempted_undeletable,
        vec![PathBuf::from("freeze-1000-s0001-a.toml")]
    );
}

#[test]
fn auto_freeze_quota_fails_closed_when_read_dir_fails_after_valid_dir_precheck() {
    let dir = TempDiagDir::new("auto_freeze_readdir_open_err");
    let freeze_dir = dir.freeze_dir();
    fs::create_dir_all(&freeze_dir).unwrap();
    let existing_toml = freeze_dir.join("freeze-1000-s0001-a.toml");
    let existing_csv = freeze_dir.join("freeze-1000-s0001-a.csv");
    fs::write(&existing_toml, vec![b't'; 300]).unwrap();
    fs::write(&existing_csv, vec![b'c'; 700]).unwrap();

    // 确认目录预检真实通过（合法非符号链接目录），进而命中 read_dir 打开失败分支。
    assert!(validate_existing_auto_freeze_dir(&freeze_dir).is_ok());

    let tight = AutoFreezeLimits {
        disk_budget_bytes: 1_200,
        disk_max_files: 2,
        ..AutoFreezeLimits::default()
    };
    let mut opened_path = None;
    let mut evicted = Vec::new();
    let report = enforce_freeze_disk_budget_with_reader(
        &freeze_dir,
        FreezeSeverity::PriorityFreeze,
        500,
        tight,
        |path| {
            opened_path = Some(path.to_path_buf());
            Err::<std::iter::Empty<std::io::Result<ScannedFreezeEntry>>, _>(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "simulated read_dir open failure",
            ))
        },
        |path| {
            evicted.push(path.to_path_buf());
            Ok(())
        },
    );

    assert_eq!(opened_path.as_deref(), Some(freeze_dir.as_path()));
    assert!(
        matches!(
            &report.outcome,
            FreezeBudgetOutcome::RejectedUnsafeOrIncomplete(msg)
                if msg.contains("read_dir failed")
        ),
        "expected read_dir open-failure rejection, got {:?}",
        report.outcome
    );
    assert!(evicted.is_empty());
    let (rem_files, rem_bytes, _) = freeze_dir_inventory(&freeze_dir);
    assert_eq!(rem_files, 2);
    assert_eq!(rem_bytes, 1_000);
    assert!(existing_toml.exists());
    assert!(existing_csv.exists());
}
