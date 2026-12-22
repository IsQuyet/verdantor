use super::*;

pub(super) fn enforce_freeze_disk_budget(
    dir: &Path,
    incoming_severity: FreezeSeverity,
    needed_bytes: u64,
    limits: AutoFreezeLimits,
) -> FreezeBudgetOutcome {
    enforce_freeze_disk_budget_with(dir, incoming_severity, needed_bytes, limits, |p| {
        fs::remove_file(p)
    })
    .outcome
}

pub(super) fn enforce_freeze_disk_budget_with(
    dir: &Path,
    incoming_severity: FreezeSeverity,
    needed_bytes: u64,
    limits: AutoFreezeLimits,
    remove_file: impl FnMut(&Path) -> std::io::Result<()>,
) -> FreezeBudgetReport {
    enforce_freeze_disk_budget_with_reader(
        dir,
        incoming_severity,
        needed_bytes,
        limits,
        |p| {
            fs::read_dir(p).map(|entries| {
                entries.map(|entry_res| {
                    let entry = entry_res?;
                    let path = entry.path();
                    let file_name = entry.file_name().to_str().unwrap_or_default().to_owned();
                    let metadata = fs::symlink_metadata(&path).map(|meta| ScannedEntryMeta {
                        is_file: meta.is_file() && !is_symlink_or_reparse(&meta),
                        len: meta.len(),
                    });
                    Ok(ScannedFreezeEntry {
                        path,
                        file_name,
                        metadata,
                    })
                })
            })
        },
        remove_file,
    )
}

pub(super) fn enforce_freeze_disk_budget_with_reader<I>(
    dir: &Path,
    incoming_severity: FreezeSeverity,
    needed_bytes: u64,
    limits: AutoFreezeLimits,
    open_dir: impl FnOnce(&Path) -> std::io::Result<I>,
    remove_file: impl FnMut(&Path) -> std::io::Result<()>,
) -> FreezeBudgetReport
where
    I: IntoIterator<Item = std::io::Result<ScannedFreezeEntry>>,
{
    if needed_bytes > limits.disk_budget_bytes || limits.disk_max_files < 2 {
        return FreezeBudgetReport::new(
            FreezeBudgetOutcome::QuotaExceeded,
            #[cfg(test)]
            0,
            #[cfg(test)]
            0,
            #[cfg(test)]
            0,
            #[cfg(test)]
            0,
        );
    }
    if let Err(err) = validate_existing_auto_freeze_dir(dir) {
        return FreezeBudgetReport::new(
            FreezeBudgetOutcome::RejectedUnsafeOrIncomplete(err),
            #[cfg(test)]
            0,
            #[cfg(test)]
            0,
            #[cfg(test)]
            0,
            #[cfg(test)]
            0,
        );
    }
    let scanned = match open_dir(dir) {
        Ok(scanned) => scanned,
        Err(err) => {
            return FreezeBudgetReport::new(
                FreezeBudgetOutcome::RejectedUnsafeOrIncomplete(format!(
                    "read_dir failed on {}: {err}",
                    dir.display()
                )),
                #[cfg(test)]
                0,
                #[cfg(test)]
                0,
                #[cfg(test)]
                0,
                #[cfg(test)]
                0,
            );
        }
    };

    enforce_freeze_disk_budget_from_entries(
        scanned,
        incoming_severity,
        needed_bytes,
        limits,
        remove_file,
    )
}

pub(super) fn enforce_freeze_disk_budget_from_entries(
    entries: impl IntoIterator<Item = std::io::Result<ScannedFreezeEntry>>,
    incoming_severity: FreezeSeverity,
    needed_bytes: u64,
    limits: AutoFreezeLimits,
    mut remove_file: impl FnMut(&Path) -> std::io::Result<()>,
) -> FreezeBudgetReport {
    if needed_bytes > limits.disk_budget_bytes || limits.disk_max_files < 2 {
        return FreezeBudgetReport::new(
            FreezeBudgetOutcome::QuotaExceeded,
            #[cfg(test)]
            0,
            #[cfg(test)]
            0,
            #[cfg(test)]
            0,
            #[cfg(test)]
            0,
        );
    }

    let mut bundles: BTreeMap<String, FreezeBundleEntry> = BTreeMap::new();
    let mut total_bytes = 0_u64;
    let mut total_files = 0_usize;

    for entry_res in entries {
        let entry = match entry_res {
            Ok(entry) => entry,
            Err(err) => {
                return FreezeBudgetReport::new(
                    FreezeBudgetOutcome::RejectedUnsafeOrIncomplete(format!(
                        "read_dir entry error during quota scan: {err}"
                    )),
                    #[cfg(test)]
                    total_bytes,
                    #[cfg(test)]
                    total_files,
                    #[cfg(test)]
                    0,
                    #[cfg(test)]
                    0,
                );
            }
        };
        let Some(stem) = entry
            .file_name
            .strip_suffix(".toml")
            .or_else(|| entry.file_name.strip_suffix(".csv"))
        else {
            continue;
        };
        if !stem.starts_with("freeze-") {
            continue;
        }
        let size = match entry.metadata {
            Ok(meta) => {
                if !meta.is_file {
                    continue;
                }
                meta.len
            }
            Err(_) => {
                // 单文件 metadata() 失败时保守计为至少 1 个受管文件，绝不按 0 丢弃。
                0
            }
        };
        let is_priority = stem.ends_with("-p");
        let slot = bundles
            .entry(stem.to_owned())
            .or_insert_with(|| FreezeBundleEntry {
                is_priority,
                files: Vec::new(),
            });
        slot.files.push((entry.path, size));
        total_bytes = total_bytes.saturating_add(size);
        total_files = total_files.saturating_add(1);
    }

    #[cfg(test)]
    let mut evicted_files = 0_usize;
    #[cfg(test)]
    let mut failed_removals = 0_usize;

    while total_bytes.saturating_add(needed_bytes) > limits.disk_budget_bytes
        || total_files.saturating_add(2) > limits.disk_max_files
    {
        let victim_key = bundles
            .iter()
            .find(|(_, b)| !b.is_priority)
            .map(|(k, _)| k.clone())
            .or_else(|| {
                (incoming_severity == FreezeSeverity::PriorityFreeze)
                    .then(|| bundles.keys().next().cloned())
                    .flatten()
            });
        let Some(key) = victim_key else {
            return FreezeBudgetReport::new(
                FreezeBudgetOutcome::QuotaExceeded,
                #[cfg(test)]
                total_bytes,
                #[cfg(test)]
                total_files,
                #[cfg(test)]
                evicted_files,
                #[cfg(test)]
                failed_removals,
            );
        };
        if let Some(bundle) = bundles.remove(&key) {
            for (path, size) in bundle.files {
                match remove_file(&path) {
                    Ok(()) => {
                        total_bytes = total_bytes.saturating_sub(size);
                        total_files = total_files.saturating_sub(1);
                        #[cfg(test)]
                        {
                            evicted_files += 1;
                        }
                    }
                    Err(err) => {
                        #[cfg(test)]
                        {
                            failed_removals += 1;
                        }
                        eprintln!(
                            "[Verdantor] Auto-freeze quota eviction failed to remove {}: {err}",
                            path.display()
                        );
                    }
                }
            }
        }
    }
    FreezeBudgetReport::new(
        FreezeBudgetOutcome::Admitted,
        #[cfg(test)]
        total_bytes,
        #[cfg(test)]
        total_files,
        #[cfg(test)]
        evicted_files,
        #[cfg(test)]
        failed_removals,
    )
}

pub(super) fn compute_post_covered_ms(event_row: &TraceRow, post_rows: &[TraceRow]) -> f64 {
    let Some(last) = post_rows.last() else {
        return 0.0;
    };
    let span = last.mono_ms - event_row.mono_ms;
    if span.is_finite() && span > 0.0 {
        span
    } else {
        post_rows.iter().map(|r| f64::from(r.frame_ms)).sum()
    }
}

pub(super) fn step_auto_freeze_capture(
    sources: &DiagnosticSources,
    debug_view: DebugViewMode,
    diag: &mut FrameDiagnostics,
    cur_world_epoch: u64,
    latest_row: Option<TraceRow>,
) {
    // 1. 若已有在途冻结尾段收集：优先检查切世界边界，随后追加尾段帧并在达标/触顶时交后台线程落盘。
    if let Some(cap) = diag.active_capture.as_mut() {
        if cur_world_epoch != cap.world_epoch {
            diag.finalize_active_capture(Some("world_switch".to_owned()));
            return;
        }
        let Some(row) = latest_row else {
            return;
        };
        if row.world_epoch != cap.world_epoch {
            diag.finalize_active_capture(Some("world_switch".to_owned()));
            return;
        }
        if cap.post_rows.len() < diag.auto_limits.post_max_rows {
            cap.post_rows.push(row);
        }
        if row.context.is_active_play_or_bench()
            && let Some(sev) = FreezeSeverity::from_frame_ms(row.frame_ms)
        {
            cap.coalesced_stalls += 1;
            cap.max_stall_ms = cap.max_stall_ms.max(row.frame_ms);
            if sev > cap.severity {
                cap.severity = sev;
            }
            if cap.coalesced_events.len() < AUTO_COALESCED_MAX_EVENTS {
                cap.coalesced_events.push(CoalescedStallSummary {
                    frame_seq: row.frame,
                    mono_ms: row.mono_ms,
                    frame_ms: row.frame_ms,
                    severity: sev.as_str().to_owned(),
                });
            }
        }
        let post_covered_ms = compute_post_covered_ms(&cap.event_row, &cap.post_rows);
        let target_ms = diag.auto_limits.post_target_secs * 1000.0;
        let tail_time_met = post_covered_ms + 1e-3 >= target_ms;
        let tail_cap_hit = cap.post_rows.len() >= diag.auto_limits.post_max_rows;
        if tail_time_met || tail_cap_hit {
            if cap.event_row.render_cpu_ms.is_none() && diag.max_render_acked_seq > 0 {
                let wait_start = *cap.ack_wait_started_mono_ms.get_or_insert(row.mono_ms);
                let extra_wait_ms = (row.mono_ms - wait_start).max(0.0);
                cap.ack_wait_frames += 1;
                if cap.ack_wait_frames <= AUTO_RENDER_ACK_WAIT_FRAMES
                    && extra_wait_ms < AUTO_RENDER_ACK_WAIT_MS
                {
                    return;
                }
            }
            let gap = if tail_time_met {
                None
            } else {
                Some("post_buffer_capacity_capped".to_owned())
            };
            diag.finalize_active_capture(gap);
        }
        return;
    }

    // 2. 常态快速路径（零堆分配、零锁、零 I/O）：仅活跃游玩/基准且帧间隔 >= 100 ms 时触发。
    let Some(event_row) = latest_row else {
        return;
    };
    if !event_row.context.is_active_play_or_bench() {
        return;
    }
    let Some(severity) = FreezeSeverity::from_frame_ms(event_row.frame_ms) else {
        return;
    };
    let Some(saves_root) = sources.saves_root.as_deref().map(|r| r.0.clone()) else {
        return;
    };
    if !diag.admit_burst_window(event_row.mono_ms, severity) {
        return;
    }

    let (pre_rows, pre_covered_ms, pre_gap_reason) = diag.snapshot_pre_history_for_event(event_row);
    let suffix = format!("-{}.toml", severity.file_code());
    let freeze_dir = auto_freeze_dir(&saves_root);
    let stamp = allocate_unique_export_stamp(&freeze_dir, "freeze", &suffix);
    let stem = format!("freeze-{}-{}", stamp.tag(), severity.file_code());
    let event_id = format!("freeze-{}", stamp.tag());
    let capture = CaptureSection {
        event_id,
        trigger: severity.as_str().to_owned(),
        severity: severity.as_str().to_owned(),
        event_frame_seq: event_row.frame,
        event_mono_ms: event_row.mono_ms,
        event_frame_ms: event_row.frame_ms,
        event_context: event_row.context.as_str().to_owned(),
        pre_target_secs: diag.auto_limits.pre_target_secs,
        post_target_secs: diag.auto_limits.post_target_secs,
        pre_frames: pre_rows.len(),
        post_frames: 0,
        pre_covered_ms,
        post_covered_ms: 0.0,
        pre_gap_reason,
        post_gap_reason: None,
        render_ack_status: if event_row.render_cpu_ms.is_some() {
            "acked".to_owned()
        } else {
            "pending".to_owned()
        },
        timeline_csv: format!("{stem}.csv"),
        coalesced_stalls: 0,
        max_stall_ms: event_row.frame_ms,
        dropped_burst_captures: diag.total_dropped_captures(),
        expected_pauses: diag.expected_pauses(),
        coalesced_events: Vec::new(),
    };
    let snapshot = build_diagnostic_snapshot(
        sources,
        diag,
        debug_view,
        stamp,
        event_row,
        capture,
        "freeze_recovery_snapshot",
    );

    diag.active_capture = Some(ActiveFreezeCapture {
        stamp,
        severity,
        world_epoch: event_row.world_epoch,
        saves_root,
        pre_rows,
        event_row,
        post_rows: Vec::with_capacity(diag.auto_limits.post_max_rows.min(256)),
        snapshot,
        coalesced_stalls: 0,
        max_stall_ms: event_row.frame_ms,
        coalesced_events: Vec::new(),
        ack_wait_frames: 0,
        ack_wait_started_mono_ms: None,
    });
}

pub(super) fn finalize_auto_freeze_on_exit(
    mut exits: MessageReader<AppExit>,
    mut diag: ResMut<FrameDiagnostics>,
) {
    if diag.exit_finalized || exits.read().next().is_none() {
        return;
    }
    diag.exit_finalized = true;
    diag.finalize_and_shutdown(AUTO_SHUTDOWN_DRAIN_TIMEOUT);
}
