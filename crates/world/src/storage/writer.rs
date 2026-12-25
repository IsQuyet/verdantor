use std::{
    collections::{HashMap, HashSet, VecDeque},
    fs, io,
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex, RwLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use redb::{Database, ReadableTable};
use voxel::{ChunkCoord, ChunkData};

use super::{
    codec::{decode_chunk_record, encode_chunk_key, encode_chunk_record},
    meta::{
        META_FILE, META_TMP_FILE, WorldMeta, replace_file, write_atomic_bytes,
        write_synced_temp_file,
    },
    redb_io::{
        CHUNK_DIFFS_TABLE, DiskState, META_RECORD_KEY, META_TABLE, PLAYER_STATE_KEY,
        PLAYER_STATE_TABLE, close_db, compact_db, ensure_db_ready, is_redb_io_latch, lock_poisoned,
        redb_err_to_io,
    },
};

const COALESCE_WINDOW: Duration = Duration::from_millis(250);
pub(super) const BATCH_FLUSH_CHUNKS: usize = 64;
const AUTO_COMPACT_MIN_BYTES: u64 = 2 * 1024 * 1024;

#[derive(Clone)]
pub(super) struct PendingBatch {
    pub(super) seq: u64,
    pub(super) owner_tx: Option<u64>,
    pub(super) chunks: Vec<(ChunkCoord, Arc<ChunkData>)>,
}

pub(super) struct ActiveEditTx {
    pub(super) id: u64,
    pub(super) thread: thread::ThreadId,
    pub(super) staged_meta: Option<(WorldMeta, Vec<u8>)>,
    pub(super) staged_player: Option<Vec<u8>>,
}

#[derive(Clone)]
pub(super) struct StagedMeta {
    pub(super) seq: u64,
    pub(super) meta: WorldMeta,
    pub(super) encoded: Vec<u8>,
}

#[derive(Clone)]
pub(super) struct StagedPlayer {
    pub(super) seq: u64,
    pub(super) encoded: Vec<u8>,
}

pub(super) type StoredIoError = (io::ErrorKind, String);
pub(super) type SnapshotOutcome = (u64, Result<(), StoredIoError>);

#[derive(Clone)]
pub(super) enum PendingError {
    /// 后台重试可自愈的瞬时 I/O 错误（待写脏块与配对玩家状态仍完整保留在队列中）。
    TransientIo(StoredIoError),
    /// 单批纯地形坏块隔离拒绝等非瞬时错误；若后续显式快照试图推进玩家状态则升级为永久锁存。
    Unreconciled(StoredIoError),
}

impl PendingError {
    pub(super) fn into_parts(self) -> StoredIoError {
        match self {
            Self::TransientIo(err) | Self::Unreconciled(err) => err,
        }
    }

    pub(super) fn into_io(self) -> io::Error {
        let (kind, msg) = self.into_parts();
        io::Error::new(kind, msg)
    }
}

pub(super) fn record_error(slot: &mut Option<PendingError>, next: PendingError) {
    match (&*slot, &next) {
        (Some(PendingError::Unreconciled(_)), PendingError::TransientIo(_)) => {}
        _ => *slot = Some(next),
    }
}

pub(super) fn check_poisoned(state: &SharedState) -> io::Result<()> {
    if let Some((kind, msg)) = state.poisoned_error.as_ref() {
        return Err(io::Error::new(*kind, msg.clone()));
    }
    Ok(())
}

pub(super) fn recompute_published_seq(state: &mut SharedState) {
    let mut pub_seq = state.flushed_seq;
    let mut blocked = false;
    for batch in &state.pending {
        if batch.owner_tx.is_some() {
            blocked = true;
            break;
        }
        pub_seq = pub_seq.max(batch.seq);
    }
    if !blocked {
        pub_seq = pub_seq.max(state.next_seq);
    }
    state.published_seq = pub_seq;
}

pub(super) fn poison_session(
    state: &mut SharedState,
    err: StoredIoError,
    flushed_seq_atomic: &AtomicU64,
    poisoned_atomic: &AtomicBool,
) {
    if state.poisoned_error.is_none() {
        state.poisoned_error = Some(err.clone());
    }
    poisoned_atomic.store(true, Ordering::Release);
    state.pending.clear();
    state.staged_meta = None;
    state.staged_player = None;
    advance_flushed_seq(state, flushed_seq_atomic);
    recompute_published_seq(state);
    if let Some(snap) = state.snapshot_req.take() {
        let poison = state.poisoned_error.clone().unwrap_or(err);
        state.snapshot_result = Some((snap.id, Err(poison)));
    }
}

pub(super) fn publishable_chunk_count(state: &SharedState) -> usize {
    state
        .pending
        .iter()
        .take_while(|b| b.owner_tx.is_none() && b.seq <= state.published_seq)
        .map(|b| b.chunks.len())
        .sum()
}

pub(super) fn has_publishable_pending(state: &SharedState) -> bool {
    state
        .pending
        .front()
        .is_some_and(|b| b.owner_tx.is_none() && b.seq <= state.published_seq)
}

pub(super) fn advance_flushed_seq(state: &mut SharedState, flushed_seq_atomic: &AtomicU64) {
    let resolved = match state.pending.front() {
        Some(front) => front.seq.saturating_sub(1),
        None => state.next_seq,
    };
    if resolved > state.flushed_seq {
        state.flushed_seq = resolved;
        flushed_seq_atomic.store(state.flushed_seq, Ordering::Release);
    }
}

fn compact_ready(state: &SharedState) -> bool {
    state.compact_requested
        && state.poisoned_error.is_none()
        && state.snapshot_req.is_none()
        && state.flushed_seq >= state.compact_target_seq
        && state
            .pending
            .front()
            .is_none_or(|b| b.seq > state.compact_target_seq)
}

pub(super) struct SnapshotRequest {
    pub(super) id: u64,
    pub(super) cutoff_seq: u64,
    pub(super) meta: WorldMeta,
    pub(super) encoded_meta: Vec<u8>,
    pub(super) meta_seq: u64,
    pub(super) encoded_player: Option<Vec<u8>>,
    pub(super) player_seq: Option<u64>,
}

#[derive(Default)]
pub(super) struct SharedState {
    pub(super) pending: VecDeque<PendingBatch>,
    pub(super) staged_meta: Option<StagedMeta>,
    pub(super) staged_player: Option<StagedPlayer>,
    pub(super) next_staged_seq: u64,
    pub(super) next_edit_tx_id: u64,
    pub(super) active_edit_txs: Vec<ActiveEditTx>,
    pub(super) published_seq: u64,
    pub(super) snapshot_req: Option<SnapshotRequest>,
    pub(super) next_snapshot_id: u64,
    pub(super) snapshot_result: Option<SnapshotOutcome>,
    pub(super) next_seq: u64,
    pub(super) flushed_seq: u64,
    pub(super) flush_requested_seq: u64,
    pub(super) compact_requested: bool,
    pub(super) compact_target_seq: u64,
    pub(super) compact_gen: u64,
    pub(super) shutdown: bool,
    pub(super) discard_pending: bool,
    pub(super) writer_exited: bool,
    pub(super) last_error: Option<PendingError>,
    /// 后台异步坏块拒批/回滚后已被移出 `pending` 但尚未真正落盘的区块坐标（`flush` 消费 `last_error` 后仍保留，直至后续健康批次实际提交该块）。
    pub(super) unreconciled_coords: HashSet<ChunkCoord>,
    /// 不可恢复的 ACID 批次/编码故障永久锁存：读取不清除，直至会话显式放弃或重开。
    pub(super) poisoned_error: Option<StoredIoError>,
    #[cfg(test)]
    pub(super) test_pause_writer: bool,
    #[cfg(test)]
    pub(super) test_writer_parked: bool,
    #[cfg(test)]
    pub(super) test_pause_after_next_flush: bool,
    #[cfg(test)]
    pub(super) test_unpause_on_snapshot: bool,
    #[cfg(test)]
    pub(super) test_pause_before_commit: bool,
    #[cfg(test)]
    pub(super) test_in_commit_pause: bool,
    #[cfg(test)]
    pub(super) test_eval_requested: bool,
    #[cfg(test)]
    pub(super) test_writer_eval_count: u64,
}

fn finish_discard_exit(
    db: &Arc<RwLock<Option<Database>>>,
    closed: &AtomicBool,
    shared: &Arc<Mutex<SharedState>>,
    cvar: &Arc<Condvar>,
    in_flight_snapshot_id: Option<u64>,
) {
    let close_res = close_db(db, closed);
    if let Ok(mut state) = shared.lock() {
        if let Some(id) = in_flight_snapshot_id {
            state.snapshot_result = Some((
                id,
                Err((
                    io::ErrorKind::BrokenPipe,
                    "storage writer thread discarded pending writes".to_owned(),
                )),
            ));
        }
        if let Some(snap) = state.snapshot_req.take() {
            state.snapshot_result = Some((
                snap.id,
                Err((
                    io::ErrorKind::BrokenPipe,
                    "storage writer thread discarded pending writes".to_owned(),
                )),
            ));
        }
        if let Err(err) = close_res {
            record_error(
                &mut state.last_error,
                PendingError::Unreconciled((err.kind(), err.to_string())),
            );
        }
        state.writer_exited = true;
        cvar.notify_all();
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "后台写者线程协调批处理落盘、玩家与元数据单事务提交、PreviousIo 重开恢复与优雅关闭信号"
)]
pub(super) fn writer_loop(
    dir: PathBuf,
    db_path: PathBuf,
    expected_identity: (u64, [u8; 16]),
    meta_store: Arc<Mutex<WorldMeta>>,
    db: Arc<RwLock<Option<Database>>>,
    needs_reopen: Arc<AtomicBool>,
    closed: Arc<AtomicBool>,
    shared: Arc<Mutex<SharedState>>,
    cvar: Arc<Condvar>,
    disk: Arc<RwLock<DiskState>>,
    flushed_seq_atomic: Arc<AtomicU64>,
    faulted_seq_atomic: Arc<AtomicU64>,
    poisoned_atomic: Arc<AtomicBool>,
) {
    let mut encoded_scratch: Vec<(ChunkCoord, [u8; 24], Vec<u8>)> = Vec::new();

    loop {
        let (batches, batch_max_seq, snapshot, staged_meta, staged_player, do_shutdown) = {
            let Ok(mut state) = shared.lock() else {
                return;
            };

            #[cfg(test)]
            while state.test_pause_writer && !state.discard_pending {
                state.test_writer_parked = true;
                cvar.notify_all();
                let Ok(next) = cvar.wait(state) else {
                    return;
                };
                state = next;
            }
            #[cfg(test)]
            {
                state.test_writer_parked = false;
            }

            while !has_publishable_pending(&state)
                && state.snapshot_req.is_none()
                && !(state.shutdown
                    && (state.active_edit_txs.is_empty() || state.poisoned_error.is_some()))
                && !compact_ready(&state)
                && !state.discard_pending
                && {
                    #[cfg(test)]
                    {
                        !state.test_eval_requested
                    }
                    #[cfg(not(test))]
                    {
                        true
                    }
                }
            {
                let Ok(next) = cvar.wait(state) else {
                    return;
                };
                state = next;
                #[cfg(test)]
                while state.test_pause_writer && !state.discard_pending {
                    state.test_writer_parked = true;
                    cvar.notify_all();
                    let Ok(n) = cvar.wait(state) else {
                        return;
                    };
                    state = n;
                }
                #[cfg(test)]
                {
                    state.test_writer_parked = false;
                }
            }

            if state.discard_pending {
                drop(state);
                finish_discard_exit(&db, &closed, &shared, &cvar, None);
                return;
            }

            if let Some(poison) = state.poisoned_error.clone() {
                if let Some(snap) = state.snapshot_req.take() {
                    state.snapshot_result = Some((snap.id, Err(poison.clone())));
                }
                if state.compact_requested {
                    state.compact_requested = false;
                    state.compact_gen += 1;
                }
                state.pending.clear();
                state.staged_meta = None;
                state.staged_player = None;
                advance_flushed_seq(&mut state, &flushed_seq_atomic);
                recompute_published_seq(&mut state);
                if state.shutdown {
                    drop(state);
                    let close_res = close_db(&db, &closed);
                    if let Ok(mut state) = shared.lock() {
                        if let Err(err) = close_res {
                            record_error(
                                &mut state.last_error,
                                PendingError::Unreconciled((err.kind(), err.to_string())),
                            );
                        }
                        state.writer_exited = true;
                        cvar.notify_all();
                    }
                    return;
                }
                cvar.notify_all();
                let Ok(next) = cvar.wait(state) else {
                    return;
                };
                drop(next);
                continue;
            }

            if state.snapshot_req.is_some()
                && matches!(state.last_error, Some(PendingError::Unreconciled(_)))
            {
                let snap = state.snapshot_req.take().expect("checked snapshot_req");
                let err = state.last_error.take().expect("checked unreconciled error");
                let parts = err.into_parts();
                poison_session(
                    &mut state,
                    parts.clone(),
                    &flushed_seq_atomic,
                    &poisoned_atomic,
                );
                state.snapshot_result = Some((snap.id, Err(parts)));
                cvar.notify_all();
                continue;
            }

            let pending_chunks = publishable_chunk_count(&state);
            if pending_chunks > 0
                && state.snapshot_req.is_none()
                && !state.shutdown
                && !state.compact_requested
                && !state.discard_pending
                && state.flush_requested_seq <= state.flushed_seq
                && pending_chunks < BATCH_FLUSH_CHUNKS
            {
                let deadline = Instant::now() + COALESCE_WINDOW;
                while state.snapshot_req.is_none()
                    && !state.shutdown
                    && !state.compact_requested
                    && !state.discard_pending
                    && state.poisoned_error.is_none()
                    && state.flush_requested_seq <= state.flushed_seq
                    && publishable_chunk_count(&state) < BATCH_FLUSH_CHUNKS
                {
                    let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                        break;
                    };
                    let Ok((next, timeout)) = cvar.wait_timeout(state, rem) else {
                        return;
                    };
                    state = next;
                    if timeout.timed_out() {
                        break;
                    }
                }
            }

            if state.discard_pending {
                drop(state);
                finish_discard_exit(&db, &closed, &shared, &cvar, None);
                return;
            }

            if state.poisoned_error.is_some() {
                continue;
            }

            if state.snapshot_req.is_some()
                && matches!(state.last_error, Some(PendingError::Unreconciled(_)))
            {
                let snap = state.snapshot_req.take().expect("checked snapshot_req");
                let err = state.last_error.take().expect("checked unreconciled error");
                let parts = err.into_parts();
                poison_session(
                    &mut state,
                    parts.clone(),
                    &flushed_seq_atomic,
                    &poisoned_atomic,
                );
                state.snapshot_result = Some((snap.id, Err(parts)));
                cvar.notify_all();
                continue;
            }

            let snapshot = state.snapshot_req.take();
            let batches: Vec<PendingBatch> = if let Some(snap) = snapshot.as_ref() {
                let effective_cutoff = snap.cutoff_seq.min(state.published_seq);
                state
                    .pending
                    .iter()
                    .take_while(|b| b.owner_tx.is_none() && b.seq <= effective_cutoff)
                    .cloned()
                    .collect()
            } else {
                state
                    .pending
                    .iter()
                    .take_while(|b| b.owner_tx.is_none() && b.seq <= state.published_seq)
                    .cloned()
                    .collect()
            };
            let max_seq = batches.last().map_or(state.flushed_seq, |b| b.seq);
            let staged_meta = state.staged_meta.clone();
            let staged_player = state.staged_player.clone();
            #[cfg(test)]
            if state.test_eval_requested {
                state.test_eval_requested = false;
                state.test_writer_eval_count += 1;
                cvar.notify_all();
            }

            (
                batches,
                max_seq,
                snapshot,
                staged_meta,
                staged_player,
                state.shutdown,
            )
        };

        if !batches.is_empty() || snapshot.is_some() {
            let sidecar_tmp = if let Some(snap) = snapshot.as_ref() {
                match write_synced_temp_file(&dir, META_TMP_FILE, &snap.encoded_meta) {
                    Ok(tmp_path) => Some(tmp_path),
                    Err(err) => {
                        let wrapped_msg = format!("world.meta sidecar write failed: {err}");
                        if let Ok(mut state) = shared.lock() {
                            if state.discard_pending {
                                drop(state);
                                finish_discard_exit(&db, &closed, &shared, &cvar, Some(snap.id));
                                return;
                            }
                            state.snapshot_result = Some((snap.id, Err((err.kind(), wrapped_msg))));
                            #[cfg(test)]
                            if state.test_pause_after_next_flush {
                                state.test_pause_after_next_flush = false;
                                state.test_pause_writer = true;
                            }
                            cvar.notify_all();
                            let skip_backoff = {
                                #[cfg(test)]
                                {
                                    state.test_pause_writer
                                }
                                #[cfg(not(test))]
                                {
                                    false
                                }
                            };
                            if !skip_backoff
                                && !state.shutdown
                                && has_publishable_pending(&state)
                                && state.snapshot_req.is_none()
                            {
                                let _ = cvar.wait_timeout(state, Duration::from_millis(50));
                            }
                        }
                        continue;
                    }
                }
            } else {
                None
            };

            let (committed_meta_seq, committed_player_seq) = if let Some(snap) = snapshot.as_ref() {
                (Some(snap.meta_seq), snap.player_seq)
            } else {
                (
                    staged_meta.as_ref().map(|sm| sm.seq),
                    staged_player.as_ref().map(|sp| sp.seq),
                )
            };

            let write_res = flush_batch(
                &db_path,
                expected_identity,
                &db,
                &needs_reopen,
                &closed,
                &disk,
                &faulted_seq_atomic,
                &shared,
                #[cfg(test)]
                &cvar,
                &batches,
                snapshot.as_ref(),
                staged_meta.as_ref(),
                staged_player.as_ref(),
                &mut encoded_scratch,
            );
            encoded_scratch.clear();
            encoded_scratch.shrink_to(0);

            match write_res {
                Ok(outcome) => {
                    if outcome.atomic_aborted {
                        if let Some(tmp) = sidecar_tmp {
                            let _ = fs::remove_file(tmp);
                        }
                        if let Ok(mut state) = shared.lock() {
                            if state.discard_pending {
                                drop(state);
                                finish_discard_exit(
                                    &db,
                                    &closed,
                                    &shared,
                                    &cvar,
                                    snapshot.as_ref().map(|s| s.id),
                                );
                                return;
                            }
                            if let Some(poison) = state.poisoned_error.clone() {
                                if let Some(snap) = snapshot {
                                    state.snapshot_result = Some((snap.id, Err(poison)));
                                }
                            } else {
                                let reason = outcome
                                    .rejected_reason
                                    .unwrap_or_else(|| "faulted chunk in atomic batch".to_owned());
                                if outcome.paired_atomic_abort {
                                    poison_session(
                                        &mut state,
                                        (io::ErrorKind::InvalidData, reason.clone()),
                                        &flushed_seq_atomic,
                                        &poisoned_atomic,
                                    );
                                    if let Some(snap) = snapshot {
                                        state.snapshot_result = Some((
                                            snap.id,
                                            Err((io::ErrorKind::InvalidData, reason)),
                                        ));
                                    }
                                } else {
                                    let prev_flushed = state.flushed_seq;
                                    while state
                                        .pending
                                        .front()
                                        .is_some_and(|b| b.seq <= batch_max_seq)
                                    {
                                        state.pending.pop_front();
                                    }
                                    for coord in outcome.dropped_coords {
                                        state.unreconciled_coords.insert(coord);
                                    }
                                    if let Some(mseq) = committed_meta_seq
                                        && state
                                            .staged_meta
                                            .as_ref()
                                            .is_some_and(|sm| sm.seq <= mseq)
                                    {
                                        state.staged_meta = None;
                                    }
                                    if let Some(pseq) = committed_player_seq
                                        && state
                                            .staged_player
                                            .as_ref()
                                            .is_some_and(|sp| sp.seq <= pseq)
                                    {
                                        state.staged_player = None;
                                    }
                                    advance_flushed_seq(&mut state, &flushed_seq_atomic);
                                    recompute_published_seq(&mut state);
                                    if let Some(snap) = snapshot {
                                        state.snapshot_result = Some((
                                            snap.id,
                                            Err((io::ErrorKind::InvalidData, reason.clone())),
                                        ));
                                        if state.flush_requested_seq > prev_flushed {
                                            record_error(
                                                &mut state.last_error,
                                                PendingError::Unreconciled((
                                                    io::ErrorKind::InvalidData,
                                                    reason,
                                                )),
                                            );
                                        }
                                    } else {
                                        record_error(
                                            &mut state.last_error,
                                            PendingError::Unreconciled((
                                                io::ErrorKind::InvalidData,
                                                reason,
                                            )),
                                        );
                                    }
                                }
                            }
                            #[cfg(test)]
                            if state.test_pause_after_next_flush {
                                state.test_pause_after_next_flush = false;
                                state.test_pause_writer = true;
                            }
                            cvar.notify_all();
                        }
                    } else {
                        let mut snapshot_sidecar_res: Result<(), StoredIoError> = Ok(());
                        if let Some(snap) = snapshot.as_ref() {
                            if let Ok(mut guard) = meta_store.lock() {
                                *guard = snap.meta.clone();
                            }
                            if let Some(tmp) = sidecar_tmp
                                && let Err(err) = replace_file(&tmp, &dir.join(META_FILE))
                            {
                                snapshot_sidecar_res = Err((
                                    err.kind(),
                                    format!("world.meta sidecar replace failed: {err}"),
                                ));
                            }
                        } else if outcome.meta_committed
                            && let Some(sm) = staged_meta.as_ref()
                        {
                            if let Ok(mut guard) = meta_store.lock() {
                                *guard = sm.meta.clone();
                            }
                            let _ = write_atomic_bytes(&dir, META_TMP_FILE, META_FILE, &sm.encoded);
                        }

                        if let Ok(mut state) = shared.lock() {
                            if state.discard_pending {
                                drop(state);
                                finish_discard_exit(
                                    &db,
                                    &closed,
                                    &shared,
                                    &cvar,
                                    snapshot.as_ref().map(|s| s.id),
                                );
                                return;
                            }
                            while state
                                .pending
                                .front()
                                .is_some_and(|b| b.seq <= batch_max_seq)
                            {
                                state.pending.pop_front();
                            }
                            for coord in &outcome.committed_coords {
                                state.unreconciled_coords.remove(coord);
                            }
                            for coord in outcome.dropped_coords {
                                state.unreconciled_coords.insert(coord);
                            }
                            if outcome.meta_committed
                                && let Some(mseq) = committed_meta_seq
                                && state.staged_meta.as_ref().is_some_and(|sm| sm.seq <= mseq)
                            {
                                state.staged_meta = None;
                            }
                            if outcome.player_committed
                                && let Some(pseq) = committed_player_seq
                                && state
                                    .staged_player
                                    .as_ref()
                                    .is_some_and(|sp| sp.seq <= pseq)
                            {
                                state.staged_player = None;
                            }
                            advance_flushed_seq(&mut state, &flushed_seq_atomic);
                            recompute_published_seq(&mut state);
                            if let Some(reason) = outcome.rejected_reason {
                                record_error(
                                    &mut state.last_error,
                                    PendingError::Unreconciled((
                                        io::ErrorKind::InvalidData,
                                        reason,
                                    )),
                                );
                            } else if matches!(state.last_error, Some(PendingError::TransientIo(_)))
                            {
                                state.last_error = None;
                            }
                            if let Some(snap) = snapshot {
                                state.snapshot_result = Some((snap.id, snapshot_sidecar_res));
                            }
                            #[cfg(test)]
                            if state.test_pause_after_next_flush {
                                state.test_pause_after_next_flush = false;
                                state.test_pause_writer = true;
                            }
                            cvar.notify_all();
                        }
                    }
                }
                Err(err) => {
                    if let Some(tmp) = sidecar_tmp {
                        let _ = fs::remove_file(tmp);
                    }
                    if let Ok(mut state) = shared.lock() {
                        if state.discard_pending {
                            drop(state);
                            finish_discard_exit(
                                &db,
                                &closed,
                                &shared,
                                &cvar,
                                snapshot.as_ref().map(|s| s.id),
                            );
                            return;
                        }
                        let prev_flushed = state.flushed_seq;
                        if let Some(snap) = snapshot {
                            state.snapshot_result =
                                Some((snap.id, Err((err.kind(), err.to_string()))));
                            if state.flush_requested_seq > prev_flushed {
                                record_error(
                                    &mut state.last_error,
                                    PendingError::TransientIo((err.kind(), err.to_string())),
                                );
                            }
                        } else {
                            record_error(
                                &mut state.last_error,
                                PendingError::TransientIo((err.kind(), err.to_string())),
                            );
                        }
                        if state.shutdown {
                            if let Some(pending_snap) = state.snapshot_req.take() {
                                state.snapshot_result =
                                    Some((pending_snap.id, Err((err.kind(), err.to_string()))));
                            }
                            if state.last_error.is_none() {
                                record_error(
                                    &mut state.last_error,
                                    PendingError::TransientIo((err.kind(), err.to_string())),
                                );
                            }
                            drop(state);
                            let _ = close_db(&db, &closed);
                            if let Ok(mut state) = shared.lock() {
                                state.writer_exited = true;
                                cvar.notify_all();
                            }
                            return;
                        }
                        #[cfg(test)]
                        if state.test_pause_after_next_flush {
                            state.test_pause_after_next_flush = false;
                            state.test_pause_writer = true;
                        }
                        cvar.notify_all();
                        let skip_backoff = {
                            #[cfg(test)]
                            {
                                state.test_pause_writer
                            }
                            #[cfg(not(test))]
                            {
                                false
                            }
                        };
                        if !skip_backoff
                            && has_publishable_pending(&state)
                            && state.snapshot_req.is_none()
                        {
                            let _ = cvar.wait_timeout(state, Duration::from_millis(50));
                        }
                    }
                    continue;
                }
            }
        }

        if shared.lock().is_ok_and(|s| s.discard_pending) {
            finish_discard_exit(&db, &closed, &shared, &cvar, None);
            return;
        }

        if shared.lock().is_ok_and(|s| compact_ready(&s)) {
            let compact_res = compact_db(
                &db_path,
                expected_identity,
                &db,
                &needs_reopen,
                &closed,
                &disk,
            );
            if let Ok(mut state) = shared.lock() {
                if state.flushed_seq >= state.compact_target_seq
                    && state
                        .pending
                        .front()
                        .is_none_or(|b| b.seq > state.compact_target_seq)
                {
                    state.compact_requested = false;
                    state.compact_gen += 1;
                }
                if let Err(err) = compact_res {
                    record_error(
                        &mut state.last_error,
                        PendingError::Unreconciled((err.kind(), err.to_string())),
                    );
                }
                cvar.notify_all();
            }
        }

        if do_shutdown {
            let can_exit = shared.lock().is_ok_and(|state| {
                state.poisoned_error.is_some()
                    || (state.pending.is_empty()
                        && state.snapshot_req.is_none()
                        && state.active_edit_txs.is_empty())
            });
            if can_exit {
                let is_poisoned = shared
                    .lock()
                    .is_ok_and(|state| state.poisoned_error.is_some());
                let need_auto_compact = !is_poisoned
                    && disk
                        .read()
                        .map(|d| d.db_bytes > AUTO_COMPACT_MIN_BYTES)
                        .unwrap_or(false);
                if need_auto_compact
                    && let Err(err) = compact_db(
                        &db_path,
                        expected_identity,
                        &db,
                        &needs_reopen,
                        &closed,
                        &disk,
                    )
                    && let Ok(mut state) = shared.lock()
                {
                    record_error(
                        &mut state.last_error,
                        PendingError::Unreconciled((err.kind(), err.to_string())),
                    );
                }
                if shared.lock().is_ok_and(|state| {
                    state.poisoned_error.is_some()
                        || (state.pending.is_empty()
                            && state.snapshot_req.is_none()
                            && state.active_edit_txs.is_empty())
                }) {
                    let close_res = close_db(&db, &closed);
                    if let Ok(mut state) = shared.lock() {
                        if let Err(err) = close_res {
                            record_error(
                                &mut state.last_error,
                                PendingError::Unreconciled((err.kind(), err.to_string())),
                            );
                        }
                        state.writer_exited = true;
                        cvar.notify_all();
                    }
                    return;
                }
            }
        }
    }
}

struct FlushOutcome {
    rejected_reason: Option<String>,
    atomic_aborted: bool,
    paired_atomic_abort: bool,
    meta_committed: bool,
    player_committed: bool,
    committed_coords: Vec<ChunkCoord>,
    dropped_coords: Vec<ChunkCoord>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "单事务提交需协调重开恢复、脏块索引校验、元数据与玩家状态同批原子写入及指标更新"
)]
fn flush_batch(
    db_path: &Path,
    expected_identity: (u64, [u8; 16]),
    db: &Arc<RwLock<Option<Database>>>,
    needs_reopen: &AtomicBool,
    closed: &AtomicBool,
    disk: &Arc<RwLock<DiskState>>,
    faulted_seq_atomic: &AtomicU64,
    shared: &Arc<Mutex<SharedState>>,
    #[cfg(test)] cvar: &Arc<Condvar>,
    batches: &[PendingBatch],
    snapshot: Option<&SnapshotRequest>,
    staged_meta: Option<&StagedMeta>,
    staged_player: Option<&StagedPlayer>,
    encoded_scratch: &mut Vec<(ChunkCoord, [u8; 24], Vec<u8>)>,
) -> io::Result<FlushOutcome> {
    // 先确保句柄可用并清理重开后的旧验证态，再读取 verified_coords。
    ensure_db_ready(db_path, db, needs_reopen, closed, disk, expected_identity)?;

    let (needs_disk_verify, mut local_faulted) = {
        let disk_guard = disk.read().map_err(|_| lock_poisoned())?;
        let mut needs_verify = HashSet::new();
        for batch in batches {
            for (coord, _) in &batch.chunks {
                if disk_guard.known_coords.contains(coord)
                    && !disk_guard.verified_coords.contains(coord)
                {
                    needs_verify.insert(*coord);
                }
            }
        }
        (needs_verify, disk_guard.faulted_chunks.clone())
    };

    let has_paired_player_or_meta =
        snapshot.is_some() || staged_meta.is_some() || staged_player.is_some();

    let mut verified_or_written = HashSet::new();
    let mut newly_verified = Vec::new();
    let mut newly_faulted: Vec<(ChunkCoord, String)> = Vec::new();
    let mut committed_coords = Vec::new();
    let mut dropped_coords = Vec::new();
    let mut has_faulted_batch = false;
    let mut rejected_reason: Option<String> = None;
    let mut atomic_aborted = false;
    let mut meta_committed = false;
    let mut player_committed = false;

    let txn_res: Result<(), redb::Error> = (|| {
        let db_guard = db.read().map_err(|_| redb::Error::Io(lock_poisoned()))?;
        let db_ref = db_guard.as_ref().ok_or(redb::Error::DatabaseClosed)?;
        let write_txn = db_ref.begin_write()?;

        if !batches.is_empty() {
            let mut table = write_txn.open_table(CHUNK_DIFFS_TABLE)?;
            let mut valid_batches = Vec::with_capacity(batches.len());
            for batch in batches {
                if let Some(reason) = batch
                    .chunks
                    .iter()
                    .find_map(|(coord, _)| local_faulted.get(coord).cloned())
                {
                    has_faulted_batch = true;
                    rejected_reason.get_or_insert(reason);
                    continue;
                }
                let mut batch_failed: Option<String> = None;
                for (coord, _) in &batch.chunks {
                    if !needs_disk_verify.contains(coord) || verified_or_written.contains(coord) {
                        continue;
                    }
                    let key = encode_chunk_key(*coord);
                    match table.get(&key)? {
                        Some(existing) => match decode_chunk_record(*coord, existing.value()) {
                            Ok(_) => {
                                verified_or_written.insert(*coord);
                                newly_verified.push(*coord);
                            }
                            Err(err) => {
                                let reason = err.to_string();
                                local_faulted.insert(*coord, reason.clone());
                                newly_faulted.push((*coord, reason.clone()));
                                batch_failed.get_or_insert(reason);
                            }
                        },
                        None => {
                            let reason = "missing expected chunk_diffs record".to_owned();
                            local_faulted.insert(*coord, reason.clone());
                            newly_faulted.push((*coord, reason.clone()));
                            batch_failed.get_or_insert(reason);
                        }
                    }
                }
                if let Some(reason) = batch_failed {
                    has_faulted_batch = true;
                    rejected_reason.get_or_insert(reason);
                } else {
                    valid_batches.push(batch);
                }
            }

            // 凡携带玩家状态/元数据的原子批次出现任一坏块，或整批无有效项，必须整笔回滚，绝不半写地形或拆裂玩家状态。
            if has_faulted_batch && (has_paired_player_or_meta || valid_batches.is_empty()) {
                drop(table);
                atomic_aborted = true;
                dropped_coords = collect_dropped_coords(batches, &[], true);
                write_txn.abort()?;
                return Ok(());
            }
            if has_faulted_batch {
                dropped_coords = collect_dropped_coords(batches, &valid_batches, false);
            }

            // 写盘前先全量预编码所有待写区块，避免中途状态分裂。
            encoded_scratch.clear();
            let total_chunks: usize = valid_batches.iter().map(|b| b.chunks.len()).sum();
            encoded_scratch.reserve(total_chunks);
            for batch in &valid_batches {
                for (coord, chunk) in &batch.chunks {
                    let key = encode_chunk_key(*coord);
                    let mut payload = Vec::new();
                    encode_chunk_record(&key, chunk, &mut payload);
                    encoded_scratch.push((*coord, key, payload));
                }
            }
            for (coord, key, payload) in &*encoded_scratch {
                table.insert(key, payload.as_slice())?;
                verified_or_written.insert(*coord);
                committed_coords.push(*coord);
            }
        }

        let meta_bytes = match snapshot {
            Some(snap) => Some(snap.encoded_meta.as_slice()),
            None if rejected_reason.is_none() && !committed_coords.is_empty() => {
                staged_meta.map(|sm| sm.encoded.as_slice())
            }
            None => None,
        };
        if let Some(bytes) = meta_bytes {
            let mut meta_table = write_txn.open_table(META_TABLE)?;
            meta_table.insert(META_RECORD_KEY, bytes)?;
            meta_committed = true;
        }

        let player_bytes = match snapshot {
            Some(snap) => snap.encoded_player.as_deref(),
            None if rejected_reason.is_none() && !committed_coords.is_empty() => {
                staged_player.map(|sp| sp.encoded.as_slice())
            }
            None => None,
        };
        if let Some(bytes) = player_bytes {
            let mut player_table = write_txn.open_table(PLAYER_STATE_TABLE)?;
            player_table.insert(PLAYER_STATE_KEY, bytes)?;
            player_committed = true;
        }

        if committed_coords.is_empty() && !meta_committed && !player_committed {
            write_txn.abort()?;
        } else {
            #[cfg(test)]
            {
                let mut state = shared
                    .lock()
                    .map_err(|_| redb::Error::Io(lock_poisoned()))?;
                if state.test_pause_before_commit {
                    state.test_in_commit_pause = true;
                    cvar.notify_all();
                    while state.test_pause_before_commit && !state.discard_pending {
                        state = cvar
                            .wait(state)
                            .map_err(|_| redb::Error::Io(lock_poisoned()))?;
                    }
                    state.test_in_commit_pause = false;
                }
            }
            let session_aborted = {
                let state = shared
                    .lock()
                    .map_err(|_| redb::Error::Io(lock_poisoned()))?;
                state.poisoned_error.is_some() || state.discard_pending
            };
            if session_aborted {
                atomic_aborted = true;
                write_txn.abort()?;
                return Ok(());
            }
            write_txn.commit()?;
        }
        Ok(())
    })();

    if !newly_faulted.is_empty() || !newly_verified.is_empty() {
        let has_newly_faulted = !newly_faulted.is_empty();
        let mut disk_guard = disk.write().map_err(|_| lock_poisoned())?;
        for coord in newly_verified {
            disk_guard.verified_coords.insert(coord);
        }
        for (coord, reason) in newly_faulted {
            disk_guard.faulted_chunks.insert(coord, reason);
        }
        if has_newly_faulted {
            faulted_seq_atomic.fetch_add(1, Ordering::Release);
        }
    }

    if let Err(err) = txn_res {
        if is_redb_io_latch(&err) {
            needs_reopen.store(true, Ordering::Release);
        }
        return Err(redb_err_to_io(err));
    }

    if atomic_aborted {
        return Ok(FlushOutcome {
            rejected_reason,
            atomic_aborted: true,
            paired_atomic_abort: has_paired_player_or_meta,
            meta_committed: false,
            player_committed: false,
            committed_coords: Vec::new(),
            dropped_coords,
        });
    }

    let db_bytes = fs::metadata(db_path).map_or(0, |m| m.len());
    let mut disk_guard = disk.write().map_err(|_| lock_poisoned())?;
    for &coord in &committed_coords {
        disk_guard.known_coords.insert(coord);
        disk_guard.verified_coords.insert(coord);
    }
    disk_guard.db_bytes = db_bytes;
    Ok(FlushOutcome {
        rejected_reason,
        atomic_aborted: false,
        paired_atomic_abort: false,
        meta_committed,
        player_committed,
        committed_coords,
        dropped_coords,
    })
}

/// 按 FIFO 顺序计算本轮被坏块拒批后最终未落盘的区块坐标（若后批成功提交同坐标则覆盖前批拒收状态）。
fn collect_dropped_coords(
    batches: &[PendingBatch],
    valid_batches: &[&PendingBatch],
    atomic_aborted: bool,
) -> Vec<ChunkCoord> {
    let valid_seqs: HashSet<u64> = if atomic_aborted {
        HashSet::new()
    } else {
        valid_batches.iter().map(|b| b.seq).collect()
    };
    let mut latest_committed: HashMap<ChunkCoord, bool> = HashMap::new();
    for batch in batches {
        let ok = !atomic_aborted && valid_seqs.contains(&batch.seq);
        for (coord, _) in &batch.chunks {
            latest_committed.insert(*coord, ok);
        }
    }
    latest_committed
        .into_iter()
        .filter_map(|(coord, ok)| (!ok).then_some(coord))
        .collect()
}
