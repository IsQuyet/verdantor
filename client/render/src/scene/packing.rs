//! 场景打包工作从接纳到移交共用同一组周转额度。

use std::{
    collections::{HashMap, VecDeque},
    num::NonZeroUsize,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use compute::{ComputeExecutor, ComputeTask, SubmitRejected, TaskEvent, TaskInput};
use crossbeam_channel::TryRecvError;
use space::ChunkKey;
use voxel::Lookup;
use world_state::{ContextStatus, SourceManifest};

use crate::terrain::{
    PackedTerrainMesh, TerrainError, TerrainLayout, pack_terrain_mesh, packing_reservation,
};
use terrain_display::DownstreamWork;
use terrain_display::{DisplayRecord, NaturalDisplay};
use terrain_display::{DisplayTicket, NaturalView};

use super::SceneError;

#[derive(Debug, Clone, Copy)]
pub(super) struct PackKey {
    pub(super) key: ChunkKey,
    pub(super) ticket: DisplayTicket,
    pub(super) mode: NaturalView,
}

pub(super) struct PackSource {
    pub(super) tag: PackKey,
    pub(super) sources: Arc<SourceManifest>,
    pub(super) speculative: bool,
}

impl PackSource {
    pub(super) fn from_record(record: &DisplayRecord) -> Self {
        Self {
            tag: PackKey {
                key: record.mesh().key(),
                ticket: record.ticket(),
                mode: record.mesh().mode(),
            },
            sources: record.shared_sources(),
            speculative: record.is_speculative(),
        }
    }

    pub(super) fn compatible(&mut self, display: &NaturalDisplay) -> bool {
        let key = self.tag.key;
        let Lookup::Known(record) = display.displayed(key) else {
            return false;
        };
        if record.ticket().value() < self.tag.ticket.value() {
            return false;
        }
        if record.ticket() == self.tag.ticket
            && !std::ptr::eq(record.sources(), self.sources.as_ref())
        {
            // 相同票号的确认回绑只替换来源凭证，网格保持原样。
            self.sources = record.shared_sources();
            self.speculative = record.is_speculative();
        }
        self.tag.mode == display.mode()
            && display.source_status(key, &self.sources, self.speculative)
                == Some(ContextStatus::Compatible)
    }
}

pub(super) struct PackedJob {
    pub(super) source: PackSource,
    pub(super) mesh: PackedTerrainMesh,
}

struct Flight {
    source: PackSource,
    input: usize,
    reserved: usize,
    invalidated: bool,
}

struct PackTask {
    record: DisplayRecord,
    layout: Arc<TerrainLayout>,
    limit: usize,
    stopped: Arc<AtomicBool>,
}

type PackOutput = Option<Result<PackedTerrainMesh, TerrainError>>;

impl ComputeTask for PackTask {
    type Scratch = ();
    type Output = PackOutput;

    fn execute(self, (): &mut ()) -> Self::Output {
        if self.stopped.load(Ordering::Acquire) {
            self.cancel()
        } else {
            Some(pack_terrain_mesh(&self.record, self.layout, self.limit))
        }
    }

    fn cancel(self) -> Self::Output {
        None
    }
}

pub(super) struct PackingQueue {
    executor: ComputeExecutor<PackKey, PackTask>,
    slots: NonZeroUsize,
    output_limit: NonZeroUsize,
    single_limit: NonZeroUsize,
    input_limit: NonZeroUsize,
    stopped: Arc<AtomicBool>,
    flights: HashMap<ChunkKey, Flight>,
    ready: VecDeque<PackedJob>,
    // 已就绪的结果仍占用额度。移入场景的单个等待项由场景显式传入。
    output_bytes: usize,
    input_bytes: usize,
}

impl PackingQueue {
    pub(super) fn new(work: DownstreamWork, output: NonZeroUsize, single: NonZeroUsize) -> Self {
        Self {
            executor: ComputeExecutor::new(work.pool, work.max_in_flight),
            slots: work.max_in_flight,
            output_limit: output,
            single_limit: single,
            input_limit: work.max_input_bytes,
            stopped: Arc::new(AtomicBool::new(false)),
            flights: HashMap::new(),
            ready: VecDeque::new(),
            output_bytes: 0,
            input_bytes: 0,
        }
    }

    pub(super) fn try_submit(
        &mut self,
        record: &DisplayRecord,
        layout: Arc<TerrainLayout>,
        pending_bytes: Option<usize>,
    ) -> Result<bool, SceneError> {
        let key = record.mesh().key();
        let input = record.memory_usage().total_bytes();
        let reserved = packing_reservation(record, &layout, self.single_limit.get());
        if self.stopped.load(Ordering::Acquire)
            || self.flights.len() + self.ready.len() + usize::from(pending_bytes.is_some())
                >= self.slots.get()
            || reserved > self.output_limit.get() - self.output_bytes - pending_bytes.unwrap_or(0)
            || input > self.input_limit.get() - self.input_bytes
        {
            return Ok(false);
        }
        debug_assert!(!self.contains(key));
        let source = PackSource::from_record(record);
        let task = PackTask {
            record: record.clone(),
            layout,
            limit: reserved,
            stopped: Arc::clone(&self.stopped),
        };
        match self.executor.try_submit(TaskInput::new(source.tag, task)) {
            Ok(()) => {
                self.flights.insert(
                    key,
                    Flight {
                        source,
                        input,
                        reserved,
                        invalidated: false,
                    },
                );
                self.input_bytes += input;
                self.output_bytes += reserved;
                Ok(true)
            }
            Err(SubmitRejected::Full(_)) => Ok(false),
            Err(SubmitRejected::Failed(_)) => Err(failed(Some(key), "打包任务域已失败")),
        }
    }

    pub(super) fn contains(&self, key: ChunkKey) -> bool {
        self.flights.contains_key(&key) || self.ready.iter().any(|job| job.source.tag.key == key)
    }

    pub(super) fn used(&self) -> (usize, usize, usize) {
        (self.flights.len(), self.ready.len(), self.output_bytes)
    }

    pub(super) fn queued_results(&self) -> usize {
        self.executor.queued_results()
    }

    pub(super) fn poll(
        &mut self,
        budget: usize,
        mut current: impl FnMut(&mut PackSource) -> bool,
        mut oversize: impl FnMut(PackKey, usize),
    ) -> Result<usize, SceneError> {
        let mut prepared = 0;
        for _ in 0..budget {
            let (tag, output) = match self.executor.try_receive() {
                Ok(TaskEvent::Completed { key, output }) => (key, output),
                Ok(TaskEvent::Failed { key, message }) => {
                    if let Some(tag) = key {
                        self.release(tag)?;
                    }
                    return Err(SceneError::Packing {
                        key: key.map(|tag| tag.key),
                        message,
                    });
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return Err(failed(None, "打包回报通道已断开")),
            };
            let Flight {
                mut source,
                reserved,
                invalidated,
                ..
            } = self.release(tag)?;
            let Some(output) = output.filter(|_| !invalidated && current(&mut source)) else {
                continue;
            };
            prepared += 1;
            match output {
                Ok(mesh) if mesh.key() == tag.key && mesh.asset_bytes() <= reserved => {
                    self.output_bytes += mesh.asset_bytes();
                    self.ready.push_back(PackedJob { source, mesh });
                }
                Ok(_) => return Err(failed(Some(tag.key), "打包结果与工作凭证不符")),
                Err(TerrainError::Budget { required, .. })
                    if reserved == self.single_limit.get() =>
                {
                    oversize(tag, required);
                }
                Err(error) => {
                    return Err(SceneError::Terrain {
                        key: tag.key,
                        error,
                    });
                }
            }
        }
        Ok(prepared)
    }

    fn release(&mut self, tag: PackKey) -> Result<Flight, SceneError> {
        let flight = self
            .flights
            .remove(&tag.key)
            .ok_or_else(|| failed(Some(tag.key), "打包回报没有对应的工作凭证"))?;
        self.input_bytes -= flight.input;
        self.output_bytes -= flight.reserved;
        if flight.source.tag.ticket != tag.ticket || flight.source.tag.mode != tag.mode {
            return Err(failed(Some(tag.key), "打包回报票号或模式不符"));
        }
        Ok(flight)
    }

    pub(super) fn invalidate(&mut self, mut keep: impl FnMut(&mut PackSource) -> bool) {
        for flight in self.flights.values_mut() {
            flight.invalidated |= !keep(&mut flight.source);
        }
        self.retain_ready(keep);
    }

    fn retain_ready(&mut self, mut keep: impl FnMut(&mut PackSource) -> bool) {
        self.ready.retain_mut(|job| {
            let retained = keep(&mut job.source);
            if !retained {
                self.output_bytes -= job.mesh.asset_bytes();
            }
            retained
        });
    }

    pub(super) fn take_ready(&mut self, key: ChunkKey) -> Option<PackedJob> {
        let index = self
            .ready
            .iter()
            .position(|job| job.source.tag.key == key)?;
        let job = self.ready.remove(index)?;
        self.output_bytes -= job.mesh.asset_bytes();
        Some(job)
    }

    pub(super) fn ready_keys(&self) -> impl Iterator<Item = ChunkKey> + '_ {
        self.ready.iter().map(|job| job.source.tag.key)
    }

    pub(super) fn stop(&mut self) {
        self.stopped.store(true, Ordering::Release);
        self.retain_ready(|_| false);
    }

    pub(super) fn drain(&mut self, budget: usize) -> Result<bool, SceneError> {
        self.poll(budget, |_| false, |_, _| {})?;
        Ok(self.flights.is_empty())
    }
}

fn failed(key: Option<ChunkKey>, message: &str) -> SceneError {
    SceneError::Packing {
        key,
        message: message.to_owned(),
    }
}
