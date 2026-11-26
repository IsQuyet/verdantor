use std::{collections::HashSet, sync::Arc};

use content::ContentChunk;
use tracing_subscriber::layer::SubscriberExt;
use voxel::{ChunkData, ChunkIndex, Lookup, NaturalId, NaturalSample, VoxelSample};
use worldgen::{Generator, Scratch};

use crate::{ChunkReplacement, InstallOutcome, InterestId, InterestOrder, ResidencyError};

use super::fixtures::{
    accounting_bounds, accounting_key, directory, fill_residents, request_two, shared_directory,
};

#[derive(Clone)]
struct ProfilingCapture(Arc<std::sync::Mutex<Vec<String>>>);

impl<S> tracing_subscriber::Layer<S> for ProfilingCapture
where
    S: tracing::Subscriber + for<'lookup> tracing_subscriber::registry::LookupSpan<'lookup>,
{
    fn on_new_span(
        &self,
        attrs: &tracing::span::Attributes<'_>,
        _id: &tracing::span::Id,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        let mut fields = ProfilingFields::default();
        attrs.record(&mut fields);
        self.0.lock().unwrap().push(format!(
            "span:{}:{}:{}",
            attrs.metadata().target(),
            attrs.metadata().name(),
            fields.0,
        ));
    }

    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        let mut fields = ProfilingFields::default();
        event.record(&mut fields);
        self.0.lock().unwrap().push(format!(
            "event:{}:{}:{}",
            event.metadata().target(),
            event.metadata().name(),
            fields.0,
        ));
    }
}

#[derive(Default)]
struct ProfilingFields(String);

impl tracing::field::Visit for ProfilingFields {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        use std::fmt::Write as _;
        let _ = write!(self.0, "{}={value:?};", field.name());
    }
}

// scoped subscriber 在实际执行线程记录生成身份和安装结果。
#[test]
fn scoped_subscriber_observes_generation_dispatch_execution_and_install() {
    let _no_subscriber = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let records = Arc::new(std::sync::Mutex::new(Vec::new()));
    let subscriber = tracing_subscriber::registry().with(ProfilingCapture(Arc::clone(&records)));
    tracing::subscriber::with_default(subscriber, || {
        let mut directory = directory();
        request_two(&mut directory);
        let job = directory.load_requests(1).unwrap().remove(0);
        let completion = job.run(&mut Scratch::default());
        assert_eq!(
            directory.complete(completion),
            Ok(InstallOutcome::Installed)
        );
    });
    let records = records.lock().unwrap().join("\n");
    assert!(records.contains("verdantor::profiling:world.generation.dispatch"));
    assert!(records.contains("generation_serial="));
    assert!(records.contains("verdantor::profiling:world.generation.execute"));
    assert!(records.contains("verdantor::profiling:world.generation.install"));
    assert!(records.contains("world.generation.install.result"));
    assert!(records.contains("outcome=\"installed\""));
}

// 相同世界运行、任务序号和区域键上的旧回报仍能识别来源与目标驻留实例。
#[test]
fn scoped_subscriber_distinguishes_generation_owner_instances() {
    let _no_subscriber = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let records = Arc::new(std::sync::Mutex::new(Vec::new()));
    let owner_ids = Arc::new(std::sync::Mutex::new(None));
    let subscriber = tracing_subscriber::registry().with(ProfilingCapture(Arc::clone(&records)));
    tracing::subscriber::with_default(subscriber, || {
        let mut source = directory();
        request_two(&mut source);
        let source_job = source.load_requests(1).unwrap().remove(0);
        let source_key = source_job.key();
        let source_serial = source_job.serial;
        let source_owner_id = source.owner.diagnostic_id.unwrap();
        let stale = source_job.run(&mut Scratch::default());

        let mut target = directory();
        request_two(&mut target);
        let target_job = target.load_requests(1).unwrap().remove(0);
        let target_owner_id = target.owner.diagnostic_id.unwrap();
        *owner_ids.lock().unwrap() = Some((source_owner_id, target_owner_id));
        assert_eq!(target.run_id(), source.run_id());
        assert_eq!(target_job.key(), source_key);
        assert_eq!(target_job.serial, source_serial);
        assert_ne!(source_owner_id, target_owner_id);

        assert_eq!(target.complete(stale), Ok(InstallOutcome::Stale));
        assert_eq!(
            target.complete(target_job.run(&mut Scratch::default())),
            Ok(InstallOutcome::Installed)
        );
    });
    let (source_owner_id, target_owner_id) = owner_ids.lock().unwrap().unwrap();
    let records = records.lock().unwrap();
    let stale_event = records
        .iter()
        .find(|record| record.contains("stale_owner_or_serial"))
        .expect("旧 owner 回报事件");
    assert!(stale_event.contains(&format!("source_owner_id=Some({source_owner_id:?})")));
    assert!(stale_event.contains(&format!("target_owner_id=Some({target_owner_id:?})")));
}

// 直接返回的重复目标保留原错误、驻留事实与检查义务，并记录失败事件。
#[test]
fn scoped_subscriber_observes_duplicate_publish_failure() {
    let _no_subscriber = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let records = Arc::new(std::sync::Mutex::new(Vec::new()));
    let subscriber = tracing_subscriber::registry().with(ProfilingCapture(Arc::clone(&records)));
    tracing::subscriber::with_default(subscriber, || {
        let mut directory = shared_directory(2, 1_000_000, false);
        let bounds = accounting_bounds(0, 0);
        directory
            .set_interest(
                InterestId(1),
                bounds,
                bounds,
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        fill_residents(&mut directory);
        let checks = directory.take_interest_changes(InterestId(1)).unwrap();
        assert!(!checks.is_empty());
        let key = accounting_key(0);
        let base = directory.published_at();
        let data = directory.generator.data.clone();
        let before = directory.stats();
        let revision = match directory.snapshot(key) {
            Lookup::Known(snapshot) => snapshot.revision_id(),
            Lookup::NotResident => panic!("重复目标已经驻留"),
        };
        let error = directory.publish(vec![
            ChunkReplacement {
                key,
                base,
                data: data.clone(),
            },
            ChunkReplacement { key, base, data },
        ]);
        assert_eq!(error, Err(ResidencyError::DuplicateUpdate { key }));
        assert_eq!(directory.stats(), before);
        assert_eq!(directory.published_at(), base);
        assert!(matches!(
            directory.snapshot(key),
            Lookup::Known(snapshot) if snapshot.revision_id() == revision
        ));
        assert_eq!(
            directory.take_interest_changes(InterestId(1)),
            Some(HashSet::new())
        );
    });
    let records = records.lock().unwrap();
    let mut events = records
        .iter()
        .filter(|record| record.contains("world.publish.result"));
    let event = events.next().expect("重复目标发布失败事件");
    assert!(event.contains("DuplicateUpdate"));
    assert!(event.contains("outcome=\"failed\""));
    assert!(event.contains("world_run="));
    assert!(events.next().is_none());
}

// 容量错误通过问号传播，统一结果事件保留原错误且不改权威状态。
#[test]
fn scoped_subscriber_observes_capacity_publish_failure() {
    let _no_subscriber = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let records = Arc::new(std::sync::Mutex::new(Vec::new()));
    let subscriber = tracing_subscriber::registry().with(ProfilingCapture(Arc::clone(&records)));
    tracing::subscriber::with_default(subscriber, || {
        let air_bytes = ChunkData::uniform(VoxelSample::AIR)
            .memory_usage()
            .total_bytes();
        let mut mixed = ChunkData::uniform(VoxelSample::AIR).edit();
        mixed.set_natural(
            ChunkIndex::new(0).unwrap(),
            NaturalSample::new(NaturalId(0), 200).unwrap(),
        );
        let mut directory = shared_directory(2, air_bytes * 2, false);
        let bounds = accounting_bounds(0, 1);
        directory
            .set_interest(
                InterestId(1),
                bounds,
                bounds,
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        fill_residents(&mut directory);
        let checks = directory.take_interest_changes(InterestId(1)).unwrap();
        assert!(!checks.is_empty());
        let base = directory.published_at();
        let before = directory.stats();
        let key = accounting_key(0);
        let revision = match directory.snapshot(key) {
            Lookup::Known(snapshot) => snapshot.revision_id(),
            Lookup::NotResident => panic!("容量拒绝前的目标已经驻留"),
        };
        let data =
            ContentChunk::new(Arc::clone(directory.generator.content()), mixed.finish()).unwrap();
        let error = directory.publish(vec![ChunkReplacement { key, base, data }]);
        assert!(matches!(error, Err(ResidencyError::PayloadLimit { .. })));
        assert_eq!(directory.stats(), before);
        assert_eq!(directory.published_at(), base);
        assert!(matches!(
            directory.snapshot(key),
            Lookup::Known(snapshot) if snapshot.revision_id() == revision
        ));
        assert_eq!(
            directory.take_interest_changes(InterestId(1)),
            Some(HashSet::new())
        );
    });
    let records = records.lock().unwrap();
    let mut events = records
        .iter()
        .filter(|record| record.contains("world.publish.result"));
    let event = events.next().expect("容量发布失败事件");
    assert!(event.contains("PayloadLimit"));
    assert!(event.contains("outcome=\"failed\""));
    assert!(event.contains("world_run="));
    assert!(events.next().is_none());
}
