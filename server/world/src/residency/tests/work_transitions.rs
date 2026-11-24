use std::sync::Arc;

use content::{ContentChunk, ContentRuleError, compile};
use proptest::prelude::*;
use voxel::{ChunkData, ChunkIndex, VoxelSample};
use world_state::SavedWatermark;

use crate::{
    GenerationCompletion, GenerationJob, InstallOutcome, InterestId, InterestOrder, ResidencyError,
    task::JobOutput,
};

use super::{
    super::slots::ResidentUsage,
    fixtures::{
        SharedGenerator, accounting_bounds, accounting_key, assert_resident_accounting,
        fill_residents, shared_directory,
    },
};

// 取消、重复回报、生成失败、来源错误和重试都不能提前增加或扣除驻留载荷。
#[test]
fn work_transitions_preserve_resident_usage() {
    let mut directory = shared_directory(4, 1_000_000, true);
    let bounds = accounting_bounds(0, 2);
    directory
        .set_interest(
            InterestId(1),
            bounds,
            bounds,
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    let mut jobs = directory.load_requests(3).unwrap().into_iter();
    let cancellation = jobs.next().unwrap().cancel();
    assert_eq!(
        directory.complete(cancellation.clone()).unwrap(),
        InstallOutcome::Cancelled
    );
    assert_resident_accounting(&directory);
    assert_eq!(
        directory.complete(cancellation).unwrap(),
        InstallOutcome::Stale
    );
    assert_resident_accounting(&directory);
    let mut failed = jobs.next().unwrap().run(&mut ());
    let failed_key = failed.key();
    failed.result = JobOutput::Generated(Err((
        ChunkIndex::new(0).unwrap(),
        ContentRuleError::UnknownBlock(voxel::BlockId(1)),
    )));
    assert!(matches!(
        directory.complete(failed),
        Err(ResidencyError::Generation { .. })
    ));
    assert_resident_accounting(&directory);
    let mut wrong_content = jobs.next().unwrap().run(&mut ());
    let wrong_key = wrong_content.key();
    wrong_content.result = JobOutput::Generated(Ok(ContentChunk::new(
        Arc::new(compile(&[]).unwrap()),
        ChunkData::uniform(VoxelSample::AIR),
    )
    .unwrap()));
    assert_eq!(
        directory.complete(wrong_content),
        Err(ResidencyError::SourceMismatch { key: wrong_key })
    );
    assert_resident_accounting(&directory);
    assert!(directory.retry(failed_key));
    assert!(directory.retry(wrong_key));
    assert_resident_accounting(&directory);
    fill_residents(&mut directory);
    let before = directory.stats();
    assert!(!directory.retry(failed_key));
    assert_eq!(directory.stats(), before);
    assert_resident_accounting(&directory);
}

// 旧实例、旧订阅同一区域和未交回的物理任务都不由缓存决定身份。
#[test]
fn stale_results_and_interest_changes_preserve_accounting() {
    let mut directory = shared_directory(4, 1_000_000, false);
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
    let old = directory.load_requests(1).unwrap().pop().unwrap();
    directory.remove_interest(InterestId(1));
    assert_resident_accounting(&directory);
    directory
        .set_interest(
            InterestId(2),
            bounds,
            bounds,
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    let current = directory.load_requests(1).unwrap().pop().unwrap();
    let completion = current.run(&mut ());
    assert_eq!(
        directory.complete(completion.clone()).unwrap(),
        InstallOutcome::Installed
    );
    assert_resident_accounting(&directory);
    assert_eq!(
        directory.complete(completion).unwrap(),
        InstallOutcome::Stale
    );
    assert_resident_accounting(&directory);
    assert_eq!(
        directory.complete(old.run(&mut ())).unwrap(),
        InstallOutcome::Stale
    );
    assert_resident_accounting(&directory);
    let mut other = shared_directory(4, 1_000_000, false);
    other
        .set_interest(
            InterestId(1),
            bounds,
            bounds,
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    let alien = other.load_requests(1).unwrap().pop().unwrap().run(&mut ());
    let before = directory.stats();
    assert_eq!(directory.complete(alien).unwrap(), InstallOutcome::Stale);
    assert_eq!(directory.stats(), before);
    assert_resident_accounting(&directory);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]
    // 随机交错兴趣切换、执行、取消、失败、重复回报、容量阻塞、重试和已保存卸载。
    #[test]
    fn resident_usage_matches_oracle_through_random_lifecycle(
        operations in prop::collection::vec((0_u8..9, -4_i64..=4, any::<usize>()), 0..160),
    ) {
        check_resident_lifecycle(operations)?;
    }
}

fn check_resident_lifecycle(
    operations: Vec<(u8, i64, usize)>,
) -> proptest::test_runner::TestCaseResult {
    let source = shared_directory(4, 1_000_000, true);
    let charge = source.generator.data.data().memory_usage().total_bytes();
    let mut directory = shared_directory(4, charge.checked_mul(2).unwrap(), true);
    let mut jobs = Vec::new();
    let mut previous: Option<GenerationCompletion> = None;
    let saved = SavedWatermark::baseline(directory.run_id());
    for (operation, x, selector) in operations {
        match operation {
            0 => directory
                .set_interest(
                    InterestId(1),
                    accounting_bounds(x, x),
                    accounting_bounds(x - 1, x + 1),
                    0,
                    InterestOrder::RangeMidpoint,
                )
                .unwrap(),
            1 => jobs.extend(directory.load_requests(2).unwrap()),
            2 | 3 | 8 if !jobs.is_empty() => {
                let job: GenerationJob<SharedGenerator> = jobs.swap_remove(selector % jobs.len());
                let mut completion = if operation == 3 {
                    job.cancel()
                } else {
                    job.run(&mut ())
                };
                if operation == 8 {
                    completion.result = JobOutput::Generated(Err((
                        ChunkIndex::new(0).unwrap(),
                        ContentRuleError::UnknownBlock(voxel::BlockId(1)),
                    )));
                }
                previous = Some(completion.clone());
                prop_assert!(
                    matches!(
                        directory.complete(completion),
                        Ok(_)
                            | Err(ResidencyError::Generation { .. }
                                | ResidencyError::PayloadLimit { .. })
                    ),
                    "完成结果只允许正常处置、注入失败或载荷容量阻塞"
                );
            }
            4 => {
                directory.remove_interest(InterestId(1));
            }
            5 => {
                directory.evict_saved(1, saved).unwrap();
            }
            6 => {
                if let Some(previous) = &previous {
                    let before = directory.stats();
                    prop_assert_eq!(
                        directory.complete(previous.clone()).unwrap(),
                        InstallOutcome::Stale
                    );
                    prop_assert_eq!(directory.stats(), before);
                }
            }
            7 => {
                directory.retry(accounting_key(x));
            }
            _ => {}
        }
        assert_resident_accounting(&directory);
        prop_assert_eq!(directory.stats().in_flight, jobs.len());
        prop_assert!(directory.stats().resident_bytes <= charge * 2);
    }
    for job in jobs {
        directory.complete(job.cancel()).unwrap();
        assert_resident_accounting(&directory);
    }
    directory.remove_interest(InterestId(1));
    directory.evict_saved(usize::MAX, saved).unwrap();
    assert_resident_accounting(&directory);
    prop_assert_eq!(directory.slots.resident, ResidentUsage::default());
    Ok(())
}
