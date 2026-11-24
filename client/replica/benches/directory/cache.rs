//! 目录基准测试中的缓存退出/重入与原地替换正确性核对辅助。

use std::collections::{HashMap, HashSet};

use space::ChunkKey;
use world_state::CommitPoint;

use super::inputs::{HeldEntry, Inputs, Move, inputs};

pub(super) struct CacheInputs {
    directory: Inputs,
    reentering: Vec<(ChunkKey, HeldEntry)>,
    exit_cut: CommitPoint,
}

pub(super) type StdDirectory = (HashMap<ChunkKey, HeldEntry>, HashSet<ChunkKey>);
pub(super) type PersistentDirectory = (imbl::HashMap<ChunkKey, HeldEntry>, imbl::HashSet<ChunkKey>);

pub(super) fn cache_inputs(scenario: Move) -> CacheInputs {
    let directory = inputs(scenario.radius(), matches!(scenario, Move::PrimarySingle));
    let run = directory.std_held[&directory.keys[0]].frozen_observed.run();
    let exit_cut = CommitPoint::new(run, world_state::CommitSeq::new(4));
    let reentry_cut = CommitPoint::new(run, world_state::CommitSeq::new(9));
    let reentering = directory
        .exiting
        .iter()
        .map(|&key| {
            let mut entry = directory.std_held[&key].clone();
            entry.frozen_observed = reentry_cut;
            (key, entry)
        })
        .collect();
    CacheInputs {
        directory,
        reentering,
        exit_cut,
    }
}

pub(super) fn std_cache_roundtrip(inputs: &CacheInputs) -> (StdDirectory, StdDirectory) {
    let mut exited = (
        inputs.directory.std_held.clone(),
        inputs.directory.std_maintained.clone(),
    );
    for key in &inputs.directory.exiting {
        exited.0.get_mut(key).unwrap().frozen_observed = inputs.exit_cut;
        exited.1.remove(key);
    }
    let mut reentered = exited.clone();
    for (key, entry) in &inputs.reentering {
        reentered.0.insert(*key, entry.clone());
        reentered.1.insert(*key);
    }
    (exited, reentered)
}

pub(super) fn persistent_cache_roundtrip(
    inputs: &CacheInputs,
) -> (PersistentDirectory, PersistentDirectory) {
    let mut exited = (
        inputs.directory.persistent_held.clone(),
        inputs.directory.persistent_maintained.clone(),
    );
    for key in &inputs.directory.exiting {
        exited.0.get_mut(key).unwrap().frozen_observed = inputs.exit_cut;
        exited.1.remove(key);
    }
    let mut reentered = exited.clone();
    for (key, entry) in &inputs.reentering {
        reentered.0.insert(*key, entry.clone());
        reentered.1.insert(*key);
    }
    (exited, reentered)
}

pub(super) fn check_cache_roundtrip(inputs: &CacheInputs) {
    let (std_exited, std_reentered) = std_cache_roundtrip(inputs);
    let (persistent_exited, persistent_reentered) = persistent_cache_roundtrip(inputs);
    let held_count = inputs.directory.keys.len();
    let exited_count = held_count - inputs.directory.exiting.len();
    assert_eq!(
        (std_exited.0.len(), std_exited.1.len()),
        (held_count, exited_count)
    );
    assert_eq!(
        (persistent_exited.0.len(), persistent_exited.1.len()),
        (held_count, exited_count)
    );
    assert_eq!(
        (std_reentered.0.len(), std_reentered.1.len()),
        (held_count, held_count)
    );
    assert_eq!(
        (persistent_reentered.0.len(), persistent_reentered.1.len()),
        (held_count, held_count)
    );
    for &key in &inputs.directory.keys {
        let expected = &inputs.directory.std_held[&key];
        assert_eq!(std_exited.0[&key].snapshot.key(), key);
        assert_eq!(persistent_exited.0[&key].snapshot.key(), key);
        assert_eq!(std_exited.0[&key].revision, expected.revision);
        assert_eq!(persistent_exited.0[&key].revision, expected.revision);
        if std_exited.1.contains(&key) {
            assert!(persistent_exited.1.contains(&key));
            assert_eq!(std_exited.0[&key].frozen_observed, expected.frozen_observed);
            assert_eq!(
                persistent_exited.0[&key].frozen_observed,
                expected.frozen_observed
            );
            assert_eq!(
                std_reentered.0[&key].frozen_observed,
                expected.frozen_observed
            );
            assert_eq!(
                persistent_reentered.0[&key].frozen_observed,
                expected.frozen_observed
            );
        }
    }
    for &key in &inputs.directory.exiting {
        assert!(!std_exited.1.contains(&key));
        assert!(!persistent_exited.1.contains(&key));
        assert_eq!(std_exited.0[&key].frozen_observed, inputs.exit_cut);
        assert_eq!(persistent_exited.0[&key].frozen_observed, inputs.exit_cut);
    }
    for (key, expected) in &inputs.reentering {
        assert!(std_reentered.1.contains(key));
        assert!(persistent_reentered.1.contains(key));
        assert_eq!(std_reentered.0[key].snapshot.key(), *key);
        assert_eq!(persistent_reentered.0[key].snapshot.key(), *key);
        assert_eq!(std_reentered.0[key].revision, expected.revision);
        assert_eq!(persistent_reentered.0[key].revision, expected.revision);
        assert_eq!(
            std_reentered.0[key].frozen_observed,
            expected.frozen_observed
        );
        assert_eq!(
            persistent_reentered.0[key].frozen_observed,
            expected.frozen_observed
        );
        assert!(inputs.directory.std_maintained.contains(key));
        assert!(inputs.directory.persistent_maintained.contains(key));
        assert_eq!(
            inputs.directory.std_held[key].frozen_observed.seq().value(),
            0
        );
        assert_eq!(
            inputs.directory.persistent_held[key]
                .frozen_observed
                .seq()
                .value(),
            0
        );
    }
}

pub(super) fn replacement(inputs: &Inputs) -> (ChunkKey, HeldEntry) {
    let key = inputs.keys[inputs.keys.len() / 2];
    let mut entry = inputs.std_held[&key].clone();
    entry.frozen_observed =
        CommitPoint::new(entry.frozen_observed.run(), world_state::CommitSeq::new(9));
    (key, entry)
}

pub(super) fn std_replace(inputs: &Inputs, key: ChunkKey, entry: &HeldEntry) -> StdDirectory {
    let mut directory = (inputs.std_held.clone(), inputs.std_maintained.clone());
    directory.0.insert(key, entry.clone());
    directory
}

pub(super) fn persistent_replace(
    inputs: &Inputs,
    key: ChunkKey,
    entry: &HeldEntry,
) -> PersistentDirectory {
    let mut directory = (
        inputs.persistent_held.clone(),
        inputs.persistent_maintained.clone(),
    );
    directory.0.insert(key, entry.clone());
    directory
}

pub(super) fn check_replacement(inputs: &Inputs, key: ChunkKey, entry: &HeldEntry) {
    let std = std_replace(inputs, key, entry);
    let persistent = persistent_replace(inputs, key, entry);
    assert_eq!(
        (std.0.len(), std.1.len()),
        (inputs.keys.len(), inputs.keys.len())
    );
    assert_eq!(
        (persistent.0.len(), persistent.1.len()),
        (inputs.keys.len(), inputs.keys.len())
    );
    assert!(persistent.1.ptr_eq(&inputs.persistent_maintained));
    for &candidate in &inputs.keys {
        let expected = if candidate == key {
            entry
        } else {
            &inputs.std_held[&candidate]
        };
        assert!(std.1.contains(&candidate));
        assert!(persistent.1.contains(&candidate));
        assert_eq!(std.0[&candidate].snapshot.key(), candidate);
        assert_eq!(persistent.0[&candidate].snapshot.key(), candidate);
        assert_eq!(std.0[&candidate].revision, expected.revision);
        assert_eq!(persistent.0[&candidate].revision, expected.revision);
        assert_eq!(std.0[&candidate].frozen_observed, expected.frozen_observed);
        assert_eq!(
            persistent.0[&candidate].frozen_observed,
            expected.frozen_observed
        );
    }
    assert_eq!(inputs.std_held[&key].frozen_observed.seq().value(), 0);
    assert_eq!(
        inputs.persistent_held[&key].frozen_observed.seq().value(),
        0
    );
}
