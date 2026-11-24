use std::{
    num::{NonZeroU32, NonZeroU64},
    time::Instant,
};

use net::{
    ClientControl, ClientTransport, HoldingBoundary, HoldingDigest, HoldingDigestBuilder,
    HoldingEntry, ServerControl,
};

use super::publication::acknowledged_fixture_with_control_capacity;
use crate::tests::support::RECEIVE_LIMITS;

pub(super) fn digest(
    snapshot: &world_state::ChunkSnapshot,
    boundary: HoldingBoundary,
    entries: &[HoldingEntry],
) -> HoldingDigest {
    let mut builder = HoldingDigestBuilder::new(snapshot.data().content().id(), boundary);
    for &entry in entries {
        builder.push(entry).unwrap();
    }
    builder.finish()
}

pub(super) fn entry(
    snapshot: &world_state::ChunkSnapshot,
    at: world_state::CommitPoint,
) -> HoldingEntry {
    HoldingEntry {
        key: snapshot.key(),
        revision: snapshot.revision_id(),
        observed: at,
    }
}

pub(super) fn audit_read(round: net::AuditId, offset: u64) -> ServerControl {
    ServerControl::AuditRead {
        round,
        offset,
        credit: NonZeroU32::MIN,
    }
}

pub(super) struct MultipageAudit {
    pub(super) residency: world::Residency<worldgen::TerrainGenerator>,
    pub(super) session: crate::session::Session,
    pub(super) client: net::LocalClient,
    pub(super) limits: crate::SessionLimits,
    pub(super) original: Vec<HoldingEntry>,
    pub(super) claims: Vec<HoldingEntry>,
    pub(super) round: net::AuditId,
    pub(super) boundary: HoldingBoundary,
    pub(super) now: Instant,
}

pub(super) fn multipage_audit() -> MultipageAudit {
    multipage_audit_with_control_capacity(8)
}

pub(super) fn multipage_audit_with_control_capacity(control_messages: usize) -> MultipageAudit {
    let (mut residency, mut session, mut client, mut limits, manifest, snapshots) =
        acknowledged_fixture_with_control_capacity(2, control_messages);
    limits.audit.page_entries = NonZeroU32::MIN;
    let now = Instant::now();
    let original = session.holding_entries(manifest.id().subscription());
    let mut claims = original.clone();
    claims[0].revision = world_state::ChunkRevisionId::from_hash(blake3::hash(b"unknown revision"));
    session.audit_due(manifest.id().subscription(), now);
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::AuditBegin { round, boundary } =
        client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("审计开始");
    };
    assert_eq!(
        boundary,
        HoldingBoundary::new(manifest.id(), manifest.change().target())
    );
    client
        .try_send(ClientControl::AuditFrozen {
            round,
            boundary,
            through: Some(NonZeroU64::MIN),
            digest: digest(&snapshots[0], boundary, &claims),
            page_entries: NonZeroU32::MIN,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    MultipageAudit {
        residency,
        session,
        client,
        limits,
        original,
        claims,
        round,
        boundary,
        now,
    }
}
