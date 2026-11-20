//! 版本化兴趣请求、服务端批准及结果映射合同。

use std::num::NonZeroU64;

use net::{
    InterestApproval, InterestApprovalError, InterestCapacity, InterestOutcome, InterestRejection,
    InterestRequest, InterestResponse, InterestResponseError, InterestVersion, SessionId,
    SubscriptionId,
};
use space::ChunkKey;

use super::fixtures::{approval, interest_request, key, subscription};

// 请求完整表达非负半径、Chunk 中心和现有优先级值域。
#[test]
fn interest_request_retains_the_full_protocol_value_domain() {
    let version = InterestVersion::new(NonZeroU64::MIN);
    let capacity = InterestCapacity::new(u64::MAX, 0, u64::MAX);
    let request = InterestRequest::new(version, key(-3), u32::MAX, 0, u32::MAX, u8::MAX, capacity);
    assert_eq!(version.get(), NonZeroU64::MIN);
    assert_eq!(version.checked_next().unwrap().get().get(), 2);
    assert_eq!(InterestVersion::new(NonZeroU64::MAX).checked_next(), None);
    assert_eq!(request.version(), version);
    assert_eq!(request.center(), key(-3));
    assert_eq!(request.display_radius(), u32::MAX);
    assert_eq!(request.required_input_halo(), 0);
    assert_eq!(request.retention_extra(), u32::MAX);
    assert_eq!(request.priority(), u8::MAX);
    assert_eq!(request.capacity().maintenance_chunks(), u64::MAX);
    assert_eq!(request.capacity().required_per_batch(), 0);
    assert_eq!(request.capacity().staged_chunks(), u64::MAX);
}

// 批准快照只裁小 r/e，并原样保留请求版本、中心、输入边带和优先级。
#[test]
fn interest_approval_clips_only_display_and_retention_radii() {
    let request = InterestRequest::new(
        InterestVersion::new(NonZeroU64::new(5).unwrap()),
        key(3),
        10,
        4,
        7,
        2,
        InterestCapacity::new(100, 12, 24),
    );
    let approved = InterestApproval::from_request(subscription(), request, 6, 3).unwrap();
    assert_eq!(approved.subscription(), subscription());
    assert_eq!(approved.request_version(), request.version());
    assert_eq!(approved.center(), request.center());
    assert_eq!(approved.display_radius(), 6);
    assert_eq!(
        approved.required_input_halo(),
        request.required_input_halo()
    );
    assert_eq!(approved.retention_extra(), 3);
    assert_eq!(approved.priority(), request.priority());
    assert_eq!(approved.capacity(), request.capacity());
    assert_eq!(approved.request(), request);
    assert_eq!(
        InterestApproval::from_request(subscription(), request, 11, 3),
        Err(InterestApprovalError::DisplayRadiusExceedsRequest)
    );
    assert_eq!(
        InterestApproval::from_request(subscription(), request, 6, 8),
        Err(InterestApprovalError::RetentionExtraExceedsRequest)
    );
}

// 接纳结果必须映射到同版本批准，重复处理同一版本保持同一协议事实。
#[test]
fn accepted_interest_response_requires_its_current_approval() {
    let request = interest_request(4);
    let approved = InterestApproval::from_request(subscription(), request, 6, 2).unwrap();
    let response = InterestResponse::new(
        subscription(),
        request,
        InterestOutcome::Accepted,
        Some(approved),
    )
    .unwrap();
    assert_eq!(response.subscription(), subscription());
    assert_eq!(response.processed_version(), request.version());
    assert_eq!(response.outcome(), InterestOutcome::Accepted);
    assert_eq!(response.approved(), Some(approved));
    assert_eq!(
        InterestResponse::new(
            subscription(),
            request,
            InterestOutcome::Accepted,
            Some(approved),
        ),
        Ok(response)
    );
    assert_eq!(
        InterestResponse::new(subscription(), request, InterestOutcome::Accepted, None,),
        Err(InterestResponseError::AcceptedWithoutApproval)
    );
    assert_eq!(
        InterestResponse::new(
            subscription(),
            interest_request(5),
            InterestOutcome::Accepted,
            Some(approved),
        ),
        Err(InterestResponseError::AcceptedVersionMismatch)
    );
    let changed_requests = [
        InterestRequest::new(request.version(), key(1), 8, 2, 4, 3, request.capacity()),
        InterestRequest::new(
            request.version(),
            request.center(),
            8,
            3,
            4,
            3,
            request.capacity(),
        ),
        InterestRequest::new(
            request.version(),
            request.center(),
            5,
            2,
            4,
            3,
            request.capacity(),
        ),
        InterestRequest::new(
            request.version(),
            request.center(),
            8,
            2,
            1,
            3,
            request.capacity(),
        ),
        InterestRequest::new(
            request.version(),
            request.center(),
            8,
            2,
            4,
            4,
            request.capacity(),
        ),
        InterestRequest::new(
            request.version(),
            request.center(),
            8,
            2,
            4,
            3,
            InterestCapacity::new(65, 32, 128),
        ),
    ];
    for changed_request in changed_requests {
        assert_eq!(
            InterestResponse::new(
                subscription(),
                changed_request,
                InterestOutcome::Accepted,
                Some(approved),
            ),
            Err(InterestResponseError::AcceptedApprovalMismatch)
        );
    }
}

// 容量拒绝消耗当前请求版本、保留更早批准，首次拒绝显式携带 None。
#[test]
fn capacity_rejection_preserves_only_an_older_approval() {
    let previous = approval(4);
    let rejected_request = InterestRequest::new(
        InterestVersion::new(NonZeroU64::new(5).unwrap()),
        key(99),
        0,
        u32::MAX,
        0,
        u8::MAX,
        InterestCapacity::new(5, 2, 3),
    );
    let rejected = InterestResponse::new(
        subscription(),
        rejected_request,
        InterestOutcome::Rejected(InterestRejection::Capacity),
        Some(previous),
    )
    .unwrap();
    assert_eq!(rejected.processed_version().get().get(), 5);
    assert_eq!(
        rejected.outcome(),
        InterestOutcome::Rejected(InterestRejection::Capacity)
    );
    assert_eq!(rejected.approved(), Some(previous));

    let first_rejection = InterestResponse::new(
        subscription(),
        interest_request(1),
        InterestOutcome::Rejected(InterestRejection::Capacity),
        None,
    )
    .unwrap();
    assert_eq!(first_rejection.approved(), None);

    for invalid_approval in [approval(5), approval(6)] {
        assert_eq!(
            InterestResponse::new(
                subscription(),
                interest_request(5),
                InterestOutcome::Rejected(InterestRejection::Capacity),
                Some(invalid_approval),
            ),
            Err(InterestResponseError::RejectedApprovalNotOlder)
        );
    }
}

// 不满足空间或输入供给合同的请求使用独立拒绝原因，并保留更早批准。
#[test]
fn invalid_interest_request_preserves_the_current_approval() {
    let previous = approval(2);
    let invalid_request = InterestRequest::new(
        InterestVersion::new(NonZeroU64::new(3).unwrap()),
        key(99),
        8,
        u32::MAX,
        4,
        3,
        InterestCapacity::new(128, 64, 256),
    );
    let response = InterestResponse::new(
        subscription(),
        invalid_request,
        InterestOutcome::Rejected(InterestRejection::InvalidRequest),
        Some(previous),
    )
    .unwrap();
    assert_eq!(
        response.outcome(),
        InterestOutcome::Rejected(InterestRejection::InvalidRequest)
    );
    assert_eq!(response.approved(), Some(previous));
}

// 同版本异正文冲突保留该版本批准；相同正文不可伪装成版本冲突。
#[test]
fn version_conflict_can_preserve_a_same_version_different_approval() {
    let accepted_request = interest_request(5);
    let accepted = InterestApproval::from_request(subscription(), accepted_request, 6, 2).unwrap();
    let conflicting_request = InterestRequest::new(
        accepted_request.version(),
        key(10),
        accepted_request.display_radius(),
        accepted_request.required_input_halo(),
        accepted_request.retention_extra(),
        accepted_request.priority(),
        InterestCapacity::new(64, 32, 128),
    );
    let conflict = InterestResponse::new(
        subscription(),
        conflicting_request,
        InterestOutcome::Rejected(InterestRejection::VersionConflict),
        Some(accepted),
    )
    .unwrap();
    assert_eq!(conflict.processed_version(), accepted_request.version());
    assert_eq!(
        conflict.outcome(),
        InterestOutcome::Rejected(InterestRejection::VersionConflict)
    );
    assert_eq!(conflict.approved(), Some(accepted));

    assert_eq!(
        InterestResponse::new(
            subscription(),
            accepted_request,
            InterestOutcome::Rejected(InterestRejection::VersionConflict),
            Some(accepted),
        ),
        Err(InterestResponseError::ConflictApprovalMatchesRequest)
    );
    assert_eq!(
        InterestResponse::new(
            subscription(),
            conflicting_request,
            InterestOutcome::Rejected(InterestRejection::VersionConflict),
            Some(approval(6)),
        ),
        Err(InterestResponseError::ConflictApprovalAfterProcessedVersion)
    );
}

// 响应不得把其他订阅的成功批准映射为当前订阅的有效状态。
#[test]
fn interest_response_rejects_an_approval_from_another_subscription() {
    let other = SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(99)), NonZeroU64::MIN);
    let other_approval = InterestApproval::from_request(other, interest_request(3), 8, 4).unwrap();
    assert_eq!(
        InterestResponse::new(
            subscription(),
            interest_request(3),
            InterestOutcome::Accepted,
            Some(other_approval),
        ),
        Err(InterestResponseError::SubscriptionMismatch)
    );
}

// 需求观察中心始终是已验证空间内的 ChunkKey。
#[test]
fn interest_request_center_is_a_chunk_identity() {
    let request = InterestRequest::new(
        InterestVersion::new(NonZeroU64::MIN),
        ChunkKey::new(space::SpaceId(7), [0, 1, -1]).unwrap(),
        0,
        0,
        0,
        0,
        InterestCapacity::new(1, 1, 1),
    );
    assert_eq!(request.center().coords(), [0, 1, -1]);
}
