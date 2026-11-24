use net::ClientControl;

use super::{
    outbound::{SendProgress, send_one},
    session::{ClientSession, Retirement},
};
use crate::{ClientFault, GroupId};

impl ClientSession {
    pub(super) fn send_group_control(&mut self) -> Result<SendProgress, ClientFault> {
        let mut order: Vec<_> = self
            .groups
            .iter()
            .map(|(&id, group)| (group.replica.subscription().serial(), id))
            .collect();
        order.sort_unstable();
        if order.is_empty() {
            return Ok(SendProgress::Idle);
        }
        let start = self.group_cursor % order.len();
        for offset in 0..order.len() {
            let index = (start + offset) % order.len();
            let id = order[index].1;
            if self
                .audit
                .as_ref()
                .is_some_and(|audit| audit.group == Some(id))
            {
                continue;
            }
            if let Some(control) = self.group_control(id)? {
                if !send_one(&mut self.link, control.clone())? {
                    return Ok(SendProgress::Blocked);
                }
                self.group_cursor = if matches!(control, ClientControl::Subscribe { .. }) {
                    0
                } else {
                    index + 1
                };
                self.group_control_sent(id, &control)?;
                return Ok(SendProgress::Sent);
            }
        }
        Ok(SendProgress::Idle)
    }

    fn group_control(&mut self, id: GroupId) -> Result<Option<ClientControl>, ClientFault> {
        let Some(group) = self.groups.get(&id) else {
            return Ok(None);
        };
        let desired = group.desired.map(|_| group.replica.subscription());
        if (group.sent != desired
            || matches!(
                group.retirement,
                Retirement::DeferredRecovery | Retirement::DeferredRestart
            ))
            && let Some(sent) = group.sent
        {
            if self.facts.contains_subscription(sent) {
                return Ok(None);
            }
            return Ok(Some(
                if matches!(
                    group.retirement,
                    Retirement::Resync | Retirement::DeferredRecovery
                ) {
                    ClientControl::Resync(sent)
                } else {
                    ClientControl::Cancel(sent)
                },
            ));
        }
        if let Some(interest) = group.desired {
            if group
                .sent
                .is_some_and(|sent| self.facts.contains_subscription(sent))
            {
                return Ok(None);
            }
            let changed = group
                .interest
                .last_request
                .is_none_or(|request| !interest.matches_request(request));
            if group.sent.is_none() || changed || group.interest.retry_pending {
                let subscription = group.replica.subscription();
                if group.sent.is_none()
                    && self.groups.iter().any(|(&other_id, other)| {
                        let auditing = self
                            .audit
                            .as_ref()
                            .is_some_and(|audit| audit.group == Some(other_id));
                        other.desired.is_some()
                            && other.sent != Some(other.replica.subscription())
                            && !matches!(
                                other.retirement,
                                Retirement::DeferredRestart | Retirement::DeferredRecovery
                            )
                            && !auditing
                            && other.replica.subscription().serial() < subscription.serial()
                    })
                {
                    // 新订阅仍按已分配序号发送，避免其他组先发更高身份使本组被服务端过滤。
                    return Ok(None);
                }
                let version = group
                    .interest
                    .next_version
                    .ok_or(ClientFault::InterestProtocol)?;
                let request = interest.request(version, self.interest_capacity);
                let control = if group.sent.is_none() {
                    ClientControl::Subscribe {
                        subscription,
                        request,
                    }
                } else {
                    ClientControl::UpdateInterest {
                        subscription,
                        request,
                    }
                };
                return Ok(Some(control));
            }
            return Ok(group.replica.next_repair());
        }
        if group.sent.is_none() {
            self.groups.remove(&id);
        }
        Ok(None)
    }

    fn group_control_sent(
        &mut self,
        id: GroupId,
        control: &ClientControl,
    ) -> Result<(), ClientFault> {
        match control {
            ClientControl::Cancel(_) | ClientControl::Resync(_) => {
                let recovery = self
                    .groups
                    .get(&id)
                    .is_some_and(|group| group.retirement == Retirement::DeferredRecovery);
                let restart = self
                    .groups
                    .get(&id)
                    .is_some_and(|group| group.retirement == Retirement::DeferredRestart);
                if recovery || restart {
                    if recovery
                        && self.groups.get(&id).is_some_and(|group| {
                            group.attempts >= self.limits.resync_attempts.get()
                        })
                    {
                        return Err(ClientFault::ResyncLimit { group: id });
                    }
                    let subscription = self.allocate().ok_or(ClientFault::CounterExhausted)?;
                    let group = self.groups.get_mut(&id).ok_or(ClientFault::AuditProtocol)?;
                    group
                        .replica
                        .restart(subscription)
                        .map_err(|error| ClientFault::Replica { group: id, error })?;
                    group.interest.restart();
                    group.attempts += usize::from(recovery);
                }
                if let Some(group) = self.groups.get_mut(&id) {
                    group.sent = None;
                    group.retirement = Retirement::None;
                    group.audit_retiring = false;
                    if group.desired.is_none() {
                        self.groups.remove(&id);
                    }
                }
            }
            ClientControl::Subscribe {
                subscription,
                request,
            }
            | ClientControl::UpdateInterest {
                subscription,
                request,
            } => {
                let group = self.groups.get_mut(&id).ok_or(ClientFault::AuditProtocol)?;
                group.sent = Some(*subscription);
                group.interest.last_request = Some(*request);
                group.interest.next_version = request.version().checked_next();
                group.interest.retry_pending = false;
            }
            ClientControl::MissingBase { .. } => {
                if let Some(group) = self.groups.get_mut(&id) {
                    group.replica.repair_sent(control);
                }
            }
            _ => return Err(ClientFault::AuditProtocol),
        }
        Ok(())
    }
}
