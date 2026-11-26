use std::{
    num::NonZeroU64,
    sync::atomic::{AtomicU64, Ordering},
};

use net::SessionId;
use uuid::Uuid;

use crate::AdmissionError;

static HOST_SERIAL: AtomicU64 = AtomicU64::new(0);

fn reserve_host(serial: &AtomicU64) -> Result<NonZeroU64, AdmissionError> {
    let previous = serial
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
            value.checked_add(1)
        })
        .map_err(|_| AdmissionError::IdentityExhausted)?;
    NonZeroU64::new(previous + 1).ok_or(AdmissionError::IdentityExhausted)
}

/// UUID 的高位标识本进程中的宿主，低位标识该宿主接纳的连接。
///
/// 两级序列均不回绕；跨进程的运行隔离由装配方提供的 `WorldRun` 和端点归属承担。
/// 本身份只用于连接消息，不承担跨进程持久身份或成员认证。
pub(crate) struct SessionSequence {
    host: NonZeroU64,
    next: Option<NonZeroU64>,
}

impl SessionSequence {
    pub(crate) fn new() -> Result<Self, AdmissionError> {
        let host = reserve_host(&HOST_SERIAL)?;
        Ok(Self {
            host,
            next: Some(NonZeroU64::MIN),
        })
    }

    #[cfg(test)]
    pub(crate) fn exhausted_fixture() -> Self {
        Self {
            host: NonZeroU64::MIN,
            next: None,
        }
    }

    pub(crate) fn next(&mut self) -> Option<SessionId> {
        let serial = self.next?;
        self.next = serial.checked_add(1);
        let encoded = (u128::from(self.host.get()) << 64) | u128::from(serial.get());
        Some(SessionId::new(Uuid::from_u128(encoded)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 两级序列直接编码，多个宿主和单个宿主连续接纳均不复用会话身份。
    #[test]
    fn host_and_connection_sequences_are_injective() {
        let mut first = SessionSequence::new().unwrap();
        let mut second = SessionSequence::new().unwrap();
        let a = first.next().unwrap();
        let b = first.next().unwrap();
        let c = second.next().unwrap();
        assert_ne!(a, b);
        assert_ne!(a, c);
        assert_ne!(b, c);
        assert_eq!(a.uuid().as_u128() >> 64, b.uuid().as_u128() >> 64);
    }

    // 宿主号的最大值只分配一次，随后明确返回启动错误，原子序列保持在最大值。
    #[test]
    fn the_process_host_sequence_reports_exhaustion_without_wrapping() {
        let serial = AtomicU64::new(u64::MAX - 1);
        assert_eq!(reserve_host(&serial).unwrap().get(), u64::MAX);
        assert!(matches!(
            reserve_host(&serial),
            Err(AdmissionError::IdentityExhausted)
        ));
        assert_eq!(serial.load(Ordering::Relaxed), u64::MAX);
    }

    // 最大连接序号可分配一次，随后明确耗尽，不回绕到旧身份。
    #[test]
    fn the_last_connection_identity_is_allocated_once() {
        let mut sequence = SessionSequence {
            host: NonZeroU64::MIN,
            next: NonZeroU64::new(u64::MAX),
        };
        assert_eq!(
            sequence.next().unwrap().uuid().as_u128(),
            (1_u128 << 64) | u128::from(u64::MAX)
        );
        assert!(sequence.next().is_none());
        assert!(sequence.next().is_none());
    }
}
