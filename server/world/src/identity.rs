use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_GENERATION_OWNER_ID: AtomicU64 = AtomicU64::new(1);

/// 仅用于本进程性能剖析的生成驻留实例身份。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GenerationOwnerId(u64);

impl GenerationOwnerId {
    pub(crate) fn allocate() -> Option<Self> {
        allocate_from(&NEXT_GENERATION_OWNER_ID)
    }
}

fn allocate_from(sequence: &AtomicU64) -> Option<GenerationOwnerId> {
    let mut current = sequence.load(Ordering::Relaxed);
    loop {
        if current == 0 {
            return None;
        }
        // 零作为已耗尽标记，不会作为有效身份返回。
        let next = current.checked_add(1).unwrap_or_default();
        match sequence.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Some(GenerationOwnerId(current)),
            Err(actual) => current = actual,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 最大身份只分配一次，后续请求明确返回不可用且序号保持耗尽标记。
    #[test]
    fn owner_identity_exhaustion_does_not_wrap_or_repeat() {
        let sequence = AtomicU64::new(u64::MAX);

        assert_eq!(allocate_from(&sequence), Some(GenerationOwnerId(u64::MAX)));
        assert_eq!(sequence.load(Ordering::Relaxed), 0);
        assert_eq!(allocate_from(&sequence), None);
        assert_eq!(allocate_from(&sequence), None);
    }
}
