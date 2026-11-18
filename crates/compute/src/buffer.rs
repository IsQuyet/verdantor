use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::Arc,
};

use crate::{executor::State, panic_message};

/// 私有缓冲单独拥有清理边界，不能让 Vec 的多元素析构触发连续 panic。
pub(crate) struct ScratchValue<S> {
    value: Option<S>,
    state: Arc<State>,
}

impl<S> ScratchValue<S> {
    pub(crate) fn new(value: S, state: Arc<State>) -> Self {
        Self {
            value: Some(value),
            state,
        }
    }
    pub(crate) fn get_mut(&mut self) -> Option<&mut S> {
        self.value.as_mut()
    }

    pub(crate) fn discard(mut self) -> Option<String> {
        self.value.take().and_then(drop_value)
    }
}

impl<S> Drop for ScratchValue<S> {
    fn drop(&mut self) {
        if let Some(value) = self.value.take()
            && let Some(message) = drop_value(value)
        {
            self.state.cleanup_failed(message);
        }
    }
}

fn drop_value<S>(value: S) -> Option<String> {
    catch_unwind(AssertUnwindSafe(|| drop(value)))
        .err()
        .map(panic_message)
}
