use std::{
    any::Any,
    panic::{AssertUnwindSafe, catch_unwind},
};

/// 把已捕获的 panic 载荷转换为诊断，不将普通业务错误包装成 panic。
///
/// 非字符串载荷的析构若再次 panic，会报告清理故障。二级载荷若仍是未知类型，
/// 不再执行其析构，避免诊断路径发生第三次异常。诊断会明确说明二级载荷未完成清理。
#[must_use]
pub fn panic_message(payload: Box<dyn Any + Send>) -> String {
    match payload.downcast::<String>() {
        Ok(message) => *message,
        Err(payload) => match payload.downcast::<&'static str>() {
            Ok(message) => (*message).to_owned(),
            Err(payload) => match catch_unwind(AssertUnwindSafe(|| drop(payload))) {
                Ok(()) => "捕获到非字符串 panic".to_owned(),
                Err(nested) => {
                    if discard_known(nested) {
                        "捕获到非字符串 panic，载荷清理时再次 panic".to_owned()
                    } else {
                        "捕获到非字符串 panic，载荷清理再次失败，已放弃析构未知二级载荷".to_owned()
                    }
                }
            },
        },
    }
}

fn discard_known(payload: Box<dyn Any + Send>) -> bool {
    match payload.downcast::<String>() {
        Ok(message) => {
            drop(message);
            true
        }
        Err(payload) => match payload.downcast::<&'static str>() {
            Ok(_) => true,
            Err(payload) => {
                std::mem::forget(payload);
                false
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct BadPayload;
    impl Drop for BadPayload {
        fn drop(&mut self) {
            panic!("载荷析构故障");
        }
    }

    // 非字符串载荷清理的再次异常不会逃出诊断边界。
    #[test]
    fn secondary_payload_cleanup_panics_stay_inside_the_diagnostic_boundary() {
        let message = panic_message(Box::new(BadPayload));
        assert!(message.contains("载荷清理时再次 panic"));
        assert_eq!(panic_message(Box::new(7_u8)), "捕获到非字符串 panic");
    }

    struct Secondary;
    impl Drop for Secondary {
        fn drop(&mut self) {
            panic!("不应再次析构未知二级载荷");
        }
    }
    struct UnknownSecondary;
    impl Drop for UnknownSecondary {
        fn drop(&mut self) {
            std::panic::panic_any(Secondary);
        }
    }

    // 未知二级载荷明确放弃清理而不触发第三次异常。
    #[test]
    fn unknown_secondary_payloads_are_retained_without_triggering_a_third_panic() {
        let message = panic_message(Box::new(UnknownSecondary));
        assert!(message.contains("已放弃析构未知二级载荷"));
    }
}
