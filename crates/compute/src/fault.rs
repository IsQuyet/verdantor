use std::any::Any;

/// 把已捕获的 panic 载荷转换为诊断，不将普通业务错误包装成 panic。
#[must_use]
pub fn panic_message(payload: Box<dyn Any + Send>) -> String {
    match payload.downcast::<String>() {
        Ok(message) => *message,
        Err(payload) => match payload.downcast::<&'static str>() {
            Ok(message) => (*message).to_owned(),
            Err(_) => "捕获到非字符串 panic".to_owned(),
        },
    }
}
