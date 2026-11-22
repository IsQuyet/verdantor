//! 两个提取基准共享的可选 Tracy 入口。

#[cfg(feature = "tracy")]
pub(super) fn install_tracy() -> std::io::Result<()> {
    use std::{
        io, thread,
        time::{Duration, Instant},
    };
    use tracing_subscriber::{fmt::format::DefaultFields, layer::SubscriberExt};

    struct Config(DefaultFields);

    impl tracing_tracy::Config for Config {
        type Formatter = DefaultFields;

        fn formatter(&self) -> &Self::Formatter {
            &self.0
        }

        fn stack_depth(&self, _: &tracing::Metadata<'_>) -> u16 {
            0
        }

        fn format_fields_in_zone_name(&self) -> bool {
            false
        }
    }

    let subscriber = tracing_subscriber::registry()
        .with(tracing_tracy::TracyLayer::new(Config(DefaultFields::new())));
    tracing::subscriber::set_global_default(subscriber).map_err(io::Error::other)?;
    let deadline = Instant::now() + Duration::from_secs(30);
    while !tracing_tracy::client::Client::is_connected() {
        if Instant::now() >= deadline {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "Tracy collector 在 30 秒内未连接，基准未开始",
            ));
        }
        thread::sleep(Duration::from_millis(10));
    }
    Ok(())
}
