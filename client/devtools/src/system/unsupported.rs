use super::{
    super::model::{GpuAdapterMemory, ProcessMemory, Reading, Unavailable},
    worker::Provider,
};

pub(super) struct UnsupportedProvider;

impl Provider for UnsupportedProvider {
    fn process_memory(&mut self) -> Reading<ProcessMemory> {
        Reading::Unavailable(Unavailable::Unsupported(
            "OS process memory sampling currently requires Windows WMI".to_owned(),
        ))
    }

    fn gpu_memory(&mut self) -> Reading<Vec<GpuAdapterMemory>> {
        Reading::Unavailable(Unavailable::Unsupported(
            "GPU process memory sampling currently requires Windows WDDM counters".to_owned(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 尚未实现的平台显式不可用，不伪造零内存或全平台支持。
    #[test]
    fn unsupported_platform_reports_both_readings_as_unavailable() {
        let mut provider = UnsupportedProvider;
        assert!(matches!(
            provider.process_memory(),
            Reading::Unavailable(Unavailable::Unsupported(_))
        ));
        assert!(matches!(
            provider.gpu_memory(),
            Reading::Unavailable(Unavailable::Unsupported(_))
        ));
    }
}
