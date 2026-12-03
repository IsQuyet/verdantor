use crate::{GpuAdapterMemory, ProcessMemory, SampleError, worker::Provider};

pub(super) struct UnsupportedProvider;

impl Provider for UnsupportedProvider {
    fn process_memory(&mut self) -> Result<ProcessMemory, SampleError> {
        Err(SampleError::Unsupported(
            "OS process memory sampling currently requires Windows WMI".to_owned(),
        ))
    }

    fn gpu_memory(&mut self) -> Result<Vec<GpuAdapterMemory>, SampleError> {
        Err(SampleError::Unsupported(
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
            Err(SampleError::Unsupported(_))
        ));
        assert!(matches!(
            provider.gpu_memory(),
            Err(SampleError::Unsupported(_))
        ));
    }
}
