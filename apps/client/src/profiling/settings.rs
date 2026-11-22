use std::{ffi::OsStr, time::Duration};

use uuid::Uuid;

use crate::{error::ProfilingError, limits::PROFILING_MAX_CONNECT_WAIT_MS};

use super::contract::{CAPTURE_ID_ENV, CONNECT_WAIT_ENV};

pub(super) struct Settings {
    pub(super) capture_id: Uuid,
    pub(super) connect_wait: Option<Duration>,
}

impl Settings {
    pub(super) fn from_env() -> Result<Self, ProfilingError> {
        let capture_id = std::env::var_os(CAPTURE_ID_ENV);
        let wait = std::env::var_os(CONNECT_WAIT_ENV);
        Self::parse(capture_id.as_deref(), wait.as_deref())
    }

    fn parse(capture_id: Option<&OsStr>, wait: Option<&OsStr>) -> Result<Self, ProfilingError> {
        if wait.is_some() && capture_id.is_none() {
            return Err(ProfilingError::WaitWithoutCaptureId);
        }
        let capture_id = capture_id.map_or_else(
            || Ok(Uuid::new_v4()),
            |raw| {
                let value = raw
                    .to_str()
                    .ok_or(ProfilingError::NonUnicodeEnvironment(CAPTURE_ID_ENV))?;
                Uuid::parse_str(value).map_err(ProfilingError::CaptureId)
            },
        )?;
        let connect_wait = wait
            .map(|raw| {
                let value = raw
                    .to_str()
                    .ok_or(ProfilingError::NonUnicodeEnvironment(CONNECT_WAIT_ENV))?;
                let milliseconds = value.parse::<u64>().map_err(ProfilingError::WaitValue)?;
                if milliseconds == 0 || milliseconds > PROFILING_MAX_CONNECT_WAIT_MS {
                    return Err(ProfilingError::WaitRange(milliseconds));
                }
                Ok(Duration::from_millis(milliseconds))
            })
            .transpose()?;
        Ok(Self {
            capture_id,
            connect_wait,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 自动采集身份完整保留，等待时长在已声明范围内解释。
    #[test]
    fn automatic_capture_preserves_identity_and_wait_duration() {
        let id = Uuid::from_u128(7).to_string();
        let settings = Settings::parse(Some(OsStr::new(&id)), Some(OsStr::new("1000"))).unwrap();
        assert_eq!(settings.capture_id, Uuid::from_u128(7));
        assert_eq!(settings.connect_wait, Some(Duration::from_secs(1)));
    }

    // 手动运行按需连接，不因缺少采集器停住应用。
    #[test]
    fn manual_capture_does_not_require_a_collector() {
        let settings = Settings::parse(None, None).unwrap();
        assert!(settings.connect_wait.is_none());
    }

    // 等待必须绑定调用方提供的身份，便于核对采到的是本次进程。
    #[test]
    fn wait_requires_an_explicit_capture_identity() {
        assert!(matches!(
            Settings::parse(None, Some(OsStr::new("1000"))),
            Err(ProfilingError::WaitWithoutCaptureId)
        ));
    }

    // 无效身份被拒绝，不能静默换成另一个随机会话。
    #[test]
    fn invalid_capture_identity_is_rejected() {
        assert!(matches!(
            Settings::parse(Some(OsStr::new("invalid")), None),
            Err(ProfilingError::CaptureId(_))
        ));
    }

    // 零等待和超出限额的值均保留为输入错误，不截断成可接受时长。
    #[test]
    fn wait_outside_the_declared_range_is_rejected() {
        let id = Uuid::nil().to_string();
        for wait in [0, PROFILING_MAX_CONNECT_WAIT_MS + 1] {
            assert!(matches!(
                Settings::parse(Some(OsStr::new(&id)), Some(OsStr::new(&wait.to_string()))),
                Err(ProfilingError::WaitRange(_))
            ));
        }
    }
}
