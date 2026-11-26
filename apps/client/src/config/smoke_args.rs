use std::{
    ffi::{OsStr, OsString},
    num::NonZeroU32,
    path::PathBuf,
};

use super::{choices::SmokeScenario, cli::option_value};

/// 先保留显式提供的冒烟选项，再统一检查它们对有界运行的依赖。
#[derive(Default)]
pub(super) struct SmokeArguments {
    pub frames: Option<NonZeroU32>,
    pub image: Option<PathBuf>,
    pub scenario: Option<SmokeScenario>,
}

impl SmokeArguments {
    pub(super) fn parse_option(
        &mut self,
        argument: &OsStr,
        args: &mut impl Iterator<Item = OsString>,
    ) -> Result<bool, String> {
        match argument.to_str() {
            Some("--smoke-scenario") => {
                if self.scenario.is_some() {
                    return Err("--smoke-scenario 不能重复指定".to_owned());
                }
                let value = option_value(args, "--smoke-scenario")?;
                self.scenario = Some(match value.to_str() {
                    Some("stationary") => SmokeScenario::Stationary,
                    Some("fly-switch") => SmokeScenario::FlySwitch,
                    _ => {
                        return Err(format!(
                            "--smoke-scenario 必须是 stationary|fly-switch，实际为 {}",
                            value.display()
                        ));
                    }
                });
            }
            Some("--smoke-image") => {
                if self.image.is_some() {
                    return Err("--smoke-image 不能重复指定".to_owned());
                }
                let path = PathBuf::from(option_value(args, "--smoke-image")?);
                let is_png = path
                    .extension()
                    .and_then(|extension| extension.to_str())
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("png"));
                if !is_png {
                    return Err(format!(
                        "--smoke-image 必须使用 .png 扩展名，实际为 {}",
                        path.display()
                    ));
                }
                self.image = Some(path);
            }
            Some("--smoke-frames") => {
                if self.frames.is_some() {
                    return Err("--smoke-frames 不能重复指定".to_owned());
                }
                let value = option_value(args, "--smoke-frames")?;
                self.frames = Some(
                    value
                        .to_str()
                        .and_then(|text| text.parse::<NonZeroU32>().ok())
                        .ok_or_else(|| {
                            format!(
                                "--smoke-frames 必须是 1..={} 的正整数，实际为 {}",
                                u32::MAX,
                                value.display()
                            )
                        })?,
                );
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    pub(super) fn validate(&self) -> Result<(), String> {
        for (option, configured) in [
            ("--smoke-scenario", self.scenario.is_some()),
            ("--smoke-image", self.image.is_some()),
        ] {
            if configured && self.frames.is_none() {
                return Err(format!("{option} 需要同时指定 --smoke-frames"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Options;

    // 最小正整数冒烟帧数可以解析为非零帧数。
    #[test]
    fn smoke_frames_accept_the_smallest_positive_count() {
        let options = Options::parse(["--smoke-frames", "1"].map(OsString::from))
            .unwrap()
            .unwrap();
        assert_eq!(options.smoke_frames, Some(NonZeroU32::MIN));
    }

    // 最大 u32 值仍属于有效的非零冒烟帧数范围。
    #[test]
    fn smoke_frames_accept_the_full_nonzero_range() {
        let options = Options::parse([
            OsString::from("--smoke-frames"),
            OsString::from(u32::MAX.to_string()),
        ])
        .unwrap()
        .unwrap();
        assert_eq!(options.smoke_frames, NonZeroU32::new(u32::MAX));
    }

    // 零、负数、非整数及溢出的冒烟帧数统一返回正整数诊断。
    #[test]
    fn invalid_smoke_frame_counts_are_rejected() {
        for value in ["0", "-1", "1.5", "abc", "4294967296"] {
            let error = Options::parse(["--smoke-frames", value].map(OsString::from)).unwrap_err();
            assert!(error.contains("--smoke-frames") && error.contains("正整数"));
        }
    }

    // 重复指定冒烟帧数返回明确错误。
    #[test]
    fn duplicate_smoke_frame_counts_are_rejected() {
        let error =
            Options::parse(["--smoke-frames", "1", "--smoke-frames", "2"].map(OsString::from))
                .unwrap_err();
        assert!(error.contains("不能重复指定"));
    }

    // 场景选择依赖有界冒烟，未知与重复测量选项均拒绝。
    #[test]
    fn measurement_scenarios_require_bounded_smoke_and_valid_options() {
        for (name, scenario) in [
            ("stationary", SmokeScenario::Stationary),
            ("fly-switch", SmokeScenario::FlySwitch),
        ] {
            let options = Options::parse(
                [
                    "--smoke-frames",
                    "2",
                    "--smoke-scenario",
                    name,
                    "--diagnostics",
                ]
                .map(OsString::from),
            )
            .unwrap()
            .unwrap();
            assert_eq!(options.smoke_scenario, scenario);
            assert!(options.diagnostics);
        }
        for args in [
            vec!["--smoke-scenario", "stationary"],
            vec!["--smoke-frames", "1", "--smoke-scenario", "unknown"],
            vec![
                "--smoke-frames",
                "1",
                "--smoke-scenario",
                "stationary",
                "--smoke-scenario",
                "fly-switch",
            ],
            vec!["--diagnostics", "--diagnostics"],
        ] {
            assert!(Options::parse(args.into_iter().map(OsString::from)).is_err());
        }
    }

    // 文件输出只能附属于有界冒烟，单独指定不能触发运行或文件副作用。
    #[test]
    fn smoke_image_requires_smoke_frames() {
        let error =
            Options::parse(["--smoke-image", "capture.png"].map(OsString::from)).unwrap_err();
        assert!(error.contains("--smoke-image") && error.contains("--smoke-frames"));
        assert!(Options::parse([]).unwrap().unwrap().smoke_image.is_none());
    }

    // 扩展名仅做 ASCII 大小写不敏感校验，不规范化或改写原始路径。
    #[test]
    fn smoke_image_accepts_png_and_preserves_path() {
        for value in [
            "测量 证据.png",
            "target/capture.PNG",
            "./target/../capture.pNg",
        ] {
            let options =
                Options::parse(["--smoke-image", value, "--smoke-frames", "1"].map(OsString::from))
                    .unwrap()
                    .unwrap();
            assert_eq!(
                options.smoke_image.unwrap().into_os_string(),
                OsString::from(value)
            );
        }
    }

    // 非 PNG、重复选项和缺值均明确指出 --smoke-image，不吞掉后续选项。
    #[test]
    fn smoke_image_rejects_invalid_repeated_or_missing_values() {
        for value in [
            "capture",
            ".png",
            "capture.jpg",
            "capture.png.exe",
            "capture.png/child",
            "capture.png ",
        ] {
            let error =
                Options::parse(["--smoke-frames", "1", "--smoke-image", value].map(OsString::from))
                    .unwrap_err();
            assert!(
                error.contains("--smoke-image") && error.contains("扩展名"),
                "{error}"
            );
        }
        for args in [
            vec!["--smoke-frames", "1", "--smoke-image"],
            vec!["--smoke-frames", "1", "--smoke-image", "--mesher", "sn"],
            vec!["--smoke-frames", "1", "--smoke-image", ""],
        ] {
            let error = Options::parse(args.into_iter().map(OsString::from)).unwrap_err();
            assert!(
                error.contains("--smoke-image") && error.contains("缺少参数值"),
                "{error}"
            );
        }
        let error = Options::parse(
            [
                "--smoke-frames",
                "1",
                "--smoke-image",
                "a.png",
                "--smoke-image",
                "b.png",
            ]
            .map(OsString::from),
        )
        .unwrap_err();
        assert!(error.contains("--smoke-image") && error.contains("不能重复"));
    }

    // Windows 原始 UTF-16 路径即使包含非 Unicode 单元也不经过有损转换。
    #[cfg(windows)]
    #[test]
    fn smoke_image_preserves_non_utf8_native_path() {
        use std::os::windows::ffi::OsStringExt;

        let path = OsString::from_wide(&[0xD800, 0x0061, 0x002E, 0x0050, 0x004E, 0x0047]);
        let options = Options::parse([
            OsString::from("--smoke-frames"),
            OsString::from("1"),
            OsString::from("--smoke-image"),
            path.clone(),
        ])
        .unwrap()
        .unwrap();
        assert_eq!(options.smoke_image.unwrap().into_os_string(), path);
    }

    // Unix 原始字节路径只校验 PNG 后缀，文件名的非 UTF-8 字节原样保留。
    #[cfg(unix)]
    #[test]
    fn smoke_image_preserves_non_utf8_native_path() {
        use std::os::unix::ffi::OsStringExt;

        let path = OsString::from_vec(vec![0xFF, b'a', b'.', b'p', b'n', b'g']);
        let options = Options::parse([
            OsString::from("--smoke-frames"),
            OsString::from("1"),
            OsString::from("--smoke-image"),
            path.clone(),
        ])
        .unwrap()
        .unwrap();
        assert_eq!(options.smoke_image.unwrap().into_os_string(), path);
    }
}
