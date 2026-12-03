use std::{
    ffi::{OsStr, OsString},
    num::NonZeroU32,
    path::PathBuf,
};

use render::ShadingMode;
use terrain_display::NaturalView;

use super::{
    choices::{ContentInput, MESHERS, SHADINGS, SmokeScenario},
    smoke_args::SmokeArguments,
    view::ViewDistance,
};

/// 客户端入口参数，内容路径始终保留操作系统的原始表示。
#[derive(Debug, PartialEq)]
pub(crate) struct Options {
    pub content: ContentInput,
    pub world: Option<PathBuf>,
    pub walk: bool,
    pub smoke_frames: Option<NonZeroU32>,
    pub smoke_image: Option<PathBuf>,
    pub smoke_scenario: SmokeScenario,
    pub diagnostics: bool,
    pub diagnostics_report: Option<PathBuf>,
    pub debug_ui: bool,
    pub view_distance: ViewDistance,
    pub mesher: NaturalView,
    pub shading: ShadingMode,
}

impl Options {
    /// 解析不含程序名的参数，帮助请求由入口打印用法。
    pub(crate) fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Option<Self>, String> {
        let mut args = args.into_iter();
        let mut packs = Vec::new();
        let mut compiled = None;
        let mut world = None;
        let mut walk = false;
        let mut shading = None;
        let mut smoke = SmokeArguments::default();
        let mut diagnostics = DiagnosticsArguments::default();
        let mut view_distance = None;
        let mut mesher = None;
        while let Some(argument) = args.next() {
            if smoke.parse_option(&argument, &mut args)?
                || diagnostics.parse_option(&argument, &mut args)?
            {
                continue;
            }
            match argument.to_str() {
                Some("--help") => return Ok(None),
                Some("--pack") => {
                    packs.push(PathBuf::from(option_value(&mut args, "--pack")?));
                }
                Some("--content") => {
                    if compiled.is_some() {
                        return Err("--content 不能重复指定".to_owned());
                    }
                    compiled = Some(PathBuf::from(option_value(&mut args, "--content")?));
                }
                Some("--world") => {
                    if world.is_some() {
                        return Err("--world 不能重复指定".to_owned());
                    }
                    world = Some(PathBuf::from(option_value(&mut args, "--world")?));
                }
                Some("--walk") => {
                    if walk {
                        return Err("--walk 不能重复指定".to_owned());
                    }
                    walk = true;
                }
                Some("--shading") => {
                    if shading.is_some() {
                        return Err("--shading 不能重复指定".to_owned());
                    }
                    let value = option_value(&mut args, "--shading")?;
                    shading = Some(named_choice(SHADINGS.into_iter(), "--shading", &value)?);
                }
                Some("--mesher") => {
                    if mesher.is_some() {
                        return Err("--mesher 不能重复指定".to_owned());
                    }
                    let value = option_value(&mut args, "--mesher")?;
                    mesher = Some(named_choice(
                        MESHERS.iter().map(|choice| (choice.name, choice.mode)),
                        "--mesher",
                        &value,
                    )?);
                }
                Some("--view-distance") => {
                    if view_distance.is_some() {
                        return Err("--view-distance 不能重复指定".to_owned());
                    }
                    let value = option_value(&mut args, "--view-distance")?;
                    let meters = value
                        .to_str()
                        .and_then(|text| text.parse::<f64>().ok())
                        .ok_or_else(|| {
                            format!("--view-distance 不是有效米数：{}", value.display())
                        })?;
                    view_distance = Some(ViewDistance::new(meters)?);
                }
                _ => {
                    return Err(format!(
                        "未知选项：{}，使用 --help 查看用法",
                        argument.display()
                    ));
                }
            }
        }
        smoke.validate()?;
        validate_modes(walk, &smoke, &diagnostics)?;
        let content = resolve_content(packs, compiled)?;
        Ok(Some(Self {
            content,
            world,
            walk,
            smoke_frames: smoke.frames,
            smoke_image: smoke.image,
            smoke_scenario: smoke.scenario.unwrap_or_default(),
            diagnostics: diagnostics.console,
            diagnostics_report: diagnostics.report,
            debug_ui: diagnostics.workspace,
            view_distance: view_distance.unwrap_or_default(),
            mesher: mesher.unwrap_or_default(),
            shading: shading.unwrap_or_default(),
        }))
    }
}

fn validate_modes(
    walk: bool,
    smoke: &SmokeArguments,
    diagnostics: &DiagnosticsArguments,
) -> Result<(), String> {
    if walk && smoke.frames.is_some() {
        return Err("--walk 用于交互式世界，不能与 --smoke-frames 同用".to_owned());
    }
    if diagnostics.workspace && smoke.frames.is_some() {
        return Err(
            "--debug-ui 不能与 --smoke-frames 同时使用，网格回读验收不包含调试 UI 像素".to_owned(),
        );
    }
    Ok(())
}

/// 诊断启动控制独立解析，不让工作区 feature 限制渗入游戏与内容参数。
#[derive(Default)]
struct DiagnosticsArguments {
    console: bool,
    report: Option<PathBuf>,
    workspace: bool,
}

impl DiagnosticsArguments {
    fn parse_option(
        &mut self,
        argument: &OsStr,
        args: &mut impl Iterator<Item = OsString>,
    ) -> Result<bool, String> {
        match argument.to_str() {
            Some("--debug-ui") => {
                if !cfg!(feature = "devtools") {
                    return Err("--debug-ui 需要启用 devtools feature".to_owned());
                }
                if self.workspace {
                    return Err("--debug-ui 不能重复指定".to_owned());
                }
                self.workspace = true;
            }
            Some("--diagnostics-report") => {
                if self.report.is_some() {
                    return Err("--diagnostics-report 不能重复指定".to_owned());
                }
                self.report = Some(PathBuf::from(option_value(args, "--diagnostics-report")?));
            }
            Some("--diagnostics") => {
                if self.console {
                    return Err("--diagnostics 不能重复指定".to_owned());
                }
                self.console = true;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}

fn resolve_content(
    mut packs: Vec<PathBuf>,
    compiled: Option<PathBuf>,
) -> Result<ContentInput, String> {
    match compiled {
        Some(path) if packs.is_empty() => Ok(ContentInput::Compiled(path)),
        Some(_) => Err("--content 与 --pack 不能同时指定".to_owned()),
        None => {
            if packs.is_empty() {
                packs.push(PathBuf::from("content/verdantor.base"));
            }
            Ok(ContentInput::Packs(packs))
        }
    }
}

fn named_choice<T: Copy>(
    choices: impl Iterator<Item = (&'static str, T)> + Clone,
    option: &str,
    value: &OsStr,
) -> Result<T, String> {
    choices
        .clone()
        .find(|(name, _)| value == *name)
        .map(|(_, mode)| mode)
        .ok_or_else(|| {
            let names = choices.map(|(name, _)| name).collect::<Vec<_>>().join("|");
            format!("{option} 必须是 {names}，实际为 {}", value.display())
        })
}

pub(super) fn option_value(
    args: &mut impl Iterator<Item = OsString>,
    option: &str,
) -> Result<OsString, String> {
    let value = args.next().ok_or_else(|| format!("{option} 缺少参数值"))?;
    if value.is_empty() || value.as_encoded_bytes().starts_with(b"--") {
        return Err(format!("{option} 缺少参数值，实际为 {}", value.display()));
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    // 交互行走唯有显式选择才启用，并保留飞行冒烟和存档入口的既有行为。
    #[test]
    fn walking_is_an_explicit_mode_for_temporary_and_saved_worlds() {
        assert!(!Options::parse([]).unwrap().unwrap().walk);
        assert!(
            Options::parse([OsString::from("--walk")])
                .unwrap()
                .unwrap()
                .walk
        );
        let saved = Options::parse(["--walk", "--world", "world"].map(OsString::from))
            .unwrap()
            .unwrap();
        assert!(saved.walk);
        assert_eq!(saved.world.as_deref(), Some(std::path::Path::new("world")));
        for args in [
            vec!["--walk", "--smoke-frames", "1"],
            vec!["--walk", "--walk"],
        ] {
            assert!(
                Options::parse(args.into_iter().map(OsString::from))
                    .unwrap_err()
                    .contains("--walk")
            );
        }
    }

    // 未知或重复的显示模式参数返回明确诊断。
    #[test]
    fn unknown_or_duplicate_mesher_arguments_are_rejected() {
        for args in [
            vec!["--mesher", "unknown"],
            vec!["--mesher", "sn", "--mesher", "mc"],
            vec!["--mesher", "cubes", "--mesher", "cubes"],
        ] {
            let error = Options::parse(args.into_iter().map(OsString::from)).unwrap_err();
            assert!(error.contains("--mesher"));
        }
    }

    // 编译内容使用独立入口，并拒绝混入源包或第二份产物。
    #[test]
    fn compiled_content_rejects_pack_or_duplicate_inputs() {
        let options = Options::parse(["--content", "target/内容.json"].map(OsString::from))
            .unwrap()
            .unwrap();
        assert_eq!(
            options.content,
            ContentInput::Compiled(PathBuf::from("target/内容.json"))
        );
        for args in [
            vec!["--content", "a.json", "--pack", "base"],
            vec!["--pack", "base", "--content", "a.json"],
            vec!["--content", "a.json", "--content", "b.json"],
        ] {
            assert!(
                Options::parse(args.into_iter().map(OsString::from))
                    .unwrap_err()
                    .contains("--content")
            );
        }
    }

    // 诊断报告独立于 UI 和控制台启用，并校验路径参数的完整性与唯一性。
    #[test]
    fn diagnostics_report_does_not_require_the_ui_or_console() {
        let options = Options::parse(["--diagnostics-report", "report.json"].map(OsString::from))
            .unwrap()
            .unwrap();
        assert_eq!(
            options.diagnostics_report,
            Some(PathBuf::from("report.json"))
        );
        assert!(!options.debug_ui);
        assert!(!options.diagnostics);
        for arguments in [
            vec!["--diagnostics-report"],
            vec!["--diagnostics-report", ""],
            vec![
                "--diagnostics-report",
                "a.json",
                "--diagnostics-report",
                "b.json",
            ],
        ] {
            assert!(Options::parse(arguments.into_iter().map(OsString::from)).is_err());
        }
    }

    // 调试 UI 显式启用且受 devtools 特性约束，并与网格冒烟模式互斥。
    #[test]
    fn debug_ui_is_opt_in_and_excluded_from_mesh_smoke() {
        assert!(!Options::parse([]).unwrap().unwrap().debug_ui);
        let parsed = Options::parse([OsString::from("--debug-ui")]);
        if cfg!(feature = "devtools") {
            assert!(parsed.unwrap().unwrap().debug_ui);
        } else {
            assert!(parsed.unwrap_err().contains("devtools"));
        }
        assert!(Options::parse(["--debug-ui", "--smoke-frames", "1"].map(OsString::from)).is_err());
        assert!(Options::parse(["--debug-ui", "--debug-ui"].map(OsString::from)).is_err());
    }

    // 无参数启动使用基础内容包及默认视图，冒烟和调试选项保持关闭。
    #[test]
    fn default_options_use_the_base_pack_without_smoke_or_debugging() {
        let options = Options::parse([]).unwrap().unwrap();
        assert_eq!(
            options,
            Options {
                content: ContentInput::Packs(vec![PathBuf::from("content/verdantor.base")]),
                world: None,
                walk: false,
                smoke_frames: None,
                smoke_image: None,
                smoke_scenario: SmokeScenario::Stationary,
                diagnostics: false,
                diagnostics_report: None,
                debug_ui: false,
                view_distance: ViewDistance::default(),
                mesher: NaturalView::default(),
                shading: ShadingMode::Content,
            }
        );
    }

    // --world 保留存档目录路径，并拒绝重复或缺少参数值。
    #[test]
    fn world_directory_preserves_path_and_rejects_duplicate_or_missing() {
        let options = Options::parse(["--world", ".local/saves/demo"].map(OsString::from))
            .unwrap()
            .unwrap();
        assert_eq!(options.world, Some(PathBuf::from(".local/saves/demo")));
        for args in [
            vec!["--world"],
            vec!["--world", ""],
            vec!["--world", "a", "--world", "b"],
        ] {
            assert!(
                Options::parse(args.into_iter().map(OsString::from))
                    .unwrap_err()
                    .contains("--world")
            );
        }
    }

    // 显式内容包按输入顺序保留原始路径，构成完整的包列表。
    #[test]
    fn explicit_packs_preserve_paths_and_order_without_defaults() {
        let options = Options::parse(["--pack", "基础 包", "--pack", "patch"].map(OsString::from))
            .unwrap()
            .unwrap();
        assert_eq!(
            options.content,
            ContentInput::Packs(vec![PathBuf::from("基础 包"), PathBuf::from("patch")])
        );
    }

    // 帮助请求返回空启动配置。
    #[test]
    fn help_returns_no_startup_options() {
        assert_eq!(Options::parse([OsString::from("--help")]), Ok(None));
    }

    // 未知选项诊断保留原始参数。
    #[test]
    fn unknown_options_report_the_original_argument() {
        let error = Options::parse([OsString::from("--unknown")]).unwrap_err();
        assert!(error.contains("未知选项") && error.contains("--unknown"));
    }

    // 需要值的选项在缺值时准确标识对应选项。
    #[test]
    fn missing_values_identify_their_options() {
        for option in [
            "--pack",
            "--content",
            "--shading",
            "--smoke-frames",
            "--smoke-scenario",
            "--view-distance",
            "--mesher",
        ] {
            let error = Options::parse([OsString::from(option)]).unwrap_err();
            assert!(error.contains(option) && error.contains("缺少参数值"));
        }
    }

    // 路径位置遇到后续选项时报告原路径选项缺值。
    #[test]
    fn following_options_are_rejected_as_pack_paths() {
        let error = Options::parse(["--pack", "--help"].map(OsString::from)).unwrap_err();
        assert!(error.contains("--pack") && error.contains("缺少参数值"));
    }

    // 空路径触发对应选项的缺值诊断。
    #[test]
    fn empty_pack_paths_report_a_missing_value() {
        let error = Options::parse(["--pack", ""].map(OsString::from)).unwrap_err();
        assert!(error.contains("--pack") && error.contains("缺少参数值"));
    }

    // 内容路径保留 Windows 原生 UTF-16 中的非 Unicode 单元。
    #[cfg(windows)]
    #[test]
    fn content_paths_preserve_native_windows_encoding() {
        use std::os::windows::ffi::OsStringExt;

        let path = OsString::from_wide(&[0xD800, 0x0061]);
        let options = Options::parse([OsString::from("--pack"), path.clone()])
            .unwrap()
            .unwrap();
        assert_eq!(
            options.content,
            ContentInput::Packs(vec![PathBuf::from(path)])
        );
    }

    // 内容路径保留 Unix 文件名中的非 UTF-8 字节。
    #[cfg(unix)]
    #[test]
    fn content_paths_preserve_native_unix_encoding() {
        use std::os::unix::ffi::OsStringExt;

        let path = OsString::from_vec(vec![0xFF, b'a']);
        let options = Options::parse([OsString::from("--pack"), path.clone()])
            .unwrap()
            .unwrap();
        assert_eq!(
            options.content,
            ContentInput::Packs(vec![PathBuf::from(path)])
        );
    }
}
