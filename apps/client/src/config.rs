use std::{
    ffi::{OsStr, OsString},
    num::{NonZeroU32, NonZeroUsize},
    path::PathBuf,
};

use bevy::input::keyboard::KeyCode;
use mesh::{NATURAL_HALO, NaturalMethod};
use render::{NaturalView, ShadingMode};

use space::{CELL_EDGE_METERS, CHUNK_EDGE, CHUNK_EDGE_U8};

/// CPU 显示结果的显式逻辑载荷上限，不预先分配对应内存。
pub(crate) const DISPLAY_MESH_BYTES: usize = 4 * 1024 * 1024 * 1024;
/// 单个在途构建的载荷与 contact 动态工作集上限，与已安装总量分开。
pub(crate) const DISPLAY_BUILD_BYTES: usize = 128 * 1024 * 1024;
/// 场景独占网格资产组的显式逻辑上限，不是驱动物理显存保证。
pub(crate) const SCENE_ASSET_BYTES: usize = 2 * 1024 * 1024 * 1024;
/// 大订阅的有界协议等待，不表示可接受的加载或帧时间。
pub(crate) const MAX_WAIT: std::time::Duration = std::time::Duration::from_mins(2);
/// 当前自由相机不要求保留输入范围外的额外区域。
pub(crate) const DEFAULT_RETENTION_EXTRA: u32 = 0;

#[expect(
    clippy::cast_precision_loss,
    reason = "Chunk 边长是可由 f64 精确表示的二次幂"
)]
const CHUNK_METERS: f64 = CHUNK_EDGE as f64 * CELL_EDGE_METERS;
pub(crate) const MAX_VIEW_METERS: f64 = 128.0;

/// 自然网格所需采样边带换算为完整 Chunk 数，向上覆盖跨块输入。
pub(crate) const fn required_input_halo_chunks() -> u8 {
    let whole_chunks = NATURAL_HALO / CHUNK_EDGE_U8;
    let remaining = NATURAL_HALO % CHUNK_EDGE_U8;
    whole_chunks + if remaining == 0 { 0 } else { 1 }
}

/// 请求距离与由它派生的整块半径，只能通过受检构造建立。
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ViewDistance {
    meters: f64,
    radius: usize,
}

impl Default for ViewDistance {
    fn default() -> Self {
        let radius = 8_u8;
        Self {
            meters: f64::from(radius) * CHUNK_METERS,
            radius: usize::from(radius),
        }
    }
}

impl ViewDistance {
    pub(crate) fn new(meters: f64) -> Result<Self, String> {
        if !meters.is_finite() || meters <= 0.0 || meters > MAX_VIEW_METERS {
            return Err(format!(
                "--view-distance 必须是大于 0 且不超过 {MAX_VIEW_METERS} 的有限米数"
            ));
        }
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "已校验米数，按当前 Chunk 尺寸取整后的半径位于 1..=8"
        )]
        // 极小正有限值相除可能下溢为零，但请求仍须至少覆盖相机所在块的一层。
        let radius = (meters / CHUNK_METERS).ceil().max(1.0) as usize;
        Ok(Self { meters, radius })
    }

    pub(crate) const fn meters(self) -> f64 {
        self.meters
    }

    pub(crate) const fn radius(self) -> usize {
        self.radius
    }

    pub(crate) const fn display_chunks(self) -> usize {
        (2 * self.radius + 1).pow(3)
    }

    pub(crate) fn input_chunks(self) -> usize {
        let input_radius = self.radius + usize::from(required_input_halo_chunks());
        (2 * input_radius + 1).pow(3)
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SmokeScenario {
    #[default]
    Stationary,
    FlySwitch,
}

pub(crate) const CONTENT_GPU_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const CONTENT_GPU_VERSIONS: usize = 2;
pub(crate) const UPLOAD_BYTES: usize = 80 * 1024 * 1024;

const SHADINGS: [(&str, ShadingMode); 2] = [
    ("content", ShadingMode::Content),
    ("geometry", ShadingMode::Geometry),
];

pub(crate) fn shading_names() -> String {
    SHADINGS
        .iter()
        .map(|&(name, _)| name)
        .collect::<Vec<_>>()
        .join("|")
}

/// 已校验的内容入口，同一启动不能同时混用源包与编译产物。
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ContentInput {
    Packs(Vec<PathBuf>),
    Compiled(PathBuf),
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct MesherChoice {
    pub name: &'static str,
    pub key: KeyCode,
    pub mode: NaturalView,
}

pub(crate) const MESHERS: [MesherChoice; 3] = [
    MesherChoice {
        name: "sn",
        key: KeyCode::Digit1,
        mode: NaturalView::Surface(NaturalMethod::SurfaceNets),
    },
    MesherChoice {
        name: "mc",
        key: KeyCode::Digit2,
        mode: NaturalView::Surface(NaturalMethod::MarchingCubes),
    },
    MesherChoice {
        name: "cubes",
        key: KeyCode::Digit3,
        mode: NaturalView::RawCubes,
    },
];

pub(crate) fn window_title(mode: NaturalView) -> String {
    format!("Verdantor — {mode:?}")
}

pub(crate) fn mesher_names() -> String {
    MESHERS
        .iter()
        .map(|choice| choice.name)
        .collect::<Vec<_>>()
        .join("|")
}

pub(crate) fn mesher_keys() -> String {
    MESHERS
        .iter()
        .map(|choice| format!("{:?}={}", choice.key, choice.name))
        .collect::<Vec<_>>()
        .join("，")
}

/// 客户端入口参数，内容路径始终保留操作系统的原始表示。
#[derive(Debug, PartialEq)]
pub(crate) struct Options {
    pub content: ContentInput,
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
        if diagnostics.workspace && smoke.frames.is_some() {
            return Err(
                "--debug-ui 不能与 --smoke-frames 同时使用，网格回读验收不包含调试 UI 像素"
                    .to_owned(),
            );
        }
        let content = resolve_content(packs, compiled)?;
        Ok(Some(Self {
            content,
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

/// 先保留显式提供的冒烟选项，再统一检查它们对有界运行的依赖。
#[derive(Default)]
struct SmokeArguments {
    frames: Option<NonZeroU32>,
    image: Option<PathBuf>,
    scenario: Option<SmokeScenario>,
}

impl SmokeArguments {
    fn parse_option(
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

    fn validate(&self) -> Result<(), String> {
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

fn option_value(
    args: &mut impl Iterator<Item = OsString>,
    option: &str,
) -> Result<OsString, String> {
    let value = args.next().ok_or_else(|| format!("{option} 缺少参数值"))?;
    if value.is_empty() || value.as_encoded_bytes().starts_with(b"--") {
        return Err(format!("{option} 缺少参数值，实际为 {}", value.display()));
    }
    Ok(value)
}

/// 两个 CPU 工作池的预算，不是全进程线程上限。
///
/// 为 Bevy 的三个任务池各预留一个工作线程。低核设备因此可能超配，主线程、
/// 模拟线程及图形驱动线程也不计入这里的预算。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ThreadBudget {
    pub shared: usize,
    pub bevy: usize,
}

impl ThreadBudget {
    pub(crate) fn from_parallelism(parallelism: NonZeroUsize) -> Self {
        let available = parallelism.get();
        let bevy = available.saturating_sub(1).clamp(3, 4);
        let shared = available.saturating_sub(bevy).clamp(1, 8);
        Self { shared, bevy }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 显示模式参数、名称和热键共享同一份无重复的选择定义。
    #[test]
    fn mesher_arguments_and_hotkeys_share_unique_choices() {
        for (index, choice) in MESHERS.iter().enumerate() {
            let options = Options::parse(["--mesher", choice.name].map(OsString::from))
                .unwrap()
                .unwrap();
            assert_eq!(options.mesher, choice.mode);
            assert!(mesher_names().contains(choice.name));
            assert!(mesher_keys().contains(&format!("{:?}={}", choice.key, choice.name)));
            for other in &MESHERS[index + 1..] {
                assert_ne!(choice.name, other.name);
                assert_ne!(choice.key, other.key);
                assert_ne!(choice.mode, other.mode);
            }
        }
    }

    // 三种显示模式保持各自约定的命令行名称和热键。
    #[test]
    fn mesher_modes_keep_their_cli_names_and_hotkeys() {
        assert_eq!(
            MESHERS.map(|choice| (choice.name, choice.key, choice.mode)),
            [
                (
                    "sn",
                    KeyCode::Digit1,
                    NaturalView::Surface(NaturalMethod::SurfaceNets),
                ),
                (
                    "mc",
                    KeyCode::Digit2,
                    NaturalView::Surface(NaturalMethod::MarchingCubes),
                ),
                ("cubes", KeyCode::Digit3, NaturalView::RawCubes),
            ]
        );
    }

    // 窗口标题准确标识曲面方法与原始格盒模式。
    #[test]
    fn window_titles_identify_the_surface_or_raw_cube_mode() {
        for (mode, title) in [
            (
                NaturalView::Surface(NaturalMethod::SurfaceNets),
                "Verdantor — Surface(SurfaceNets)",
            ),
            (
                NaturalView::Surface(NaturalMethod::MarchingCubes),
                "Verdantor — Surface(MarchingCubes)",
            ),
            (NaturalView::RawCubes, "Verdantor — RawCubes"),
        ] {
            assert_eq!(window_title(mode), title);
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

    // 显式着色模式由共享表解析，未知或重复值返回错误。
    #[test]
    fn shading_choices_share_a_table_and_reject_invalid_arguments() {
        for (name, mode) in SHADINGS {
            let options = Options::parse(["--shading", name].map(OsString::from))
                .unwrap()
                .unwrap();
            assert_eq!(options.shading, mode);
            assert!(shading_names().contains(name));
        }
        for args in [
            vec!["--shading", "unknown"],
            vec!["--shading", "content", "--shading", "geometry"],
        ] {
            assert!(
                Options::parse(args.into_iter().map(OsString::from))
                    .unwrap_err()
                    .contains("--shading")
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

    // 默认128m，输入半径由网格边带和Chunk尺寸共同推导。
    #[test]
    fn default_view_requests_128_meters_and_derives_the_input_halo() {
        let distance = Options::parse([]).unwrap().unwrap().view_distance;
        assert_eq!(distance.meters().to_bits(), 128.0_f64.to_bits());
        assert_eq!(distance.radius(), 8);
        assert_eq!(required_input_halo_chunks(), 1);
        assert_eq!(
            (distance.display_chunks(), distance.input_chunks()),
            (4913, 6859)
        );
    }

    // 128m 按实际 Chunk 米数推导显示块与完整输入边带。
    #[test]
    fn view_128_meters_derives_chunk_counts_and_halo() {
        assert_eq!(CHUNK_METERS.to_bits(), 16.0_f64.to_bits());
        let options = Options::parse(["--view-distance", "128"].map(OsString::from))
            .unwrap()
            .unwrap();
        let distance = options.view_distance;
        assert_eq!(distance.radius(), 8);
        assert_eq!(
            (distance.display_chunks(), distance.input_chunks()),
            (4913, 6859)
        );
    }

    // 正小数向上覆盖整块，包含浮点除法可能下溢的极小正值。
    #[test]
    fn positive_fractional_distance_rounds_up_to_whole_chunks() {
        for (meters, radius) in [
            (f64::from_bits(1), 1),
            (0.001, 1),
            (16.0, 1),
            (16.001, 2),
            (127.5, 8),
        ] {
            let distance = ViewDistance::new(meters).unwrap();
            assert_eq!(distance.meters().to_bits(), meters.to_bits());
            assert_eq!(distance.radius(), radius);
        }
    }

    // 非法及重复视距明确拒绝，不能截断到上限或静默回退。
    #[test]
    fn invalid_or_repeated_view_distance_is_rejected() {
        for value in ["0", "-1", "128.001", "NaN", "inf", "-inf", "1e999", "abc"] {
            let error = Options::parse(["--view-distance", value].map(OsString::from)).unwrap_err();
            assert!(error.contains("--view-distance"), "{error}");
        }
        assert!(
            Options::parse(["--view-distance", "16", "--view-distance", "32"].map(OsString::from))
                .is_err()
        );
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

    // 单核预算仍为三个 Bevy 任务池及共享池保留有限工作线程。
    #[test]
    fn single_core_budgets_keep_bounded_workers_for_each_pool() {
        let budget = ThreadBudget::from_parallelism(NonZeroUsize::MIN);
        assert_eq!(budget, ThreadBudget { shared: 1, bevy: 3 });
    }

    // 四核预算分配三个 Bevy 工作线程和一个共享线程。
    #[test]
    fn four_core_budgets_allocate_three_bevy_and_one_shared_worker() {
        let budget = ThreadBudget::from_parallelism(NonZeroUsize::new(4).unwrap());
        assert_eq!(budget, ThreadBudget { shared: 1, bevy: 3 });
    }

    // 八核预算由 Bevy 和共享池各分配四个工作线程。
    #[test]
    fn eight_core_budgets_split_workers_between_bevy_and_shared_pools() {
        let budget = ThreadBudget::from_parallelism(NonZeroUsize::new(8).unwrap());
        assert_eq!(budget, ThreadBudget { shared: 4, bevy: 4 });
    }

    // 极高并行度下两个工作池仍遵守各自线程上限。
    #[test]
    fn high_parallelism_keeps_both_worker_pools_bounded() {
        let budget = ThreadBudget::from_parallelism(NonZeroUsize::new(usize::MAX).unwrap());
        assert_eq!(budget, ThreadBudget { shared: 8, bevy: 4 });
    }

    // 各核数预算遵守池边界，四核以上的总工作线程数至多等于核数。
    #[test]
    fn worker_budgets_respect_pool_bounds_and_available_cores() {
        for cores in 1..=256 {
            let budget = ThreadBudget::from_parallelism(NonZeroUsize::new(cores).unwrap());
            assert!((3..=4).contains(&budget.bevy));
            assert!((1..=8).contains(&budget.shared));
            if cores >= 4 {
                assert!(budget.shared + budget.bevy <= cores);
            }
        }
    }
}
