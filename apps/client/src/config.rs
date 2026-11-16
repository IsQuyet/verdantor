use std::{
    ffi::OsString,
    num::{NonZeroU32, NonZeroUsize},
    path::PathBuf,
};

use bevy::input::keyboard::KeyCode;
use mesh::NaturalMethod;
use render::{NaturalView, ShadingMode};

pub(crate) const VISIBLE_RADIUS: usize = 2;
pub(crate) const DISPLAY_CHUNKS: usize = (2 * VISIBLE_RADIUS + 1).pow(3);
pub(crate) const INPUT_CHUNKS: usize = (2 * VISIBLE_RADIUS + 3).pow(3);
pub(crate) const SCENE_ASSET_BYTES: usize = 128 * 1024 * 1024;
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
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Options {
    pub content: ContentInput,
    pub smoke_frames: Option<NonZeroU32>,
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
        let mut smoke_frames = None;
        let mut mesher = None;
        while let Some(argument) = args.next() {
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
                    shading = Some(
                        SHADINGS
                            .iter()
                            .find(|(name, _)| value == *name)
                            .map(|&(_, mode)| mode)
                            .ok_or_else(|| {
                                format!(
                                    "--shading 必须是 {}，实际为 {}",
                                    shading_names(),
                                    value.display()
                                )
                            })?,
                    );
                }
                Some("--mesher") => {
                    if mesher.is_some() {
                        return Err("--mesher 不能重复指定".to_owned());
                    }
                    let value = option_value(&mut args, "--mesher")?;
                    mesher = Some(
                        MESHERS
                            .iter()
                            .find(|choice| value == choice.name)
                            .map(|choice| choice.mode)
                            .ok_or_else(|| {
                                format!(
                                    "--mesher 必须是 {}，实际为 {}",
                                    mesher_names(),
                                    value.display()
                                )
                            })?,
                    );
                }
                Some("--smoke-frames") => {
                    if smoke_frames.is_some() {
                        return Err("--smoke-frames 不能重复指定".to_owned());
                    }
                    let value = option_value(&mut args, "--smoke-frames")?;
                    smoke_frames = Some(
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
                _ => {
                    return Err(format!(
                        "未知选项：{}，使用 --help 查看用法",
                        argument.display()
                    ));
                }
            }
        }
        let content = match compiled {
            Some(path) if packs.is_empty() => ContentInput::Compiled(path),
            Some(_) => return Err("--content 与 --pack 不能同时指定".to_owned()),
            None => {
                if packs.is_empty() {
                    packs.push(PathBuf::from("content/verdantor.base"));
                }
                ContentInput::Packs(packs)
            }
        };
        Ok(Some(Self {
            content,
            smoke_frames,
            mesher: mesher.unwrap_or_default(),
            shading: shading.unwrap_or_default(),
        }))
    }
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

    #[test]
    fn 显示模式参数与热键采用同一份选择定义() {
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

    #[test]
    fn 三种显示模式保留对应命令行名称和热键() {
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

    #[test]
    fn 窗口标题区分曲面方法与原始格盒() {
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

    #[test]
    fn 未知或重复显示模式明确拒绝而不使用默认替换() {
        for args in [
            vec!["--mesher", "unknown"],
            vec!["--mesher", "sn", "--mesher", "mc"],
            vec!["--mesher", "cubes", "--mesher", "cubes"],
        ] {
            let error = Options::parse(args.into_iter().map(OsString::from)).unwrap_err();
            assert!(error.contains("--mesher"));
        }
    }

    #[test]
    fn 编译内容是独立入口且不与源包或第二份产物混用() {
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

    #[test]
    fn 显式着色模式由同一表解析且拒绝未知或重复值() {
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

    #[test]
    fn 无参数时使用基础内容包且不开启冒烟退出() {
        let options = Options::parse([]).unwrap().unwrap();
        assert_eq!(
            options,
            Options {
                content: ContentInput::Packs(vec![PathBuf::from("content/verdantor.base")]),
                smoke_frames: None,
                mesher: NaturalView::default(),
                shading: ShadingMode::Content,
            }
        );
    }

    #[test]
    fn 多个内容包保持显式路径与次序且不追加默认包() {
        let options = Options::parse(["--pack", "基础 包", "--pack", "patch"].map(OsString::from))
            .unwrap()
            .unwrap();
        assert_eq!(
            options.content,
            ContentInput::Packs(vec![PathBuf::from("基础 包"), PathBuf::from("patch")])
        );
    }

    #[test]
    fn 帮助返回无启动配置() {
        assert_eq!(Options::parse([OsString::from("--help")]), Ok(None));
    }

    #[test]
    fn 接受正数冒烟帧数() {
        let options = Options::parse(["--smoke-frames", "1"].map(OsString::from))
            .unwrap()
            .unwrap();
        assert_eq!(options.smoke_frames, Some(NonZeroU32::MIN));
    }

    #[test]
    fn 接受完整非零帧数范围() {
        let options = Options::parse([
            OsString::from("--smoke-frames"),
            OsString::from(u32::MAX.to_string()),
        ])
        .unwrap()
        .unwrap();
        assert_eq!(options.smoke_frames, NonZeroU32::new(u32::MAX));
    }

    #[test]
    fn 未知选项包含原参数诊断() {
        let error = Options::parse([OsString::from("--unknown")]).unwrap_err();
        assert!(error.contains("未知选项") && error.contains("--unknown"));
    }

    #[test]
    fn 选项缺值时指出对应选项() {
        for option in [
            "--pack",
            "--content",
            "--shading",
            "--smoke-frames",
            "--mesher",
        ] {
            let error = Options::parse([OsString::from(option)]).unwrap_err();
            assert!(error.contains(option) && error.contains("缺少参数值"));
        }
    }

    #[test]
    fn 后续选项不被吞为路径() {
        let error = Options::parse(["--pack", "--help"].map(OsString::from)).unwrap_err();
        assert!(error.contains("--pack") && error.contains("缺少参数值"));
    }

    #[test]
    fn 空路径不是有效参数值() {
        let error = Options::parse(["--pack", ""].map(OsString::from)).unwrap_err();
        assert!(error.contains("--pack") && error.contains("缺少参数值"));
    }

    #[test]
    fn 拒绝零负数非整数和溢出帧数() {
        for value in ["0", "-1", "1.5", "abc", "4294967296"] {
            let error = Options::parse(["--smoke-frames", value].map(OsString::from)).unwrap_err();
            assert!(error.contains("--smoke-frames") && error.contains("正整数"));
        }
    }

    #[test]
    fn 重复帧数配置明确拒绝() {
        let error =
            Options::parse(["--smoke-frames", "1", "--smoke-frames", "2"].map(OsString::from))
                .unwrap_err();
        assert!(error.contains("不能重复指定"));
    }

    #[cfg(windows)]
    #[test]
    fn 内容路径保留非utf8的windows原始表示() {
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

    #[cfg(unix)]
    #[test]
    fn 内容路径保留非utf8的unix原始表示() {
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

    #[test]
    fn 显示立方体和输入边带共享半径定义() {
        assert_eq!((DISPLAY_CHUNKS, INPUT_CHUNKS), (125, 343));
    }

    #[test]
    fn 低核机器仍保留所有任务池的有限工作线程() {
        let budget = ThreadBudget::from_parallelism(NonZeroUsize::MIN);
        assert_eq!(budget, ThreadBudget { shared: 1, bevy: 3 });
    }

    #[test]
    fn 四核预算优先满足bevy再提供一个共享线程() {
        let budget = ThreadBudget::from_parallelism(NonZeroUsize::new(4).unwrap());
        assert_eq!(budget, ThreadBudget { shared: 1, bevy: 3 });
    }

    #[test]
    fn 八核预算将bevy之外的并行度交给共享池() {
        let budget = ThreadBudget::from_parallelism(NonZeroUsize::new(8).unwrap());
        assert_eq!(budget, ThreadBudget { shared: 4, bevy: 4 });
    }

    #[test]
    fn 高并行度仍限制两个工作池的预算() {
        let budget = ThreadBudget::from_parallelism(NonZeroUsize::new(usize::MAX).unwrap());
        assert_eq!(budget, ThreadBudget { shared: 8, bevy: 4 });
    }

    #[test]
    fn 所有预算都符合工作池边界且正常核数不超配() {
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
