use std::path::PathBuf;

use mesh::NaturalMethod;
use render::ShadingMode;
use terrain_display::NaturalView;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SmokeScenario {
    #[default]
    Stationary,
    FlySwitch,
}

pub(super) const SHADINGS: [(&str, ShadingMode); 2] = [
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
    pub mode: NaturalView,
}

pub(crate) const MESHERS: [MesherChoice; 3] = [
    MesherChoice {
        name: "sn",
        mode: NaturalView::Surface(NaturalMethod::SurfaceNets),
    },
    MesherChoice {
        name: "mc",
        mode: NaturalView::Surface(NaturalMethod::MarchingCubes),
    },
    MesherChoice {
        name: "cubes",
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

#[cfg(test)]
mod tests {
    use std::ffi::OsString;

    use super::*;
    use crate::config::Options;

    // 命令行仍能选择显示模式，选项由同一份互异列表产生。
    #[test]
    fn mesher_arguments_share_unique_choices() {
        for (index, choice) in MESHERS.iter().enumerate() {
            let options = Options::parse(["--mesher", choice.name].map(OsString::from))
                .unwrap()
                .unwrap();
            assert_eq!(options.mesher, choice.mode);
            assert!(mesher_names().contains(choice.name));
            for other in &MESHERS[index + 1..] {
                assert_ne!(choice.name, other.name);
                assert_ne!(choice.mode, other.mode);
            }
        }
    }

    // 玩家数字键用于操作工具；网格算法保持独立命令行选择事实。
    #[test]
    fn mesher_modes_keep_their_cli_names() {
        assert_eq!(
            MESHERS.map(|choice| (choice.name, choice.mode)),
            [
                ("sn", NaturalView::Surface(NaturalMethod::SurfaceNets)),
                ("mc", NaturalView::Surface(NaturalMethod::MarchingCubes)),
                ("cubes", NaturalView::RawCubes),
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
}
