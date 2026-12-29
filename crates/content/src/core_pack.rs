use std::env;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::ContentRegistry;

const PACKS_SUBDIR: &str = "packs";
const CORE_PACK_SUBDIR: &str = "core";
const DEFAULT_XDG_DATA_DIRS: &str = "/usr/local/share:/usr/share";

/// 目标操作系统的路径约定（用于只读核心包与数据目录纯函数单测，避免依赖真实宿主机环境）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OsPlatform {
    Windows,
    MacOs,
    Linux,
}

impl OsPlatform {
    #[cfg(target_os = "windows")]
    pub const CURRENT: Self = Self::Windows;
    #[cfg(target_os = "macos")]
    pub const CURRENT: Self = Self::MacOs;
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    pub const CURRENT: Self = Self::Linux;
}

/// 参与只读内置核心包探测的运行时环境变量快照（严禁编译期 `env!()` 泄露本机路径）。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CorePackEnv {
    pub cargo_manifest_dir: Option<OsString>,
    pub xdg_data_dirs: Option<OsString>,
}

impl CorePackEnv {
    #[must_use]
    pub fn from_process() -> Self {
        Self {
            cargo_manifest_dir: env::var_os("CARGO_MANIFEST_DIR"),
            xdg_data_dirs: env::var_os("XDG_DATA_DIRS"),
        }
    }
}

#[inline]
#[must_use]
pub fn is_blank_os(value: &OsStr) -> bool {
    match value.to_str() {
        Some(text) => text.trim().is_empty(),
        None => value.is_empty(),
    }
}

fn push_unique(list: &mut Vec<PathBuf>, path: PathBuf) {
    if !list.contains(&path) {
        list.push(path);
    }
}

fn cargo_manifest_pack_candidates(env: &CorePackEnv) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(manifest) = env
        .cargo_manifest_dir
        .as_deref()
        .filter(|v| !is_blank_os(v))
    {
        let manifest_dir = PathBuf::from(manifest);
        push_unique(
            &mut candidates,
            manifest_dir.join(PACKS_SUBDIR).join(CORE_PACK_SUBDIR),
        );
        if let Some(repo_root) = manifest_dir.parent() {
            push_unique(
                &mut candidates,
                repo_root.join(PACKS_SUBDIR).join(CORE_PACK_SUBDIR),
            );
            if let Some(outer_root) = repo_root.parent() {
                push_unique(
                    &mut candidates,
                    outer_root.join(PACKS_SUBDIR).join(CORE_PACK_SUBDIR),
                );
            }
        }
    }
    candidates
}

fn is_absolute_for_platform(path: &Path, platform: OsPlatform) -> bool {
    match platform {
        OsPlatform::Linux | OsPlatform::MacOs => {
            path.as_os_str()
                .to_str()
                .is_some_and(|s| s.starts_with('/'))
                || path.is_absolute()
        }
        OsPlatform::Windows => path.is_absolute(),
    }
}

fn parse_xdg_data_dirs(raw: Option<&OsStr>) -> Vec<PathBuf> {
    let source = raw
        .filter(|v| !is_blank_os(v))
        .unwrap_or_else(|| OsStr::new(DEFAULT_XDG_DATA_DIRS));
    let mut dirs = Vec::new();

    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        for part in source.as_bytes().split(|&b| b == b':') {
            if part.is_empty() {
                continue;
            }
            let path = Path::new(OsStr::from_bytes(part));
            if is_absolute_for_platform(path, OsPlatform::Linux) {
                push_unique(&mut dirs, path.to_path_buf());
            }
        }
    }
    #[cfg(not(unix))]
    if let Some(text) = source.to_str() {
        for part in text.split(':') {
            if part.is_empty() {
                continue;
            }
            let path = Path::new(part);
            if is_absolute_for_platform(path, OsPlatform::Linux) {
                push_unique(&mut dirs, path.to_path_buf());
            }
        }
    }

    dirs
}

fn release_and_system_pack_candidates(
    platform: OsPlatform,
    exe_path: Option<&Path>,
    env: &CorePackEnv,
) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(exe_dir) = exe_path.and_then(Path::parent) {
        // Bevy 默认自包含发行布局（Windows / Linux Steam / tar.gz / AppImage）。
        push_unique(
            &mut candidates,
            exe_dir.join(PACKS_SUBDIR).join(CORE_PACK_SUBDIR),
        );
        // macOS App Bundle 布局：<app>/Contents/MacOS/<bin> -> <app>/Contents/Resources/packs/core。
        if platform == OsPlatform::MacOs
            && let Some(parent) = exe_dir.parent()
        {
            push_unique(
                &mut candidates,
                parent
                    .join("Resources")
                    .join(PACKS_SUBDIR)
                    .join(CORE_PACK_SUBDIR),
            );
        }
    }

    // Linux freedesktop.org XDG 系统级只读资产目录。
    if platform == OsPlatform::Linux {
        for base in parse_xdg_data_dirs(env.xdg_data_dirs.as_deref()) {
            push_unique(
                &mut candidates,
                base.join("verdantor")
                    .join(PACKS_SUBDIR)
                    .join(CORE_PACK_SUBDIR),
            );
        }
    }

    candidates
}

/// 按 Bevy + XDG 标准顺序枚举只读内置核心包候选路径（不含 `--pack`）：
/// 1. 运行时 `CARGO_MANIFEST_DIR`（开发期 `cargo run` / `cargo test`）；
/// 2. `<exe_dir>/packs/core`（macOS 追加 `<exe_dir>/../Resources/packs/core`）；
/// 3. Linux `XDG_DATA_DIRS`（默认 `/usr/local/share:/usr/share`，仅绝对路径）下 `<dir>/verdantor/packs/core`。
#[must_use]
pub fn core_pack_candidates(
    platform: OsPlatform,
    exe_path: Option<&Path>,
    env: &CorePackEnv,
) -> Vec<PathBuf> {
    let mut candidates = cargo_manifest_pack_candidates(env);
    for candidate in release_and_system_pack_candidates(platform, exe_path, env) {
        push_unique(&mut candidates, candidate);
    }
    candidates
}

fn probe_first_existing(candidates: &[PathBuf]) -> Result<Option<PathBuf>, String> {
    for candidate in candidates {
        match fs::symlink_metadata(candidate) {
            Ok(_) => return Ok(Some(candidate.clone())),
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
                ) => {}
            Err(err) => {
                return Err(format!(
                    "无法访问核心内容包候选路径 '{}': {err}",
                    candidate.display()
                ));
            }
        }
    }
    Ok(None)
}

/// 加载基础只读核心内容包（严格遵循 `--pack` > 运行时 `CARGO_MANIFEST_DIR` > 发行目录 > Linux `XDG_DATA_DIRS`）：
///
/// - 显式 `--pack` 为空、缺失或损坏时直接报错退出（不依赖 `current_exe()`）；
/// - 未命中 `CARGO_MANIFEST_DIR` 且 `current_exe()` 失败时明确报错退出，绝不静默回退内嵌包；
/// - 任意候选路径实际存在但损坏/非目录/缺清单时直接报错退出，绝不静默跳过或回退内嵌包；
/// - 仅在所有候选路径确实均不存在时，返回明确告警并回退编译期内嵌核心包。
pub fn load_base_content_from(
    pack_dir: Option<&Path>,
    platform: OsPlatform,
    exe_path: Result<&Path, &str>,
    env: &CorePackEnv,
) -> Result<(ContentRegistry, Option<String>), String> {
    if let Some(explicit) = pack_dir {
        if is_blank_os(explicit.as_os_str()) {
            return Err("--pack 不能为空或纯空白路径".to_owned());
        }
        return ContentRegistry::load_from_dir(explicit).map(|reg| (reg, None));
    }

    if let Some(found) = probe_first_existing(&cargo_manifest_pack_candidates(env))? {
        return ContentRegistry::load_from_dir(&found).map(|reg| (reg, None));
    }

    let resolved_exe = exe_path
        .map_err(|err| format!("无法获取当前可执行文件路径以定位内置核心包 packs/core: {err}"))?;
    let system_candidates = release_and_system_pack_candidates(platform, Some(resolved_exe), env);
    match probe_first_existing(&system_candidates)? {
        Some(found) => ContentRegistry::load_from_dir(&found).map(|reg| (reg, None)),
        None => Ok((
            ContentRegistry::builtin_core().clone(),
            Some(
                "未找到外部 packs/core 内容包目录，已回退至编译期内嵌核心包（无磁盘 PBR 贴图）"
                    .to_owned(),
            ),
        )),
    }
}

/// 使用当前进程运行时环境加载只读基础核心内容包（绝不触碰玩家可写数据目录）。
pub fn load_base_content(
    pack_dir: Option<&Path>,
) -> Result<(ContentRegistry, Option<String>), String> {
    if pack_dir.is_some() {
        return load_base_content_from(
            pack_dir,
            OsPlatform::CURRENT,
            Err("unused"),
            &CorePackEnv::default(),
        );
    }
    let pack_env = CorePackEnv::from_process();
    let exe_res = env::current_exe().map_err(|err| err.to_string());
    load_base_content_from(
        None,
        OsPlatform::CURRENT,
        exe_res.as_deref().map_err(String::as_str),
        &pack_env,
    )
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use image::{ImageBuffer, Luma, Rgb};

    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "verdantor_core_pack_{tag}_{}_{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp dir");
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write_minimal_textured_pack(pack_dir: &Path) {
        fs::create_dir_all(pack_dir.join("textures")).expect("create textures dir");
        fs::write(
            pack_dir.join("pack.toml"),
            "id = \"core\"\nname = \"Core\"\nversion = \"0.1.0\"\n",
        )
        .expect("write pack.toml");
        fs::write(
            pack_dir.join("materials.toml"),
            r#"
[[materials]]
id = "core:rock"
display_name = "Rock"
forms = ["natural", "block"]
hardness = 2.0
base_color = [0.3, 0.3, 0.3]
roughness = 0.80
uv_scale = 0.5
albedo = "textures/rock_albedo.png"
normal = "textures/rock_normal.png"
roughness_map = "textures/rock_rough.png"
ao_map = "textures/rock_ao.png"
"#,
        )
        .expect("write materials.toml");
        let rgba: ImageBuffer<Rgb<u8>, Vec<u8>> =
            ImageBuffer::from_pixel(4, 4, Rgb([120, 130, 140]));
        rgba.save(pack_dir.join("textures/rock_albedo.png"))
            .expect("save albedo");
        let normal: ImageBuffer<Rgb<u8>, Vec<u8>> =
            ImageBuffer::from_pixel(4, 4, Rgb([128, 128, 255]));
        normal
            .save(pack_dir.join("textures/rock_normal.png"))
            .expect("save normal");
        let gray: ImageBuffer<Luma<u8>, Vec<u8>> = ImageBuffer::from_pixel(4, 4, Luma([200]));
        gray.save(pack_dir.join("textures/rock_rough.png"))
            .expect("save rough");
        gray.save(pack_dir.join("textures/rock_ao.png"))
            .expect("save ao");
    }

    #[test]
    fn core_pack_discovery_follows_bevy_and_xdg_standards_strictly() {
        let temp = TempDir::new("pack_standard");
        let empty_env = CorePackEnv::default();

        // 1. 发行自包含目录：<exe_dir>/packs/core（Windows / Linux 通用）。
        let dist_dir = temp.0.join("dist");
        let dist_exe = dist_dir.join("verdantor.exe");
        let dist_pack = dist_dir.join("packs").join("core");
        write_minimal_textured_pack(&dist_pack);
        let (reg, warning) =
            load_base_content_from(None, OsPlatform::Windows, Ok(&dist_exe), &empty_env)
                .expect("load dist core pack");
        assert!(warning.is_none());
        assert_eq!(reg.pack_dir(), Some(dist_pack.as_path()));
        let rock = reg.material_by_name("core:rock").expect("core:rock");
        assert_eq!(rock.albedo, "textures/rock_albedo.png");
        assert_eq!(rock.normal, "textures/rock_normal.png");
        assert_eq!(rock.roughness_map, "textures/rock_rough.png");
        assert_eq!(rock.ao_map, "textures/rock_ao.png");

        // 2. macOS App Bundle 布局：<app>/Contents/MacOS/verdantor -> <app>/Contents/Resources/packs/core。
        let mac_contents = temp.0.join("Verdantor.app").join("Contents");
        let mac_exe = mac_contents.join("MacOS").join("verdantor");
        let mac_pack = mac_contents.join("Resources").join("packs").join("core");
        write_minimal_textured_pack(&mac_pack);
        let (reg, warning) =
            load_base_content_from(None, OsPlatform::MacOs, Ok(&mac_exe), &empty_env)
                .expect("load macOS bundle core pack");
        assert!(warning.is_none());
        assert_eq!(reg.pack_dir(), Some(mac_pack.as_path()));

        // 3. 开发期 Cargo 运行时环境：CARGO_MANIFEST_DIR 定位 <manifest>/packs/core、../packs/core 与 ../../packs/core。
        let repo = temp.0.join("repo");
        let crate_dir = repo.join("apps").join("client");
        fs::create_dir_all(&crate_dir).unwrap();
        let repo_pack = repo.join("packs").join("core");
        write_minimal_textured_pack(&repo_pack);
        let dev_env = CorePackEnv {
            cargo_manifest_dir: Some(crate_dir.as_os_str().to_os_string()),
            xdg_data_dirs: None,
        };
        let (reg, warning) = load_base_content_from(
            None,
            OsPlatform::Windows,
            Err("unused when CARGO_MANIFEST_DIR hits"),
            &dev_env,
        )
        .expect(
            "CARGO_MANIFEST_DIR must locate workspace packs/core without relying on current_exe",
        );
        assert!(warning.is_none());
        assert_eq!(reg.pack_dir(), Some(repo_pack.as_path()));

        // 一层深度子包（如 benchmarks/）应通过 <manifest>/../packs/core 定位工作区核心包。
        let bench_dir = repo.join("benchmarks");
        fs::create_dir_all(&bench_dir).unwrap();
        let bench_env = CorePackEnv {
            cargo_manifest_dir: Some(bench_dir.as_os_str().to_os_string()),
            xdg_data_dirs: None,
        };
        let (reg_bench, warning) = load_base_content_from(
            None,
            OsPlatform::Windows,
            Err("unused when CARGO_MANIFEST_DIR hits"),
            &bench_env,
        )
        .expect("one-level manifest dir must locate workspace packs/core");
        assert!(warning.is_none());
        assert_eq!(reg_bench.pack_dir(), Some(repo_pack.as_path()));

        // <manifest>/packs/core 优先于 <manifest>/../../packs/core。
        let local_pack = crate_dir.join("packs").join("core");
        write_minimal_textured_pack(&local_pack);
        let (reg_local, warning) =
            load_base_content_from(None, OsPlatform::Windows, Err("unused"), &dev_env)
                .expect("manifest-local packs/core takes precedence");
        assert!(warning.is_none());
        assert_eq!(reg_local.pack_dir(), Some(local_pack.as_path()));

        // 4. Linux XDG_DATA_DIRS 默认与自定义（按 `:` 切分并按 XDG 规范过滤相对/空项）。
        let linux_exe = Path::new("/opt/verdantor/verdantor");
        let default_linux = core_pack_candidates(OsPlatform::Linux, Some(linux_exe), &empty_env);
        assert_eq!(
            default_linux,
            vec![
                PathBuf::from("/opt/verdantor/packs/core"),
                PathBuf::from("/usr/local/share/verdantor/packs/core"),
                PathBuf::from("/usr/share/verdantor/packs/core"),
            ]
        );
        let custom_xdg_env = CorePackEnv {
            cargo_manifest_dir: None,
            xdg_data_dirs: Some(OsString::from("relative/share::/opt/share:/srv/share/")),
        };
        let custom_linux =
            core_pack_candidates(OsPlatform::Linux, Some(linux_exe), &custom_xdg_env);
        assert_eq!(
            custom_linux,
            vec![
                PathBuf::from("/opt/verdantor/packs/core"),
                PathBuf::from("/opt/share/verdantor/packs/core"),
                PathBuf::from("/srv/share/verdantor/packs/core"),
            ]
        );
        let only_relative_env = CorePackEnv {
            cargo_manifest_dir: None,
            xdg_data_dirs: Some(OsString::from("rel1:./rel2::")),
        };
        let rel_filtered =
            core_pack_candidates(OsPlatform::Linux, Some(linux_exe), &only_relative_env);
        assert_eq!(
            rel_filtered,
            vec![PathBuf::from("/opt/verdantor/packs/core")]
        );

        // 非 Linux 平台不读取 XDG_DATA_DIRS，且不附加 macOS Resources 之外的推测路径。
        let win_candidates =
            core_pack_candidates(OsPlatform::Windows, Some(linux_exe), &custom_xdg_env);
        assert_eq!(
            win_candidates,
            vec![PathBuf::from("/opt/verdantor/packs/core")]
        );
        let mac_candidates =
            core_pack_candidates(OsPlatform::MacOs, Some(linux_exe), &custom_xdg_env);
        assert_eq!(
            mac_candidates,
            vec![
                PathBuf::from("/opt/verdantor/packs/core"),
                PathBuf::from("/opt/Resources/packs/core"),
            ]
        );

        #[cfg(unix)]
        {
            let xdg_a = temp.0.join("xdg_a");
            let xdg_pack = xdg_a.join("verdantor").join("packs").join("core");
            write_minimal_textured_pack(&xdg_pack);
            let env_unix = CorePackEnv {
                cargo_manifest_dir: None,
                xdg_data_dirs: Some(OsString::from(format!(
                    "rel/ignored::{}",
                    xdg_a.to_str().unwrap()
                ))),
            };
            let orphan_exe = temp.0.join("orphan").join("verdantor");
            let (xdg_reg, xdg_warn) =
                load_base_content_from(None, OsPlatform::Linux, Ok(&orphan_exe), &env_unix)
                    .expect("load core pack from XDG_DATA_DIRS");
            assert!(xdg_warn.is_none());
            assert_eq!(xdg_reg.pack_dir(), Some(xdg_pack.as_path()));
        }

        // 5. 全部候选缺失时输出清晰告警并回退内嵌核心包。
        let orphan_exe = temp
            .0
            .join("orphan")
            .join("bin")
            .join("verdantor-bench.exe");
        let (builtin, warning) =
            load_base_content_from(None, OsPlatform::Windows, Ok(&orphan_exe), &empty_env)
                .expect("missing external pack should warn and fall back to builtin");
        assert!(warning.is_some());
        assert_eq!(builtin.pack_dir(), None);

        // 6. 命中已存在但损坏的外部核心包目录时明确报错退出，绝不静默跳过或回退内嵌包。
        let corrupt_dir = temp.0.join("corrupt_dist");
        let corrupt_exe = corrupt_dir.join("verdantor-bench.exe");
        let corrupt_pack = corrupt_dir.join("packs").join("core");
        fs::create_dir_all(&corrupt_pack).unwrap();
        fs::write(corrupt_pack.join("pack.toml"), "broken = [toml").unwrap();
        let err = load_base_content_from(None, OsPlatform::Windows, Ok(&corrupt_exe), &empty_env)
            .expect_err("corrupt discovered pack must fail instead of falling back");
        assert!(!err.is_empty());

        // 7. 显式 --pack 为空/空白/缺失/损坏均直接报错，且不依赖 current_exe。
        assert!(
            load_base_content_from(
                Some(Path::new("")),
                OsPlatform::Windows,
                Err("no exe"),
                &empty_env
            )
            .is_err()
        );
        assert!(
            load_base_content_from(
                Some(Path::new("   ")),
                OsPlatform::Windows,
                Err("no exe"),
                &empty_env
            )
            .is_err()
        );
        assert!(
            load_base_content_from(
                Some(&temp.0.join("missing_pack")),
                OsPlatform::Windows,
                Err("no exe"),
                &empty_env
            )
            .is_err()
        );
        assert!(
            load_base_content_from(
                Some(&corrupt_pack),
                OsPlatform::Windows,
                Err("no exe"),
                &empty_env
            )
            .is_err()
        );
        let (explicit_reg, explicit_warn) = load_base_content_from(
            Some(&dist_pack),
            OsPlatform::Windows,
            Err("no exe"),
            &empty_env,
        )
        .expect("explicit --pack must succeed even when current_exe fails");
        assert!(explicit_warn.is_none());
        assert_eq!(explicit_reg.pack_dir(), Some(dist_pack.as_path()));

        // 8. 未传 --pack、未命中 CARGO_MANIFEST_DIR 且 current_exe() 失败时必须明确报错退出。
        let exe_err = load_base_content_from(
            None,
            OsPlatform::Windows,
            Err("simulated current_exe failure"),
            &empty_env,
        )
        .expect_err("current_exe failure must propagate as error");
        assert!(exe_err.contains("simulated current_exe failure"));
    }
}
