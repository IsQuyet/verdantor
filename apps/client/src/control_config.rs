//! 玩家配置文件的路径、故障诊断和完整快照替换。与任何一个世界的存档独立。

use std::{
    env, fs,
    io::{self, Read as _, Write as _},
    path::{Path, PathBuf},
};

use bevy::prelude::{App, Resource, warn};
use player_controls::{Bindings, ConfigError, MAX_CONFIG_BYTES};

use crate::controls::Controls;

#[derive(Default, Resource)]
pub(crate) struct ControlConfig {
    path: Option<PathBuf>,
    load_issue: Option<String>,
}

impl ControlConfig {
    pub(crate) fn install(app: &mut App) {
        let (config, controls) = Self::open(user_path());
        if let Some(issue) = config.load_issue() {
            warn!("无法加载操作配置，当前使用默认键位：{issue}");
        }
        app.insert_resource(config).insert_resource(controls);
    }

    pub(crate) fn open(path: Option<PathBuf>) -> (Self, Controls) {
        let (bindings, load_issue) = match &path {
            None => (
                Bindings::default(),
                Some(FileError::NoDirectory.to_string()),
            ),
            Some(path) => match read(path) {
                Ok(bindings) => (bindings, None),
                Err(error) => (
                    Bindings::default(),
                    Some(format!("{}: {error}", path.display())),
                ),
            },
        };
        (Self { path, load_issue }, Controls(bindings))
    }

    pub(crate) fn load_issue(&self) -> Option<&str> {
        self.load_issue.as_deref()
    }

    /// 文件替换成功后才采用候选；失败时旧配置及启动诊断继续有效。
    pub(crate) fn apply(
        &mut self,
        controls: &mut Controls,
        candidate: Bindings,
    ) -> Result<(), FileError> {
        let path = self.path.as_deref().ok_or(FileError::NoDirectory)?;
        write(path, &candidate)?;
        controls.0 = candidate;
        self.load_issue = None;
        Ok(())
    }
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum FileError {
    #[error("无法定位用户配置目录 / User configuration directory unavailable")]
    NoDirectory,
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Format(#[from] ConfigError),
}

fn user_path() -> Option<PathBuf> {
    let absolute = |name| {
        env::var_os(name)
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
    };
    let directory = if cfg!(windows) {
        absolute("APPDATA")
    } else if cfg!(target_os = "macos") {
        absolute("HOME").map(|path| path.join("Library/Application Support"))
    } else {
        absolute("XDG_CONFIG_HOME").or_else(|| absolute("HOME").map(|path| path.join(".config")))
    }?;
    Some(directory.join("verdantor").join("controls.json"))
}

fn read(path: &Path) -> Result<Bindings, FileError> {
    let mut bytes = Vec::new();
    match fs::File::open(path) {
        Ok(file) => file
            .take((MAX_CONFIG_BYTES + 1) as u64)
            .read_to_end(&mut bytes)?,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Bindings::default()),
        Err(error) => return Err(error.into()),
    };
    Ok(player_controls::decode(&bytes)?)
}

fn write(path: &Path, bindings: &Bindings) -> Result<(), FileError> {
    let parent = path.parent().ok_or(FileError::NoDirectory)?;
    let bytes = player_controls::encode(bindings)?;
    fs::create_dir_all(parent)?;
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    file.write_all(&bytes)?;
    file.as_file().sync_all()?;
    file.persist(path).map_err(|error| error.error)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use bevy::prelude::KeyCode;
    use player_controls::{Action, Trigger};

    use super::*;

    // 冷启动、有效替换及恢复默认均读取同一份文件，独立于世界。
    #[test]
    fn saved_changes_and_reset_survive_reopening_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings").join("controls.json");
        let (mut config, mut controls) = ControlConfig::open(Some(path.clone()));
        assert!(config.load_issue().is_none());
        assert!(!path.exists());
        let changed = controls
            .0
            .replacing(Action::Attack, &[Trigger::Key(KeyCode::KeyE)])
            .unwrap();
        config.apply(&mut controls, changed.clone()).unwrap();
        let (mut reopened, mut active) = ControlConfig::open(Some(path.clone()));
        assert_eq!(active.0, changed);
        reopened.apply(&mut active, Bindings::default()).unwrap();
        assert_eq!(ControlConfig::open(Some(path)).1.0, Bindings::default());
    }

    // 损坏或超出上限的文件仅回退运行配置；读取保留全部原始字节。
    #[test]
    fn invalid_config_is_diagnosed_without_touching_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("controls.json");
        for invalid in [b"{".to_vec(), vec![b' '; MAX_CONFIG_BYTES + 1]] {
            fs::write(&path, &invalid).unwrap();
            let (config, controls) = ControlConfig::open(Some(path.clone()));
            assert!(config.load_issue().is_some());
            assert_eq!(controls.0, Bindings::default());
            assert_eq!(fs::read(&path).unwrap(), invalid);
        }
    }

    // 目标被占用导致原子替换失败，保留已生效键位且回收同目录临时文件。
    #[test]
    fn failed_save_keeps_active_bindings() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("controls.json");
        fs::create_dir(&path).unwrap();
        let (mut config, mut controls) = ControlConfig::open(Some(path.clone()));
        let changed = controls
            .0
            .replacing(Action::Attack, &[Trigger::Key(KeyCode::KeyE)])
            .unwrap();
        assert!(config.apply(&mut controls, changed).is_err());
        assert_eq!(controls.0, Bindings::default());
        assert!(config.load_issue().is_some());
        assert!(path.is_dir());
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }
}
