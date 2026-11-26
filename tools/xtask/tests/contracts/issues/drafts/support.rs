use std::{fs, path::Path, process::Command};

use serde_json::Value;

use super::super::support::Fixture;

pub(super) fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

pub(super) fn managed(fixture: &Fixture, action: &str, path: &Path) -> Command {
    let mut command = fixture.command();
    command.args(["issue", action, "--input"]).arg(path);
    command
}
