use std::{fs, path::Path, process::Command};

use serde_json::Value;

use super::super::support::{Fixture, Note};

pub(super) fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

pub(super) fn managed(fixture: &Fixture, action: &str, path: &Path) -> Command {
    let mut command = fixture.command();
    command.args(["issue", action, "--input"]).arg(path);
    command
}

pub(super) fn fixed_note(fixture: &Fixture, id: &str) -> Note {
    let original = fixture.note();
    let mut record = original.record();
    record["id"] = Value::from(id);
    let path = original.path.parent().unwrap().join(format!("{id}.json"));
    fs::write(&path, serde_json::to_vec_pretty(&record).unwrap()).unwrap();
    Note {
        id: id.to_owned(),
        path,
    }
}
