use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

fn main() {
    let manifest_dir = env::var_os("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));

    emit_rerun_directives(&manifest_dir);

    let (git_commit, git_dirty) = detect_git_identity(&manifest_dir);
    println!("cargo:rustc-env=VERDANTOR_GIT_COMMIT={git_commit}");
    println!("cargo:rustc-env=VERDANTOR_GIT_DIRTY={git_dirty}");
}

fn detect_git_identity(manifest_dir: &Path) -> (String, bool) {
    let Some(commit) =
        run_git_trimmed(manifest_dir, &["rev-parse", "HEAD"]).filter(|s| !s.is_empty())
    else {
        return ("unknown".to_owned(), false);
    };
    let Some(status_stdout) = run_git_raw(manifest_dir, &["status", "--porcelain"]) else {
        return ("unknown".to_owned(), false);
    };
    let dirty = !status_stdout.trim().is_empty();
    (commit, dirty)
}

fn emit_rerun_directives(manifest_dir: &Path) {
    println!("cargo:rerun-if-changed=build.rs");

    let mut watched = BTreeSet::new();
    let mut watch_if_exists = |path: PathBuf| {
        if path.exists() {
            watched.insert(normalize_path(&path));
        }
    };

    let workspace_root = manifest_dir.parent().unwrap_or(manifest_dir);

    for rel in [
        "Cargo.toml",
        "Cargo.lock",
        "benchmarks/Cargo.toml",
        "benchmarks/src",
        "apps/client/Cargo.toml",
        "apps/client/src",
        "crates/renderer/Cargo.toml",
        "crates/renderer/src",
        "crates/world/Cargo.toml",
        "crates/world/src",
        "crates/worldgen/Cargo.toml",
        "crates/worldgen/src",
        "crates/physics/Cargo.toml",
        "crates/physics/src",
        "crates/content/Cargo.toml",
        "crates/content/src",
        "crates/storage/Cargo.toml",
        "crates/storage/src",
        "crates/simulation/Cargo.toml",
        "crates/simulation/src",
        "crates/mesher/Cargo.toml",
        "crates/mesher/src",
        "crates/voxel/Cargo.toml",
        "crates/voxel/src",
        "packs/core/pack.toml",
        "packs/core/materials.toml",
        "packs/core/recipes.toml",
        "scripts",
    ] {
        watch_if_exists(workspace_root.join(rel));
    }

    let dot_git = workspace_root.join(".git");
    if dot_git.exists() {
        watch_if_exists(dot_git);
    } else {
        watch_if_exists(workspace_root.to_path_buf());
    }

    if let Some(head_path) = resolve_git_path(manifest_dir, "HEAD")
        && head_path.exists()
    {
        if let Ok(head_contents) = fs::read_to_string(&head_path)
            && let Some(sym_ref) = head_contents.trim().strip_prefix("ref:")
        {
            let sym_ref = sym_ref.trim();
            if !sym_ref.is_empty()
                && let Some(ref_path) = resolve_git_path(manifest_dir, sym_ref)
            {
                if ref_path.exists() {
                    watch_if_exists(ref_path.clone());
                }
                if let Some(parent) = ref_path.parent()
                    && let Some(existing_dir) = parent.ancestors().find(|p| p.exists())
                {
                    watch_if_exists(existing_dir.to_path_buf());
                }
            }
            if let Some(packed_refs) = resolve_git_path(manifest_dir, "packed-refs") {
                watch_if_exists(packed_refs);
            }
        }
        watch_if_exists(head_path);
    }

    if let Some(index_path) = resolve_git_path(manifest_dir, "index") {
        watch_if_exists(index_path);
    }

    for path in watched {
        println!("cargo:rerun-if-changed={}", path.display());
    }
}

fn resolve_git_path(manifest_dir: &Path, git_rel: &str) -> Option<PathBuf> {
    let raw = run_git_trimmed(manifest_dir, &["rev-parse", "--git-path", git_rel])?;
    if raw.is_empty() {
        return None;
    }
    let path = PathBuf::from(raw);
    let resolved = if path.is_absolute() {
        path
    } else {
        manifest_dir.join(path)
    };
    Some(normalize_path(&resolved))
}

fn normalize_path(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(
                    normalized.components().next_back(),
                    Some(Component::Normal(_))
                ) {
                    normalized.pop();
                } else {
                    normalized.push(component);
                }
            }
            other => normalized.push(other),
        }
    }
    normalized
}

fn run_git_raw(cwd: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .arg("--no-optional-locks")
        .args(args)
        .current_dir(cwd)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout).ok()
}

fn run_git_trimmed(cwd: &Path, args: &[&str]) -> Option<String> {
    run_git_raw(cwd, args).map(|s| s.trim().to_owned())
}
