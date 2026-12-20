use std::env;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    let manifest_dir = env::var_os("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));

    emit_git_rerun_directives(&manifest_dir);

    let git_commit = run_git_trimmed(&manifest_dir, &["rev-parse", "HEAD"])
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_owned());

    let git_dirty = if git_commit == "unknown" {
        false
    } else {
        run_git_raw(&manifest_dir, &["status", "--porcelain"])
            .is_some_and(|stdout| !stdout.trim().is_empty())
    };

    println!("cargo:rustc-env=VERDANTOR_GIT_COMMIT={git_commit}");
    println!("cargo:rustc-env=VERDANTOR_GIT_DIRTY={git_dirty}");
}

fn emit_git_rerun_directives(manifest_dir: &Path) {
    let Some(head_path) = resolve_git_path(manifest_dir, "HEAD") else {
        return;
    };
    if head_path.exists() {
        println!("cargo:rerun-if-changed={}", head_path.display());

        if let Ok(head_contents) = fs::read_to_string(&head_path)
            && let Some(sym_ref) = head_contents.trim().strip_prefix("ref:")
        {
            let sym_ref = sym_ref.trim();
            if !sym_ref.is_empty()
                && let Some(ref_path) = resolve_git_path(manifest_dir, sym_ref)
                && ref_path.exists()
            {
                println!("cargo:rerun-if-changed={}", ref_path.display());
            }
            if let Some(packed_refs) = resolve_git_path(manifest_dir, "packed-refs")
                && packed_refs.exists()
            {
                println!("cargo:rerun-if-changed={}", packed_refs.display());
            }
        }
    }

    if let Some(index_path) = resolve_git_path(manifest_dir, "index")
        && index_path.exists()
    {
        println!("cargo:rerun-if-changed={}", index_path.display());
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
