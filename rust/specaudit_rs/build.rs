//! Compiles the crate's own source hash into the extension as `SOURCE_HASH`.
//!
//! `specaudit/_native.py` computes the same hash from the files on disk and refuses a
//! build whose hash differs (a "stale" build). Definition, shared with
//! `_native.source_hash`: sha256 over Cargo.toml, build.rs and Cargo.lock (each when
//! present) and every src/**/*.rs, each fed as
//! b"<relative path with />\0<file bytes>\0", files in sorted relative-path order.
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};

fn rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("read src/") {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            rs_files(&path, out);
        } else if path.extension().map_or(false, |e| e == "rs") {
            out.push(path);
        }
    }
}

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let mut files: Vec<PathBuf> = ["Cargo.toml", "build.rs", "Cargo.lock"]
        .iter()
        .map(|f| root.join(f))
        .filter(|p| p.exists())
        .collect();
    rs_files(&root.join("src"), &mut files);
    let rel = |p: &PathBuf| -> String {
        p.strip_prefix(&root).unwrap().to_string_lossy().replace('\\', "/")
    };
    files.sort_by_key(|p| rel(p));
    let mut h = Sha256::new();
    for f in &files {
        h.update(rel(f).as_bytes());
        h.update(b"\0");
        h.update(fs::read(f).expect("read source file"));
        h.update(b"\0");
    }
    let hex: String = h.finalize().iter().map(|b| format!("{:02x}", b)).collect();
    println!("cargo:rustc-env=SPECAUDIT_SOURCE_HASH={}", hex);
    println!("cargo:rerun-if-changed=Cargo.toml");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=Cargo.lock");
    println!("cargo:rerun-if-changed=src");
}
