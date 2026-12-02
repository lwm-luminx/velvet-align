use std::path::PathBuf;
use std::process::Command;

fn find_clang_rt_dir() -> Option<PathBuf> {
    let candidates: &[&[&str]] = &[
        &["xcrun", "clang", "--print-file-name=libclang_rt.osx.a"],
        &["clang", "--print-file-name=libclang_rt.osx.a"],
    ];
    for cmd in candidates {
        if let Ok(out) = Command::new(cmd[0]).args(&cmd[1..]).output()
            && out.status.success()
        {
            let path = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
            if path.is_file()
                && let Some(parent) = path.parent()
            {
                return Some(parent.to_path_buf());
            }
        }
    }
    let res_cmds: &[&[&str]] = &[&["xcrun", "clang", "--print-resource-dir"], &["clang", "--print-resource-dir"]];
    for cmd in res_cmds {
        if let Ok(out) = Command::new(cmd[0]).args(&cmd[1..]).output()
            && out.status.success()
        {
            let darwin = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()).join("lib").join("darwin");
            if darwin.join("libclang_rt.osx.a").is_file() {
                return Some(darwin);
            }
        }
    }
    None
}

fn main() {
    println!("cargo:rerun-if-env-changed=CARGO_CFG_TARGET_OS");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        if let Some(dir) = find_clang_rt_dir() {
            println!("cargo:rustc-link-search=native={}", dir.display());
            println!("cargo:rustc-link-lib=static=clang_rt.osx");
        } else {
            println!("cargo:warning=Could not locate libclang_rt.osx.a via xcrun/clang");
        }
    }
}
