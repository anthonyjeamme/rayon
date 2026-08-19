//! Lie la lib statique NGX du SDK DLSS (voir scripts/setup-dlss.ps1).
//! `nvsdk_ngx_d.lib` = variante liée à la CRT dynamique (/MD), comme Rust MSVC.

use std::path::PathBuf;

fn main() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let lib_dir = manifest.join("../../third_party/dlss/lib/Windows_x86_64/x64");
    if !lib_dir.exists() {
        panic!(
            "SDK DLSS introuvable ({}). Lance scripts/setup-dlss.ps1 d'abord.",
            lib_dir.display()
        );
    }
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=static=nvsdk_ngx_d");
    // Dépendances Windows de la lib NGX (registre et fenêtres).
    println!("cargo:rustc-link-lib=dylib=advapi32");
    println!("cargo:rustc-link-lib=dylib=user32");
    println!("cargo:rerun-if-changed=build.rs");
}
