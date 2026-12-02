//! Les dépendances Windows de la lib statique NGX que `dlss_wgpu` lie
//! (registre et fenêtres) : la crate ne les déclare pas, et depuis wgpu 30
//! plus rien d'autre ne les amène — sans elles, l'édition de liens échoue
//! sur `RegOpenKeyExW` et consorts (vu sur les tests du moteur ; le viewer
//! passait grâce à `crates/ngx`, qui les lie pour son propre compte).

fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        println!("cargo:rustc-link-lib=dylib=advapi32");
        println!("cargo:rustc-link-lib=dylib=user32");
    }
    println!("cargo:rerun-if-changed=build.rs");
}
