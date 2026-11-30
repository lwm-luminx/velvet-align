//! Downloads the public domain songs in tests/public_domain/songs.json into tests/public_domain/.cache/ for
//! velvet-align's tests, and checks each download against its pinned sha256. Nothing it downloads is committed.
//!
//!     cargo run --example fetch_public_domain             # fetch what's missing; fail on a changed source
//!     cargo run --example fetch_public_domain -- --pin    # fetch and write the sha256s into songs.json (review the diff)
//!     cargo run --example fetch_public_domain -- daisy-bell

#[path = "../tests/common/public_domain.rs"]
mod public_domain;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pin = args.iter().any(|a| a == "--pin");
    let only: Vec<String> = args.into_iter().filter(|a| !a.starts_with("--")).collect();
    if let Err(error) = public_domain::fetch(pin, &only) {
        eprintln!("{error}");
        std::process::exit(1);
    }
    println!("Fetched into {}", public_domain::cache().display());
}
