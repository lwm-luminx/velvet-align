//! Melody cleanliness of timing files: `pitch_stats [--reclean] FILE...` reports each file; with exactly two files
//! (old, new) and no `--reclean`, also compares them. With `--reclean`, each file is compared with its own contour
//! after the 0.6 line gate and run cleanup (an estimate that cannot see loudness or periodicity).

use std::path::Path;

use velvet_align::pitch::PitchConfig;
use velvet_align::pitch_stats::{PitchStats, compare, measure, parts, reclean, row};

fn load(path: &Path) -> Option<(velvet_align::timing::Pitch, Vec<velvet_align::timing::Line>)> {
    let bytes = std::fs::read(path).ok()?;
    parts(&serde_json::from_slice(&bytes).ok()?)
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let recleaning = args.iter().any(|a| a == "--reclean");
    args.retain(|a| a != "--reclean");
    if args.is_empty() {
        eprintln!("usage: pitch_stats [--reclean] FILE...");
        std::process::exit(2);
    }
    let config = PitchConfig::default();
    let (mut before, mut after) = (PitchStats::default(), PitchStats::default());
    let mut measured = vec![];
    for arg in &args {
        let path = Path::new(arg);
        let name = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let Some((pitch, lines)) = load(path) else {
            eprintln!("{name}: no pitch contour");
            continue;
        };
        let s = measure(&pitch, &lines, &config);
        println!("{}", row(&name, &s));
        if recleaning {
            let r = measure(&reclean(&pitch, &lines, &config), &lines, &config);
            println!("{}", row("  recleaned", &r));
            println!("  {}", compare(&s, &r));
            before.add(&s);
            after.add(&r);
        }
        measured.push(s);
    }
    if recleaning && measured.len() > 1 {
        println!("{}", row("TOTAL before", &before));
        println!("{}", row("TOTAL recleaned", &after));
        println!("  {}", compare(&before, &after));
    } else if measured.len() == 2 {
        println!("  {}", compare(&measured[0], &measured[1]));
    }
}
