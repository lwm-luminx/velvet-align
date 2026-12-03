//! Measure one research backend per process so external peak-memory measurements are comparable.
use clap::Parser;
use serde_json::json;
use std::path::PathBuf;
use velvet_align::{audio, batch, features::sound::Sound};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    folder: PathBuf,
    #[arg(long)]
    models: PathBuf,
    #[arg(long, value_parser=["clap2","beats","musicfm","clap"])]
    model: String,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 12)]
    limit: usize,
}
fn main() -> Result<(), String> {
    let args = Args::parse();
    let start = std::time::Instant::now();
    let mut model = Sound::load(&args.models, &args.model)?;
    let mut rows = vec![];
    for path in batch::audio_files(&args.folder).into_iter().take(args.limit) {
        eprintln!("{}: {}", args.model, path.display());
        let begin = std::time::Instant::now();
        let audio = audio::load(&path)?;
        let result = model.measure(&audio)?;
        rows.push(json!({"file":path,"result":result,"totalSeconds":begin.elapsed().as_secs_f64()}));
        std::fs::write(
            &args.out,
            serde_json::to_vec_pretty(&json!({"model":args.model,"tracks":rows,
            "totalSeconds":start.elapsed().as_secs_f64()}))
            .unwrap(),
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}
