//! Local whole-mix benchmark. Input is a JSON array of [audio path, reference LRC path] pairs.
//! Keep words in memory. Emit only anonymous measurements, one JSON object per recording.
#[cfg(feature = "models")]
fn main() -> Result<(), String> {
    use std::path::PathBuf;
    use velvet_align::{align, lyrics, models::OnnxAligner, run};
    let path = std::env::args_os().nth(1).ok_or("expected a local manifest")?;
    let pairs: Vec<(PathBuf, PathBuf)> =
        serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let mut model = OnnxAligner::new(None, "cpu");
    for (id, (audio, lrc)) in pairs.iter().enumerate() {
        let mut words = lyrics::from_file(lrc)?;
        let reference = std::mem::replace(&mut words.times, vec![None; words.lines.len()]);
        let samples = model.mixed(audio)?;
        let chars = model.characters()?;
        let probs = chars.log_probs(&samples)?;
        let aligned = align::align_lines(&words.lines, &words.times, &probs, &*chars, chars.blank, chars.frame_seconds);
        let lines = run::timed_lines(&words, &aligned);
        let mut measurements = vec![];
        for (line, stamp) in lines.iter().zip(reference) {
            if let Some(t) = stamp
                && !line.syllables.is_empty()
            {
                let mean = line.syllables.iter().map(|s| s.confidence).sum::<f64>() / line.syllables.len() as f64;
                measurements.push(serde_json::json!({"error":line.start-t,"confidence":mean,"flag":line.flag}));
            }
        }
        if measurements.is_empty() {
            return Err(format!("recording {id} has no reference lines"));
        }
        println!("{}", serde_json::json!({"id":id,"lines":measurements}));
    }
    Ok(())
}

#[cfg(not(feature = "models"))]
fn main() {
    panic!("singing benchmark requires the models feature");
}
