//! Runs the Rust model pipeline on files, for archive/python/check_untrained.py: Demucs separation, wav2vec2 log
//! probabilities and the resampler, each written as raw little-endian f32 to compare with PyTorch.

use std::path::Path;

use velvet_align::{audio, models};

fn write(path: &str, v: &[f32]) {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(path, bytes).unwrap();
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let folder = Path::new(&a[2]);
    match a[1].as_str() {
        "demucs" => {
            let input = audio::load(Path::new(&a[3])).unwrap();
            let mut d = models::Demucs::load(folder, "cpu").unwrap();
            let t = std::time::Instant::now();
            let out = d.separate(&[input.channels[0].clone(), input.channels[1].clone()], "vocals").unwrap();
            eprintln!("separated in {:?}", t.elapsed());
            let mut all = out[0].clone();
            all.extend(&out[1]);
            write(&a[4], &all);
        }
        "wav2vec2" => {
            let bytes = std::fs::read(&a[3]).unwrap();
            let samples: Vec<f32> = bytes.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let mut c = models::Characters::load(folder, "cpu").unwrap();
            let lp = c.log_probs(&samples).unwrap();
            eprintln!("{} frames x {}", lp.frames, lp.vocabulary);
            write(&a[4], &lp.values);
        }
        "resample" => {
            let input = audio::load(Path::new(&a[3])).unwrap();
            write(&a[4], &audio::resample(&input.channels[0], input.rate, a[5].parse().unwrap()));
        }
        _ => panic!(),
    }
}
