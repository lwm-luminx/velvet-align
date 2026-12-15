//! velvet-align: syllable timing for sung lyrics from audio the venue owns, on the venue's own Mac.
//!
//! The pieces, from the bottom up: lyric text and its digests ([`text`]), CTC forced alignment ([`ctc`], [`align`]),
//! the Velvet JSON timing file ([`timing`]), where the words come from ([`lyrics`], [`proxy`]), who the recording is
//! ([`identity`], [`chromaprint`], [`musicbrainz`]), a night's set or a library ([`batch`], [`library`], [`redo`]), the run that ties
//! them together ([`run`]), the models ([`models`], with the `models` feature), the background agent Velvet Display
//! hands folders to ([`agent`]), and the C library for Velvet Display and Arbiter ([`ffi`]).

pub mod agent;
pub mod align;
mod atomic;
pub mod audio;
pub mod batch;
pub mod chromaprint;
pub mod ctc;
pub mod download;
pub mod features;
pub mod ffi;
pub mod identity;
pub mod library;
pub mod lyrics;
pub mod melody;
#[cfg(feature = "models")]
pub mod models;
pub mod musicbrainz;
pub mod pitch;
pub mod pitch_stats;
pub mod proxy;
pub mod redo;
pub mod rhythm;
pub mod run;
pub mod text;
pub mod timing;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The aligner this build has: the ONNX models, or none (a build without the `models` feature can still prepare,
/// identify and dry-run, and take an [`run::Aligner`] from its caller).
#[cfg(feature = "models")]
pub fn default_aligner(models: Option<&std::path::Path>, device: &str) -> Box<dyn run::Aligner + Send> {
    Box::new(models::OnnxAligner::new(models, device))
}

#[cfg(not(feature = "models"))]
pub fn default_aligner(_models: Option<&std::path::Path>, _device: &str) -> Box<dyn run::Aligner + Send> {
    struct NoModels;
    impl run::Aligner for NoModels {
        fn lines(&mut self, _job: &run::Job, _separate: bool) -> Result<Vec<timing::Line>, String> {
            Err("this build has no models (build with --features models)".into())
        }
    }
    Box::new(NoModels)
}
