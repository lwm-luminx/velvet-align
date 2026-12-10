//! Chromaprint's audio fingerprint in Rust, so Velvet Display (sandboxed, it can't run `fpcalc`) and Arbiter can
//! fingerprint a song in process. It is Chromaprint's default algorithm (`TEST2`, what `fpcalc` and AcoustID use),
//! ported from Chromaprint's MIT-licensed parts: the chroma, chroma filter and normalizer, the integral image, the
//! filters and classifiers, and the fingerprint compressor.
//!
//! Chromaprint is Copyright (C) 2010-2016 Lukas Lalinsky; those parts are under the MIT License, whose text is in
//! this crate's LICENSE file. Chromaprint's LGPL resampler (from FFmpeg) is not ported: [`fingerprint_file`]
//! resamples with [`crate::audio::resample`] instead, so a fingerprint can differ from `fpcalc`'s in a few bits, as two
//! encodings of one recording do; AcoustID and [`crate::identity::similarity`] match on similarity, not equality.
//!
//! Feed [`Chromaprint`] mono 16-bit samples at [`SAMPLE_RATE`] with [`Chromaprint::consume`], then read
//! [`Chromaprint::fingerprint`] (raw sub-fingerprints, about eight a second) or [`Chromaprint::compressed`] (what
//! `fpcalc` prints and AcoustID's lookup takes).

use std::f64::consts::PI;
use std::sync::LazyLock;

/// The sample rate Chromaprint works at.
pub const SAMPLE_RATE: u32 = 11025;
/// AcoustID's algorithm number for this fingerprint (Chromaprint's `CHROMAPRINT_ALGORITHM_TEST2`).
pub const ALGORITHM: u8 = 1;
const FRAME_SIZE: usize = 4096;
/// A frame every 1365 samples: frames overlap by two thirds.
const FRAME_STEP: usize = FRAME_SIZE - (FRAME_SIZE - FRAME_SIZE / 3);
const MIN_FREQUENCY: f64 = 28.0;
const MAX_FREQUENCY: f64 = 3520.0;
const BANDS: usize = 12;
const FILTER_COEFFICIENTS: [f64; 5] = [0.25, 0.75, 1.0, 0.75, 0.25];
const GRAY_CODE: [u32; 4] = [0, 1, 3, 2];
/// Sub-fingerprints a second: one per frame step.
pub const RATE: f64 = SAMPLE_RATE as f64 / FRAME_STEP as f64;

/// A Haar-like filter (type 0-5) over `width` frames and `height` bands from band `y`, with its three thresholds.
struct Classifier {
    kind: u8,
    y: usize,
    height: usize,
    width: usize,
    thresholds: [f64; 3],
}

const fn c(kind: u8, y: usize, height: usize, width: usize, t0: f64, t1: f64, t2: f64) -> Classifier {
    Classifier { kind, y, height, width, thresholds: [t0, t1, t2] }
}

/// Chromaprint's `TEST2` classifiers (fingerprinter_configuration.cpp).
const CLASSIFIERS: [Classifier; 16] = [
    c(0, 4, 3, 15, 1.98215, 2.35817, 2.63523),
    c(4, 4, 6, 15, -1.03809, -0.651211, -0.282167),
    c(1, 0, 4, 16, -0.298702, 0.119262, 0.558497),
    c(3, 8, 2, 12, -0.105439, 0.0153946, 0.135898),
    c(3, 4, 4, 8, -0.142891, 0.0258736, 0.200632),
    c(4, 0, 3, 5, -0.826319, -0.590612, -0.368214),
    c(1, 2, 2, 9, -0.557409, -0.233035, 0.0534525),
    c(2, 7, 3, 4, -0.0646826, 0.00620476, 0.0784847),
    c(2, 6, 2, 16, -0.192387, -0.029699, 0.215855),
    c(2, 1, 3, 2, -0.0397818, -0.00568076, 0.0292026),
    c(5, 10, 1, 15, -0.53823, -0.369934, -0.190235),
    c(3, 6, 2, 10, -0.124877, 0.0296483, 0.139239),
    c(2, 1, 1, 14, -0.101475, 0.0225617, 0.231971),
    c(3, 5, 6, 4, -0.0799915, -0.00729616, 0.063262),
    c(1, 9, 2, 12, -0.272556, 0.019424, 0.302559),
    c(3, 4, 2, 14, -0.164292, -0.0321188, 0.0846339),
];

const MAX_FILTER_WIDTH: usize = 16;

impl Classifier {
    /// The filter at frame `x`, compared as ln((1 + a) / (1 + b)).
    fn apply(&self, x: usize, area: &impl Fn(usize, usize, usize, usize) -> f64) -> f64 {
        let (y, w, h) = (self.y, self.width, self.height);
        let (a, b) = match self.kind {
            0 => (area(x, y, x + w, y + h), 0.0),
            1 => (area(x, y + h / 2, x + w, y + h), area(x, y, x + w, y + h / 2)),
            2 => (area(x + w / 2, y, x + w, y + h), area(x, y, x + w / 2, y + h)),
            3 => (
                area(x, y + h / 2, x + w / 2, y + h) + area(x + w / 2, y, x + w, y + h / 2),
                area(x, y, x + w / 2, y + h / 2) + area(x + w / 2, y + h / 2, x + w, y + h),
            ),
            4 => (
                area(x, y + h / 3, x + w, y + 2 * (h / 3)),
                area(x, y, x + w, y + h / 3) + area(x, y + 2 * (h / 3), x + w, y + h),
            ),
            _ => (
                area(x + w / 3, y, x + 2 * (w / 3), y + h),
                area(x, y, x + w / 3, y + h) + area(x + 2 * (w / 3), y, x + w, y + h),
            ),
        };
        ((1.0 + a) / (1.0 + b)).ln()
    }

    fn quantize(&self, value: f64) -> usize {
        let [t0, t1, t2] = self.thresholds;
        if value < t1 {
            if value < t0 { 0 } else { 1 }
        } else if value < t2 {
            2
        } else {
            3
        }
    }
}

/// Each FFT bin's chroma band, -1 outside 28 Hz to 3520 Hz.
static NOTES: LazyLock<Vec<i32>> = LazyLock::new(|| {
    let mut notes = vec![-1; FRAME_SIZE / 2 + 1];
    let index = |frequency: f64| (FRAME_SIZE as f64 * frequency / SAMPLE_RATE as f64).round() as usize;
    let (low, high) = (index(MIN_FREQUENCY).max(1), index(MAX_FREQUENCY).min(FRAME_SIZE / 2));
    for (bin, note) in notes.iter_mut().enumerate().take(high).skip(low) {
        let frequency = bin as f64 * SAMPLE_RATE as f64 / FRAME_SIZE as f64;
        let octave = (frequency / (440.0 / 16.0)).ln() / 2f64.ln();
        *note = (BANDS as f64 * (octave - octave.floor())) as i32;
    }
    notes
});

/// A radix-2 FFT of real frames, Hamming-windowed as Chromaprint does, giving each bin's power.
struct RealFft {
    window: Vec<f64>,
    cosines: Vec<f64>,
    sines: Vec<f64>,
    reversed: Vec<usize>,
}

impl RealFft {
    fn new(size: usize) -> Self {
        // Scaled to int16, as Chromaprint does, so its silence threshold means the same.
        let window = (0..size)
            .map(|i| (0.54 - 0.46 * (i as f64 * 2.0 * PI / (size - 1) as f64).cos()) / i16::MAX as f64)
            .collect();
        let cosines = (0..size / 2).map(|k| (-2.0 * PI * k as f64 / size as f64).cos()).collect();
        let sines = (0..size / 2).map(|k| (-2.0 * PI * k as f64 / size as f64).sin()).collect();
        let levels = size.trailing_zeros();
        let reversed = (0..size)
            .map(|index| {
                let (mut result, mut value) = (0, index);
                for _ in 0..levels {
                    result = (result << 1) | (value & 1);
                    value >>= 1;
                }
                result
            })
            .collect();
        RealFft { window, cosines, sines, reversed }
    }

    /// |X[k]|² for k in 0..=size/2.
    fn power_spectrum(&self, samples: &[i16]) -> Vec<f64> {
        let size = self.window.len();
        let mut real = vec![0f64; size];
        let mut imaginary = vec![0f64; size];
        for index in 0..size {
            real[self.reversed[index]] = samples[index] as f64 * self.window[index];
        }
        let mut length = 2;
        while length <= size {
            let (half, step) = (length / 2, size / length);
            let mut block = 0;
            while block < size {
                for k in 0..half {
                    let (c, s) = (self.cosines[k * step], self.sines[k * step]);
                    let (i, j) = (block + k, block + k + half);
                    let tr = real[j] * c - imaginary[j] * s;
                    let ti = real[j] * s + imaginary[j] * c;
                    real[j] = real[i] - tr;
                    imaginary[j] = imaginary[i] - ti;
                    real[i] += tr;
                    imaginary[i] += ti;
                }
                block += length;
            }
            length <<= 1;
        }
        (0..=size / 2).map(|k| real[k] * real[k] + imaginary[k] * imaginary[k]).collect()
    }
}

/// A fingerprint being made: feed it samples, read the sub-fingerprints so far.
pub struct Chromaprint {
    fingerprint: Vec<u32>,
    pending: Vec<i16>,
    fft: RealFft,
    chroma_history: Vec<[f64; BANDS]>,
    integral: Vec<[f64; BANDS]>,
}

impl Default for Chromaprint {
    fn default() -> Self {
        Self::new()
    }
}

impl Chromaprint {
    pub fn new() -> Self {
        Chromaprint {
            fingerprint: vec![],
            pending: vec![],
            fft: RealFft::new(FRAME_SIZE),
            chroma_history: vec![],
            integral: vec![],
        }
    }

    /// Adds mono samples at 11025 Hz.
    pub fn consume(&mut self, samples: &[i16]) {
        self.pending.extend_from_slice(samples);
        let mut start = 0;
        while self.pending.len() - start >= FRAME_SIZE {
            let frame = self.pending[start..start + FRAME_SIZE].to_vec();
            self.frame(&frame);
            start += FRAME_STEP;
        }
        if start > 0 {
            self.pending.drain(..start);
        }
    }

    /// The raw fingerprint so far, one 32-bit sub-fingerprint per frame step once the first 16 frames are in.
    pub fn fingerprint(&self) -> &[u32] {
        &self.fingerprint
    }

    /// The fingerprint as `fpcalc` prints it and AcoustID takes it: compressed, URL-safe base64 without padding.
    pub fn compressed(&self) -> String {
        compress(&self.fingerprint, ALGORITHM)
    }

    fn frame(&mut self, samples: &[i16]) {
        let power = self.fft.power_spectrum(samples);
        let mut chroma = [0f64; BANDS];
        for (bin, &note) in NOTES.iter().enumerate() {
            if note >= 0 {
                chroma[note as usize] += power[bin];
            }
        }
        self.chroma_history.push(chroma);
        if self.chroma_history.len() < FILTER_COEFFICIENTS.len() {
            return;
        }
        if self.chroma_history.len() > FILTER_COEFFICIENTS.len() {
            self.chroma_history.remove(0);
        }
        let mut filtered = [0f64; BANDS];
        for (row, coefficient) in self.chroma_history.iter().zip(FILTER_COEFFICIENTS) {
            for band in 0..BANDS {
                filtered[band] += row[band] * coefficient;
            }
        }
        let norm = filtered.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm < 0.01 {
            filtered = [0.0; BANDS];
        } else {
            for value in &mut filtered {
                *value /= norm;
            }
        }
        self.add_row(&filtered);
        if self.integral.len() >= MAX_FILTER_WIDTH {
            let value = self.subfingerprint(self.integral.len() - MAX_FILTER_WIDTH);
            self.fingerprint.push(value);
        }
    }

    fn add_row(&mut self, row: &[f64; BANDS]) {
        let mut sums = [0f64; BANDS];
        let mut running = 0.0;
        let last = self.integral.last().copied();
        for band in 0..BANDS {
            running += row[band];
            sums[band] = running + last.map_or(0.0, |l| l[band]);
        }
        self.integral.push(sums);
    }

    fn subfingerprint(&self, offset: usize) -> u32 {
        let integral = &self.integral;
        // The sum of rows r1..r2 (frames) and columns c1..c2 (chroma bands).
        let area = |r1: usize, c1: usize, r2: usize, c2: usize| -> f64 {
            if r1 == r2 || c1 == c2 {
                return 0.0;
            }
            let at = |row: isize, column: isize| {
                if row < 0 || column < 0 { 0.0 } else { integral[row as usize][column as usize] }
            };
            let (r1, c1, r2, c2) = (r1 as isize, c1 as isize, r2 as isize, c2 as isize);
            at(r2 - 1, c2 - 1) - at(r1 - 1, c2 - 1) - at(r2 - 1, c1 - 1) + at(r1 - 1, c1 - 1)
        };
        CLASSIFIERS.iter().fold(0u32, |bits, classifier| {
            (bits << 2) | GRAY_CODE[classifier.quantize(classifier.apply(offset, &area))]
        })
    }
}

/// Fingerprints mono 11025 Hz samples in one go.
pub fn fingerprint(samples: &[i16]) -> Vec<u32> {
    let mut printer = Chromaprint::new();
    printer.consume(samples);
    printer.fingerprint
}

/// Compresses a raw fingerprint the way Chromaprint does (fingerprint_compressor.cpp): each sub-fingerprint XOR the
/// one before, its set bits as gaps in 3-bit values (7 and over spill into 5-bit values), behind a 4-byte header of
/// algorithm and length, as URL-safe base64 without padding.
pub fn compress(fingerprint: &[u32], algorithm: u8) -> String {
    let (mut normal, mut exceptional) = (Vec::<u8>::new(), Vec::<u8>::new());
    for (index, &value) in fingerprint.iter().enumerate() {
        let mut x = if index == 0 { value } else { value ^ fingerprint[index - 1] };
        let (mut bit, mut last) = (1u32, 0u32);
        while x != 0 {
            if x & 1 != 0 {
                let gap = bit - last;
                if gap >= 7 {
                    normal.push(7);
                    exceptional.push((gap - 7) as u8);
                } else {
                    normal.push(gap as u8);
                }
                last = bit;
            }
            x >>= 1;
            bit += 1;
        }
        normal.push(0);
    }
    let size = fingerprint.len();
    let mut bytes = vec![algorithm, (size >> 16) as u8, (size >> 8) as u8, size as u8];
    bytes.extend(pack(&normal, 3));
    bytes.extend(pack(&exceptional, 5));
    base64_url(&bytes)
}

/// Packs small values into bytes, least significant bit first.
fn pack(values: &[u8], bits: usize) -> Vec<u8> {
    let mut out = vec![0u8; (values.len() * bits).div_ceil(8)];
    let mut position = 0;
    for &value in values {
        for bit in 0..bits {
            if value & (1 << bit) != 0 {
                out[(position + bit) / 8] |= 1 << ((position + bit) % 8);
            }
        }
        position += bits;
    }
    out
}

fn base64_url(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n =
            (chunk[0] as u32) << 16 | (*chunk.get(1).unwrap_or(&0) as u32) << 8 | *chunk.get(2).unwrap_or(&0) as u32;
        for i in 0..=chunk.len() {
            out.push(ALPHABET[(n >> (18 - 6 * i) & 63) as usize] as char);
        }
    }
    out
}

/// Mono float samples (-1 to 1) at `rate` to the 16-bit 11025 Hz samples Chromaprint takes.
pub fn prepare(mono: &[f32], rate: u32) -> Vec<i16> {
    crate::audio::resample(mono, rate, SAMPLE_RATE)
        .into_iter()
        .map(|v| (v * 32767.0).round().clamp(-32768.0, 32767.0) as i16)
        .collect()
}

/// A file's fingerprint: the raw sub-fingerprints of its first `seconds` (all of it when None), channels averaged as
/// `fpcalc` does, and the whole file's duration in seconds (what AcoustID wants with it).
#[cfg(feature = "models")]
pub fn fingerprint_file(path: &std::path::Path, seconds: Option<f64>) -> Result<(Vec<u32>, f64), String> {
    let audio = crate::audio::load(path)?;
    let mut mono = audio.mono();
    let duration = mono.len() as f64 / audio.rate as f64;
    if let Some(seconds) = seconds {
        mono.truncate((seconds.max(0.0) * audio.rate as f64) as usize);
    }
    Ok((fingerprint(&prepare(&mono, audio.rate)), duration))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A test signal: half-second chords stepped by a linear congruential generator, at 11025 Hz. The expected values
    /// are what `fpcalc -raw` (Chromaprint 1.5.1) printed for the same samples written to a WAV file.
    fn chords(seconds: usize) -> Vec<i16> {
        let rate = 11025usize;
        let (mut state, mut base, mut out) = (12345u64, 0f64, vec![]);
        for n in 0..seconds * rate {
            if n % (rate / 2) == 0 {
                state = state.wrapping_mul(1103515245).wrapping_add(12345) % 2147483648;
                base = 220.0 * 2f64.powf((state % 24) as f64 / 12.0);
            }
            let t = n as f64 / rate as f64;
            let v = 6000.0
                * ((2.0 * PI * base * t).sin()
                    + 0.5 * (2.0 * PI * base * 1.5 * t).sin()
                    + 0.3 * (2.0 * PI * base * 2.0 * t).sin());
            out.push(v.round() as i16);
        }
        out
    }

    const FPCALC_RAW: [u32; 75] = [
        3467129002, 3467129002, 3450347689, 3433652392, 3433685160, 3438129580, 3429208488, 3425801128, 3442705128,
        3442641464, 3476220427, 1328736778, 1244817930, 1261644298, 1269840138, 1336939530, 1336672346, 1302855870,
        1302937764, 1302978720, 1282056352, 1277866384, 69636480, 69374848, 69370560, 19040768, 320907812, 304130596,
        841001516, 572566313, 572586042, 572543002, 572522730, 841220266, 845037738, 542032042, 550416810, 546223722,
        546290191, 546286095, 546154767, 546744333, 559331341, 573750287, 573751310, 1647444030, 1647444014,
        1647453166, 1649615534, 1652564654, 1635794614, 1887442562, 1887699586, 1350566529, 1350582912, 1082167988,
        1077981852, 1343274504, 1395829256, 1378003464, 1378003464, 1378069002, 1377957898, 1377833994, 1377828922,
        1130364970, 1084162090, 1083048042, 1083061098, 1083060841, 1082995304, 1082981992, 1087158856, 1075624520,
        1128184520,
    ];

    const FPCALC_COMPRESSED: &str = "AQAAS5LUWFKyAMkf5DqOmSKxm_glXOxRhUWyPEeOX7iOZ4xxRUdFOcGW_JByYReuNEEzHn3z4cdFPLywnR8OHpGPZMwEW0KTVPiPT0nwdjiT40lyRAtTHM-hPwr-BPoXBXmSoHmO4kmI6w2eKWCcPJhinbiM5EeOKVcO6g-mLZdxlQtOQMen4VESNBV6EU-SJAl-4lmQHHnwLIHL4wp-LgCknJDIEAAEgpNAQQhDwCBoiDAEACYEORsoAyUhQDEigGCGCEMgAIIqhChygAlCEIcGWQoMARIJLgw";

    #[test]
    fn matches_fpcalc() {
        let printed = fingerprint(&chords(12));
        assert_eq!(printed.len(), FPCALC_RAW.len());
        let differing: u32 = printed.iter().zip(FPCALC_RAW).map(|(a, b)| (a ^ b).count_ones()).sum();
        assert_eq!(differing, 0);
        assert_eq!(compress(&FPCALC_RAW, ALGORITHM), FPCALC_COMPRESSED);
    }

    #[test]
    fn streams_in_any_chunks() {
        let samples = chords(6);
        let mut printer = Chromaprint::new();
        let mut index = 0;
        for size in [1, 500, 4095, 4097, 1365, 10000] {
            if index >= samples.len() {
                break;
            }
            printer.consume(&samples[index..samples.len().min(index + size)]);
            index += size;
        }
        printer.consume(&samples[index.min(samples.len())..]);
        assert_eq!(printer.fingerprint(), fingerprint(&samples).as_slice());
        assert!(!printer.fingerprint().is_empty());
        assert!(printer.compressed().starts_with("AQAA"));
    }

    #[test]
    fn silence_is_steady() {
        let printed = fingerprint(&vec![0i16; 11025 * 4]);
        assert!(printed.windows(2).all(|w| w[0] == w[1]));
    }

    #[test]
    fn finds_itself() {
        let printed = fingerprint(&chords(12));
        assert!(crate::identity::similarity(&printed, &printed[..], 0) > 0.999);
    }

    fn write_wav(path: &std::path::Path, samples: &[i16], rate: u32) {
        let data: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let mut bytes = b"RIFF".to_vec();
        bytes.extend((36 + data.len() as u32).to_le_bytes());
        bytes.extend(b"WAVEfmt ");
        bytes.extend(16u32.to_le_bytes());
        bytes.extend(1u16.to_le_bytes());
        bytes.extend(1u16.to_le_bytes());
        bytes.extend(rate.to_le_bytes());
        bytes.extend((rate * 2).to_le_bytes());
        bytes.extend(2u16.to_le_bytes());
        bytes.extend(16u16.to_le_bytes());
        bytes.extend(b"data");
        bytes.extend((data.len() as u32).to_le_bytes());
        bytes.extend(data);
        std::fs::write(path, bytes).unwrap();
    }

    #[cfg(feature = "models")]
    #[test]
    fn a_file_at_11025_hz_matches_fpcalc() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chords.wav");
        write_wav(&path, &chords(12), SAMPLE_RATE);
        let (printed, duration) = fingerprint_file(&path, None).unwrap();
        assert!((duration - 12.0).abs() < 0.001);
        let differing: u32 = printed.iter().zip(FPCALC_RAW).map(|(a, b)| (a ^ b).count_ones()).sum();
        assert_eq!(printed.len(), FPCALC_RAW.len());
        assert!(differing <= 32, "{differing} bits differ");
        let (short, _) = fingerprint_file(&path, Some(6.0)).unwrap();
        assert!(short.len() < printed.len());
    }

    #[cfg(feature = "models")]
    #[test]
    fn a_resampled_file_is_the_same_recording() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chords-22050.wav");
        // The same chords at twice the rate: every sample repeated, then low-passed by the resampler.
        let doubled: Vec<i16> = chords(12).into_iter().flat_map(|s| [s, s]).collect();
        write_wav(&path, &doubled, 22050);
        let (printed, _) = fingerprint_file(&path, None).unwrap();
        assert!(crate::identity::similarity(&printed, &FPCALC_RAW, 2) > 0.8);
    }

    #[test]
    fn base64_matches_the_standard_alphabet_without_padding() {
        assert_eq!(base64_url(b"\xfb\xff"), "-_8");
        assert_eq!(base64_url(b"abc"), "YWJj");
        assert_eq!(base64_url(b"a"), "YQ");
    }
}
