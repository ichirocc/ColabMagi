//! Everything the app can ask about one part of its two-language mode (Japanese + Nepali), in the app's own runtime: the Japanese
//! Parakeet, the Nepali model (Parakeet_ne) and the built-in Whisper with its two rows, each as Recognizer.java runs it.
//! Usage: lang_clips <built-in Whisper dir> <Parakeet_ja dir> <Parakeet_ne dir> <whisper_ne_allowed_tokens.bin> <pieces.bin> <list> <out.tsv>
//! list: one raw f32le 16 kHz mono file per line, 30 s at most. pieces.bin: one length byte and the bytes, for every token of the vocabulary.
//! out: file, Japanese text, score, ms, Nepali text, score, ms, Whisper's ms, then for its rows ja and ne: tokens, log-probability sum, scored,
//! no-speech, hit max.
use rtranslator_native::onnx::{tensor::Tensor, Session};
use rtranslator_native::parakeet::Parakeet;
use rtranslator_native::whisper_decode::*;
use std::collections::HashMap;
use std::io::Write;
use std::sync::Arc;
use std::time::Instant;

const JA: i64 = 50266;
const NE: i64 = 50313;

fn one(s: &Session, name: &str, t: Tensor) -> Vec<Tensor> {
    s.run(HashMap::from([(name.to_string(), t)])).unwrap()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let load = |f: &str| Session::load(&format!("{}/Whisper_{f}.onnx", a[1])).unwrap();
    let (mel_s, enc_s, init_s, dec) = (load("initializer"), load("encoder"), load("cache_initializer_batch"), load("decoder"));
    let (names, input) = (init_s.output_names().to_vec(), init_s.input_names()[0].clone());
    let (ja, ne) = (Parakeet::load(&a[2]).unwrap(), Parakeet::load(&a[3]).unwrap());
    let allowed = std::fs::read(&a[4]).unwrap().iter().flat_map(|b| (0..8).map(move |i| b >> i & 1 == 1)).collect();
    let (raw, mut pieces, mut k) = (std::fs::read(&a[5]).unwrap(), TokenBytes::default(), 0);
    while k < raw.len() {
        let end = k + 1 + raw[k] as usize;
        pieces.bytes.extend(&raw[k + 1..end]);
        pieces.ends.push(pieces.bytes.len() as u32);
        k = end;
    }
    let mask = Arc::new(NeMask { allowed, pieces: Some(Arc::new(pieces)) });
    let one_line = |s: &str| s.replace(['\t', '\n', '\r'], " ");
    let mut out = std::io::BufWriter::new(std::fs::File::create(&a[7]).unwrap());
    for path in std::fs::read_to_string(&a[6]).unwrap().lines() {
        let pcm: Vec<f32> = std::fs::read(path).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let n = pcm.len();
        write!(out, "{path}").unwrap();
        let mut padded = pcm.clone();
        padded.resize(n + 8000, 0.0); // the app adds 0.5 s of silence for both Parakeets (parakeetTailPad)
        for p in [&ja, &ne] {
            let t = Instant::now();
            let o = p.transcribe(&padded, None).unwrap();
            write!(out, "\t{}\t{:.4}\t{}", one_line(&o.text), o.log_prob, t.elapsed().as_millis()).unwrap();
        }
        // the two rows: the whole 30 s encoded once, given to the decoder twice
        let t = Instant::now();
        let mel = one(&mel_s, "audio_pcm", Tensor::f32(vec![1, n], pcm)).remove(0);
        let h = one(&enc_s, "input_features", mel).remove(0);
        let v = h.as_f32().unwrap();
        let two = Tensor::f32(vec![2, h.shape[1], h.shape[2]], [v, v].concat());
        let kv: HashMap<&String, Tensor> = names.iter().zip(one(&init_s, &input, two)).collect();
        let get = |i: usize, k: &str| Arc::new(kv[&format!("present.{i}.encoder.{k}")].clone());
        let enc = (0..names.len() / 2).map(|i| (get(i, "key"), get(i, "value"))).collect();
        let max_tokens = ((n as f64 / 16000.0 * 30.0).ceil() as usize).clamp(1, 445);
        let rows = [(JA, Constraint::NoTimestamps), (NE, Constraint::Nepali(mask.clone()))]
            .map(|(l, constraint)| RowSpec { prefix: vec![50258, l, 50359, 50363], constraint });
        let opt = Options { max_tokens, prefix_at_once: true, keep_finished: false, parallel_rows: true };
        let r = decode(&dec, enc, &rows, &opt, None).unwrap().rows;
        write!(out, "\t{}", t.elapsed().as_millis()).unwrap();
        for r in r {
            let tokens: Vec<String> = r.tokens.iter().map(|x| x.to_string()).collect();
            write!(out, "\t{}\t{}\t{}\t{}\t{}", tokens.join(","), r.logprob_sum, r.scored, r.no_speech, r.hit_max as u8).unwrap();
        }
        writeln!(out).unwrap();
        out.flush().unwrap(); // what is done counts, also when the time is up
    }
}
