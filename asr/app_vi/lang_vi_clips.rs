//! Everything the app can ask about one part of its two-language mode (Japanese + Vietnamese), in the app's own runtime: the Japanese
//! Parakeet, VietASR (asr/app_patches/for_app_vi) and the built-in Whisper with its two rows, each as Recognizer.java runs it.
//! Usage: lang_vi_clips <built-in Whisper dir> <Parakeet_ja dir> <VietASR dir> <list> <out.tsv> [BLANK_LESS]   BLANK_LESS as in Zipformer::load (app: 1.5 for v2)
//! list: one raw f32le 16 kHz mono file per line, 30 s at most.
//! out: file, Japanese text, score, ms, Vietnamese text, score, ms, the lone word dropped as a sound, Whisper's ms, then for its rows ja
//! and vi: tokens, log-probability sum, scored, no-speech, hit max; last how Vietnamese the part sounds to the Japanese model (sound_language.rs).
use rtranslator_native::onnx::{tensor::Tensor, Session};
use rtranslator_native::parakeet::Parakeet;
use rtranslator_native::whisper_decode::*;
use rtranslator_native::zipformer::Zipformer;
use std::collections::HashMap;
use std::io::Write;
use std::sync::Arc;
use std::time::Instant;

const JA: i64 = 50266;
const VI: i64 = 50278;

fn one(s: &Session, name: &str, t: Tensor) -> Vec<Tensor> {
    s.run(HashMap::from([(name.to_string(), t)])).unwrap()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let load = |f: &str| Session::load(&format!("{}/Whisper_{f}.onnx", a[1])).unwrap();
    let (mel_s, enc_s, init_s, dec) = (load("initializer"), load("encoder"), load("cache_initializer_batch"), load("decoder"));
    let (names, input) = (init_s.output_names().to_vec(), init_s.input_names()[0].clone());
    let (ja, vi) = (Parakeet::load(&a[2]).unwrap(), Zipformer::load(&a[3], "", a.get(6).map_or(0.0, |v| v.parse().unwrap())).unwrap());
    let one_line = |s: &str| s.replace(['\t', '\n', '\r'], " ");
    let mut out = std::io::BufWriter::new(std::fs::File::create(&a[5]).unwrap());
    for path in std::fs::read_to_string(&a[4]).unwrap().lines() {
        let pcm: Vec<f32> = std::fs::read(path).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let n = pcm.len();
        let mut padded = pcm.clone();
        padded.resize(n + 8000, 0.0); // the app adds 0.5 s of silence for Parakeet (parakeetTailPad)
        let t = Instant::now();
        let o = ja.transcribe(&padded, None).unwrap();
        let sounds = o.vietnamese.unwrap_or(f32::NAN);
        write!(out, "{path}\t{}\t{:.4}\t{}", one_line(&o.text), o.log_prob, t.elapsed().as_millis()).unwrap();
        let t = Instant::now();
        let o = vi.transcribe(&pcm).unwrap();
        write!(out, "\t{}\t{:.4}\t{}\t{}", one_line(&o.text), o.log_prob, t.elapsed().as_millis(), o.sound.unwrap_or_default()).unwrap();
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
        let rows = [JA, VI].map(|l| RowSpec { prefix: vec![50258, l, 50359, 50363], constraint: Constraint::NoTimestamps });
        let opt = Options { max_tokens, prefix_at_once: true, keep_finished: false, parallel_rows: true };
        let r = decode(&dec, enc, &rows, &opt, None).unwrap().rows;
        write!(out, "\t{}", t.elapsed().as_millis()).unwrap();
        for r in r {
            let tokens: Vec<String> = r.tokens.iter().map(|x| x.to_string()).collect();
            write!(out, "\t{}\t{}\t{}\t{}\t{}", tokens.join(","), r.logprob_sum, r.scored, r.no_speech, r.hit_max as u8).unwrap();
        }
        writeln!(out, "\t{sounds:.3}").unwrap();
        out.flush().unwrap(); // what is done counts, also when the time is up
    }
}
