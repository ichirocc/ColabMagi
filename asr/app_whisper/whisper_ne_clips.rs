//! The app's Nepali Whisper (files/Whisper_ne) on a list of clips, the way Recognizer.java runs one Nepali part:
//! Whisper_initializer (log-mel) -> encoder over the spoken length + 1 s -> cache initializer -> greedy decoding.
//! Usage: whisper_ne_clips <Whisper_ne dir> <Whisper_initializer.onnx> <id of <|ne|>> <list> <out.tsv>
//! list: one raw f32le 16 kHz mono file per line. out: file, tokens, log-probability sum, scored, no-speech, hit max, ms x4.
use rtranslator_native::onnx::tensor::Tensor;
use rtranslator_native::onnx::Session;
use rtranslator_native::whisper_decode::*;
use std::collections::HashMap;
use std::io::Write;
use std::sync::Arc;
use std::time::Instant;

/// EncoderLength.spoken
fn frames(samples: usize) -> usize {
    let n = (samples / 160 + 100).clamp(1000, 3000);
    n + (n & 1)
}

fn one(s: &Session, name: &str, t: Tensor) -> Vec<Tensor> {
    s.run(HashMap::from([(name.to_string(), t)])).unwrap()
}

fn memory(what: &str) {
    let s = std::fs::read_to_string("/proc/self/status").unwrap();
    let mb = |k: &str| s.lines().find(|l| l.starts_with(k)).unwrap().split_whitespace().nth(1).unwrap().parse::<u64>().unwrap() / 1000;
    println!("memory {what}: now {} MB, peak {} MB", mb("VmRSS:"), mb("VmHWM:"));
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let load = |p: String| Session::load(&p).unwrap();
    let t = Instant::now();
    let (mel_s, enc_s) = (load(a[2].clone()), load(format!("{}/Whisper_encoder.onnx", a[1])));
    let (init_s, dec) = (load(format!("{}/Whisper_cache_initializer.onnx", a[1])), load(format!("{}/Whisper_decoder.onnx", a[1])));
    println!("load {} ms", t.elapsed().as_millis());
    memory("loaded");
    let ne: i64 = a[3].parse().unwrap();
    let names = init_s.output_names().to_vec();
    let mut out = std::io::BufWriter::new(std::fs::File::create(&a[5]).unwrap());
    for path in std::fs::read_to_string(&a[4]).unwrap().lines() {
        let pcm: Vec<f32> = std::fs::read(path).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let n = pcm.len();
        let mut ms = vec![];
        let t = Instant::now();
        let mel = one(&mel_s, "audio_pcm", Tensor::f32(vec![1, n], pcm)).remove(0);
        let (bands, total, f) = (mel.shape[1], mel.shape[2], frames(n));
        let v = mel.as_f32().unwrap();
        let cut: Vec<f32> = (0..bands).flat_map(|b| v[b * total..b * total + f.min(total)].iter().copied()).collect();
        ms.push(t.elapsed().as_millis());
        let t = Instant::now();
        let hidden = one(&enc_s, "input_features", Tensor::f32(vec![1, bands, f.min(total)], cut)).remove(0);
        ms.push(t.elapsed().as_millis());
        let t = Instant::now();
        let kv: HashMap<&String, Tensor> = names.iter().zip(one(&init_s, "encoder_hidden_states", hidden)).collect();
        let get = |i: usize, k: &str| Arc::new(kv[&format!("present.{i}.encoder.{k}")].clone());
        let enc = (0..names.len() / 2).map(|i| (get(i, "key"), get(i, "value"))).collect();
        ms.push(t.elapsed().as_millis());
        let t = Instant::now();
        let max_tokens = ((n as f64 / 16000.0 * 30.0).ceil() as usize).clamp(1, 445);
        let rows = [RowSpec { prefix: vec![50258, ne, 50359, 50363], constraint: Constraint::NoTimestamps }];
        let r = decode(&dec, enc, &rows, &Options { max_tokens, prefix_at_once: true, keep_finished: false, parallel_rows: true }, None).unwrap().rows.remove(0);
        ms.push(t.elapsed().as_millis());
        let join = |v: Vec<String>| v.join(",");
        writeln!(out, "{path}\t{}\t{}\t{}\t{}\t{}\t{}", join(r.tokens.iter().map(|x| x.to_string()).collect()), r.logprob_sum, r.scored, r.no_speech,
            r.hit_max as u8, join(ms.iter().map(|x| x.to_string()).collect())).unwrap();
    }
    memory("end");
}
