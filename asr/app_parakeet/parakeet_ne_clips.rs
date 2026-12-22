//! The trained Nepali model (Parakeet_ne, int8) on the same list of clips as whisper_ne_clips, in the app's own runtime.
//! Usage: parakeet_ne_clips <Parakeet_ne dir> <list> <out.tsv>
//! list: one raw f32le 16 kHz mono file per line. out: file, text, ms x3 (features, encoder, decoder), the text of the CTC head,
//! average log probability of the written pieces (the score the app keeps a minimum for).
use rtranslator_native::parakeet::{Parakeet, CTC_CHECK};
use std::io::Write;
use std::time::Instant;

fn memory(what: &str) {
    let s = std::fs::read_to_string("/proc/self/status").unwrap();
    let mb = |k: &str| s.lines().find(|l| l.starts_with(k)).unwrap().split_whitespace().nth(1).unwrap().parse::<u64>().unwrap() / 1000;
    println!("memory {what}: now {} MB, peak {} MB", mb("VmRSS:"), mb("VmHWM:"));
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t = Instant::now();
    let p = Parakeet::load(&a[1]).unwrap();
    CTC_CHECK.store(true, std::sync::atomic::Ordering::Relaxed);
    println!("load {} ms", t.elapsed().as_millis());
    memory("loaded");
    let mut out = std::io::BufWriter::new(std::fs::File::create(&a[3]).unwrap());
    for path in std::fs::read_to_string(&a[2]).unwrap().lines() {
        let pcm: Vec<f32> = std::fs::read(path).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let o = p.transcribe(&pcm, None).unwrap();
        let one_line = |s: &str| s.replace(['\t', '\n'], " ");
        writeln!(out, "{path}\t{}\t{},{},{}\t{}\t{:.4}", one_line(&o.text), o.feat_ms, o.enc_ms, o.dec_ms, one_line(o.ctc_text.as_deref().unwrap_or("")), o.log_prob).unwrap();
    }
    memory("end");
}
