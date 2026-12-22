//! Care-term boosting measured: every clip decoded with several settings over one encoder run.
//! `parakeet_terms <model dir> <terms file,...> <names file> <variants> <list file>`: the list has `id<TAB>16 kHz mono
//! f32 file` lines; a variant is `name:terms file number:start:later:ab:gap` (bonus of a term's first piece and of its
//! later pieces, AB_MODE, CTC spotting of the terms within this gap, 0 = none), or `none` for no words at all. One JSON
//! object per line.
use rtranslator_native::parakeet::{Hotwords, Parakeet, AB_MODE, TERM_CONTINUE, TERM_START};
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

fn lines(p: &str) -> Vec<String> { std::fs::read_to_string(p).unwrap().lines().filter(|l| !l.is_empty()).map(String::from).collect() }

fn quoted(s: &str) -> String { format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\"")) }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let p = Parakeet::load(&a[1]).unwrap();
    let (terms, names): (Vec<Vec<String>>, _) = (a[2].split(',').map(lines).collect(), lines(&a[3]));
    let as_names: Vec<Hotwords> = terms.iter().map(|t| Hotwords::new(t, &[], &p.vocab)).collect();
    let name_hw = Hotwords::new(&names, &[], &p.vocab);
    for l in lines(&a[5]) {
        let (id, f) = l.split_once('\t').unwrap();
        let mut pcm: Vec<f32> = std::fs::read(f).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        pcm.resize(pcm.len() + 8000, 0.0);   // the app adds 0.5 s of silence (parakeetTailPad)
        let (mel, frames) = p.features(&pcm);
        let (enc, d, len) = p.encode(mel, frames).unwrap();
        let lp = p.ctc_logprobs(&enc, d, len).unwrap();
        let (mut out, mut spot_ms, mut dec_ms) = (Vec::new(), 0, 0);
        for v in a[4].split(',') {
            let w: Vec<&str> = v.split(':').collect();
            let n = |i: usize| w.get(i).map_or(0.0f32, |x| x.parse().unwrap());
            let t = Instant::now();
            let text = if w.len() == 1 { p.decode(&enc, d, len, None).unwrap().0 } else {
                TERM_START.store(n(2).to_bits(), Relaxed);
                TERM_CONTINUE.store(n(3).to_bits(), Relaxed);
                AB_MODE.store(n(4) as u32, Relaxed);
                let mut hw = Hotwords::new(&names, &terms[n(1) as usize], &p.vocab);
                let text = p.decode(&enc, d, len, Some(&mut hw)).unwrap().0;
                p.spot_within(&lp, len, &name_hw, text, rtranslator_native::parakeet::SPOT_GAP).0
            };
            dec_ms = dec_ms.max(t.elapsed().as_millis());
            let t = Instant::now();
            let text = if n(5) < 0.0 { p.spot_within(&lp, len, &as_names[n(1) as usize], text, n(5)).0 } else { text };
            spot_ms = spot_ms.max(t.elapsed().as_millis());
            out.push(format!("{}:{}", quoted(w[0]), quoted(&text)));
        }
        println!("{{\"id\":{},\"sec\":{:.2},\"dec_ms\":{dec_ms},\"spot_ms\":{spot_ms},\"text\":{{{}}}}}", quoted(id), pcm.len() as f32 / 16000.0, out.join(","));
    }
}
