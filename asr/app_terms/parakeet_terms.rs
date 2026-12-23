//! Care-term boosting measured: every clip decoded with several settings over one encoder run.
//! `parakeet_terms <model dir> <terms file,...> <names file> <variants> <list file> <sound terms> <guard> <cues>`: the list has `id<TAB>16 kHz mono
//! f32 file` lines; a variant is `name:terms file number:start:later:ab:gap` (bonus of a term's first piece and of its
//! later pieces, AB_MODE, CTC spotting of the terms within this gap, 0 = none, threshold of the repair by sound, 0 = none),
//! or `none` for no words at all, or `ship` for the app's own call (transcribe, with its boost, the names and the repair
//! by sound). One JSON object per line. The repair reads `<terms>`, `<guard>` and `<cues>` given last.
use rtranslator_native::parakeet::{Hotwords, Parakeet, AB_MODE, CONTINUE, TERM_CONTINUE, TERM_START};
use rtranslator_native::sound_repair::SoundTerms;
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
    let read = |i: usize| a.get(i).map_or(String::new(), |f| std::fs::read_to_string(f).unwrap());
    let mut sound = SoundTerms::new(&read(6), &read(7), &read(8), &p.vocab);
    *p.sound.write().unwrap() = Some(std::sync::Arc::new(SoundTerms::new(&read(6), &read(7), &read(8), &p.vocab)));
    for l in lines(&a[5]) {
        let (id, f) = l.split_once('\t').unwrap();
        let mut pcm: Vec<f32> = std::fs::read(f).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        pcm.resize(pcm.len() + 8000, 0.0);   // the app adds 0.5 s of silence (parakeetTailPad)
        let (mel, frames) = p.features(&pcm);
        let (enc, d, len) = p.encode(mel, frames).unwrap();
        let t = Instant::now();
        let lp = p.ctc_logprobs(&enc, d, len).unwrap();
        let ctc_ms = t.elapsed().as_millis();
        let (mut out, mut spot_ms, mut dec_ms, mut sound_ms, mut fixes) = (Vec::new(), 0, 0, 0f64, Vec::new());
        for v in a[4].split(',') {
            let w: Vec<&str> = v.split(':').collect();
            let n = |i: usize| w.get(i).map_or(0.0f32, |x| x.parse().unwrap());
            let t = Instant::now();
            let text = if w[0] == "ship" {
                AB_MODE.store(0, Relaxed);
                (TERM_START.store(0, Relaxed), TERM_CONTINUE.store(CONTINUE.to_bits(), Relaxed));
                let o = p.transcribe(&pcm, Some(&mut Hotwords::new(&names, &terms[0], &p.vocab))).unwrap();
                fixes.push(format!("{}:[{}]", quoted(w[0]), o.fixes.iter().map(|f| quoted(&format!("{}>{}>{:.1}>{:.2}", f.from, f.to, f.gap, f.distance))).collect::<Vec<_>>().join(",")));
                o.text
            } else if w.len() == 1 { p.decode(&enc, d, len, None).unwrap().0 } else {
                TERM_START.store(n(2).to_bits(), Relaxed);
                TERM_CONTINUE.store(n(3).to_bits(), Relaxed);
                AB_MODE.store(n(4) as u32, Relaxed);
                let mut hw = Hotwords::new(&names, &terms[n(1) as usize], &p.vocab);
                let (mut text, .., written) = p.decode_pieces(&enc, d, len, Some(&mut hw)).unwrap();
                if n(6) < 0.0 {
                    sound.theta = n(6);
                    let t = Instant::now();
                    let (new, f) = sound.repair(&lp, lp.len() / len, len, &written, &p.vocab, hw.words.iter().map(|w| w.as_str()));
                    sound_ms = sound_ms.max(t.elapsed().as_secs_f64() * 1000.0);
                    fixes.push(format!("{}:[{}]", quoted(w[0]), f.iter().map(|f| quoted(&format!("{}>{}>{:.1}>{:.2}", f.from, f.to, f.gap, f.distance))).collect::<Vec<_>>().join(",")));
                    text = new;
                }
                p.spot_within(&lp, len, &name_hw, text, rtranslator_native::parakeet::SPOT_GAP).0
            };
            if w[0] != "ship" { dec_ms = dec_ms.max(t.elapsed().as_millis()); }
            let t = Instant::now();
            let text = if n(5) < 0.0 { p.spot_within(&lp, len, &as_names[n(1) as usize], text, n(5)).0 } else { text };
            spot_ms = spot_ms.max(t.elapsed().as_millis());
            out.push(format!("{}:{}", quoted(w[0]), quoted(&text)));
        }
        // every candidate for the plain decoding, for choosing the thresholds afterwards: term, from, to, difference, distance
        let (plain, .., written) = p.decode_pieces(&enc, d, len, None).unwrap();
        let text = SoundTerms::characters(&written, &p.vocab);
        let cands: Vec<String> = sound.candidates(&lp, lp.len() / len, len, &text, -40.0).iter().map(|c| format!("[{},{},{},{:.2},{:.4}]", quoted(sound.word(c.term)), c.from, c.to, c.gap, c.distance)).collect();
        let raw: String = text.iter().map(|c| c.0).collect();
        assert_eq!(raw.trim(), plain);
        println!("{{\"raw\":{},\"cands\":[{}],\"id\":{},\"sec\":{:.2},\"dec_ms\":{dec_ms},\"spot_ms\":{spot_ms},\"ctc_ms\":{ctc_ms},\"sound_ms\":{sound_ms:.2},\"fixes\":{{{}}},\"text\":{{{}}}}}", quoted(&raw), cands.join(","), quoted(id), pcm.len() as f32 / 16000.0, fixes.join(","), out.join(","));
    }
}
