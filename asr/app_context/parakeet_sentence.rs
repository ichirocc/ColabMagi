//! アプリの日本語のモデルに音を聞かせ、用語の直しにかかる時間とメモリを測る（ColabMagi の測定用。アプリには入れない）。
//! parakeet_sentence <モデル> <表のフォルダ> <asr_sentence_terms.bin> <16 kHz の wav …>  → 1 本ごとに、いまの直しと、文で決める直しの文
use rtranslator_native::{parakeet::{Hotwords, Parakeet}, sentence_repair::SentenceTerms, sound_repair::SoundTerms};
use std::sync::Arc;

fn resident() -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines().find_map(|l| l.strip_prefix("VmRSS:")?.trim().split(' ').next()?.parse::<f64>().ok()).unwrap_or(0.0) / 1024.0
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let p = Parakeet::load(&a[0]).unwrap();
    let table = |n: &str| std::fs::read_to_string(format!("{}/asr_sound_{n}", a[1])).unwrap();
    *p.sound.write().unwrap() = Some(Arc::new(SoundTerms::new(&table("terms.tsv"), &table("guard.txt"), &table("context.tsv"), &p.vocab)));
    // 2 度読む: 1 度目は、読むために一度だけ使う場所も入る。2 度目に増えた分が、使っているあいだ持ち続けるメモリ
    let load = || {
        let (before, t) = (resident(), std::time::Instant::now());
        let s = Arc::new(SentenceTerms::read(&std::fs::read(&a[2]).unwrap()).expect("the file"));
        eprintln!("読み込み {} ミリ秒、増えたメモリ {:.1} MB", t.elapsed().as_millis(), resident() - before);
        s
    };
    let (_first, s) = (load(), load());
    let mut hw = Hotwords::new(&[], &[], &p.vocab);
    let (mut spent, mut most, mut seconds, mut whole) = ([0f64; 2], 0f64, 0f64, 0f64);
    for f in &a[3..] {
        let b = std::fs::read(f).unwrap();
        let mut pcm: Vec<f32> = b[44..].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect();
        pcm.extend(vec![0.0; 8000]);
        let mut texts = vec![];
        for way in 0..2 {
            *p.sentence.write().unwrap() = (way == 1).then(|| s.clone());
            let t = std::time::Instant::now();
            let o = p.transcribe(&pcm, Some(&mut hw)).unwrap();
            if way == 1 { whole += t.elapsed().as_secs_f64() * 1e3; most = most.max(o.fix_ms * 10.0 / (o.frames as f64 * 0.08)); seconds += o.frames as f64 * 0.08; }
            spent[way] += o.fix_ms;
            texts.push(o.text);
        }
        println!("{}\t{}\t{}", f.rsplit('/').next().unwrap_or(f), texts[0], texts[1]);
    }
    eprintln!("{} 本、{seconds:.0} 秒の音。10 秒あたり: いまの直し {:.1} ミリ秒、文で決める直し {:.1} ミリ秒（いちばん重い 1 本 {most:.1}）、聞き取り全体 {:.0} ミリ秒",
        a.len() - 3, spent[0] * 10.0 / seconds, spent[1] * 10.0 / seconds, whole * 10.0 / seconds);
}
