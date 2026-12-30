//! The user's own words measured: every clip recognised as the app does, without the words and with them (at the head of
//! the favoured terms, and put right by their readings: src/my_words.rs).
//! `my_words <model dir> <app resources/jane> <names> <terms> <terms with the words first> <words and readings> <list>`: the list has
//! `id<TAB>16 kHz mono f32 file` lines. One JSON object per line.
use rtranslator_native::my_words::MyWords;
use rtranslator_native::parakeet::{Hotwords, Parakeet};
use rtranslator_native::sentence_repair::SentenceTerms;
use rtranslator_native::sound_repair::SoundTerms;
use std::sync::Arc;

fn read(p: &str) -> String { std::fs::read_to_string(p).unwrap() }
fn lines(p: &str) -> Vec<String> { read(p).lines().filter(|l| !l.is_empty()).map(String::from).collect() }
fn quoted(s: &str) -> String { format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\"")) }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let p = Parakeet::load(&a[1]).unwrap();
    let table = |n: &str| read(&format!("{}/{n}", a[2]));
    let guard = table("asr_sound_guard.txt");
    *p.sound.write().unwrap() = Some(Arc::new(SoundTerms::new(&table("asr_sound_terms.tsv"), &guard, &table("asr_sound_context.tsv"), &p.vocab)));
    *p.sentence.write().unwrap() = Some(Arc::new(SentenceTerms::read(&std::fs::read(format!("{}/asr_sentence_terms.bin", a[2])).unwrap()).unwrap()));
    let mine = Arc::new(MyWords::new(&read(&a[6]), &(guard + "\n" + &table("asr_katakana_guard.txt")), &p.vocab));
    let (names, now, first) = (lines(&a[3]), lines(&a[4]), lines(&a[5]));
    for l in lines(&a[7]) {
        let (id, f) = l.split_once('\t').unwrap();
        let mut pcm: Vec<f32> = std::fs::read(f).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        pcm.resize(pcm.len() + 8000, 0.0);   // the app adds 0.5 s of silence (parakeetTailPad)
        let (mut texts, mut fixes, mut ms) = (vec![], vec![], vec![]);
        for (name, terms, words) in [("now", &now, None), ("first", &first, None), ("mine", &first, Some(mine.clone()))] {
            *p.mine.write().unwrap() = words;
            let o = p.transcribe(&pcm, Some(&mut Hotwords::new(&names, terms, &p.vocab))).unwrap();
            texts.push(format!("{}:{}", quoted(name), quoted(&o.text)));
            fixes.push(format!("{}:[{}]", quoted(name), o.fixes.iter().map(|f| quoted(&format!("{}>{}>{:.1}>{:.2}", f.from, f.to, f.gap, f.distance))).collect::<Vec<_>>().join(",")));
            ms.push(format!("{}:{:.1}", quoted(name), o.fix_ms));
        }
        println!("{{\"id\":{},\"fixes\":{{{}}},\"fix_ms\":{{{}}},\"text\":{{{}}}}}", quoted(id), fixes.join(","), ms.join(","), texts.join(","));
    }
}
