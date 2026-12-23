//! Does Parakeet give the same text after it is released and loaded again (as the app does after 10 minutes without
//! Japanese)? One line per load: how many clips gave another text than after the first load, by how many characters.
//! `parakeet_reload <model dir> <loads> <16 kHz mono f32 file>...`
use rtranslator_native::parakeet::Parakeet;

fn distance(a: &[char], b: &[char]) -> usize {
    let mut d: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut diag = std::mem::replace(&mut d[0], i + 1);
        for (j, y) in b.iter().enumerate() {
            let best = (diag + (x != y) as usize).min(d[j] + 1).min(d[j + 1] + 1);
            diag = std::mem::replace(&mut d[j + 1], best);
        }
    }
    d[b.len()]
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let clips: Vec<Vec<f32>> = a[3..].iter().map(|f| std::fs::read(f).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()).collect();
    let mut first: Vec<Vec<char>> = vec![];
    for load in 1..=a[2].parse::<usize>().unwrap() {
        let p = Parakeet::load(&a[1]).unwrap();
        let texts: Vec<Vec<char>> = clips.iter().map(|c| p.transcribe(c, None).unwrap().text.chars().collect()).collect();
        drop(p);
        if load == 1 { first = texts.clone(); }
        let d: Vec<usize> = first.iter().zip(&texts).map(|(x, y)| distance(x, y)).collect();
        let (sum, total) = (d.iter().sum::<usize>(), first.iter().map(|x| x.len()).sum::<usize>());
        println!("load {load}: {} of {} clips changed, {sum} of {total} characters ({:.1} %), {} empty, most in one clip {}", d.iter().filter(|&&x| x > 0).count(), d.len(),
            100.0 * sum as f64 / total as f64, texts.iter().filter(|x| x.is_empty()).count(), d.iter().max().unwrap());
    }
}
