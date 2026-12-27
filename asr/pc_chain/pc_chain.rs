//! For asr/noise_clip_pc.py: each LIST line "in.f32 out_prefix" (48 kHz mono f32 LE) goes through the PC app's input
//! as it is: Resampler 48 kHz -> 16 kHz, then the HighPass of vad.rs. Writes PREFIX.chain.f32, and PREFIX.fixed.f32
//! when denoise::broken says the voice broke up (PR 171's repair_clipped). Prints "prefix\tbroken\tshare>=0.97".
use magi_core::{denoise, room::HighPass, vad::Resampler};
fn rd(p: &str) -> Vec<f32> { std::fs::read(p).unwrap().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect() }
fn wr(p: &str, x: &[f32]) { std::fs::write(p, x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap(); }
fn main() {
    let list = std::fs::read_to_string(std::env::args().nth(1).unwrap()).unwrap();
    for l in list.lines() {
        let (src, out) = l.split_once(' ').unwrap();
        let x = rd(src);
        let mut rs = Resampler::new(48000);
        let mut y = Vec::new();
        for c in x.chunks(4800) { rs.process(c, &mut y); }
        let mut hp = HighPass::new(16000);
        let y: Vec<f32> = y.iter().map(|&s| hp.process(s)).collect();
        wr(&format!("{out}.chain.f32"), &y);
        let b = denoise::broken(&y);
        if b { wr(&format!("{out}.fixed.f32"), &denoise::repair_clipped(&y)); }
        let share = y.iter().filter(|v| v.abs() >= 0.97).count() as f64 / y.len().max(1) as f64;
        println!("{out}\t{}\t{share:.4}", b as u8);
    }
}
