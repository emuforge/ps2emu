//! Compares the Vulkan renderer at 1x with the software rasterizer on a
//! person's own disc and savestate (`docs/hw/gs.md`, "Comparing the renderers").
//!
//! `compare_renderers MODE STATE DISC FRAMES [DIR]`, where MODE is
//! - `run`: both run on from the state;
//! - `step`: Vulkan loads the software renderer's state before every frame, so
//!   each frame shows only its own differences;
//! - `save`: two Vulkan machines, one of which saves after every frame;
//! - `load`: a state saved with each renderer after FRAMES frames, loaded into
//!   each renderer.
//!
//! `run` and `step` compare the frame buffer on display in GS memory, before
//! deinterlacing. With DIR, the frame with the most differences is written there.

use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use forge_disc::Disc;
use ps2_core::{Machine, Settings};
use ps2_gs::GsRenderConfig;
use ps2_gs::crtc::{DisplayCircuit, readout_rgba8};
use ps2_gs_vk::VulkanGsBackend;

/// How two pictures differ, in the largest channel difference of each pixel.
struct Difference {
    mean: f64,
    over_8: f64,
    over_32: f64,
    signed: [f64; 3],
}

fn compare(a: &[u8], b: &[u8]) -> Difference {
    let (mut sum, mut over_8, mut over_32, mut signed) = (0u64, 0u64, 0u64, [0i64; 3]);
    let pixels = (a.len() / 4).max(1) as f64;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        let mut worst = 0;
        for c in 0..3 {
            let d = i32::from(pa[c]) - i32::from(pb[c]);
            signed[c] += i64::from(d);
            sum += u64::from(d.unsigned_abs());
            worst = worst.max(d.abs());
        }
        over_8 += u64::from(worst > 8);
        over_32 += u64::from(worst > 32);
    }
    Difference {
        mean: sum as f64 / (pixels * 3.0),
        over_8: over_8 as f64 / pixels * 100.0,
        over_32: over_32 as f64 / pixels * 100.0,
        signed: signed.map(|s| s as f64 / pixels),
    }
}

fn machine(state: &[u8], disc: &Path, vulkan: bool) -> Result<Machine, String> {
    let mut m = Machine::with_settings(Settings::default());
    m.attach_disc(Disc::open(disc)?);
    m.load_all(state)?;
    if vulkan {
        m.gs.set_backend(Some(Box::new(VulkanGsBackend::new(GsRenderConfig::default())?)));
    }
    Ok(m)
}

fn frame_buffer(vram: &[u8], circuit: DisplayCircuit) -> Vec<u8> {
    let mut rgba = vec![0; usize::from(circuit.width) * usize::from(circuit.height) * 4];
    readout_rgba8(vram, circuit, &mut rgba);
    rgba
}

fn write_ppm(path: &Path, rgba: &[u8], width: usize) -> Result<(), String> {
    let mut out = format!("P6\n{} {}\n255\n", width, rgba.len() / 4 / width).into_bytes();
    for px in rgba.as_chunks::<4>().0 {
        out.extend_from_slice(&px[..3]);
    }
    std::fs::write(path, out).map_err(|e| format!("{}: {e}", path.display()))
}

fn picture(m: &mut Machine) -> Vec<u8> {
    let mut rgba = Vec::new();
    m.gs.readout_display_frame_scaled(&mut rgba);
    rgba
}

fn compare_frames(
    state: &[u8],
    disc: &Path,
    frames: usize,
    step: bool,
    dir: Option<&Path>,
) -> Result<(), String> {
    let mut software = machine(state, disc, false)?;
    let mut vulkan = machine(state, disc, true)?;
    let mut worst = -1.0;
    for f in 0..frames {
        if step {
            vulkan.load_all(&software.save_state())?;
        }
        software.run_frame();
        vulkan.run_frame();
        let circuit = software.gs.display_circuit();
        let a = frame_buffer(&vulkan.gs.complete_vram(), circuit);
        let b = frame_buffer(&software.gs.vram, circuit);
        let d = compare(&a, &b);
        println!(
            "f={f:03} psm={:?} mean={:.3} >8={:.2}% >32={:.2}% vulkan-software=({:+.2},{:+.2},{:+.2}) ram={}",
            circuit.psm,
            d.mean,
            d.over_8,
            d.over_32,
            d.signed[0],
            d.signed[1],
            d.signed[2],
            if software.bus.ram == vulkan.bus.ram { "same" } else { "differs" },
        );
        if d.mean > worst
            && let Some(dir) = dir
        {
            worst = d.mean;
            write_ppm(&dir.join("vulkan.ppm"), &a, circuit.width.into())?;
            write_ppm(&dir.join("software.ppm"), &b, circuit.width.into())?;
        }
    }
    Ok(())
}

fn compare_saves(state: &[u8], disc: &Path, frames: usize) -> Result<(), String> {
    let mut saving = machine(state, disc, true)?;
    let mut plain = machine(state, disc, true)?;
    let mut buf = Vec::new();
    let (mut times, mut readbacks) = (Vec::new(), Vec::new());
    let mut different = 0;
    for _ in 0..frames {
        saving.run_frame();
        plain.run_frame();
        let same_picture = picture(&mut saving) == picture(&mut plain);
        if !same_picture || saving.bus.ram != plain.bus.ram {
            different += 1;
        }
        let start = Instant::now();
        saving.save_state_into(&mut buf);
        times.push(start.elapsed().as_secs_f64() * 1e3);
        let start = Instant::now();
        let _ = saving.gs.complete_vram();
        readbacks.push(start.elapsed().as_secs_f64() * 1e3);
    }
    let same_vram = saving.gs.complete_vram() == plain.gs.complete_vram();
    times.sort_by(f64::total_cmp);
    readbacks.sort_by(f64::total_cmp);
    println!(
        "{frames} saves: {different} frames differ from a run without saves, VRAM at the end {}; \
         a save takes {:.2} ms (median), {:.2} ms (longest), \
         of which the GS readback takes {:.2} ms (median)",
        if same_vram { "same" } else { "differs" },
        times[times.len() / 2],
        times[times.len() - 1],
        readbacks[readbacks.len() / 2],
    );
    Ok(())
}

fn compare_loads(state: &[u8], disc: &Path, frames: usize) -> Result<(), String> {
    for (name, from_vulkan) in [("vulkan", true), ("software", false)] {
        let mut original = machine(state, disc, from_vulkan)?;
        for _ in 0..frames {
            original.run_frame();
        }
        let saved = original.save_state();
        let mut loaded = [machine(&saved, disc, true)?, machine(&saved, disc, false)?];
        for f in 0..5 {
            let circuit = original.gs.display_circuit();
            let want = frame_buffer(&original.gs.complete_vram(), circuit);
            for (into, m) in ["vulkan", "software"].iter().zip(&mut loaded) {
                let d = compare(&frame_buffer(&m.gs.complete_vram(), circuit), &want);
                println!(
                    "saved with {name}, loaded into {into}, {f} frames later: mean={:.3} >32={:.2}%",
                    d.mean, d.over_32
                );
                m.run_frame();
            }
            original.run_frame();
        }
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [mode, state, disc, frames, rest @ ..] = args.as_slice() else {
        return Err("usage: compare_renderers run|step|save|load STATE DISC FRAMES [DIR]".into());
    };
    let state = std::fs::read(state).map_err(|e| format!("{state}: {e}"))?;
    let disc = Path::new(disc);
    let frames: usize = frames.parse().map_err(|_| format!("FRAMES {frames}?"))?;
    match mode.as_str() {
        "run" | "step" => {
            compare_frames(&state, disc, frames, mode == "step", rest.first().map(Path::new))
        }
        "save" => compare_saves(&state, disc, frames.max(1)),
        "load" => compare_loads(&state, disc, frames),
        _ => Err(format!("unknown mode `{mode}`")),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
