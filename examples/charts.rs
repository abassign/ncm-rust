//! Generates the SVG figures used by `docs/PAPER.md`.
//!
//!     cargo run --release --example charts
//!
//! Hand-rolled SVG: the project has no plotting dependency (and no Python), so
//! the figures are produced by the same toolchain that builds the engine.
//! All numbers below are measured on one machine (i9-11900K, 16 threads, fp32,
//! container, `OPENBLAS_NUM_THREADS=RAYON_NUM_THREADS=8`) with the same
//! binaries, min of 5 interleaved runs (`NCM_NO_FASTOPS=1` toggles the fused
//! kernels, the two binaries differ only by the `openblas` feature).

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

const FONT: &str = "ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif";
const MONO: &str = "ui-monospace, SFMono-Regular, Menlo, monospace";

// ── measured data ───────────────────────────────────────────────────────────
/// Sudoku eval: 64 puzzles, batch 64, seconds.
const SUDOKU_EVAL: [(f64, &str); 4] = [
    (17.39, "gemm"),
    (17.34, "openblas"),
    (9.44, "gemm + fastops"),
    (10.16, "openblas + fastops"),
];
/// Sudoku interactive: 16 puzzles, batch 1, seconds.
const SUDOKU_B1: [(f64, &str); 4] = [
    (15.02, "gemm"),
    (5.85, "openblas"),
    (13.29, "gemm + fastops"),
    (4.14, "openblas + fastops"),
];
/// TinyStories: 8 samples, batch 8, seconds.
const TINYSTORIES: [(f64, &str); 4] = [
    (9.25, "gemm"),
    (7.25, "openblas"),
    (6.63, "gemm + fastops"),
    (4.87, "openblas + fastops"),
];
/// Per phase, Sudoku 64 puzzles batch 64, milliseconds (min of 5 runs).
const PHASE_LABELS: [&str; 6] = [
    "qkv",
    "head copies",
    "QK-norm+RoPE",
    "attention",
    "out proj",
    "MLP (GELU)",
];
const PHASES_PLAIN: [f64; 6] = [1554.0, 276.0, 2723.0, 3866.0, 343.0, 7826.0];
const PHASES_FAST: [f64; 6] = [1591.0, 279.0, 118.0, 2507.0, 359.0, 4213.0];
/// Runtime footprint without the 1.0 GB of weights, MiB.
const FOOTPRINT: [(&str, f64, &str); 2] = [
    (
        "ncm (Rust, CPU)",
        135.0,
        "debian-slim + 6.5 MB binary + libopenblas",
    ),
    (
        "PyTorch reference image",
        1140.0,
        "python + torch CPU + wheels",
    ),
];

const COLORS: [&str; 6] = [
    "#0969da", "#1a7f37", "#8250df", "#bc4c00", "#0e7490", "#cf222e",
];
const BG: &str = "#ffffff";
const FG: &str = "#1f2328";
const MUTED: &str = "#59636e";
const GRID: &str = "#d0d7de";
/// text drawn inside the coloured segments
const ON_BAR: &str = "#ffffff";

fn header(w: u32, h: u32, title: &str, subtitle: &str) -> String {
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="{FONT}">
<rect width="{w}" height="{h}" fill="{BG}"/>
<text x="28" y="38" fill="{FG}" font-size="19" font-weight="600">{title}</text>
<text x="28" y="60" fill="{MUTED}" font-size="12.5">{subtitle}</text>
"##
    )
}

/// Grouped bars: relative time (baseline = 100), lower is better.
fn fig_relative() -> String {
    let (w, h) = (920u32, 408u32);
    let mut s = header(
        w,
        h,
        "Relative time per workload (baseline = plain candle GEMMs, lower is better)",
        "Sudoku / TinyStories, CPU i9-11900K (16 threads, fp32), min of 5 runs · 100 = 17.4 / 15.0 / 9.3 s",
    );
    let groups = [
        ("Sudoku eval\n64 puzzles, batch 64", &SUDOKU_EVAL),
        ("Sudoku interactive\n16 puzzles, batch 1", &SUDOKU_B1),
        ("TinyStories\n8 samples, batch 8", &TINYSTORIES),
    ];
    let (x0, y0, pw, ph) = (70.0, 98.0, 820.0, 208.0);
    // axes
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0] {
        let y = y0 + ph - ph * frac;
        let _ = write!(
            s,
            r##"<line x1="{x0}" y1="{y:.1}" x2="{:.1}" y2="{y:.1}" stroke="{GRID}" stroke-width="1"/><text x="{:.1}" y="{:.1}" fill="{MUTED}" font-size="11" text-anchor="end">{:.0}%</text>"##,
            x0 + pw,
            x0 - 8.0,
            y + 4.0,
            frac * 100.0
        );
    }
    let gw = pw / groups.len() as f64;
    for (gi, (label, data)) in groups.iter().enumerate() {
        let base = data.iter().map(|d| d.0).fold(f64::MIN, f64::max);
        let bw = gw * 0.19;
        for (bi, (v, name)) in data.iter().enumerate() {
            let rel = v / base * 100.0;
            let bh = ph * rel / 100.0;
            let x = x0 + gw * gi as f64 + gw * 0.08 + bw * bi as f64 + 3.0 * bi as f64;
            let y = y0 + ph - bh;
            let _ = write!(
                s,
                r##"<rect x="{x:.1}" y="{y:.1}" width="{bw:.1}" height="{bh:.1}" fill="{}" rx="2"/><text x="{:.1}" y="{:.1}" fill="{FG}" font-size="11" text-anchor="middle">{rel:.0}</text>"##,
                COLORS[bi],
                x + bw / 2.0,
                y - 5.0
            );
            let _ = name;
        }
        for (li, part) in label.split('\n').enumerate() {
            let _ = write!(
                s,
                r##"<text x="{:.1}" y="{:.1}" fill="{MUTED}" font-size="12" text-anchor="middle">{part}</text>"##,
                x0 + gw * gi as f64 + gw / 2.0,
                y0 + ph + 22.0 + li as f64 * 15.0
            );
        }
    }
    // legend
    let ly = y0 + ph + 58.0;
    for (i, (_, name)) in SUDOKU_EVAL.iter().enumerate() {
        let lx = x0 + i as f64 * 205.0;
        let _ = write!(
            s,
            r##"<rect x="{lx:.1}" y="{ly:.1}" width="11" height="11" fill="{}" rx="2"/><text x="{:.1}" y="{:.1}" fill="{FG}" font-size="12">{name}</text>"##,
            COLORS[i],
            lx + 17.0,
            ly + 10.0
        );
    }
    s.push_str("</svg>\n");
    s
}

/// Stacked horizontal bars: where the block time goes, without / with the
/// parallel+fused kernels.
fn fig_phases() -> String {
    let (w, h) = (920u32, 330u32);
    let mut s = header(
        w,
        h,
        "Where the time goes inside the transformer block (Sudoku, batch 64)",
        "64 puzzles, one forward per level (11 levels x 8 layers), per-phase timers, min of 5 runs",
    );
    let (x0, bw) = (150.0f64, 700.0f64);
    let rows = [
        ("without fastops", &PHASES_PLAIN),
        ("with fastops", &PHASES_FAST),
    ];
    let total_max = PHASES_PLAIN
        .iter()
        .sum::<f64>()
        .max(PHASES_FAST.iter().sum());
    for (ri, (label, values)) in rows.iter().enumerate() {
        let y = 92.0 + ri as f64 * 78.0;
        let _ = write!(
            s,
            r##"<text x="{:.1}" y="{:.1}" fill="{FG}" font-size="13" text-anchor="end">{label}</text>"##,
            x0 - 14.0,
            y + 26.0
        );
        let mut x = x0;
        for (i, v) in values.iter().enumerate() {
            let bwv = bw * v / total_max;
            let _ = write!(
                s,
                r##"<rect x="{x:.1}" y="{y:.1}" width="{bwv:.1}" height="44" fill="{}" rx="1"/>"##,
                COLORS[i]
            );
            if bwv > 46.0 {
                let _ = write!(
                    s,
                    r##"<text x="{:.1}" y="{:.1}" fill="{ON_BAR}" font-size="11.5" text-anchor="middle" font-weight="600">{:.1}</text>"##,
                    x + bwv / 2.0,
                    y + 27.0,
                    v / 1000.0
                );
            }
            x += bwv;
        }
        let _ = write!(
            s,
            r##"<text x="{:.1}" y="{:.1}" fill="{FG}" font-size="12.5">{:.1} s</text>"##,
            x + 10.0,
            y + 27.0,
            values.iter().sum::<f64>() / 1000.0
        );
    }
    for (i, label) in PHASE_LABELS.iter().enumerate() {
        let x = x0 + i as f64 * 137.0;
        let _ = write!(
            s,
            r##"<rect x="{x:.1}" y="268" width="11" height="11" fill="{}" rx="2"/><text x="{:.1}" y="278" fill="{FG}" font-size="11.5">{label}</text>"##,
            COLORS[i],
            x + 16.0
        );
    }
    let _ = write!(
        s,
        r##"<text x="28" y="316" fill="{MUTED}" font-size="12">QK-norm+RoPE 23x faster (one parallel pass instead of ~13), MLP 1.9x (exact GELU parallelised), attention 1.5x (softmax).</text>"##
    );
    s.push_str("</svg>\n");
    s
}

/// Footprint: runtime image size without the model weights.
fn fig_footprint() -> String {
    let (w, h) = (920u32, 238u32);
    let mut s = header(
        w,
        h,
        "Runtime footprint (container, without the 1.0 GB of weights)",
        "What you need to ship to run the model: no Python interpreter, no wheel tree",
    );
    let (x0, bw) = (250.0f64, 560.0f64);
    for (i, (label, mb, note)) in FOOTPRINT.iter().enumerate() {
        let y = 88.0 + i as f64 * 66.0;
        let len = bw * mb / 1140.0;
        let _ = write!(
            s,
            r##"<text x="{:.1}" y="{:.1}" fill="{FG}" font-size="13.5" text-anchor="end">{label}</text>"##,
            x0 - 14.0,
            y + 24.0
        );
        // label inside the bar when it is long, otherwise on its right
        let (tx, tf) = if len > 380.0 {
            (x0 + 12.0, ON_BAR)
        } else {
            (x0 + len + 10.0, FG)
        };
        let _ = write!(
            s,
            r##"<rect x="{x0:.1}" y="{y:.1}" width="{len:.1}" height="34" fill="{}" rx="3"/><text x="{tx:.1}" y="{:.1}" fill="{tf}" font-size="12.5" font-weight="600">{mb:.0} MiB</text><text x="{:.1}" y="{:.1}" fill="{tf}" font-size="12.5"> · {note}</text>"##,
            COLORS[i * 3],
            y + 22.0,
            tx + 58.0,
            y + 22.0
        );
    }
    let _ = write!(
        s,
        r##"<text x="28" y="216" fill="{MUTED}" font-size="12">6.2k lines of Rust, 15-20 tensor ops, one fixed graph, no autograd: the model runs on a libc + a BLAS.</text>"##
    );
    s.push_str("</svg>\n");
    s
}

fn main() -> std::io::Result<()> {
    let dir = Path::new("docs/figs");
    fs::create_dir_all(dir)?;
    fs::write(dir.join("fig1-relative-time.svg"), fig_relative())?;
    fs::write(dir.join("fig2-block-phases.svg"), fig_phases())?;
    fs::write(dir.join("fig3-footprint.svg"), fig_footprint())?;
    println!("wrote docs/figs/fig1-relative-time.svg");
    println!("wrote docs/figs/fig2-block-phases.svg");
    println!("wrote docs/figs/fig3-footprint.svg");
    let _ = MONO;
    Ok(())
}
