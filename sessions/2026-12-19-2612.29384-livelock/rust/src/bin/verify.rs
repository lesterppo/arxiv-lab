//! Extensive live test mirroring the Python experiment, plus:
//! - property sweep over 20k seeded random cases (prediction vs sim,
//!   monitor stops all livelocks / no controls)
//! - soak: 200-step task, 64 files
//! - thread-identity: same cases on 8 threads, identical results
//! - Python parity: reads parity_cases.txt (path arg or ./parity_cases.txt)
//! Prints one JSON line; exit 1 on any failure.
use livelock_rs::{predict_finish, simulate, Case};
use std::io::Read;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        let mut x = self.0;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn pick(&mut self, xs: &[i64]) -> i64 { xs[(self.next() % xs.len() as u64) as usize] }
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % ((hi - lo) as u64)) as i64
    }
}

fn random_case(r: &mut Rng) -> Case {
    let k = r.pick(&[1, 2, 3, 4, 5, 6, 8, 12]);
    Case {
        budget: r.pick(&[4000, 8000, 12000, 16000, 24000, 32000, 64000]),
        fixed: r.pick(&[0, 1000, 2000, 4000]),
        summary0: r.pick(&[0, 250, 500, 1000]),
        per_step: r.pick(&[0, 25, 50, 100, 200, 400, 800]),
        file_sizes: (0..k).map(|_| r.range(100, 8000)).collect(),
        steps: r.pick(&[1, 2, 3, 5, 10, 20, 50]),
    }
}

fn check_case(c: &Case) -> (bool, bool, bool) {
    // (prediction matches, is_livelock, monitor_correct)
    let (pred, _) = predict_finish(c);
    // finishing needs steps*(k+1) turns; cap above that so a slow
    // finish is never misread as livelock
    let cap = c.steps * (c.file_sizes.len() as i64 + 1) + 4 * c.file_sizes.len() as i64 + 10;
    let sim = simulate(c, cap, None);
    let finished = sim.outcome == "finished";
    let w = 2 * c.file_sizes.len() as i64 + 2;
    let guarded = simulate(c, cap, Some(w));
    let monitor_ok = if finished {
        guarded.outcome == "finished"
    } else {
        guarded.outcome == "monitor_stopped"
    };
    (pred == finished, !finished, monitor_ok)
}

fn main() {
    let mut failures = 0;
    // 1) Python-experiment grid (632-case sweep, homogeneous part)
    let mut grid_n = 0; let mut grid_match = 0;
    for &budget in &[8000, 16000, 32000] {
        for &a in &[0, 100, 400] {
            for &k in &[2, 3, 4, 6] {
                for &f in &[1000, 2000, 3000, 5000] {
                    for &m in &[1, 5, 20] {
                        let c = Case { budget, fixed: 2000, summary0: 500,
                            per_step: a, file_sizes: vec![f; k as usize], steps: m };
                        let (ok, _, mok) = check_case(&c);
                        grid_n += 1; grid_match += ok as i64;
                        if !ok || !mok { failures += 1; }
                    }
                }
            }
        }
    }
    // 2) Property sweep, 20k random cases
    let mut rng = Rng(0x20261219);
    let (mut sweep_n, mut sweep_match, mut sweep_lock, mut sweep_mon_bad) = (0, 0, 0, 0);
    let mut cases = Vec::new();
    for _ in 0..20_000 {
        let c = random_case(&mut rng);
        let (ok, lock, mok) = check_case(&c);
        sweep_n += 1; sweep_match += ok as i64; sweep_lock += lock as i64;
        if !mok { sweep_mon_bad += 1; }
        if cases.len() < 2000 { cases.push(c); }
    }
    if sweep_match != sweep_n || sweep_mon_bad != 0 { failures += 1; }
    // 3) Soak: 200 steps x 64 files, summary growth crosses threshold mid-way
    let soak = Case { budget: 200_000, fixed: 2000, summary0: 500, per_step: 400,
        file_sizes: vec![2000; 64], steps: 200 };
    let (pred, bad) = predict_finish(&soak);
    let sim = simulate(&soak, 100_000, None);
    let soak_ok = !pred && bad == Some(sim.steps_done) && sim.outcome == "livelock";
    if !soak_ok { failures += 1; }
    // 4) Thread identity
    let base: Vec<_> = cases.iter().map(|c| simulate(c, 400, Some(10))).collect();
    let mut handles = Vec::new();
    for _ in 0..8 {
        let cs = cases.clone();
        handles.push(std::thread::spawn(move || {
            cs.iter().map(|c| simulate(c, 400, Some(10))).collect::<Vec<_>>()
        }));
    }
    let thread_ok = handles.into_iter().all(|h| h.join().unwrap() == base);
    if !thread_ok { failures += 1; }
    // 5) Python parity file: budget fixed summary0 per_step steps sizes... |
    //    pred first_bad(-1) outcome turns tokens compactions steps_done
    //    guarded_outcome guarded_tokens
    let path = std::env::args().nth(1).unwrap_or_else(|| "parity_cases.txt".into());
    let (mut parity_n, mut parity_bad) = (0, 0);
    match std::fs::File::open(&path) {
        Ok(mut fh) => {
            let mut text = String::new();
            fh.read_to_string(&mut text).unwrap();
            for line in text.lines().filter(|l| !l.trim().is_empty()) {
                let (lhs, rhs) = line.split_once('|').unwrap();
                let nums: Vec<i64> = lhs.split_whitespace()
                    .map(|s| s.parse().unwrap()).collect();
                let c = Case { budget: nums[0], fixed: nums[1], summary0: nums[2],
                    per_step: nums[3], steps: nums[4], file_sizes: nums[5..].to_vec() };
                let exp: Vec<&str> = rhs.split_whitespace().collect();
                let (pred, bad) = predict_finish(&c);
                let sim = simulate(&c, 400, None);
                let w = 2 * c.file_sizes.len() as i64 + 2;
                let g = simulate(&c, 400, Some(w));
                let got = format!("{} {} {} {} {} {} {} {} {}",
                    pred as i64, bad.unwrap_or(-1), sim.outcome, sim.turns,
                    sim.tokens, sim.compactions, sim.steps_done,
                    g.outcome, g.tokens);
                parity_n += 1;
                if got != exp.join(" ") {
                    parity_bad += 1;
                    if parity_bad <= 3 {
                        eprintln!("PARITY MISMATCH case={line}\n got={got}");
                    }
                }
            }
        }
        Err(e) => { eprintln!("parity file {path}: {e}"); failures += 1; }
    }
    if parity_bad != 0 { failures += 1; }
    println!("{{\"grid_cases\":{grid_n},\"grid_match\":{grid_match},\
        \"sweep_cases\":{sweep_n},\"sweep_match\":{sweep_match},\
        \"sweep_livelocks\":{sweep_lock},\"sweep_monitor_bad\":{sweep_mon_bad},\
        \"soak_ok\":{soak_ok},\"soak_first_bad_step\":{},\
        \"thread_identity_ok\":{thread_ok},\
        \"parity_cases\":{parity_n},\"parity_mismatches\":{parity_bad},\
        \"failures\":{failures}}}",
        bad.unwrap_or(-1));
    if failures > 0 { std::process::exit(1); }
}
