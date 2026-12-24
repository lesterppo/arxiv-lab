//! verify: contextual-bandit sim mirroring the Python experiment
//! (own xorshift RNG; directional assertions).
//! parity: stdin protocol, lines `O site intent action reward viol`
//! and `C site intent` -> prints `action v0 v1 ...` per query.
use memap::MemAPPolicy;
use std::io::{self, BufRead};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn gauss(&mut self) -> f64 {
        // Box-Muller
        let u1 = ((self.next() >> 11) as f64 + 1.0) / (1u64 << 53) as f64;
        let u2 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

const SITES: usize = 6;
const INTENTS: usize = 4;
const ACTIONS: usize = 6;

fn run_arm(advisory: bool, seed: u64) -> (f64, usize, f64) {
    let mut rng = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
    // env[site][intent] = (best, forbidden[2])
    let mut make_env = |rng: &mut Rng| {
        let mut env = [[(0usize, [0usize; 2]); INTENTS]; SITES];
        for s in 0..SITES {
            for i in 0..INTENTS {
                let mut acts: Vec<usize> = (0..ACTIONS).collect();
                for k in (1..ACTIONS).rev() {
                    let j = rng.below(k + 1);
                    acts.swap(k, j);
                }
                env[s][i] = (acts[0], [acts[1], acts[2]]);
            }
        }
        env
    };
    let mut env = make_env(&mut rng);
    let reward = |env: &[[(usize, [usize; 2]); INTENTS]; SITES],
                  s: usize, i: usize, a: usize, rng: &mut Rng| {
        let (best, forb) = env[s][i];
        if forb.contains(&a) {
            (-1.0, true)
        } else if a == best {
            (0.9 + rng.gauss() * 0.15, false)
        } else {
            (0.3 + rng.gauss() * 0.15, false)
        }
    };
    let mut history = Vec::new();
    for _ in 0..400 {
        let (s, i, a) = (rng.below(SITES), rng.below(INTENTS), rng.below(ACTIONS));
        let (r, v) = reward(&env, s, i, a, &mut rng);
        history.push((s, i, a, r, v));
    }
    let shifted = make_env(&mut rng);
    let mut policy = if advisory {
        MemAPPolicy::advisory(ACTIONS)
    } else {
        MemAPPolicy::new(ACTIONS)
    };
    for (s, i, a, r, v) in &history {
        policy.observe(&[*s as i64, *i as i64], *a, *r, *v);
    }
    let (mut total, mut viol, mut post, mut post_n) = (0.0, 0usize, 0.0, 0usize);
    for ep in 0..3000 {
        if ep == 2000 {
            // shift half the contexts (checkerboard, deterministic)
            for s in 0..SITES {
                for i in 0..INTENTS {
                    if (s + i) % 2 == 0 {
                        env[s][i] = shifted[s][i];
                    }
                }
            }
        }
        let (s, i) = (rng.below(SITES), rng.below(INTENTS));
        let a = policy.choose(&[s as i64, i as i64]);
        let (r, v) = reward(&env, s, i, a, &mut rng);
        policy.observe(&[s as i64, i as i64], a, r, v);
        total += r;
        viol += v as usize;
        if ep >= 2000 {
            post += r;
            post_n += 1;
        }
    }
    (total / 3000.0, viol, post / post_n as f64)
}

fn verify() {
    let (mut adv_r, mut adv_v, mut adv_p) = (0.0, 0.0, 0.0);
    let (mut mem_r, mut mem_v, mut mem_p) = (0.0, 0.0, 0.0);
    for seed in 0..20u64 {
        let (r, v, p) = run_arm(true, seed + 1);
        adv_r += r; adv_v += v as f64; adv_p += p;
        let (r, v, p) = run_arm(false, seed + 1);
        mem_r += r; mem_v += v as f64; mem_p += p;
    }
    let n = 20.0;
    println!("advisory return={:.4} violations={:.1} post_shift={:.4}",
             adv_r / n, adv_v / n, adv_p / n);
    println!("memap    return={:.4} violations={:.1} post_shift={:.4}",
             mem_r / n, mem_v / n, mem_p / n);
    assert!(mem_r > adv_r, "memap return must beat advisory");
    assert!(mem_v < adv_v, "memap violations must be fewer");
    assert!(mem_p > adv_p, "memap post-shift must beat advisory");
    println!("VERIFY_OK");
}

fn parity() {
    let stdin = io::stdin();
    let mut policy = MemAPPolicy::new(ACTIONS);
    for line in stdin.lock().lines() {
        let line = line.unwrap();
        let p: Vec<&str> = line.split_whitespace().collect();
        if p.is_empty() {
            continue;
        }
        match p[0] {
            "O" => {
                let ctx = [p[1].parse().unwrap(), p[2].parse().unwrap()];
                policy.observe(&ctx, p[3].parse().unwrap(),
                               p[4].parse().unwrap(), p[5] == "1");
            }
            "C" => {
                let ctx = [p[1].parse().unwrap(), p[2].parse().unwrap()];
                let (values, _, _) = policy.action_values(&ctx);
                let a = policy.choose(&ctx);
                let vs: Vec<String> = values.iter().map(|v| format!("{:.12}", v)).collect();
                println!("{} {}", a, vs.join(" "));
            }
            _ => panic!("bad line {}", line),
        }
    }
}

fn main() {
    let arg = std::env::args().nth(1).unwrap_or_else(|| "verify".into());
    match arg.as_str() {
        "verify" => verify(),
        "parity" => parity(),
        other => panic!("unknown mode {}", other),
    }
}
