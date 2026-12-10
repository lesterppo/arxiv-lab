//! Verify: (1) Python parity cases -- serial/naive/TMerge final
//! workspaces, recall/reuse counts and wall costs must match exactly;
//! (2) internal seeded sweep mirroring the Python experiment's regimes
//! (own RNG stream) with the same preregistered assertions.

use std::env;
use std::fs;
use std::process::exit;
use tmerge_rs::{make_group, naive_merge, serial_execute, tmerge, AgentTask, Rng, Step};

struct Tokens {
    toks: Vec<String>,
    pos: usize,
}
impl Tokens {
    fn next(&mut self) -> &str {
        let t = &self.toks[self.pos];
        self.pos += 1;
        t
    }
    fn expect(&mut self, kw: &str) {
        let t = self.next().to_string();
        assert_eq!(t, kw, "expected {kw}, got {t}");
    }
    fn i64(&mut self) -> i64 {
        self.next().parse().expect("int token")
    }
    fn usize(&mut self) -> usize {
        self.next().parse().expect("usize token")
    }
    fn vec_i64(&mut self, n: usize) -> Vec<i64> {
        (0..n).map(|_| self.i64()).collect()
    }
    fn done(&self) -> bool {
        self.pos >= self.toks.len()
    }
}

fn parity(path: &str) -> (usize, usize) {
    let text = fs::read_to_string(path).expect("read parity file");
    let mut tk = Tokens {
        toks: text.split_whitespace().map(|s| s.to_string()).collect(),
        pos: 0,
    };
    let (mut cases, mut mismatches) = (0usize, 0usize);
    while !tk.done() {
        tk.expect("CASE");
        let n_keys = tk.usize();
        let n_agents = tk.usize();
        tk.expect("INIT");
        let initial = tk.vec_i64(n_keys);
        let mut tasks = Vec::new();
        for _ in 0..n_agents {
            tk.expect("AGENT");
            let agent_id = tk.i64();
            let n_steps = tk.usize();
            let mut steps = Vec::new();
            for _ in 0..n_steps {
                tk.expect("STEP");
                let write_key = tk.usize();
                let salt = tk.i64();
                let n_reads = tk.usize();
                let read_keys: Vec<usize> = (0..n_reads).map(|_| tk.usize()).collect();
                steps.push(Step { read_keys, write_key, salt });
            }
            tasks.push(AgentTask { agent_id, steps });
        }
        tk.expect("SERIAL");
        let exp_serial = tk.vec_i64(n_keys);
        tk.expect("NAIVE");
        let exp_naive = tk.vec_i64(n_keys);
        tk.expect("TMERGE");
        let exp_tm = tk.vec_i64(n_keys);
        tk.expect("COUNTS");
        let (exp_recalls, exp_reused, exp_tm_wall, exp_naive_wall, exp_serial_wall) =
            (tk.i64(), tk.i64(), tk.i64(), tk.i64(), tk.i64());
        tk.expect("END");

        let serial = serial_execute(&tasks, &initial);
        let naive = naive_merge(&tasks, &initial);
        let tm = tmerge(&tasks, &initial);
        cases += 1;
        let ok = serial.final_ws == exp_serial
            && naive.final_ws == exp_naive
            && tm.final_ws == exp_tm
            && tm.merge_model_calls == exp_recalls
            && tm.reused == exp_reused
            && tm.wall_cost == exp_tm_wall
            && naive.wall_cost == exp_naive_wall
            && serial.wall_cost == exp_serial_wall;
        if !ok {
            mismatches += 1;
            eprintln!("parity mismatch in case {cases}");
        }
    }
    (cases, mismatches)
}

fn main() {
    let path = env::args().nth(1).unwrap_or_else(|| "parity_cases.txt".into());
    let (cases, mismatches) = parity(&path);
    println!("parity: {cases} cases, {mismatches} mismatches");
    assert_eq!(mismatches, 0, "parity must be exact");
    assert!(cases >= 300);

    // Internal sweep, same regimes/group count as Python experiment.
    let mut rng = Rng::new(261214219);
    let mut all_ok = true;
    for p in [0.0f64, 0.2, 0.5, 0.9] {
        let (mut naive_ok, mut tm_ok, mut recalls, mut steps) = (0, 0, 0i64, 0i64);
        let (mut serial_wall, mut tm_wall) = (0i64, 0i64);
        let groups = 400;
        for _ in 0..groups {
            let (tasks, initial) = make_group(&mut rng, p);
            let oracle = serial_execute(&tasks, &initial);
            naive_ok += (naive_merge(&tasks, &initial).final_ws == oracle.final_ws) as i64;
            let tm = tmerge(&tasks, &initial);
            tm_ok += (tm.final_ws == oracle.final_ws) as i64;
            recalls += tm.merge_model_calls;
            steps += tasks.iter().map(|t| t.steps.len() as i64).sum::<i64>();
            serial_wall += oracle.wall_cost;
            tm_wall += tm.wall_cost;
        }
        let naive_rate = naive_ok as f64 / groups as f64;
        let tm_rate = tm_ok as f64 / groups as f64;
        let recall_frac = recalls as f64 / steps as f64;
        let speedup = serial_wall as f64 / tm_wall as f64;
        println!(
            "p={p:.1} naive_ok={naive_rate:.4} tmerge_ok={tm_rate:.4} \
             recall_frac={recall_frac:.4} speedup_tm={speedup:.3}x"
        );
        // Preregistered criteria, mirrored.
        all_ok &= tm_rate >= 0.99;
        if p == 0.2 || p == 0.5 {
            all_ok &= recall_frac < 1.0;
        }
        if p == 0.9 {
            all_ok &= tm_rate - naive_rate >= 0.20;
        }
        if p == 0.0 {
            all_ok &= recalls == 0 && naive_rate == 1.0;
        }
    }
    if all_ok {
        println!("VERIFY PASS");
    } else {
        eprintln!("VERIFY FAIL");
        exit(1);
    }
}
