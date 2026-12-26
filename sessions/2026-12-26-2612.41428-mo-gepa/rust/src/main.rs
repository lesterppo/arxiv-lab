use mo_gepa::{
    compute_minmax_bounds, compute_parity_digest, dominates, pareto_front, rms_distance,
    Candidate, DiversityArchive, Lcg, DEFAULT_EPSILON,
};

fn run_soak(n_trials: usize, seed: u64) -> (usize, usize, usize, usize, usize) {
    let mut rng = Lcg::new(seed);
    let mut dom_violations = 0usize;
    let mut cov_violations = 0usize;
    let mut dist_violations = 0usize;
    let mut rej_ok = 0usize;
    let mut rej_total = 0usize;

    for _ in 0..n_trials {
        let n = 1 + (rng.next_u64() % 24) as usize;
        let mut arch = DiversityArchive::new(DEFAULT_EPSILON);
        let mut cands = Vec::with_capacity(n);
        for i in 0..n {
            let perf = rng.next_unit();
            let cost = 1.0 + 249.0 * rng.next_unit();
            cands.push(Candidate { cid: i, perf, cost });
        }

        for &c in &cands {
            let prev = arch.archive.clone();
            let vc = c.objective_vector();
            let was_dom = prev.iter().any(|q| dominates(q.objective_vector(), vc));
            let inserted = arch.add(c);
            if was_dom {
                rej_total += 1;
                if !inserted {
                    rej_ok += 1;
                }
            }
            if inserted && !prev.is_empty() {
                let surviving: Vec<Candidate> = prev
                    .into_iter()
                    .filter(|q| !dominates(vc, q.objective_vector()))
                    .collect();
                if !surviving.is_empty() {
                    let uf = pareto_front(&arch.pool);
                    let bounds = compute_minmax_bounds(&uf);
                    let mut min_d = f64::INFINITY;
                    for q in &surviving {
                        let d = rms_distance(vc, q.objective_vector(), bounds);
                        if d < min_d {
                            min_d = d;
                        }
                    }
                    if min_d + 1e-12 < DEFAULT_EPSILON {
                        dist_violations += 1;
                    }
                }
            }
        }

        let m = arch.archive.len();
        for i in 0..m {
            for j in 0..m {
                if i != j
                    && dominates(
                        arch.archive[i].objective_vector(),
                        arch.archive[j].objective_vector(),
                    )
                {
                    dom_violations += 1;
                }
            }
        }

        let pf = pareto_front(&cands);
        for c in &cands {
            let in_pf = pf.iter().any(|q| q.cid == c.cid);
            if !in_pf && !pf.iter().any(|q| dominates(q.objective_vector(), c.objective_vector())) {
                cov_violations += 1;
            }
        }
    }

    (dom_violations, cov_violations, dist_violations, rej_ok, rej_total)
}

fn main() {
    let soak_n = 25_000usize;
    let (dom_v, cov_v, dist_v, rej_ok, rej_tot) = run_soak(soak_n, 0x9E37_79B9_7F4A_7C15);
    let parity_n = 2_000u32;
    let digest = compute_parity_digest(parity_n);

    println!(
        "{{\"soak_cases\":{},\"dom_violations\":{},\"coverage_violations\":{},\"dist_violations\":{},\"dominated_rejections\":\"{}/{}\",\"parity_cases\":{},\"parity_fnv1a_64\":\"{:016x}\"}}",
        soak_n, dom_v, cov_v, dist_v, rej_ok, rej_tot, parity_n, digest
    );
    assert_eq!(dom_v, 0);
    assert_eq!(cov_v, 0);
    assert_eq!(dist_v, 0);
    assert_eq!(rej_ok, rej_tot);
}
