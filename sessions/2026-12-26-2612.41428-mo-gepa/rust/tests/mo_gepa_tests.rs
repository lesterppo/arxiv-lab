use mo_gepa::{
    accepts_minibatch, compute_parity_digest, dominates, fnv1a_64, hypervolume_2d_min,
    near_duplicate_fraction, pareto_front, Candidate, DiversityArchive, DEFAULT_EPSILON,
};

#[test]
fn test_dominance_and_acceptance() {
    assert!(dominates((0.9, -10.0), (0.8, -12.0)));
    assert!(!dominates((0.9, -10.0), (0.9, -10.0)));
    assert!(!dominates((0.9, -12.0), (0.8, -10.0)));
    assert!(accepts_minibatch((0.8, -10.0), (0.9, -15.0)));
    assert!(accepts_minibatch((0.8, -10.0), (0.8, -10.0)));
    assert!(!accepts_minibatch((0.8, -10.0), (0.7, -12.0)));
}

#[test]
fn test_pareto_front() {
    let cands = vec![
        Candidate { cid: 0, perf: 0.90, cost: 50.0 },
        Candidate { cid: 1, perf: 0.85, cost: 20.0 },
        Candidate { cid: 2, perf: 0.70, cost: 10.0 },
        Candidate { cid: 3, perf: 0.80, cost: 30.0 },
        Candidate { cid: 4, perf: 0.90, cost: 60.0 },
    ];
    let pf = pareto_front(&cands);
    let ids: Vec<usize> = pf.iter().map(|c| c.cid).collect();
    assert_eq!(ids, vec![0, 1, 2]);
}

#[test]
fn test_widening_artifact() {
    let mut arch = DiversityArchive::new(DEFAULT_EPSILON);
    for c in [
        Candidate { cid: 0, perf: 0.50, cost: 10.0 },
        Candidate { cid: 1, perf: 0.60, cost: 20.0 },
        Candidate { cid: 2, perf: 0.55, cost: 15.0 },
        Candidate { cid: 3, perf: 0.05, cost: 1.0 },
        Candidate { cid: 4, perf: 0.99, cost: 200.0 },
    ] {
        arch.add(c);
    }
    assert!(near_duplicate_fraction(&arch.archive, DEFAULT_EPSILON) > 0.0);
}

#[test]
fn test_order_dependence() {
    let a = Candidate { cid: 0, perf: 0.50, cost: 10.0 };
    let b = Candidate { cid: 1, perf: 0.51, cost: 10.2 };
    let c = Candidate { cid: 2, perf: 0.90, cost: 50.0 };
    let mut a1 = DiversityArchive::new(DEFAULT_EPSILON);
    for x in [a, c, b] {
        a1.add(x);
    }
    let mut a2 = DiversityArchive::new(DEFAULT_EPSILON);
    for x in [b, c, a] {
        a2.add(x);
    }
    let s1: Vec<usize> = a1.archive.iter().map(|x| x.cid).collect();
    let s2: Vec<usize> = a2.archive.iter().map(|x| x.cid).collect();
    assert_ne!(s1, s2);
}

#[test]
fn test_hypervolume_exact() {
    let hv1 = hypervolume_2d_min(&[(0.0, 0.0)], (1.1, 1.1));
    assert!((hv1 - 1.21).abs() < 1e-12);
    let hv2 = hypervolume_2d_min(&[(0.0, 1.0), (1.0, 0.0)], (2.0, 2.0));
    assert!((hv2 - 3.0).abs() < 1e-12);
    let hv3 = hypervolume_2d_min(&[(1.2, 0.1), (0.1, 1.5)], (1.1, 1.1));
    assert!(hv3.abs() < 1e-12);
}

#[test]
fn test_fnv1a_and_python_parity() {
    assert_eq!(fnv1a_64(b""), 0xCBF2_9CE4_8422_2325);
    assert_eq!(fnv1a_64(b"a"), 0xAF63_DC4C_8601_EC8C);
    let digest = compute_parity_digest(2_000);
    assert_eq!(format!("{:016x}", digest), "daed0ffc32f1b999");
}
