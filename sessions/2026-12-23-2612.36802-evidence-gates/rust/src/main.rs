use evidence_gates::{
    action_a_single, action_b_single, evaluate_report_contract, parity_digest,
    reference_floor_check, run_sequential_action_b, ActionB, Contract, FloorVerdict, SplitMix64,
};

fn main() {
    // 1. Independent-seed verify soak (20,000 cases, seed 90902612)
    let verify_seed: u64 = 90_902_612;
    let verify_n: usize = 20_000;
    let mut rng = SplitMix64::new(verify_seed);
    let mut v_floor = 0usize;
    let mut v_obs1 = 0usize;
    let mut v_prop1_i = 0usize;
    let mut v_prop1_ii = 0usize;
    let mut saw_early_tau_gt = false;
    let mut saw_abstain_tau_lt = false;

    for i in 0..verify_n {
        let eps = rng.uniform(0.5, 10.0);
        let beta = rng.uniform(0.0, 12.0);
        let delta = rng.uniform(0.0, 15.0);
        let o_d = rng.uniform(-50.0, 50.0);
        let o_v = o_d + if i % 2 == 0 { delta } else { -delta };
        let t_lo = o_d - beta;
        let t_hi = o_d + beta;
        let max_d = (o_v - t_lo).abs().max((o_v - t_hi).abs());
        let min_d = if o_v >= t_lo && o_v <= t_hi {
            0.0
        } else {
            (o_v - t_lo).abs().min((o_v - t_hi).abs())
        };
        match reference_floor_check(delta, beta, eps) {
            FloorVerdict::Pass if max_d > eps + 1e-12 => v_floor += 1,
            FloorVerdict::Fail if min_d <= eps - 1e-12 => v_floor += 1,
            _ => {}
        }

        let c0 = rng.uniform(-30.0, 30.0);
        let h0 = rng.uniform(0.1, 15.0);
        let c1 = rng.uniform(-30.0, 30.0);
        let h1 = rng.uniform(0.1, 15.0);
        let c2 = rng.uniform(-30.0, 30.0);
        let h2 = rng.uniform(0.1, 15.0);
        let looks = [(4, c0, h0), (12, c1, h1), (20, c2, h2)];

        if h0.min(h1).min(h2) > eps {
            let rb = evaluate_report_contract(&looks, eps, Contract::Bundled);
            let rs = evaluate_report_contract(&looks, eps, Contract::Separated);
            if rb.estimate_released || rb.certified || !rs.estimate_released {
                v_obs1 += 1;
            }
        }
        let ua = action_a_single(c0, h0, eps, true);
        let ta = action_a_single(c0, h0, eps, false);
        if ua != evidence_gates::ActionA::Abstain && ua != ta {
            v_prop1_i += 1;
        }
        let ub = action_b_single(c0, h0, eps, eps, true);
        let tb = action_b_single(c0, h0, eps, eps, false);
        if ub != ActionB::Abstain && ub != tb {
            v_prop1_i += 1;
        }
        if ub == ActionB::Abstain && tb != ActionB::Abstain && tb != ActionB::Reject {
            v_prop1_ii += 1;
        }
        if i % 3 == 0 {
            let (nu, _) = run_sequential_action_b(&looks, eps, eps * 1.8, true);
            let (nt, at) = run_sequential_action_b(&looks, eps, eps * 1.8, false);
            if nt < nu && at != ActionB::Abstain {
                saw_early_tau_gt = true;
            }
        } else if i % 3 == 1 {
            let (_, au) = run_sequential_action_b(&looks, eps, eps * 0.4, true);
            let (_, at) = run_sequential_action_b(&looks, eps, eps * 0.4, false);
            if au == ActionB::Abstain && at != ActionB::Abstain {
                saw_abstain_tau_lt = true;
            }
        }
    }

    // 2. Python-vs-Rust parity digest on 2,000 cases (seed 20261223)
    let parity_seed: u64 = 20_261_223;
    let parity_n: usize = 2_000;
    let (digest, pass_floor, suppressed, added_reject) = parity_digest(parity_seed, parity_n);

    println!(
        "{{\"verify_seed\":{},\"verify_n\":{},\"violations\":{{\"floor\":{},\"obs1\":{},\"prop1_i\":{},\"prop1_ii\":{}}},\"prop1_iii\":{{\"early_tau_gt_eps\":{},\"abstain_tau_lt_eps\":{}}},\"parity_seed\":{},\"parity_n\":{},\"parity_fnv1a_hex\":\"{:016x}\",\"parity_counts\":{{\"pass_floor\":{},\"suppressed\":{},\"added_reject\":{}}}}}",
        verify_seed,
        verify_n,
        v_floor,
        v_obs1,
        v_prop1_i,
        v_prop1_ii,
        saw_early_tau_gt,
        saw_abstain_tau_lt,
        parity_seed,
        parity_n,
        digest,
        pass_floor,
        suppressed,
        added_reject
    );
}
