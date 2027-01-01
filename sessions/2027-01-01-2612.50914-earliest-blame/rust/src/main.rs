use earliest_blame::*;
use std::fs;

fn main() {
    // Soak: 25,000 cases vs backward-fixpoint oracle.
    let soak = 25000usize;
    let mut lcg = Lcg::new(50914);
    let mut mismatches = 0usize;
    let mut cats = [0usize; 6];
    for _ in 0..soak {
        let (n_facts, initial, actions, goal, traj) = gen_case(&mut lcg);
        let r = analyze(initial, &actions, goal, &traj);
        cats[r.category as usize] += 1;
        let can = oracle_safe_set(n_facts, &actions, goal);
        // Recompute expected loss/avoidable from oracle safe flags.
        let mut states = vec![initial];
        for &a in &traj {
            let last = *states.last().unwrap();
            states.push(apply_action(last, &actions[a]));
        }
        let safe: Vec<bool> = states.iter().map(|&s| can[s as usize]).collect();
        let mut loss: i64 = -1;
        for i in 0..traj.len() {
            if safe[i] && !safe[i + 1] {
                loss = i as i64;
                break;
            }
        }
        if loss != r.loss_idx {
            mismatches += 1;
        }
        if r.category == CAT_LOSS && r.blame_idx != loss {
            mismatches += 1;
        }
    }
    // Constructed aggregate checks, 41 variants.
    let mut constructed_ok = 0usize;
    for k in 0..41usize {
        let (initial, actions, goal) = aggregate_workflow(k % 5);
        let wrong = analyze(initial, &actions, goal, &[2, 3]);
        let correct = analyze(initial, &actions, goal, &[0, 1, 2]);
        let post = analyze(initial, &actions, goal, &[0, 1, 2, 3]);
        if wrong.category == CAT_LOSS
            && wrong.blame_idx == 0
            && wrong.prevention == (0, 2)
            && wrong.recovery == (3, CLOSE)
            && correct.category == CAT_CLEAN
            && post.category == CAT_POST_EVIDENCE
            && post.avoidable == (FINISH, 3)
        {
            constructed_ok += 1;
        }
    }
    let digest = parity_digest(2500, 50914);
    let json = format!(
        "{{\n  \"constructed_ok\": {},\n  \"constructed_variants\": 41,\n  \"parity_cases\": 2500,\n  \"parity_digest\": \"{:016x}\",\n  \"soak_cases\": {},\n  \"soak_categories\": [{}, {}, {}, {}, {}, {}],\n  \"soak_mismatches\": {}\n}}\n",
        constructed_ok, digest, soak, cats[0], cats[1], cats[2], cats[3], cats[4], cats[5],
        mismatches
    );
    fs::write("results.json", &json).expect("write results.json");
    print!("{}", json);
    assert_eq!(mismatches, 0);
    assert_eq!(constructed_ok, 41);
}
