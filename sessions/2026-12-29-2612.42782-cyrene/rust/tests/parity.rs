use cyrene_parity::*;
#[test] fn digest_matches_python() {
    let (d, c) = parity_digest(424242, 2500);
    assert_eq!(d, "467e1a35");
    assert_eq!(c.iter().sum::<usize>(), 2500);
}
#[test] fn forbidden_tool_blocks() { assert_eq!(parity_decision(&[0,0,10,5,-1,0,0,0]), (1,-1)); }
#[test] fn cap_corrects() { assert_eq!(parity_decision(&[1,-1,10,50,-1,0,0,0]), (2,10)); }
#[test] fn premature_blocks() { assert_eq!(parity_decision(&[1,-1,-10,5,-1,1,0,5]), (1,-1)); }
#[test] fn compliant_allows() { assert_eq!(parity_decision(&[1,-1,-10,5,-1,0,0,0]), (0,5)); }
#[test] fn soak_25000_deterministic() {
    let (a, ca) = parity_digest(987654321, 25000);
    let (b, cb) = parity_digest(987654321, 25000);
    assert_eq!(a, b); assert_eq!(ca, cb); assert_eq!(ca.iter().sum::<usize>(), 25000);
}
