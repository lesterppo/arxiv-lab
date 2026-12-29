fn main() {
    let (digest, counts) = cyrene_parity::parity_digest(424242, 2500);
    println!("{{\"cases\":2500,\"seed\":424242,\"fnv1a_digest\":\"{}\",\"decision_counts_allow_block_correct\":[{},{},{}]}}",
             digest, counts[0], counts[1], counts[2]);
}
