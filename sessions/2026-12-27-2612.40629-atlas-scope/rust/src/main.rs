fn main() {
    let (allow, deny, digest) = atlas_scope::parity_cases(4000);
    println!("cases=4000 allow={} deny={} fnv1a_digest={:016x}",
             allow, deny, digest);
}
