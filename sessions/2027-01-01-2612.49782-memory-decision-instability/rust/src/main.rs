use memory_instability::{
    compute_parity_digest, exact_category_convolution, PAPER_TABLE4_TAU05, PAPER_TABLE_C3_RETRIEVER,
};

fn main() {
    let (o4, e4, enr4, p4) = exact_category_convolution(PAPER_TABLE4_TAU05);
    let (oc3, ec3, enrc3, pc3) = exact_category_convolution(PAPER_TABLE_C3_RETRIEVER);
    let digest = compute_parity_digest(2500, 20270101);
    println!("table4: obs={} exp={:.6} enr={:.4} p={:.6e}", o4, e4, enr4, p4);
    println!("table_c3: obs={} exp={:.6} enr={:.4} p={:.6e}", oc3, ec3, enrc3, pc3);
    println!("parity_cases=2500 seed=20270101 fnv1a64={:016x}", digest);
}
