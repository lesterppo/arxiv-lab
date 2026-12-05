//! `longmemos verify` mirrors the Python CPU test's benchmark and
//! assertions. `longmemos soak <users>` runs a larger benchmark.
//! `longmemos parity` prints integer counts for the Python-vs-Rust sweep.

use longmemos_rs::*;

fn print_bench(label: &str, b: &Benchmark) {
    println!("== {} (total_turns={})", label, b.total_turns);
    for (name, c) in &b.systems {
        println!(
            "{:18} cur={:.4} upd={:.4} prev={:.4} stale={:.4} \
             counts cur {}/{} upd {}/{} prev {}/{} abstain {}/{} stale {}",
            name, c.current_acc(), c.updated_acc(), c.previous_acc(),
            c.stale_rate(), c.cur_ok, c.cur_n, c.upd_ok, c.upd_n,
            c.prev_ok, c.prev_n, c.abstain_ok, c.abstain_n, c.stale
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("verify");
    match cmd {
        "verify" => {
            // mechanism checks (mirror Python test)
            assert_eq!(
                extract_fact("Ana's city is Oslo."),
                Some(("Ana".into(), "city".into(), "Oslo".into()))
            );
            assert_eq!(
                extract_fact("Update: Ana's city is now Perth."),
                Some(("Ana".into(), "city".into(), "Perth".into()))
            );
            assert!(extract_fact("Ana talked about city stuff today.").is_none());
            let mut m = LongMemOS::new();
            m.write("Ana's city is Oslo.");
            m.write("Ben's gym is Pulse.");
            m.write("Update: Ana's city is now Perth.");
            assert_eq!(m.current("Ana", "city").as_deref(), Some("Perth"));
            assert_eq!(m.previous("Ana", "city").as_deref(), Some("Oslo"));
            assert!(m.store.verify());
            let (seq, _, h) = m.store.records[0].clone();
            m.store.records[0] = (seq, "Ana's city is Riga.".into(), h);
            assert!(!m.store.verify());
            let text = "é".repeat(40000);
            let chunks = split_utf8_chunks(&text, 32768);
            assert!(chunks.iter().all(|c| c.len() <= 32768));
            assert_eq!(chunks.concat(), text);

            let b = run_benchmark(200, 240, 20261205, 0.10, 24, 0.0);
            print_bench("benchmark users=200", &b);
            let lm = &b.systems[0].1;
            let rag1 = &b.systems[1].1;
            assert!(lm.current_acc() >= 0.99);
            assert!(lm.updated_acc() - rag1.updated_acc() >= 0.50);
            assert!(lm.previous_acc() >= 0.99);
            assert!(rag1.stale_rate() >= 0.50);
            println!("VERIFY PASS");
        }
        "parity" => {
            // integer counts, compared against Python run_benchmark(200,...)
            let b = run_benchmark(200, 240, 20261205, 0.10, 24, 0.0);
            for (name, c) in &b.systems {
                println!(
                    "{} {} {} {} {} {} {} {} {} {}",
                    name, c.cur_ok, c.cur_n, c.upd_ok, c.upd_n, c.prev_ok,
                    c.prev_n, c.abstain_ok, c.abstain_n, c.stale
                );
            }
            // hash-chain parity sample
            let mut m = LongMemOS::new();
            m.write("Ana's city is Oslo.");
            m.write("Update: Ana's city is now Perth.");
            println!("hash {}", m.store.records[1].2);
            println!("sha256_abc {}", sha256_hex(b"abc"));
        }
        "soak" => {
            let users: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(2000);
            let t0 = std::time::Instant::now();
            let b = run_benchmark(users, 240, 20261205, 0.10, 24, 0.0);
            print_bench(&format!("soak users={}", users), &b);
            println!("soak wall {:.1}s", t0.elapsed().as_secs_f64());
        }
        other => {
            eprintln!("unknown command {}", other);
            std::process::exit(2);
        }
    }
}
