use longmemos_rs::*;

#[test]
fn extraction_all_templates() {
    assert_eq!(extract_fact("Ana's city is Oslo."),
               Some(("Ana".into(), "city".into(), "Oslo".into())));
    assert_eq!(extract_fact("Update: Ana's city is now Perth."),
               Some(("Ana".into(), "city".into(), "Perth".into())));
    assert_eq!(extract_fact("Note that Ana changed city to Riga."),
               Some(("Ana".into(), "city".into(), "Riga".into())));
    assert_eq!(extract_fact("Ana told me their city is Suva."),
               Some(("Ana".into(), "city".into(), "Suva".into())));
    assert!(extract_fact("Ana talked about city stuff today.").is_none());
    assert!(extract_fact("FYI Ana -- city: Vigo.").is_none());
    assert!(extract_fact("").is_none());
    assert!(extract_fact("Ana's city is Oslo").is_none()); // no period
}

#[test]
fn sha256_known_vectors() {
    assert_eq!(sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    assert_eq!(sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
}

#[test]
fn supersedes_and_previous_distinct() {
    let mut m = LongMemOS::new();
    m.write("Ana's city is Oslo.");
    m.write("Ana's city is Oslo.");            // repeat: chain grows, value same
    m.write("Update: Ana's city is now Perth.");
    m.write("Update: Ana's city is now Oslo."); // back to Oslo
    assert_eq!(m.current("Ana", "city").as_deref(), Some("Oslo"));
    assert_eq!(m.previous("Ana", "city").as_deref(), Some("Perth"));
    assert_eq!(m.current("Ana", "bank"), None);
    assert_eq!(m.previous("Ana", "bank"), None);
    assert!(m.store.verify());
}

#[test]
fn tamper_detection() {
    let mut m = LongMemOS::new();
    for t in ["Ana's city is Oslo.", "Ben's gym is Pulse.",
              "Update: Ana's city is now Perth."] {
        m.write(t);
    }
    assert!(m.store.verify());
    for i in 0..3 {
        let mut m2 = LongMemOS::new();
        for t in ["Ana's city is Oslo.", "Ben's gym is Pulse.",
                  "Update: Ana's city is now Perth."] {
            m2.write(t);
        }
        let (seq, text, h) = m2.store.records[i].clone();
        m2.store.records[i] = (seq, format!("{}x", text), h);
        assert!(!m2.store.verify(), "tamper at {} must be detected", i);
    }
}

#[test]
fn chunking_utf8_boundaries() {
    for size in [1usize, 2, 3, 7, 64, 32768] {
        let text = "aé€b".repeat(5000);
        let chunks = split_utf8_chunks(&text, size.max(3));
        assert!(chunks.iter().all(|c| c.len() <= size.max(3)));
        assert_eq!(chunks.concat(), text);
    }
    assert_eq!(split_utf8_chunks("", 32768), vec!["".to_string()]);
}

#[test]
fn retrieval_paths() {
    let mut m = LongMemOS::new();
    m.write("Ana's city is Oslo.");
    m.write("Ana's gym is Pulse.");
    m.write("Ben's city is Riga.");
    let hits = m.retrieve_lexical("ana city", 5);
    assert_eq!(hits[0].1, "Ana's city is Oslo.");
    let neigh = m.graph_neighbors("Ana");
    assert_eq!(neigh.len(), 2);
    assert!(neigh.iter().any(|(a, v)| a == "gym" && v.as_deref() == Some("Pulse")));
}
