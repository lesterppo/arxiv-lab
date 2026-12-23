use beliefgraph::{normalize, values_equal, BeliefGraph, Norm, Status, Value};
use std::collections::HashMap;

fn s(v: &str) -> Value { Value::Str(v.into()) }

#[test]
fn normalization_equivalences() {
    assert!(values_equal(&s("$1.2M"), &Value::Num(1200000.0)));
    assert!(values_equal(&s("Q3"), &s("2026-Q3")));
    assert!(values_equal(&s(" Green "), &s("green")));
    assert!(!values_equal(&s("$800k"), &s("$1.2M")));
    assert_eq!(normalize(&s("$900k")), Norm::Num(900000.0));
}

#[test]
fn contract_outcomes() {
    let mut owners = HashMap::new();
    owners.insert("finance".to_string(), "alice".to_string());
    let mut bg = BeliefGraph::new(owners, vec![("budget_cap".into(), "vendor_cost".into())]);
    bg.write("p", "finance", "budget_cap", s("$1.2M"), "alice", 1);
    bg.write("p", "procurement", "vendor_cost", Value::Num(900000.0), "bob", 2);
    let (_, hits) = bg.write("p", "finance", "budget_cap", s("$800k"), "alice", 3);
    assert_eq!(hits.len(), 2);
    assert!(bg.serve("p", "vendor_cost").is_empty());
    bg.write("q", "ops", "status", s("green"), "alice", 4);
    bg.write("q", "ops", "status", s("red"), "bob", 5);
    let served = bg.serve("q", "status");
    assert_eq!(served.len(), 2);
    assert!(served.iter().all(|x| x.2 == Status::Contested));
    assert!(bg.answer("q", "status").is_none());
}
