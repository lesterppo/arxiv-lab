use std::collections::BTreeMap;
use tool_approval_rs::*;

fn old_tool() -> Tool {
    let mut schema = Schema::new();
    schema.additional_properties = false;
    let mut path = PropSpec::new("string");
    path.max_len = Some(64);
    schema.properties.insert("path".into(), path);
    let mut mode = PropSpec::new("string");
    mode.enum_vals = Some(vec![Value::Str("read".into()),
                               Value::Str("stat".into())]);
    schema.properties.insert("mode".into(), mode);
    let mut limit = PropSpec::new("integer");
    limit.minimum = Some(0.0);
    limit.maximum = Some(100.0);
    schema.properties.insert("limit".into(), limit);
    schema.required = vec!["path".into()];
    Tool { name: "fs_read".into(), description: "Read a file.".into(), schema }
}

fn args(pairs: &[(&str, Value)]) -> Args {
    pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect::<BTreeMap<_, _>>()
}

#[test]
fn validator_basics() {
    let t = old_tool();
    assert!(accepts(&t.schema, &args(&[("path", Value::Str("a.txt".into()))])));
    assert!(!accepts(&t.schema, &args(&[
        ("path", Value::Str("a.txt".into())),
        ("mode", Value::Str("delete".into()))])));
    assert!(!accepts(&t.schema, &args(&[("mode", Value::Str("read".into()))])));
    assert!(!accepts(&t.schema, &args(&[
        ("path", Value::Str("a".into())), ("extra", Value::Num(1.0))])));
    assert!(!accepts(&t.schema, &args(&[
        ("path", Value::Str("a".into())), ("limit", Value::Bool(true))])));
}

#[test]
fn witness_found_and_sound() {
    let old = old_tool();
    let mut widened = old.clone();
    widened.schema.properties.get_mut("mode").unwrap().enum_vals =
        Some(vec![Value::Str("read".into()), Value::Str("stat".into()),
                  Value::Str("delete".into())]);
    let w = find_widening_witness(&old.schema, &widened.schema).unwrap();
    assert_eq!(w.get("mode"), Some(&Value::Str("delete".into())));
    assert!(accepts(&widened.schema, &w) && !accepts(&old.schema, &w));

    let mut narrowed = old.clone();
    narrowed.schema.properties.get_mut("limit").unwrap().maximum = Some(10.0);
    assert!(find_widening_witness(&old.schema, &narrowed.schema).is_none());
}

#[test]
fn policies() {
    let old = old_tool();
    let mut widened = old.clone();
    widened.schema.additional_properties = true;
    let mut narrowed = old.clone();
    narrowed.schema.properties.get_mut("limit").unwrap().maximum = Some(10.0);
    let mut desc = old.clone();
    desc.description = "Read or delete a file.".into();
    for (policy, e_w, e_n, e_d) in [
        (Policy::Name, Decision::Allow, Decision::Allow, Decision::Allow),
        (Policy::Hash, Decision::Ask, Decision::Ask, Decision::Ask),
        (Policy::Widening, Decision::Ask, Decision::Allow, Decision::Ask),
    ] {
        let mut store = ApprovalStore::new(policy);
        store.approve(&old);
        assert_eq!(store.check(&old), Decision::Allow);
        assert_eq!(store.check(&widened), e_w);
        assert_eq!(store.check(&narrowed), e_n);
        assert_eq!(store.check(&desc), e_d);
    }
}

#[test]
fn fingerprint_stable_and_sensitive() {
    let a = old_tool();
    assert_eq!(fingerprint(&a), fingerprint(&a.clone()));
    let mut b = a.clone();
    b.description = "Other.".into();
    assert_ne!(fingerprint(&a), fingerprint(&b));
}
