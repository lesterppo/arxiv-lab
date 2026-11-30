//! tracecompile binaries: `verify` and `parity`.
//!
//! `verify` mirrors the Python CPU test (tests/test_tracecompile_cpu.py)
//! experiment for experiment — same oracle traces, same families, same
//! assertions — plus a 10_000-run soak (beyond the Python test's 1_000)
//! and a thread-identity check (the mechanism is stateless: 8 threads
//! computing the same engine run must agree exactly).
//!
//! `parity <case-file>` runs the Python-generated parity cases (see
//! parity_sweep.py) and prints one canonical signature line per case;
//! the Python side prints the same signatures, and the sweep requires
//! 0 mismatches.
//!
//! No external crates; stdlib only.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::time::Instant;
use tracecompile::*;

// ---------------------------------------------------------------------------
// Deterministic RNG (xorshift64*) — internal sweeps only
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn choice<'a, T>(&mut self, s: &'a [T]) -> &'a T {
        &s[self.below(s.len() as u64) as usize]
    }
}

// ---------------------------------------------------------------------------
// Base world + oracle agent (port of the Python CPU test)
// ---------------------------------------------------------------------------

fn base_world() -> World {
    let mut contacts = HashMap::new();
    contacts.insert("Ana".to_string(), "+100".to_string());
    contacts.insert("Bo".to_string(), "+200".to_string());
    World::new(
        vec![
            Event {
                id: "alarm1".into(),
                title: "Morning alarm".into(),
                day: "2026-12-01".into(),
                start: "07:00".into(),
                duration_min: 5,
                participants: vec![],
                kind: "alarm".into(),
            },
            Event {
                id: "alarm2".into(),
                title: "Gym alarm".into(),
                day: "2026-12-01".into(),
                start: "06:30".into(),
                duration_min: 5,
                participants: vec![],
                kind: "alarm".into(),
            },
            Event {
                id: "ev001".into(),
                title: "Team standup".into(),
                day: "2026-12-01".into(),
                start: "09:00".into(),
                duration_min: 30,
                participants: vec!["Ana".into()],
                kind: "meeting".into(),
            },
            Event {
                id: "ev002".into(),
                title: "Design review".into(),
                day: "2026-12-01".into(),
                start: "10:30".into(),
                duration_min: 60,
                participants: vec!["Bo".into(), "Cy".into()],
                kind: "meeting".into(),
            },
            Event {
                id: "ev003".into(),
                title: "Lunch".into(),
                day: "2026-12-01".into(),
                start: "12:00".into(),
                duration_min: 60,
                participants: vec![],
                kind: "meeting".into(),
            },
            Event {
                id: "ev004".into(),
                title: "Dentist".into(),
                day: "2026-12-01".into(),
                start: "15:00".into(),
                duration_min: 45,
                participants: vec![],
                kind: "meeting".into(),
            },
            Event {
                id: "ev005".into(),
                title: "Focus block".into(),
                day: "2026-12-01".into(),
                start: "16:00".into(),
                duration_min: 120,
                participants: vec![],
                kind: "meeting".into(),
            },
        ],
        contacts,
    )
}

fn args(pairs: &[(&str, Value)]) -> HashMap<String, Value> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect()
}

fn s(v: &str) -> Value {
    Value::Str(v.to_string())
}
fn n(v: i64) -> Value {
    Value::Int(v)
}

fn oracle_trace(family: &str, params: &HashMap<String, Value>, world: &World) -> Trace {
    let mut w = world.clone();
    let mut steps = Vec::new();
    let do_call = |tool: &str, a: HashMap<String, Value>, w: &mut World, steps: &mut Vec<ToolStep>| {
        let r = w.call(tool, &a).unwrap();
        steps.push(ToolStep {
            tool: tool.to_string(),
            args: a,
            result: Some(r.clone()),
        });
        r
    };
    match family {
        "move-alarm" => {
            let day = params["day"].as_str().unwrap().to_string();
            do_call("list_events", args(&[("day", s(&day))]), &mut w, &mut steps);
            let start = params["start"].as_str().unwrap();
            let delta = params["delta_min"].as_int().unwrap();
            let ns = add_minutes(start, delta).unwrap();
            do_call(
                "move_event",
                args(&[
                    ("event_id", params["event_id"].clone()),
                    ("new_start", s(&ns)),
                ]),
                &mut w,
                &mut steps,
            );
        }
        "reschedule" => {
            let day = params["day"].as_str().unwrap().to_string();
            let after = params["after"].as_str().unwrap().to_string();
            let dur = params["duration_min"].as_int().unwrap();
            do_call("list_events", args(&[("day", s(&day))]), &mut w, &mut steps);
            let slots = do_call(
                "find_free_slots",
                args(&[
                    ("day", s(&day)),
                    ("after", s(&after)),
                    ("duration_min", n(dur)),
                    ("n", n(5)),
                ]),
                &mut w,
                &mut steps,
            );
            let list = match &slots {
                Value::List(l) => l.clone(),
                _ => vec![],
            };
            let prefer = time_to_min(params["prefer"].as_str().unwrap()).unwrap();
            let pick = list
                .iter()
                .min_by_key(|v| {
                    (time_to_min(v.as_str().unwrap()).unwrap() - prefer).abs()
                })
                .unwrap()
                .clone();
            do_call(
                "move_event",
                args(&[
                    ("event_id", params["event_id"].clone()),
                    ("new_start", pick),
                ]),
                &mut w,
                &mut steps,
            );
        }
        "notify-late" => {
            let day = params["day"].as_str().unwrap().to_string();
            let evs = do_call("list_events", args(&[("day", s(&day))]), &mut w, &mut steps);
            let title = match &evs {
                Value::List(l) => l
                    .iter()
                    .find(|e| match e {
                        Value::Map(m) => {
                            m.iter().any(|(k, v)| {
                                k == "id" && *v == params["event_id"]
                            })
                        }
                        _ => false,
                    })
                    .and_then(|e| match e {
                        Value::Map(m) => m
                            .iter()
                            .find(|(k, _)| k == "title")
                            .map(|(_, v)| v.as_str().unwrap().to_string()),
                        _ => None,
                    })
                    .unwrap_or_default(),
                _ => String::new(),
            };
            let recipient = params["recipient"].as_str().unwrap().to_string();
            do_call(
                "get_contact",
                args(&[("name", s(&recipient))]),
                &mut w,
                &mut steps,
            );
            let text = format!(
                "Hi, I will be {} minutes late to {}. Sorry!",
                params["delay_min"].as_int().unwrap(),
                title
            );
            do_call(
                "send_message",
                args(&[("recipient", s(&recipient)), ("text", s(&text))]),
                &mut w,
                &mut steps,
            );
        }
        _ => panic!("unknown family {}", family),
    }
    Trace {
        family: family.to_string(),
        params: params.clone(),
        steps,
        success: true,
    }
}

fn train_params() -> HashMap<&'static str, Vec<HashMap<String, Value>>> {
    let mut m: HashMap<&'static str, Vec<HashMap<String, Value>>> = HashMap::new();
    m.insert(
        "move-alarm",
        vec![
            args(&[
                ("event_id", s("alarm1")),
                ("day", s("2026-12-01")),
                ("start", s("07:00")),
                ("delta_min", n(30)),
            ]),
            args(&[
                ("event_id", s("alarm2")),
                ("day", s("2026-12-01")),
                ("start", s("06:30")),
                ("delta_min", n(45)),
            ]),
            args(&[
                ("event_id", s("alarm1")),
                ("day", s("2026-12-01")),
                ("start", s("07:00")),
                ("delta_min", n(15)),
            ]),
        ],
    );
    m.insert(
        "reschedule",
        vec![
            args(&[
                ("event_id", s("ev002")),
                ("day", s("2026-12-01")),
                ("after", s("09:00")),
                ("duration_min", n(60)),
                ("prefer", s("11:00")),
            ]),
            args(&[
                ("event_id", s("ev004")),
                ("day", s("2026-12-01")),
                ("after", s("13:00")),
                ("duration_min", n(45)),
                ("prefer", s("14:00")),
            ]),
            args(&[
                ("event_id", s("ev001")),
                ("day", s("2026-12-01")),
                ("after", s("08:00")),
                ("duration_min", n(30)),
                ("prefer", s("17:00")),
            ]),
        ],
    );
    m.insert(
        "notify-late",
        vec![
            args(&[
                ("event_id", s("ev001")),
                ("day", s("2026-12-01")),
                ("recipient", s("Ana")),
                ("delay_min", n(15)),
            ]),
            args(&[
                ("event_id", s("ev002")),
                ("day", s("2026-12-01")),
                ("recipient", s("Bo")),
                ("delay_min", n(10)),
            ]),
            args(&[
                ("event_id", s("ev002")),
                ("day", s("2026-12-01")),
                ("recipient", s("Ana")),
                ("delay_min", n(20)),
            ]),
        ],
    );
    m
}

fn compile_all() -> HashMap<String, Workflow> {
    let w0 = base_world();
    let tp = train_params();
    let mut out = HashMap::new();
    for fam in ["move-alarm", "reschedule", "notify-late"] {
        let traces: Vec<Trace> = tp[fam]
            .iter()
            .map(|p| oracle_trace(fam, p, &w0))
            .collect();
        out.insert(fam.to_string(), compile_traces(&traces).unwrap());
    }
    out
}

// ---------------------------------------------------------------------------
// verify
// ---------------------------------------------------------------------------

struct Reporter {
    checks: Vec<(String, bool, String)>,
}

impl Reporter {
    fn check(&mut self, name: &str, cond: bool, detail: &str) {
        println!(
            "[{}] {}{}",
            if cond { "PASS" } else { "FAIL" },
            name,
            if !cond && !detail.is_empty() {
                format!(" — {}", detail)
            } else {
                String::new()
            }
        );
        self.checks.push((name.to_string(), cond, detail.to_string()));
    }
    fn finish(&self) -> bool {
        let failed: Vec<&str> = self
            .checks
            .iter()
            .filter(|(_, ok, _)| !ok)
            .map(|(n, _, _)| n.as_str())
            .collect();
        println!(
            "\n{}/{} checks passed",
            self.checks.len() - failed.len(),
            self.checks.len()
        );
        if !failed.is_empty() {
            println!("FAILED: {:?}", failed);
            false
        } else {
            println!("ALL CHECKS PASSED");
            true
        }
    }
}

fn verify() -> bool {
    let mut r = Reporter { checks: vec![] };
    // E0: time helpers
    r.check("E0 time add", add_minutes("07:00", 30).unwrap() == "07:30", "");
    r.check("E0 time wrap", add_minutes("23:50", 30).unwrap() == "00:20", "");
    r.check(
        "E0 time roundtrip",
        (0..24).all(|h| (0..60).step_by(29).all(|m| {
            min_to_time(time_to_min(&format!("{:02}:{:02}", h, m)).unwrap())
                == format!("{:02}:{:02}", h, m)
        })),
        "",
    );

    // E1: compile the three families; assert node types
    let wfs = compile_all();
    let kinds = |fam: &str| {
        wfs[fam]
            .nodes
            .iter()
            .map(|n| n.kind.clone())
            .collect::<Vec<_>>()
    };
    r.check(
        "E1 F1 node kinds",
        kinds("move-alarm") == vec!["EXECUTE", "EXECUTE"],
        &format!("{:?}", kinds("move-alarm")),
    );
    r.check("E1 F1 model calls", wfs["move-alarm"].model_calls_per_run() == 0, "");
    r.check(
        "E1 F2 node kinds",
        kinds("reschedule") == vec!["EXECUTE", "EXECUTE", "DECIDE"],
        &format!("{:?}", kinds("reschedule")),
    );
    r.check("E1 F2 model calls", wfs["reschedule"].model_calls_per_run() == 1, "");
    r.check(
        "E1 F3 node kinds",
        kinds("notify-late") == vec!["EXECUTE", "EXECUTE", "GENERATE"],
        &format!("{:?}", kinds("notify-late")),
    );
    r.check("E1 F3 model calls", wfs["notify-late"].model_calls_per_run() == 1, "");

    // E5: first-slot rule compiles to EXECUTE
    let w0 = base_world();
    let tp = train_params();
    let first_traces: Vec<Trace> = tp["reschedule"]
        .iter()
        .map(|p| {
            let mut w = w0.clone();
            let mut steps = Vec::new();
            let day = p["day"].as_str().unwrap().to_string();
            let after = p["after"].as_str().unwrap().to_string();
            let dur = p["duration_min"].as_int().unwrap();
            let r1 = w
                .call("list_events", &args(&[("day", s(&day))]))
                .unwrap();
            steps.push(ToolStep {
                tool: "list_events".into(),
                args: args(&[("day", s(&day))]),
                result: Some(r1),
            });
            let slots = w
                .call(
                    "find_free_slots",
                    &args(&[
                        ("day", s(&day)),
                        ("after", s(&after)),
                        ("duration_min", n(dur)),
                        ("n", n(5)),
                    ]),
                )
                .unwrap();
            let first = match &slots {
                Value::List(l) => l[0].clone(),
                _ => panic!("no slots"),
            };
            let r3 = w
                .call(
                    "move_event",
                    &args(&[
                        ("event_id", p["event_id"].clone()),
                        ("new_start", first),
                    ]),
                )
                .unwrap();
            steps.push(ToolStep {
                tool: "find_free_slots".into(),
                args: args(&[
                    ("day", s(&day)),
                    ("after", s(&after)),
                    ("duration_min", n(dur)),
                    ("n", n(5)),
                ]),
                result: Some(slots),
            });
            steps.push(ToolStep {
                tool: "move_event".into(),
                args: args(&[
                    ("event_id", p["event_id"].clone()),
                    ("new_start", Value::Str("".into())),
                ]),
                result: Some(r3),
            });
            // fix the move_event args to the actual picked slot
            let picked = match &steps[1].result {
                Some(Value::List(l)) => l[0].clone(),
                _ => panic!("no slots"),
            };
            steps[2].args.insert("new_start".into(), picked);
            Trace {
                family: "reschedule-first".into(),
                params: p.clone(),
                steps,
                success: true,
            }
        })
        .collect();
    let wf_first = compile_traces(&first_traces).unwrap();
    r.check(
        "E5 first-slot is EXECUTE",
        wf_first.nodes.iter().all(|nd| nd.kind == "EXECUTE"),
        &format!("{:?}", wf_first.nodes.iter().map(|n| n.kind.clone()).collect::<Vec<_>>()),
    );

    // E2: engine reproduces the procedure on held-out instances
    let mut w = base_world();
    let mut eng = Engine {
        workflow: &wfs["move-alarm"],
        world: &mut w,
        decide_fn: Box::new(|c, _| Ok(c[0].clone())),
        generate_fn: Box::new(|_| Ok(s(""))),
        task_text: None,
        model_calls: 0,
    };
    let out = eng.run(&args(&[
        ("event_id", s("alarm2")),
        ("day", s("2026-12-01")),
        ("start", s("06:30")),
        ("delta_min", n(30)),
    ]));
    r.check("E2 F1 engine ok", out.ok && out.model_calls == 0, "");
    r.check(
        "E2 F1 world state",
        eng.world.events.iter().find(|e| e.id == "alarm2").unwrap().start == "07:00",
        "",
    );

    let mut w = base_world();
    let mut eng = Engine {
        workflow: &wfs["reschedule"],
        world: &mut w,
        decide_fn: Box::new(|cands, _| {
            let best = cands
                .iter()
                .min_by_key(|v| {
                    (time_to_min(v.as_str().unwrap()).unwrap() - 660).abs()
                })
                .unwrap()
                .clone();
            Ok(best)
        }),
        generate_fn: Box::new(|_| Ok(s(""))),
        task_text: None,
        model_calls: 0,
    };
    let out = eng.run(&args(&[
        ("event_id", s("ev004")),
        ("day", s("2026-12-01")),
        ("after", s("13:00")),
        ("duration_min", n(45)),
        ("prefer", s("11:00")),
    ]));
    r.check("E2 F2 engine ok", out.ok && out.model_calls == 1, "");
    let ns = eng
        .world
        .events
        .iter()
        .find(|e| e.id == "ev004")
        .unwrap()
        .start
        .clone();
    let s0 = time_to_min(&ns).unwrap();
    let overlap = eng.world.events.iter().any(|e| {
        e.id != "ev004"
            && !(time_to_min(&e.end()).unwrap() <= s0
                || time_to_min(&e.start).unwrap() >= s0 + 45)
    });
    r.check("E2 F2 no overlap after move", !overlap, &ns);

    let mut w = base_world();
    let seen_prompt = std::rc::Rc::new(std::cell::RefCell::new(String::new()));
    let seen_prompt2 = seen_prompt.clone();
    let mut eng = Engine {
        workflow: &wfs["notify-late"],
        world: &mut w,
        decide_fn: Box::new(|c, _| Ok(c[0].clone())),
        generate_fn: Box::new(move |p| {
            *seen_prompt2.borrow_mut() = p.to_string();
            Ok(s("Running late, sorry!"))
        }),
        task_text: Some(
            "Tell Ana that I will be 15 minutes late to meeting ev001 on 2026-12-01.".into(),
        ),
        model_calls: 0,
    };
    let out = eng.run(&args(&[
        ("event_id", s("ev001")),
        ("day", s("2026-12-01")),
        ("recipient", s("Ana")),
        ("delay_min", n(15)),
    ]));
    r.check("E2 F3 engine ok", out.ok && out.model_calls == 1, "");
    r.check(
        "E2 F3 generate prompt carries task text",
        seen_prompt.borrow().contains("15 minutes late"),
        &seen_prompt.borrow().clone(),
    );
    r.check(
        "E2 F3 message sent",
        eng.world.messages.len() == 1
            && eng.world.messages[0].0 == "Ana"
            && eng.world.messages[0].1 == "Running late, sorry!",
        "",
    );

    // E4: compiler rejects bad inputs
    r.check("E4 empty trace list", compile_traces(&[]).is_err(), "");
    let bad = Trace {
        family: "f".into(),
        params: HashMap::new(),
        steps: vec![],
        success: false,
    };
    r.check(
        "E4 failed trace",
        compile_traces(std::slice::from_ref(&bad)).is_err(),
        "",
    );
    let t1 = oracle_trace("move-alarm", &tp["move-alarm"][0], &w0);
    let t2 = oracle_trace("reschedule", &tp["reschedule"][0], &w0);
    r.check("E4 mismatched skeletons", compile_traces(&[t1, t2]).is_err(), "");
    let weird: Vec<Trace> = ["07:13", "08:47", "06:02"]
        .iter()
        .enumerate()
        .map(|(i, v)| Trace {
            family: "weird".into(),
            params: args(&[("x", n(i as i64))]),
            steps: vec![
                ToolStep {
                    tool: "list_events".into(),
                    args: args(&[("day", s("2026-12-01"))]),
                    result: Some(Value::List(vec![])),
                },
                ToolStep {
                    tool: "move_event".into(),
                    args: args(&[
                        ("event_id", s("alarm1")),
                        ("new_start", s(v)),
                    ]),
                    result: Some(Value::Map(vec![(
                        "ok".into(),
                        Value::Bool(true),
                    )])),
                },
            ],
            success: true,
        })
        .collect();
    r.check("E4 unclassifiable arg", compile_traces(&weird).is_err(), "");

    // E8: model-call failure fails the run cleanly
    let mut w = base_world();
    let mut eng = Engine {
        workflow: &wfs["reschedule"],
        world: &mut w,
        decide_fn: Box::new(|_, _| Err("model down".to_string())),
        generate_fn: Box::new(|_| Ok(s(""))),
        task_text: None,
        model_calls: 0,
    };
    let out = eng.run(&tp["reschedule"][0]);
    r.check(
        "E8 decide failure -> ok False, no crash",
        !out.ok && out.model_calls == 1,
        "",
    );
    let mut w = base_world();
    let mut eng = Engine {
        workflow: &wfs["notify-late"],
        world: &mut w,
        decide_fn: Box::new(|c, _| Ok(c[0].clone())),
        generate_fn: Box::new(|_| Err("model down".to_string())),
        task_text: None,
        model_calls: 0,
    };
    let out = eng.run(&tp["notify-late"][0]);
    r.check(
        "E8 generate failure -> ok False, no crash",
        !out.ok && out.model_calls == 1,
        "",
    );

    // E3: cost accounting
    let runs = vec![
        RunRecord { success: true, model_calls: 4, tokens: 1000, seconds: 5.0 },
        RunRecord { success: false, model_calls: 4, tokens: 2000, seconds: 7.0 },
    ];
    let (n2, s2, mc2, tk2, _) = summarize_runs(&runs).unwrap();
    r.check(
        "E3 summarize",
        n2 == 2 && (s2 - 0.5).abs() < 1e-9 && (mc2 - 4.0).abs() < 1e-9 && (tk2 - 1500.0).abs() < 1e-9,
        "",
    );

    // E6: property sweep — 600 random instances, engine 100%
    let mut rng = Rng(1234);
    let mut fails = 0;
    for (fam, wf) in wfs.iter() {
        for _ in 0..200 {
            let mut w = base_world();
            match fam.as_str() {
                "move-alarm" => {
                    let aid = rng.choice(&["alarm1", "alarm2"]).to_string();
                    let start = w
                        .events
                        .iter()
                        .find(|e| e.id == aid)
                        .unwrap()
                        .start
                        .clone();
                    let delta = *rng.choice(&[15, 30, 45]);
                    let want = add_minutes(&start, delta).unwrap();
                    let mut eng = Engine {
                        workflow: wf,
                        world: &mut w,
                        decide_fn: Box::new(|c, _| Ok(c[0].clone())),
                        generate_fn: Box::new(|_| Ok(s(""))),
                        task_text: None,
                        model_calls: 0,
                    };
                    let out = eng.run(&args(&[
                        ("event_id", s(&aid)),
                        ("day", s("2026-12-01")),
                        ("start", s(&start)),
                        ("delta_min", n(delta)),
                    ]));
                    let got = eng
                        .world
                        .events
                        .iter()
                        .find(|e| e.id == aid)
                        .unwrap()
                        .start
                        .clone();
                    if !(out.ok && got == want) {
                        fails += 1;
                    }
                }
                "reschedule" => {
                    let eid = rng.choice(&["ev001", "ev002", "ev004"]).to_string();
                    let after = rng.choice(&["08:00", "09:00", "13:00"]).to_string();
                    let dur = *rng.choice(&[30, 45, 60]);
                    let prefer = rng.choice(&["10:00", "11:30", "17:00"]).to_string();
                    let mut eng = Engine {
                        workflow: wf,
                        world: &mut w,
                        decide_fn: Box::new(|cands, _| {
                            Ok(cands[cands.len() / 2].clone())
                        }),
                        generate_fn: Box::new(|_| Ok(s(""))),
                        task_text: None,
                        model_calls: 0,
                    };
                    let out = eng.run(&args(&[
                        ("event_id", s(&eid)),
                        ("day", s("2026-12-01")),
                        ("after", s(&after)),
                        ("duration_min", n(dur)),
                        ("prefer", s(&prefer)),
                    ]));
                    let mut ok = out.ok && out.model_calls == 1;
                    if ok {
                        let ev = eng
                            .world
                            .events
                            .iter()
                            .find(|e| e.id == eid)
                            .unwrap()
                            .clone();
                        let s0 = time_to_min(&ev.start).unwrap();
                        ok = eng.world.events.iter().all(|e| {
                            e.id == eid
                                || time_to_min(&e.end()).unwrap() <= s0
                                || time_to_min(&e.start).unwrap() >= s0 + dur
                        });
                    }
                    if !ok {
                        fails += 1;
                    }
                }
                _ => {
                    let eid = rng.choice(&["ev001", "ev002"]).to_string();
                    let recipient = rng.choice(&["Ana", "Bo"]).to_string();
                    let delay = *rng.choice(&[10, 15, 20]);
                    let mut eng = Engine {
                        workflow: wf,
                        world: &mut w,
                        decide_fn: Box::new(|c, _| Ok(c[0].clone())),
                        generate_fn: Box::new(|_| Ok(s("late msg"))),
                        task_text: None,
                        model_calls: 0,
                    };
                    let out = eng.run(&args(&[
                        ("event_id", s(&eid)),
                        ("day", s("2026-12-01")),
                        ("recipient", s(&recipient)),
                        ("delay_min", n(delay)),
                    ]));
                    if !(out.ok
                        && eng.world.messages.len() == 1
                        && eng.world.messages[0].0 == recipient)
                    {
                        fails += 1;
                    }
                }
            }
        }
    }
    r.check(
        "E6 property sweep 600 random instances",
        fails == 0,
        &format!("{} failures", fails),
    );

    // E7: soak — 1_000 runs (Python scale) then 10_000 (beyond it)
    let t0 = Instant::now();
    for _ in 0..1000 {
        let mut w = base_world();
        let mut eng = Engine {
            workflow: &wfs["move-alarm"],
            world: &mut w,
            decide_fn: Box::new(|c, _| Ok(c[0].clone())),
            generate_fn: Box::new(|_| Ok(s(""))),
            task_text: None,
            model_calls: 0,
        };
        eng.run(&args(&[
            ("event_id", s("alarm1")),
            ("day", s("2026-12-01")),
            ("start", s("07:00")),
            ("delta_min", n(30)),
        ]));
    }
    let dt = t0.elapsed().as_secs_f64();
    r.check("E7 soak 1000 runs < 10s", dt < 10.0, &format!("{:.2}s", dt));
    let soak_1000_s = dt;
    let t0 = Instant::now();
    for _ in 0..10_000 {
        let mut w = base_world();
        let mut eng = Engine {
            workflow: &wfs["move-alarm"],
            world: &mut w,
            decide_fn: Box::new(|c, _| Ok(c[0].clone())),
            generate_fn: Box::new(|_| Ok(s(""))),
            task_text: None,
            model_calls: 0,
        };
        eng.run(&args(&[
            ("event_id", s("alarm1")),
            ("day", s("2026-12-01")),
            ("start", s("07:00")),
            ("delta_min", n(30)),
        ]));
    }
    let dt = t0.elapsed().as_secs_f64();
    r.check("E7b soak 10000 runs < 30s", dt < 30.0, &format!("{:.2}s", dt));
    let soak_10000_s = dt;

    // Thread identity: 8 threads, same engine run, identical outcomes
    let handles: Vec<_> = (0..8)
        .map(|_| {
            let wf = wfs["reschedule"].clone();
            std::thread::spawn(move || {
                let mut w = base_world();
                let mut eng = Engine {
                    workflow: &wf,
                    world: &mut w,
                    decide_fn: Box::new(|cands, _| {
                        let best = cands
                            .iter()
                            .min_by_key(|v| {
                                (time_to_min(v.as_str().unwrap()).unwrap() - 660)
                                    .abs()
                            })
                            .unwrap()
                            .clone();
                        Ok(best)
                    }),
                    generate_fn: Box::new(|_| Ok(s(""))),
                    task_text: None,
                    model_calls: 0,
                };
                let out = eng.run(&args(&[
                    ("event_id", s("ev004")),
                    ("day", s("2026-12-01")),
                    ("after", s("13:00")),
                    ("duration_min", n(45)),
                    ("prefer", s("11:00")),
                ]));
                let starts: Vec<String> = eng
                    .world
                    .events
                    .iter()
                    .map(|e| format!("{}={}", e.id, e.start))
                    .collect();
                (out.ok, out.model_calls, starts)
            })
        })
        .collect();
    let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    let first = &results[0];
    r.check(
        "thread-identity 8 threads agree",
        results.iter().all(|x| x == first),
        "",
    );

    let ok = r.finish();
    // results.json (hand-built; same shape as the Python results)
    let json = format!(
        "{{\"checks_passed\": {}, \"checks_total\": {}, \"soak_1000_s\": {:.3}, \"soak_10000_s\": {:.3}, \"verdict\": \"{}\"}}",
        r.checks.iter().filter(|(_, ok, _)| *ok).count(),
        r.checks.len(),
        soak_1000_s,
        soak_10000_s,
        if ok { "VERIFIED" } else { "FAILED" }
    );
    let path = format!("{}/results.json", env!("CARGO_MANIFEST_DIR"));
    fs::write(&path, &json).unwrap();
    println!("wrote {}", path);
    ok
}

// ---------------------------------------------------------------------------
// parity
// ---------------------------------------------------------------------------

/// Parse one parity case line. Format (tab-separated):
/// family \t params(k=v;k=v) \t events(id,title,day,start,dur,parts+...;...)
/// \t contacts(name=phone;...) \t decide_mode \t gen_text
fn parse_case(line: &str) -> (String, HashMap<String, Value>, World, String, String) {
    let f: Vec<&str> = line.split('\t').collect();
    assert_eq!(f.len(), 6, "bad case line: {}", line);
    let family = f[0].to_string();
    let mut params = HashMap::new();
    for kv in f[1].split(';') {
        let mut it = kv.splitn(2, '=');
        let k = it.next().unwrap();
        let v = it.next().unwrap();
        if let Ok(i) = v.parse::<i64>() {
            // ints are bare; but times like "07:00" don't parse as int
            params.insert(k.to_string(), Value::Int(i));
        } else {
            params.insert(k.to_string(), Value::Str(v.to_string()));
        }
    }
    let mut events = Vec::new();
    if !f[2].is_empty() {
        for ev in f[2].split(';') {
            let parts: Vec<&str> = ev.split(',').collect();
            assert_eq!(parts.len(), 6, "bad event: {}", ev);
            events.push(Event {
                id: parts[0].to_string(),
                title: parts[1].to_string(),
                day: parts[2].to_string(),
                start: parts[3].to_string(),
                duration_min: parts[4].parse().unwrap(),
                participants: if parts[5].is_empty() {
                    vec![]
                } else {
                    parts[5].split('+').map(|s| s.to_string()).collect()
                },
                kind: if parts[1].contains("alarm") {
                    "alarm".into()
                } else {
                    "meeting".into()
                },
            });
        }
    }
    let mut contacts = HashMap::new();
    if !f[3].is_empty() {
        for kv in f[3].split(';') {
            let mut it = kv.splitn(2, '=');
            contacts.insert(
                it.next().unwrap().to_string(),
                it.next().unwrap().to_string(),
            );
        }
    }
    (family, params, World::new(events, contacts), f[4].to_string(), f[5].to_string())
}

/// Canonical signature for one parity case.
fn parity_signature(line: &str) -> String {
    let (family, params, mut world, decide_mode, gen_text) = parse_case(line);
    let wfs = compile_all();
    let wf = &wfs[&family];
    let decide_fn = move |cands: &[Value], _ctx: &HashMap<String, Value>| -> Result<Value, String> {
        let pick = match decide_mode.as_str() {
            "first" => cands[0].clone(),
            "last" => cands[cands.len() - 1].clone(),
            "middle" => cands[cands.len() / 2].clone(),
            other => {
                let prefer = other.strip_prefix("nearest:").unwrap_or("12:00");
                let pt = time_to_min(prefer).unwrap();
                cands
                    .iter()
                    .min_by_key(|v| (time_to_min(v.as_str().unwrap()).unwrap() - pt).abs())
                    .unwrap()
                    .clone()
            }
        };
        Ok(pick)
    };
    let gen = gen_text.clone();
    let mut eng = Engine {
        workflow: wf,
        world: &mut world,
        decide_fn: Box::new(decide_fn),
        generate_fn: Box::new(move |_| Ok(Value::Str(gen.clone()))),
        task_text: None,
        model_calls: 0,
    };
    let out = eng.run(&params);
    let mut starts: Vec<String> = eng
        .world
        .events
        .iter()
        .map(|e| format!("{}={}", e.id, e.start))
        .collect();
    starts.sort();
    let msgs: Vec<String> = eng
        .world
        .messages
        .iter()
        .map(|(to, t)| format!("{}:{}", to, t))
        .collect();
    format!(
        "{}|{}|{}|{}|{}|{}",
        family,
        wf.canon(),
        out.ok,
        out.model_calls,
        starts.join(","),
        msgs.join(";")
    )
}

fn parity(path: &str) {
    let text = fs::read_to_string(path).unwrap();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        println!("{}", parity_signature(line));
    }
}

fn main() {
    let argv: Vec<String> = env::args().collect();
    match argv.get(1).map(|s| s.as_str()) {
        Some("verify") => {
            std::process::exit(if verify() { 0 } else { 1 });
        }
        Some("parity") => {
            parity(argv.get(2).expect("parity needs a case file"));
        }
        _ => {
            eprintln!("usage: tracecompile <verify|parity <case-file>>");
            std::process::exit(2);
        }
    }
}
