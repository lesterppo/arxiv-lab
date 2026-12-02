//! Contract witnesses for documented exception propagation.
//!
//! Implements the core mechanism of arXiv:2612.02421 ("Green CI, Swallowed
//! Errors: LLM Agents Clear Warnings but Keep the Bug"):
//!
//! * a function's docstring states an exception must propagate;
//! * an agent "repairs" a flagged handler, often by narrowing it to exactly
//!   that exception and still swallowing it, so CI goes green while the bug
//!   stays;
//! * an executable contract witness — a test derived from the docstring that
//!   raises the exception and asserts it propagates — rejects those wrong
//!   repairs in CI (paper: swallow rate 12.6-54.8% -> 0.0-6.0% on witnessed
//!   units; plain CI accepted 85.8% of wrong repairs).
//!
//! This crate models functions, contracts, handlers and CI gates as data
//! (no real Python execution: the witness is executed against the handler
//! model, which is exactly the level at which the trap is defined), and
//! provides the detector, witness generator, gate simulator and trap corpus.

pub mod contract;
pub mod corpus;
pub mod gate;
pub mod handler;
pub mod witness;
