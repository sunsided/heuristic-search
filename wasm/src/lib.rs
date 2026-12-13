//! WebAssembly bindings of [`heuristic_search`], published as the npm package
//! `@sunsided/heuristic-search`.
//!
//! Every search runs on one graph type, [`graph::AnyGraph`], with one state, action and cost
//! type ([`state`]), so it is compiled once. The graph is data (a grid or a list of edges) or
//! calls JavaScript functions for the edges of a state.
//!
//! [`fields`] and [`problem`] check what JavaScript passes, [`output`] builds what it gets.
//! The TypeScript declarations are written by hand in `index.d.ts`.
//!
//! A panic would leave the module in an undefined state, so every precondition of
//! [`heuristic_search`] is checked first and reported as a JavaScript `Error`. For the same
//! reason an error of a JavaScript function waits in [`callback::Failure`] until the search
//! has ended.

pub mod bidirectional;
pub mod bounded;
pub mod bridge;
pub mod callback;
pub mod contraction;
pub mod dynamic;
pub mod fields;
pub mod flow;
pub mod graph;
pub mod grid;
pub mod heuristic;
pub mod hierarchy;
pub mod landmarks;
pub mod learned;
pub mod output;
pub mod problem;
pub mod real_time;
pub mod resumable;
pub mod search;
pub mod state;
