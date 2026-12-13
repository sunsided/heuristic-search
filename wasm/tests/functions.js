// The functions that `examples/golden` names, since JSON cannot hold them. Every one does the
// same as its Rust counterpart, operation by operation, so that the results are equal.
import * as hs from "@sunsided/heuristic-search";

/** Runs a real-time search several times with one table. */
export function trials(name, problem, options, count) {
  const { heuristic, ...rest } = problem;
  const table = new hs.LearnedHeuristic({ graph: rest.graph, goal: rest.goal, heuristic });
  const results = Array.from({ length: count }, () => hs[name](rest, table, options));
  const entries = table.entries();
  table.free();

  return { results, entries };
}

/** @type {Record<string, any>} */
export const functions = {
  toGoal: (v) => Math.min((v + 4) % 12, 12 - ((v + 4) % 12)),
  fromStart: (v) => Math.min(v, 12 - v),
  zero: () => 0,
  byId: (state) => state,
  negativeId: (state) => -state,
  evaluate: (from, _action, to) => ((from + to) % 5 === 0 ? Infinity : 2.5),
  sixth: (state) => Math.floor(state / 6),
  infinity: Infinity,
};
