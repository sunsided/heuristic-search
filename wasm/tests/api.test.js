// What the golden cases cannot show: graphs from functions, errors, and the borders of every
// argument that the Rust crate asserts on.
import assert from "node:assert/strict";
import { test } from "node:test";
import * as hs from "@sunsided/heuristic-search";

const grid = { type: "grid", rows: ["....", ".@@.", "...."] };
const across = { graph: grid, start: 0, goal: 11 };
const line = { type: "edges", vertexCount: 3, edges: [[0, 1, 1], [1, 2, 1]], directed: false };
const along = { graph: line, start: 0, goal: 2 };

/** The whole numbers from 0, each with an edge to the next. */
const numbers = {
  type: "implicit",
  successors: (n) => [{ state: n + 1, cost: 1, action: "up" }],
  predecessors: (n) => (n > 0 ? [{ state: n - 1, cost: 1, action: "up" }] : []),
};

const table = () => new hs.LearnedHeuristic({ graph: grid, goal: 11 });

test("the example of the README", () => {
  const { status, solution } = hs.aStar(across);
  assert.equal(status, "found");
  assert.deepEqual(solution.states, [0, 1, 2, 3, 7, 11]);
  assert.equal(solution.cost, 5);
});

test("states can be any JSON", () => {
  const pour = ([a, b]) => [
    { state: [3, b], cost: 1, action: "fill a" },
    { state: [a, 5], cost: 1, action: "fill b" },
    { state: [0, b], cost: 1, action: "empty a" },
    { state: [a, 0], cost: 1, action: "empty b" },
    { state: [a - Math.min(a, 5 - b), b + Math.min(a, 5 - b)], cost: 1, action: "a to b" },
    { state: [a + Math.min(b, 3 - a), b - Math.min(b, 3 - a)], cost: 1, action: "b to a" },
  ];
  const graph = { type: "implicit", successors: pour };
  const { solution } = hs.aStar({ graph, start: [0, 0], isGoal: ([, b]) => b === 4 });
  assert.equal(solution.cost, 6);
  assert.equal(solution.actions[0], "fill b");
  assert.deepEqual(solution.states.at(-1), [3, 4]);

  const keyed = { type: "implicit", successors: ({ x }) => [{ state: { x: x + 1 }, cost: 0.5 }] };
  const path = hs.dijkstra({ graph: keyed, start: { x: 0 }, goal: { x: 2 } }).solution;
  assert.deepEqual(path, { states: [{ x: 0 }, { x: 1 }, { x: 2 }], actions: [null, null], cost: 1 });
});

test("an error in a function of the caller arrives unchanged", () => {
  const mine = new RangeError("mine");
  const fail = () => {
    throw mine;
  };
  const is = (error) => error === mine;
  assert.throws(() => hs.aStar({ ...along, heuristic: fail }), is);
  assert.throws(() => hs.aStar({ graph: line, start: 0, isGoal: fail }), is);
  assert.throws(() => hs.bfs({ graph: { type: "implicit", successors: fail }, start: 0, goal: 1 }), is);
  assert.throws(() => hs.araStar(along, { weights: [1], onSolution: fail }), is);
  assert.throws(() => new hs.LpaStar({ ...along, distance: fail }), is);
  assert.throws(() => new hs.Hierarchy({ graph: line, regions: fail }), is);

  // An object whose search was cut off has no valid state to go on from.
  const learned = table();
  assert.throws(() => hs.lrtaStar({ graph: grid, start: 0, isGoal: fail }, learned), is);
  assert.throws(() => hs.lrtaStar(across, learned), is);
  assert.throws(() => learned.get(0), is);
});

test("limits", () => {
  const endless = { graph: numbers, start: 0, isGoal: () => false };
  const start = performance.now();
  const { status, solution } = hs.aStar(endless, { timeoutMs: 50 });
  const elapsed = performance.now() - start;
  assert.equal(status, "limitReached");
  assert.equal(solution, undefined);
  assert.ok(elapsed >= 45 && elapsed < 1000, `${elapsed} ms`);

  assert.equal(hs.dijkstra(endless, { maxExpansions: 7 }).stats.expanded, 7);
  assert.equal(hs.aStar(across, { maxExpansions: 0 }).status, "limitReached");
});

test("every kind of heuristic", () => {
  const landmarks = new hs.Landmarks({ graph: grid, start: 0, count: 2 });
  const toGoal = landmarks.heuristicTo(11);
  assert.equal(toGoal.estimate(0), 5);
  const learned = table();
  hs.lrtaStar(across, learned);
  for (const heuristic of [() => 0, toGoal, learned]) {
    // Twice: a search must not use up the object.
    for (const _ of [1, 2]) {
      assert.equal(hs.aStar({ ...across, heuristic }).solution.cost, 5);
    }
  }
  const backwardHeuristic = landmarks.heuristicFrom(0);
  assert.equal(hs.nbs({ ...across, heuristic: toGoal, backwardHeuristic }).solution.cost, 5);
  assert.equal(hs.aStar({ ...along, heuristic: () => Infinity }).status, "unsolvable");

  const islands = { type: "edges", vertexCount: 2, edges: [], directed: true };
  const apart = new hs.Landmarks({ graph: islands, start: 0, count: 2 });
  assert.equal(apart.lowerBound(0, 1), Infinity);
});

test("the table of a real-time search", () => {
  const learned = table();
  assert.equal(learned.size, 0);
  assert.equal(learned.learned(0), undefined);
  assert.equal(learned.get(10), 1);
  assert.equal(learned.set(10, 2), true);
  assert.equal(learned.set(10, 2), false);
  learned.set(9, Infinity);
  const copy = learned.copy();
  learned.free();
  assert.deepEqual(copy.entries(), [[9, Infinity], [10, 2]]);
  copy.clear();
  assert.equal(copy.size, 0);

  while (hs.lrtaStar(across, copy).trial.updates > 0);
  assert.equal(copy.get(0), 5);

  const peek = { graph: grid, start: 0, isGoal: () => copy.get(0) < 0 };
  assert.throws(() => hs.lrtaStar(peek, copy), /a search is using this LearnedHeuristic/);
});

test("the two sides of a search can have states of their own", () => {
  const graph = {
    ...numbers,
    predecessors: ({ atLeast }) => [{ state: { atLeast: atLeast - 1 }, cost: 1, action: "up" }],
  };
  const problem = { graph, start: 0, goal: { atLeast: 4 }, meets: (n, { atLeast }) => n >= atLeast };
  for (const search of ["bidirectionalBfs", "bidirectionalDijkstra", "nbs", "dibbs", "baeStar", "mm"]) {
    const { solution } = hs[search](problem);
    assert.deepEqual(solution.states, [0, 1, 2, 3, 4], search);
    assert.deepEqual(solution.actions, ["up", "up", "up", "up"], search);
  }

  const wrong = { ...graph, predecessors: () => [{ state: { atLeast: 0 }, cost: 1, action: "fly" }] };
  assert.throws(() => hs.nbs({ ...problem, graph: wrong }), /"fly" .* cannot be applied/);
});

test("better and better solutions", () => {
  const seen = [];
  const onSolution = ({ cost }, bound) => seen.push([cost, bound]);
  const { solution, complete } = hs.araStar(across, { weights: [5, 1], onSolution });
  assert.equal(complete, true);
  assert.equal(seen.at(-1)[0], solution.cost);
  assert.ok(seen.at(-1)[1] <= solution.cost);
});

test("graphs from functions can be prepared for queries", () => {
  const ring = {
    type: "implicit",
    successors: (n) => [{ state: (n + 1) % 6, cost: 1 }],
    predecessors: (n) => [{ state: (n + 5) % 6, cost: 1 }],
  };
  const settings = { graph: ring, states: [0] };
  const contraction = new hs.ContractionHierarchy(settings);
  assert.equal(contraction.size, 6);
  assert.equal(contraction.query({ start: 4, goal: 1 }).solution.cost, 3);
  const hierarchy = new hs.Hierarchy({ ...settings, regions: (n) => n >> 1 });
  assert.deepEqual(hierarchy.query({ start: 4, goal: 1 }).solution.states, [4, 5, 0, 1]);
  assert.equal(new hs.FlowField({ graph: ring, goal: 0 }).cost(1), 5);
  assert.throws(() => new hs.Hierarchy({ graph: ring, regions: () => 0 }), /needs states/);
});

test("changes of the graph", () => {
  const planner = new hs.DStarLite({ graph: grid, start: 0, goal: 11 });
  assert.equal(planner.compute().solution.cost, 5);
  planner.setFree(3, false);
  assert.deepEqual(planner.compute().solution.states, [0, 4, 8, 9, 10, 11]);
  planner.setFree(8, false);
  assert.equal(planner.compute().status, "unsolvable");
  planner.setFree(3, true);
  planner.moveStart(2);
  assert.equal(planner.compute().solution.cost, 3);

  const lpa = new hs.LpaStar(along);
  lpa.setCost(0, 2, 1.5);
  assert.equal(lpa.compute().solution.cost, 1.5);
  lpa.setCost(0, 2, Infinity);
  assert.equal(lpa.compute().solution.cost, 2);
  // The planner has its own copy.
  assert.deepEqual(line.edges, [[0, 1, 1], [1, 2, 1]]);

  const field = new hs.FieldDStar({ rows: ["..", ".."], start: [0, 0], goal: [2, 2] });
  assert.ok(Math.abs(field.compute().solution.cost - 2 * Math.SQRT2) < 1e-9);
  field.setCost([0, 0], 3);
  assert.equal(field.cost([0, 0]), 3);
  assert.equal(field.cost([2, 0]), Infinity);
  assert.ok(field.compute().solution.cost > 2 * Math.SQRT2);
});

test("long paths do not overflow the stack", () => {
  const far = (n) => ({ graph: numbers, start: 0, goal: n, heuristic: (m) => Math.max(n - m, 0) });
  assert.equal(hs.dfs(far(50_000)).solution.cost, 50_000);
  assert.equal(hs.idaStar(far(3000)).solution.cost, 3000);
  assert.equal(hs.rbfs(far(3000)).solution.cost, 3000);
});

/** Calls at the border of what is allowed. */
const allowed = {
  weightedAStar: () => hs.weightedAStar(across, { weight: 0 }),
  dps: () => hs.dps(across, { weight: 1 }),
  focalSearch: () => hs.focalSearch(across, { weight: 1, focal: () => 0 }),
  ees: () => hs.ees(across, { weight: 1, costToGo: () => 0, distanceToGo: () => 0 }),
  mhaStar: () => hs.mhaStar(across, { heuristics: [], heuristicWeight: 1, anchorWeight: 1 }),
  araStar: () => hs.araStar(across, { weights: [] }),
  beamSearch: () => hs.beamSearch(across, { width: 1 }),
  beamStackSearch: () => hs.beamStackSearch(across, { width: 1 }),
  depthLimitedDfs: () => hs.depthLimitedDfs(across, { depth: 0 }),
  idaStarTt: () => hs.idaStarTt(across, { capacity: 0 }),
  "the largest table": () => hs.idaStarTt(across, { capacity: 2 ** 24 }),
  smaStar: () => hs.smaStar(across, { memory: 0 }),
  lssLrtaStar: () => hs.lssLrtaStar(across, table(), { lookahead: 1 }),
  lhbBwaStar: () => hs.lhbBwaStar(across, table(), { lookahead: 1, weight: 1, batch: 1 }),
  lhbUpdate: () => hs.lhbUpdate(across, table(), { expansions: 0 }),
  step: () => new hs.RealTimeDStar(across, { localShare: 0 }).step(1),
  localShare: () => new hs.RealTimeDStar(across, { localShare: 1 }).step(1),
  clusterSize: () => new hs.Hierarchy({ graph: grid, clusterSize: 1 }).query({ start: 0, goal: 11 }),
  count: () => new hs.Landmarks({ graph: grid, start: 5, count: 0 }).landmarks,
  "a blocked start": () => hs.jps({ graph: grid, start: 5, goal: 11 }),
  "a blocked goal": () => hs.thetaStar({ graph: grid, start: 0, goal: 5 }),
  "no starts": () => new hs.LpaStar({ graph: line, starts: [], goal: 2 }).compute(),
  "no goals": () => hs.nbs({ graph: line, start: 0, goals: [] }),
  "the highest cost": () => hs.aStar({ graph: { ...line, edges: [[0, 1, 1e300]] }, start: 0, goal: 1 }),
};

for (const [name, call] of Object.entries(allowed)) {
  test(`allowed: ${name}`, () => {
    assert.notEqual(call(), undefined);
  });
}

/** Calls just beyond the border, and what the error says. */
const wrong = [
  [() => hs.weightedAStar(across, { weight: -0.1 }), /weight must be a number from 0/],
  [() => hs.dps(across, { weight: 0.9 }), /weight must be a number from 1/],
  [() => hs.ees(across, { weight: 0.9, costToGo: () => 0, distanceToGo: () => 0 }), /weight must be/],
  [() => hs.focalSearch(across, { weight: 1, focal: () => NaN }), /expected a number, got NaN/],
  [() => hs.mhaStar(across, { heuristics: [], heuristicWeight: 0, anchorWeight: 1 }), /heuristicWeight/],
  [() => hs.araStar(across, { weights: [0.5] }), /weights must be/],
  [() => hs.beamSearch(across, { width: 0 }), /width must be a whole number from 1/],
  [() => hs.beamStackSearch(across, { width: 0 }), /width must be a whole number from 1/],
  [() => hs.idaStarTt(across, { capacity: 2 ** 24 + 1 }), /capacity must be at most 16777216/],
  [() => hs.lssLrtaStar(across, table(), { lookahead: 0 }), /lookahead must be a whole number from 1/],
  [() => hs.lhbBwaStar(across, table(), { lookahead: 1, weight: 1, batch: 0 }), /batch must be/],
  [() => hs.lhbBwaStar(across, table(), { lookahead: 1, weight: 0.9, batch: 1 }), /weight must be/],
  [() => hs.lrtaStar({ graph: grid, starts: [0, 1], goal: 2 }, table()), /exactly one start/],
  [() => new hs.RealTimeDStar(across).step(0), /expansions must be a whole number from 1/],
  [() => new hs.RealTimeDStar(across, { localShare: 1.1 }), /localShare must be a number from 0 to 1/],
  [() => new hs.AdStar(across, { weight: 0.9 }), /weight must be a number from 1/],
  [() => new hs.AdStar(across, { weight: 1 }).setWeight(0), /weight must be a number from 1/],
  [() => new hs.Hierarchy({ graph: grid, clusterSize: 0 }), /clusterSize must be a whole number from 1/],
  [() => new hs.Hierarchy({ graph: grid }), /either clusterSize or regions/],
  [() => new hs.LpaStar({ graph: { ...line, edges: [[0, 1, 0]] }, start: 0, goal: 1 }), /costs above 0/],
  [() => new hs.LpaStar({ graph: numbers, start: 0, goal: 1 }), /type grid or edges/],
  [() => new hs.LpaStar(along).setCost(0, 1, 0), /a number above 0/],
  [() => new hs.LpaStar(along).setFree(0, true), /only a grid has free cells/],
  [() => new hs.LpaStar(across).setCost(0, 1, 1), /only a graph of type edges has costs/],
  [() => new hs.DStarLite({ graph: line, starts: [0, 1], goal: 2 }).moveStart(1), /several starts/],
  [() => new hs.FieldDStar({ rows: [".."], start: [0, 0], goal: [3, 1] }), /not a corner/],
  [() => new hs.FieldDStar({ rows: [".."], start: [0, 0], goal: [2, 1], minCost: 2 }), /minCost/],
  [() => new hs.FieldDStar({ rows: [".."], start: [0, 0], goal: [2, 1] }).setCost([0, 0], 0.5), /minCost/],
  [() => new hs.ContractionHierarchy({ graph: line }).query({ start: 0, goal: 9 }), /not in the hierarchy/],
  [() => new hs.AStarSearch(across, { weight: 2 }), /only the algorithm weightedAStar has a weight/],
  [() => new hs.FlowField({ graph: { ...numbers, predecessors: undefined }, goal: 1 }), /predecessors/],
  [() => hs.jps(along), /needs a grid/],
  [() => new hs.JpsRoutes(along), /needs a grid/],
  [() => hs.jps({ graph: grid, start: 0, goals: [1, 2] }), /exactly one goal/],
  [() => hs.nbs({ graph: line, start: 0, isGoal: () => true }), /goal/],
  [() => hs.aStar({ graph: grid, start: 12, goal: 0 }), /12 is not a vertex/],
  [() => hs.aStar({ graph: { type: "grid", rows: [] }, start: 0, goal: 0 }), /at least one cell/],
  [() => hs.aStar({ graph: { type: "grid", rows: ["..", "."] }, start: 0, goal: 0 }), /row 1 must have 2/],
  [() => hs.aStar({ graph: { type: "grid", rows: ["#"] }, start: 0, goal: 0 }), /unknown cell '#'/],
  [() => hs.aStar({ graph: { ...line, edges: [[0, 3, 1]] }, start: 0, goal: 1 }), /outside 0..3/],
  [() => hs.aStar({ graph: { ...line, edges: [[0, 1, -1]] }, start: 0, goal: 1 }), /cost from 0/],
  [() => hs.aStar({ graph: { ...line, edges: [[0, 1, 1e301]] }, start: 0, goal: 1 }), /to 1e300/],
  [() => hs.aStar({ graph: line, start: 0, goal: 1, starts: [1] }), /either start or starts/],
  [() => hs.aStar({ graph: line, start: 0 }), /missing field `goal`/],
  [() => hs.aStar({ ...along, heuristics: () => 0 }), /unknown field `heuristics`/],
  [() => hs.aStar(along, { timeoutMS: 1 }), /unknown field `timeoutMS`/],
  [() => hs.aStar(along, { timeoutMs: -1 }), /timeoutMs/],
  [() => hs.aStar({ ...along, heuristic: () => undefined }), /got undefined/],
  [() => hs.aStar(null), /got null/],
];

for (const [index, [call, message]] of wrong.entries()) {
  test(`wrong ${index}: ${message.source}`, () => {
    assert.throws(call, (error) => {
      assert.ok(error instanceof Error && !(error instanceof WebAssembly.RuntimeError));
      assert.match(error.message, message);
      assert.doesNotMatch(error.message, /bug in/);

      return true;
    });
  });
}
