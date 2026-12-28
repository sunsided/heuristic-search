// The package must offer everything the Rust crate does. These tests fail when the crate gets
// a public item, the module a function or the searches a result that is not covered.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import * as hs from "@sunsided/heuristic-search";

const read = (path) => readFileSync(new URL(path, import.meta.url), "utf8");

/**
 * The JavaScript export for each public Rust function. Those that end in `_multi` are the same
 * export with `starts`, and those in `_meet` the same with `meets`.
 */
const functions = {
  a_star: "aStar",
  ana_star: "anaStar",
  ara_star: "araStar",
  bae_star: "baeStar",
  beam_search: "beamSearch",
  beam_stack_search: "beamStackSearch",
  bfs: "bfs",
  bidirectional_bfs: "bidirectionalBfs",
  bidirectional_dijkstra: "bidirectionalDijkstra",
  depth_limited_dfs: "depthLimitedDfs",
  dfs: "dfs",
  dibbs: "dibbs",
  dijkstra: "dijkstra",
  dps: "dps",
  ees: "ees",
  focal_search: "focalSearch",
  fringe_search: "fringeSearch",
  gbfs: "gbfs",
  hierarchical_a_star: "Hierarchy",
  ida_star: "idaStar",
  ida_star_tt: "idaStarTt",
  iddfs: "iddfs",
  jps: "jps",
  lazy_sp: "lazySp",
  lazy_theta_star: "lazyThetaStar",
  lhb_bwa_star: "lhbBwaStar",
  lhb_gbfs: "lhbGbfs",
  lhb_lrta_star: "lhbLrtaStar",
  lhb_update: "lhbUpdate",
  lrta_star: "lrtaStar",
  lss_lrta_star: "lssLrtaStar",
  mha_star: "mhaStar",
  mm: "mm",
  nbs: "nbs",
  rbfs: "rbfs",
  rta_star: "rtaStar",
  rtaa_star: "rtaaStar",
  sma_star: "smaStar",
  theta_star: "thetaStar",
  weighted_a_star: "weightedAStar",
};

/** Public Rust items without a counterpart in JavaScript, and why. */
const missing = {
  hda_star: "WebAssembly has no threads here; aStar returns a path of the same cost",
  hierarchical_a_star_par: "WebAssembly has no threads here; Hierarchy returns the same path",
  solve_batch: "WebAssembly has no threads here; call a search in a loop",
  Workspace: "reuses memory between queries of one type, which the bindings cannot tell apart",
  a_star_in: "needs a Workspace",
  dijkstra_in: "needs a Workspace",
  gbfs_in: "needs a Workspace",
  weighted_a_star_in: "needs a Workspace",
  FocalList: "a data structure for searches in Rust",
  TieBreak: "only a FocalList takes it",
  CostExt: "arithmetic on costs in Rust",
  Decimal: "a cost type; costs are numbers in JavaScript",
  focal_fn: "JavaScript passes the function itself",
  heuristic_fn: "JavaScript passes the function itself",
  meet_fn: "JavaScript passes the function itself",
};

/** The TypeScript name for each public Rust type. */
const types = {
  AStarSearch: "AStarSearch",
  AdStar: "AdStar",
  AdStarMulti: "AdStar",
  AgentStep: "RealTimeDStar",
  AnyAngleResult: "PathResult",
  AnytimeGraphResult: "AnytimeResult",
  AnytimeResult: "AnytimeResult",
  BidirectionalGraph: "ImplicitGraph",
  Budget: "Limits",
  ContractionHierarchy: "ContractionHierarchy",
  Cost: "Edge",
  CostGrid: "FieldDStar",
  DStarLite: "DStarLite",
  DStarLiteMulti: "DStarLite",
  DynamicGraph: "ChangingGraph",
  DynamicResult: "PathResult",
  EdgeEvaluator: "lazySp",
  EdgeSelector: "lazySp",
  EesEstimates: "ees",
  EightConnected: "GridGraph",
  FieldDStar: "FieldDStar",
  FieldResult: "PathResult",
  FlowField: "FlowField",
  FocalFn: "focalSearch",
  FocalKey: "focalSearch",
  Goal: "Problem",
  GraphResult: "Result",
  GridCell: "GridGraph",
  GridClusters: "Hierarchy",
  GridStep: "GridStep",
  Heuristic: "Heuristic",
  HeuristicFn: "Heuristic",
  Hierarchy: "Hierarchy",
  JpsRoutes: "JpsRoutes",
  LandmarkHeuristic: "LandmarkHeuristic",
  LandmarkSelection: "Landmarks",
  Landmarks: "Landmarks",
  LearnedHeuristic: "LearnedHeuristic",
  Limits: "Limits",
  LineOfSight: "thetaStar",
  LpaStar: "LpaStar",
  LpaStarMulti: "LpaStar",
  MeetFn: "BidirectionalProblem",
  MeetRelation: "BidirectionalProblem",
  MeetResult: "Result",
  MhaWeights: "mhaStar",
  NonNegF64: "Edge",
  Octile: "GridGraph",
  OctileDistance: "Problem",
  Outcome: "Outcome",
  Predecessors: "ImplicitGraph",
  RealTimeDStar: "RealTimeDStar",
  Regions: "Hierarchy",
  RegressionGraph: "BidirectionalProblem",
  ReplayError: "BidirectionalProblem",
  SearchResult: "Outcome",
  Solution: "Solution",
  Stats: "Stats",
  Successors: "ImplicitGraph",
  TrialResult: "TrialResult",
  TrialStats: "Trial",
  UniformGrid: "GridGraph",
  Weight: "Weight",
  WitnessLimits: "ContractionHierarchy",
  Zero: "Problem",
};

/** The names that `src/lib.rs` of the crate exports, without the variants of a function. */
function rustItems() {
  const uses = [...read("../../src/lib.rs").matchAll(/^pub use [\w:]+::(?:\{([^}]*)\}|(\w+));/gm)];
  const names = uses
    .flatMap(([, list, single]) => (list ?? single).split(",").map((name) => name.trim()))
    .filter(Boolean);
  assert.ok(names.length > 150, "src/lib.rs was read");
  const base = (name) => name.replace(/_(multi|meet)(?=_in$|$)/, "");

  return names.filter((name) => base(name) === name || !names.includes(base(name)));
}

/** The names that `index.d.ts` declares. */
const declared = [
  ...read("../index.d.ts").matchAll(/^export (function|class|type|interface) (\w+)/gm),
].map(([, kind, name]) => ({ kind, name }));

test("every public Rust item has a counterpart", () => {
  const items = rustItems();
  const known = { ...functions, ...missing, ...types };
  assert.deepEqual(items.filter((item) => !(item in known)), []);
  assert.deepEqual(Object.keys(known).filter((item) => !items.includes(item)), []);
});

test("every counterpart exists", () => {
  for (const name of Object.values(functions)) {
    assert.equal(typeof hs[name], "function", name);
  }

  const names = declared.map(({ name }) => name);
  for (const name of Object.values(types)) {
    assert.ok(names.includes(name), name);
  }
});

test("the declarations match the exports", () => {
  const values = declared.filter(({ kind }) => kind === "function" || kind === "class");
  assert.deepEqual(values.map(({ name }) => name).sort(), Object.keys(hs).sort());
});

test("the methods of every class are declared", () => {
  const source = read("../index.d.ts");
  for (const { name } of declared.filter(({ kind }) => kind === "class")) {
    const start = source.indexOf(`export class ${name}`);
    const body = source.slice(start, source.indexOf("\n}\n", start));
    for (const method of Object.getOwnPropertyNames(hs[name].prototype)) {
      const internal = ["constructor", "__destroy_into_raw"].includes(method);
      assert.ok(internal || new RegExp(`^  (readonly )?${method}[(:]`, "m").test(body), `${name}.${method}`);
    }
  }
});

test("the package exports every function of the module", () => {
  const glue = read("../pkg/heuristic_search_wasm.js");
  const names = [...glue.matchAll(/^export (?:function|class) (\w+)/gm)].map(([, name]) => name);
  assert.deepEqual(
    names.filter((name) => !["initSync", "start"].includes(name) && !(name in hs)),
    [],
  );
});

test("every export has a golden case", () => {
  const cases = JSON.parse(read("../target/golden.json"));
  const names = cases.map(({ name, arguments: args }) => (name === "$trials" ? args[0] : name));
  // The real-time searches and the landmarks return these two.
  const others = ["LandmarkHeuristic", "LearnedHeuristic"];
  const exports = Object.keys(hs).filter((name) => !others.includes(name));
  assert.deepEqual(exports.filter((name) => !names.includes(name)), []);
});
