// Checked by `tsc`, never run: the declarations accept the intended use and nothing else.
import {
  aStar,
  AdStar,
  araStar,
  beamStackSearch,
  FlowField,
  focalSearch,
  Hierarchy,
  jps,
  JpsRoutes,
  Landmarks,
  lazySp,
  LearnedHeuristic,
  lhbUpdate,
  lrtaStar,
  LpaStar,
  nbs,
  weightedAStar,
  type GridGraph,
  type ImplicitGraph,
  type Problem,
  type Trial,
} from "@sunsided/heuristic-search";

const grid: GridGraph = { type: "grid", rows: ["..."] };
const problem: Problem<GridGraph> = { graph: grid, start: 0, goal: 2 };

const result = aStar(problem, { maxExpansions: 100, timeoutMs: 5 });
const maybe: number[] | undefined = result.solution?.states;
if (result.status === "found") {
  const step: [number, number] | undefined = result.solution.actions[0];
  void step;
}

interface Jugs {
  small: number;
  large: number;
}
type Pour = "fill" | "empty";
const jugs: ImplicitGraph<Jugs, Pour> = {
  type: "implicit",
  successors: ({ small }) => [{ state: { small, large: 5 }, cost: 1, action: "fill" }],
};
const pours: Pour[] | undefined = aStar({
  graph: jugs,
  start: { small: 0, large: 0 },
  isGoal: (state) => state.large === 4,
  heuristic: (state) => state.large,
}).solution?.actions;

// The states and actions of an inline graph are inferred.
const inline = aStar({
  graph: { type: "implicit", successors: (n: number) => [{ state: n + 1, cost: 1, action: "up" }] },
  start: 0,
  isGoal: (n) => n === 3,
});
const ups: string[] | undefined = inline.solution?.actions;

// The backward side of this search has nodes of its own.
const regression: ImplicitGraph<number, string, { atLeast: number }> = {
  type: "implicit",
  successors: (n) => [{ state: n + 1, cost: 1, action: "up" }],
  predecessors: ({ atLeast }) => [{ state: { atLeast: atLeast - 1 }, cost: 1, action: "up" }],
};
nbs({ graph: regression, start: 0, goal: { atLeast: 3 }, meets: (n, { atLeast }) => n >= atLeast });

const landmarks = new Landmarks({ graph: grid, start: 0, count: 2 });
aStar({ ...problem, heuristic: landmarks.heuristicTo(2) });

const table = new LearnedHeuristic<number>({ graph: grid, goal: 2 });
const trial: Trial<unknown> = lrtaStar({ graph: grid, start: 0, goal: 2 }, table);
const changed: number = lhbUpdate({ graph: grid, start: 0, goal: 2 }, table, { expansions: 3 });
const values: [number, number][] = table.entries();

const direction: [number, number] | undefined = new FlowField({ graph: grid, goal: 2 }).next(0)
  ?.action;
new Hierarchy({ graph: grid, clusterSize: 2 }).query({ start: 0, goal: 2 });
new Hierarchy({ graph: jugs, regions: ({ small }) => small, states: [{ small: 0, large: 0 }] });
focalSearch(problem, { weight: 1.5, focal: (_state, parent) => (parent ? parent.key + 1 : 0) });
lazySp(problem, { evaluate: (from, [dx], to) => from + dx + to, selector: "bisection" });
araStar(problem, { weights: [3, 1], onSolution: ({ cost }, bound) => void (cost - bound) });
beamStackSearch(problem, { width: 5, onSolution: ({ cost }) => void cost });
const route: number[] | undefined = new JpsRoutes({ graph: grid, start: 0, goal: 2 }).nextRoute()
  .solution?.states;
void [route, maybe, pours, ups, trial, changed, values, direction];

// @ts-expect-error: the weight is required.
weightedAStar(problem, {});
// @ts-expect-error: a typo in an option.
aStar(problem, { timeoutMS: 100 });
// @ts-expect-error: a problem needs a goal.
aStar({ graph: grid, start: 0 });
// @ts-expect-error: one start or several, not both.
aStar({ graph: grid, start: 0, starts: [1], goal: 2 });
// @ts-expect-error: only a grid has jump points.
jps({ graph: { type: "edges", vertexCount: 3, edges: [], directed: true }, start: 0, goal: 2 });
// @ts-expect-error: routes around obstacles need a grid.
new JpsRoutes({ graph: { type: "edges", vertexCount: 3, edges: [], directed: true }, start: 0, goal: 2 });
// @ts-expect-error: a planner cannot change the edges of an implicit graph.
new LpaStar({ graph: jugs, start: 0, goal: 2 });
// @ts-expect-error: the weight is required.
new AdStar({ graph: grid, start: 0, goal: 2 });
// @ts-expect-error: an implicit graph needs seeds.
new Hierarchy({ graph: jugs, regions: () => 0 });
// @ts-expect-error: a path is only there after a check.
result.solution.states;
