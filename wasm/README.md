# @sunsided/heuristic-search

Heuristic search for JavaScript: A\* and its relatives, on grids, on graphs and on problems
whose states are generated on the fly. All searches of the Rust crate
[`heuristic-search`](https://crates.io/crates/heuristic-search), compiled to WebAssembly, with
TypeScript declarations.

```js
import { aStar } from "@sunsided/heuristic-search";

const result = aStar({
  graph: {
    type: "grid",
    rows: [
      "....",
      ".@@.",
      "....",
    ],
  },
  // States count the cells row by row: y * width + x.
  start: 0,
  goal: 11,
});

if (result.status === "found") {
  console.log(result.solution.states); // [0, 1, 2, 3, 7, 11]
  console.log(result.solution.cost); // 5
}
```

## Installation

```sh
npm install @sunsided/heuristic-search
```

The same versions are on GitHub Packages. That registry needs a
[token](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-npm-registry)
with the scope `read:packages`, even for public packages, and this in `.npmrc`:

```ini
@sunsided:registry=https://npm.pkg.github.com
```

The package has the version of the crate it was built from.

It works in browsers, Web Workers and Node 20 or newer, and with bundlers such as Vite,
webpack and esbuild without any setup. The module is embedded in the JavaScript: about 530 kB
with gzip.

## Problems

A problem is a graph, one or several starts, the goals and a heuristic. Every search takes the
same one, so you can compare them by changing the call.

| Graph | States |
| --- | --- |
| `{ type: "grid", rows }` | The cells of an 8-connected grid. Diagonal steps cost √2 and do not cut corners |
| `{ type: "edges", vertexCount, edges, directed }` | The numbers below `vertexCount` |
| `{ type: "implicit", successors, predecessors }` | Any JSON value. The edges come from your functions, so the graph can be infinite |

```js
// Two jugs of 3 and 5 litres: measure 4.
const result = aStar({
  graph: {
    type: "implicit",
    successors: ([a, b]) => [
      { state: [3, b], cost: 1, action: "fill a" },
      { state: [a, 5], cost: 1, action: "fill b" },
      { state: [0, b], cost: 1, action: "empty a" },
      { state: [a, 0], cost: 1, action: "empty b" },
      { state: [a - Math.min(a, 5 - b), b + Math.min(a, 5 - b)], cost: 1, action: "a to b" },
      { state: [a + Math.min(b, 3 - a), b - Math.min(b, 3 - a)], cost: 1, action: "b to a" },
    ],
  },
  start: [0, 0],
  isGoal: ([, b]) => b === 4,
});
```

Two states are the same if `JSON.stringify` gives the same text. So build objects with their keys
always in the same order.

The goal is `goal`, `goals` or a function `isGoal`. The heuristic is a function, or one of the
objects `LandmarkHeuristic` and `LearnedHeuristic`. On a grid with explicit goals you can leave it
out: the default is the distance without obstacles. Elsewhere the default is 0.

Calls between WebAssembly and JavaScript take time. If your graph fits in memory, `grid` and
`edges` are much faster than `implicit`, and a `LandmarkHeuristic` is faster than a function.

## Searches

| Function | Algorithm | Result |
| --- | --- | --- |
| `aStar`, `dijkstra`, `fringeSearch` | A\*, Dijkstra, fringe search | cheapest path |
| `bfs`, `iddfs` | Breadth-first and iterative deepening depth-first search | fewest edges |
| `idaStar`, `idaStarTt`, `rbfs`, `smaStar` | IDA\*, recursive best-first search, SMA\* | cheapest path with little memory |
| `weightedAStar`, `focalSearch`, `ees`, `dps`, `mhaStar` | Bounded-suboptimal searches | at most a factor above the cheapest cost |
| `araStar`, `anaStar`, `beamStackSearch` | Anytime searches | a path fast, then better ones, in the end the cheapest |
| `gbfs`, `beamSearch`, `dfs`, `depthLimitedDfs` | Greedy, beam and depth-first search | some path |
| `bidirectionalBfs`, `bidirectionalDijkstra`, `nbs`, `dibbs`, `baeStar`, `mm` | Searches from both ends | fewest edges for BFS, else cheapest path |
| `lazySp` | LazySP: few evaluations of expensive edges | cheapest path |
| `jps` | Jump point search on a grid | cheapest path |
| `thetaStar`, `lazyThetaStar` | Theta\* on a grid | short path at any angle |
| `lrtaStar`, `rtaStar`, `lssLrtaStar`, `rtaaStar`, `lhbLrtaStar`, `lhbGbfs`, `lhbBwaStar` | Real-time searches | the way of an agent that plans a little before each move |

The cheapest path needs a heuristic that never estimates too much, and some searches need a
consistent one. The declarations say which.

Classes keep their state between calls:

| Class | Use |
| --- | --- |
| `AStarSearch` | Spread A\*, weighted A\*, GBFS or Dijkstra over several frames |
| `JpsRoutes` | Several different routes on a grid, cheapest first |
| `FlowField` | One search for any number of agents with the same goals |
| `LpaStar`, `DStarLite`, `AdStar`, `FieldDStar`, `RealTimeDStar` | Plan again while costs change or the agent moves |
| `ContractionHierarchy`, `Hierarchy` | Prepare a graph once for many queries |
| `Landmarks` | Make a good heuristic for any graph |
| `LearnedHeuristic` | The table in which the real-time searches learn |

Objects hold memory of the WebAssembly module. The garbage collector frees it at some time; call
`free()` to do it at once.

```js
import { DStarLite } from "@sunsided/heuristic-search";

const planner = new DStarLite({
  graph: { type: "grid", rows: ["....", ".@@.", "...."] },
  start: 0,
  goal: 11,
});
planner.compute().solution.states; // [0, 1, 2, 3, 7, 11]
planner.setFree(3, false);
planner.compute().solution.states; // [0, 4, 8, 9, 10, 11]
planner.free();
```

Not sure which one? Use `aStar`. If that takes too long, use `jps` on a grid with open areas or
rooms, and `weightedAStar` with a weight from 1.2 to 3 on anything else.

## Limits

A search blocks its thread until it returns, and some run forever on an infinite graph or
without a path. So:

- Pass `timeoutMs` or `maxExpansions`. With the same `maxExpansions` the result is always the
  same; with `timeoutMs` it depends on the machine.
- On a web page, run long searches in a Web Worker:

```js
// worker.js
import { aStar } from "@sunsided/heuristic-search";

onmessage = ({ data }) => postMessage(aStar(data, { timeoutMs: 500 }));
```

```js
// main.js
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
worker.onmessage = ({ data }) => console.log(data.status);
worker.postMessage(problem);
```

Functions cannot be sent to a worker. Build a problem that has some inside it.

A page with a Content Security Policy must allow `'wasm-unsafe-eval'` in `script-src`.

## Errors

Wrong arguments, also misspelled fields, throw an `Error` that names the problem. An error that
one of your functions throws ends the search and arrives unchanged.

## Differences to the Rust crate

- The parallel functions `hda_star`, `solve_batch` and `hierarchical_a_star_par` are missing,
  since they need threads.
- There is no `Workspace` for reusing memory between searches, and no landmark heuristic that uses
  only the best landmarks for a query.
- Costs are always numbers from 0 to 1e300, not exact fractions or the exact `a + b√2` of a grid.
- Weights are rounded down to thousandths, and `lhbBwaStar` takes only weights from 1.
- A graph has at most 67108864 vertices, and `idaStarTt` a `capacity` of at most 16777216.
- `_multi` functions are the same call with `starts`, and `_meet` functions with `meets`.
- The planners for changing costs take `grid` and `edges` graphs and own a copy. You change it
  with `setCost` and `setFree`, and the planner knows.

## License

MIT OR Apache-2.0
