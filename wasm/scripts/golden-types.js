// Writes target/golden.ts from target/golden.json: every case as a typed call and a typed
// result, so that `tsc` fails when index.d.ts does not describe what the package takes and
// returns.
import { readFileSync, writeFileSync } from "node:fs";

const target = new URL("../target/", import.meta.url);
const cases = JSON.parse(readFileSync(new URL("golden.json", target)));

// JSON holds only the names of the functions, and tests/types.ts checks their types.
const list = (values) =>
  values
    .map((value) => JSON.stringify(value).replaceAll(/\{"\$function":"\w+"\}/g, "(null as never)"))
    .join(", ");

/** The call `code` and its result. JSON turned infinities and `undefined` into `null`. */
const typed = (code, expected) =>
  expected === null
    ? `${code};`
    : `{ let result = ${code}; result = ${JSON.stringify(expected).replaceAll("null", "Infinity")}; }`;

const lines = cases.map(({ name, arguments: args, expected, calls }) => {
  if (name === "$trials") {
    const [search, problem, options] = args;
    const code = `hs.${search}(${list([problem])}, new hs.LearnedHeuristic<number>(), ${list([options])})`;

    return typed(code, expected.results[0]);
  }
  if (!calls) {
    return typed(`hs.${name}(${list(args)})`, expected);
  }

  const steps = calls.map(([method, methodArgs, result]) =>
    methodArgs
      ? typed(`object.${method}(${list(methodArgs)})`, result)
      : `{ const result: typeof object.${method} = ${JSON.stringify(result)}; void result; }`,
  );

  return `{ const object = new hs.${name}(${list(args)}); ${steps.join(" ")} }`;
});

writeFileSync(
  new URL("golden.ts", target),
  `import * as hs from "@sunsided/heuristic-search";\n${lines.join("\n")}\n`,
);
