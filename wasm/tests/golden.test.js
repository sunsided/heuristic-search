// The package must return exactly what the Rust crate returns natively.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import * as hs from "@sunsided/heuristic-search";
import { functions, trials } from "./functions.js";

/** Puts the functions in the places where the cases name one. */
const revive = (_key, value) => (value?.$function ? functions[value.$function] : value);
const cases = JSON.parse(readFileSync(new URL("../target/golden.json", import.meta.url)), revive);

/** JSON turns infinities into `null`, in the cases as well as here. */
const plain = (value) => JSON.parse(JSON.stringify(value ?? null));

for (const [index, { name, arguments: args, expected, calls }] of cases.entries()) {
  const label = name === "$trials" ? args[0] : name;
  test(`${index}: ${label}`, () => {
    if (!calls) {
      const actual = name === "$trials" ? trials(...args) : hs[name](...args);
      assert.deepEqual(plain(actual), plain(expected));
      return;
    }

    const object = new hs[name](...args);
    for (const [step, [method, methodArgs, result]] of calls.entries()) {
      const actual = methodArgs ? object[method](...methodArgs) : object[method];
      assert.deepEqual(plain(actual), plain(result), `call ${step}: ${method}`);
    }
    // `intoTrial` consumes the object.
    if (calls.at(-1)[0] !== "intoTrial") {
      object.free();
    }
  });
}
