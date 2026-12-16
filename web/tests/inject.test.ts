// Replays the Python injections' random draws through the TypeScript port.
// Fixtures: uv run python scripts/inject_fixtures.py
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import * as inject from "../src/lib/static/inject.ts";
import { image, type Image } from "../src/lib/static/ndimage.ts";

const fx = JSON.parse(readFileSync(new URL("./inject-fixtures.json", import.meta.url), "utf8"));
const host = image(64, 64, fx.host);
const donor = image(64, 64, fx.donor);
const psf = image(64, 64, fx.psf);

function draws(units: number[]): inject.Rng {
  let i = 0;
  const u = () => units[i++ % units.length];
  return {
    random: u,
    uniform: (lo, hi) => lo + u() * (hi - lo),
    integers: (lo, hi) => lo + Math.floor(u() * (hi - lo)),
    choice: (items) => items[Math.floor(u() * items.length)],
  };
}

function maxDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  assert.equal(a.length, b.length);
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}

test("source mask matches scipy", () => {
  assert.ok(maxDiff(inject.sourceMask(donor).data, fx.mask) < 1e-5);
});

const run: Record<string, (r: inject.Rng) => Image> = {
  arc: (r) => inject.arc(host, r, 12),
  merger: (r) => inject.merger(host, donor, r, 8),
  point_on_galaxy: (r) => inject.pointOnGalaxy(host, psf, r, 20),
  trail: (r) => inject.trail(host, r, 10),
  cosmic_ray: (r) => inject.cosmicRay(host, r, 30),
  hot_column: (r) => inject.hotColumn(host, r, 6),
};

for (const [name, fn] of Object.entries(run)) {
  test(`${name} matches Python`, () => {
    const d = maxDiff(fn(draws(fx.units)).data, fx.cases[name]);
    assert.ok(d < 1e-3, `${name}: max difference ${d}`);
  });
}

test("seeded generator is deterministic and in range", () => {
  const a = inject.seeded(7);
  const b = inject.seeded(7);
  for (let i = 0; i < 100; i++) {
    const x = a.random();
    assert.equal(x, b.random());
    assert.ok(x >= 0 && x < 1);
  }
});
