import { copyFileSync, mkdirSync, existsSync, readdirSync } from "node:fs";
import { dirname, resolve, join } from "node:path";
import { fileURLToPath } from "node:url";

const pkgRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const repoRoot = resolve(pkgRoot, "../..");
const distIife = resolve(pkgRoot, "dist/iraspa-webgpu.iife.js");
const destDir = resolve(repoRoot, "python/pyiraspa/pyiraspa/static");
const destJs = resolve(destDir, "iraspa-webgpu.js");
const dataSrc = resolve(repoRoot, "examples/data");
const dataDest = resolve(repoRoot, "python/pyiraspa/pyiraspa/data");

if (!existsSync(distIife)) {
  console.error("Missing IIFE build output:", distIife);
  process.exit(1);
}

mkdirSync(destDir, { recursive: true });
copyFileSync(distIife, destJs);
console.log("Copied", distIife, "->", destJs);

const examplesWebJs = resolve(repoRoot, "examples/web/iraspa-webgpu.js");
copyFileSync(distIife, examplesWebJs);
console.log("Copied", distIife, "->", examplesWebJs);

if (existsSync(dataSrc)) {
  mkdirSync(dataDest, { recursive: true });
  for (const name of readdirSync(dataSrc)) {
    copyFileSync(join(dataSrc, name), join(dataDest, name));
  }
  console.log("Synced examples/data -> pyiraspa/data");
}
