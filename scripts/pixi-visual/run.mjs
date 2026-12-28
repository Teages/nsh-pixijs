#!/usr/bin/env node
// The PixiJS visual regression runner (`pnpm test:visual`): the official
// visual tests of pixijs/pixijs at `fetch.mjs`'s tag, rendered by
// `nsh-pixijs` headless on this machine's GPU and compared to the upstream
// `webgpu` snapshots, as upstream's own `tests/visual/visuals.test.ts` and
// `tester.ts` run them (128 × 128 over `0x1099bb` unless the scene says
// else, `pixelmatch` 5 at `threshold: 0.2`, at most `pixelMatch` (100)
// pixels off).
//
// How: the scenes are rewritten to import the `pixi.js` package (their `~/`
// specifiers, `@test-utils`, and the shader files they import as text) into
// a generated entry under `playground/.cache/pixi-visual/`, with the assets
// (as `data:` URLs: the headless test host has no network stack) and the
// snapshots (as base64), and `nsh test` runs it; the engine side is
// `playground/pixi-visual/harness.ts`. The results come back through
// `nsh test --reporter json`; diff images of the failing scenes and a
// summary go to `.cache/pixi-visual-report/`. The entry is removed after
// the run (it is under `.cache/`, which is ignored).
//
//   node scripts/pixi-visual/run.mjs [--category <name>]... [--filter <substr>]...
//        [--limit <n>] [--include-html] [--out <report.json>] [--chunk <n>]
//        [--timeout <ms>] [--list] [--keep] [--verbose]

import { Buffer } from 'node:buffer'
import { spawn } from 'node:child_process'
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { fileURLToPath } from 'node:url'
import pixelmatch from 'pixelmatch'
import { PNG } from 'pngjs'

import { cacheDir, fetchPixiVisual, isFetched, TAG } from './fetch.mjs'

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..')
/** Where the generated entry goes: in the playground (so `pixi.js`, `nsh-pixijs` and `nsh/test` resolve), under its ignored `.cache/`. */
const WORK = path.join(ROOT, 'playground/.cache/pixi-visual')
/** Where the report goes. */
const REPORT = path.join(ROOT, '.cache/pixi-visual-report')
/**
 * Scenes the runner leaves out on purpose, with why: what they need the
 * headless engine cannot give, and asking hangs it, so every scene after
 * them in their file would be lost. A compatibility gap like any other, one
 * the report names.
 */
const LEAVE_OUT = new Map([
  ['restore-context-scene-ts', 'forceContextLoss: the renderer\'s restore never settles on the headless bridge, and the scene hangs the file'],
])

/** The marker `harness.ts` prefixes a failing scene's result with. */
const RESULT_MARK = 'PIXI_VISUAL'
/** Upstream's asset server, answered from memory by the harness. */
const SERVER = 'http://127.0.0.1:8080/tests/'

// --- Arguments ------------------------------------------------------------------------------------

const USAGE = 'node scripts/pixi-visual/run.mjs [--category <name>]... [--filter <substr>]... [--limit <n>] [--include-html] [--out <report.json>] [--chunk <n>] [--timeout <ms>] [--list] [--keep] [--verbose]'

function parseArgs(argv) {
  const args = {
    categories: new Set(),
    filters: [],
    limit: Infinity,
    includeHtml: false,
    out: null,
    chunk: 100,
    timeout: 60 * 60 * 1000,
    list: false,
    keep: false,
    verbose: false,
  }

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]
    const value = () => {
      if (i + 1 >= argv.length)
        throw new Error(`${arg} needs a value\n${USAGE}`)

      return argv[++i]
    }

    switch (arg) {
      case '--category':
        args.categories.add(value())
        break
      case '--filter':
        args.filters.push(value())
        break
      case '--limit':
        args.limit = Number(value())
        break
      case '--out':
        args.out = path.resolve(value())
        break
      case '--chunk':
        args.chunk = Math.max(1, Number(value()))
        break
      case '--timeout':
        args.timeout = Number(value())
        break
      case '--include-html':
        args.includeHtml = true
        break
      case '--list':
        args.list = true
        break
      case '--keep':
        args.keep = true
        break
      case '--verbose':
        args.verbose = true
        break
      case '-h':
      case '--help':
        console.log(USAGE)
        process.exit(0)
        break
      default:
        throw new Error(`unknown argument ${arg}\n${USAGE}`)
    }
  }

  return args
}

// --- Scenes ---------------------------------------------------------------------------------------

/** Every `*.scene.ts` under the checkout's `scenes/`, with what its source declares statically. */
function discoverScenes(cache) {
  const scenesDir = path.join(cache, 'tests/visual/scenes')
  const snapshotsDir = path.join(cache, 'tests/visual/snapshots')
  const scenes = []

  /** A literal in the scene's source: `key: [..]`, `key: {..}` or `key: value` at the top of the object. */
  const literal = (source, key) => {
    const match = new RegExp(`^\\s*${key}:\\s*(\\[[^\\]]*\\]|\\{[^}]*\\}|[^,\\n]+)`, 'm').exec(source)

    return match === null
      ? null
      : match[1].trim()
  }

  const walk = (dir) => {
    for (const entry of readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
      const file = path.join(dir, entry.name)
      if (entry.isDirectory()) {
        walk(file)
        continue
      }
      if (!entry.name.endsWith('.scene.ts'))
        continue
      const rel = path.relative(scenesDir, file).split(path.sep).join('/')
      const source = readFileSync(file, 'utf8')
      const id = path.basename(rel).toLowerCase().replaceAll('.', '-')
      const renderers = literal(source, 'renderers')
      const exclude = literal(source, 'excludeRenderers')
      const names = text => (text === null
        ? []
        : [
            ...text.matchAll(/['"](\w+)['"]/g),
          ].map(m => m[1]))
      const category = rel.split('/')[0]
      // Whether `webgpu` is among the renderers the scene runs on, as upstream works it out: a
      // list runs those alone, a flag per renderer the ones that are `true` (left out: `true`), and
      // `excludeRenderers` takes its names out of either.
      const webgpu = !names(exclude).includes('webgpu')
        && (renderers === null || (renderers.startsWith('[')
          ? names(renderers).includes('webgpu')
          : !/webgpu['"]?\s*:\s*false/.test(renderers)))
      const snapshot = path.join(snapshotsDir, `${id}-webgpu.png`)

      scenes.push({
        id,
        category,
        path: rel,
        file,
        source,
        skip: /^\s*skip:\s*true/m.test(source),
        skipCI: /^\s*skipCI:\s*true/m.test(source),
        webgpu,
        html: category === 'text-html',
        snapshot: existsSync(snapshot)
          ? snapshot
          : null,
      })
    }
  }

  walk(scenesDir)

  return scenes
}

/** The scenes to run by the arguments, and the ones left out with why. */
function selectScenes(scenes, args) {
  const selected = []
  const skipped = []

  for (const scene of scenes) {
    const why = !scene.webgpu
      ? 'not a webgpu scene'
      : scene.skip
        ? 'skip: true'
        : scene.skipCI
          ? 'skipCI: true'
          : scene.html && !args.includeHtml
            ? 'text-html (HTMLText needs a DOM; --include-html)'
            : LEAVE_OUT.has(scene.id)
              ? LEAVE_OUT.get(scene.id)
              : scene.snapshot === null
                ? 'no webgpu snapshot'
                : args.categories.size > 0 && !args.categories.has(scene.category)
                  ? 'another category'
                  : args.filters.length > 0 && !args.filters.some(f => scene.id === f.replace(/-$/, '') || scene.id.includes(f) || scene.path.includes(f))
                    ? 'another filter'
                    : null

    if (why === null)
      selected.push(scene)
    else if (why.startsWith('another'))
      continue
    else
      skipped.push({ ...scene, why })
  }

  return {
    selected: selected.slice(0, args.limit),
    skipped,
  }
}

// --- Rewriting ------------------------------------------------------------------------------------

/** The `pixi.js` package's subpath exports: the `~/x/y/init` modules of the upstream source are its `pixi.js/x/y` ones. */
function pixiExports() {
  const { exports } = JSON.parse(readFileSync(path.join(ROOT, 'node_modules/pixi.js/package.json'), 'utf8'))

  return new Set(Object.keys(exports).filter(k => k.startsWith('./')).map(k => k.slice(2)))
}

/** What an upstream source specifier becomes in the generated module: `outputDir` is where the module lands, for the specifiers resolved relatively. */
function rewriteSpecifier(spec, outputDir, exports) {
  if (spec.startsWith('~/')) {
    const inner = spec.slice(2)
    if (inner.endsWith('/init')) {
      const base = inner.slice(0, -5)
      // The package's optional init modules: upstream's directory `~/compressed-textures/astc/init`
      // is the package export `pixi.js/astc`, and `~/advanced-blend-modes/init` is `pixi.js/advanced-blend-modes`.
      for (const candidate of [
        base,
        base.replace(/^compressed-textures\//, ''),
      ]) {
        if (exports.has(candidate))
          return `pixi.js/${candidate}`
      }
    }

    return 'pixi.js'
  }
  if (/^(?:\.\.\/)+src\//.test(spec) || spec.startsWith('src/'))
    return 'pixi.js'
  if (spec === '@test-utils')
    return `./${path.relative(outputDir, path.join(WORK, 'test-utils')).split(path.sep).join('/')}`

  return spec
}

/** The shader files a scene imports as text, inlined: `import circleWgsl from './circle.wgsl'` becomes `const circleWgsl = "..."`. */
function inlineShaders(source, sceneDir) {
  return source.replace(/^import\s+(\w+)\s+from\s+['"](\.[^'"]+\.(?:wgsl|vert|frag|glsl))['"];?[ \t]*$/gm, (_match, name, spec) => {
    const code = readFileSync(path.resolve(sceneDir, spec), 'utf8')

    return `const ${name} = ${JSON.stringify(code)};`
  })
}

/** Rewrites an upstream module (a scene, a helper beside it, or `types.ts`) to import the `pixi.js` package: `sourceDir` is where it came from (its shader files are read there), `outputDir` where it lands. */
function rewriteModule(source, sourceDir, outputDir, exports) {
  return inlineShaders(source, sourceDir).replace(/(\bfrom\s+|\bimport\s*)(['"])([^'"\n]+)\2/g, (match, head, quote, spec) =>
    `${head}${quote}${rewriteSpecifier(spec, outputDir, exports)}${quote}`)
}

const MIME = {
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
  '.svg': 'image/svg+xml',
  '.json': 'application/json',
  '.ttf': 'font/ttf',
  '.otf': 'font/otf',
  '.woff': 'font/woff',
  '.woff2': 'font/woff2',
  '.fnt': 'text/plain',
  '.txt': 'text/plain',
  '.xml': 'text/plain',
  '.mp4': 'video/mp4',
  '.webm': 'video/webm',
  '.ogv': 'video/ogg',
}

/** The assets of both asset directories, keyed by their path under the server's `tests/`, as `data:` URLs. */
function collectAssets(cache) {
  const assets = {}
  let bytes = 0

  for (const [dir, key] of [
    ['tests/visual/assets', 'visual/assets'],
    ['tests/utils/assets', 'utils/assets'],
  ]) {
    /** Every file under `at`, `rel` its path below the asset directory, as `${key}/${rel}`: data URL. */
    const walk = (at, rel) => {
      for (const entry of readdirSync(at, { withFileTypes: true })) {
        const file = path.join(at, entry.name)
        const r = rel === ''
          ? entry.name
          : `${rel}/${entry.name}`
        if (entry.isDirectory()) {
          walk(file, r)
          continue
        }
        const data = readFileSync(file)

        bytes += data.length
        assets[`${key}/${r}`] = `data:${MIME[path.extname(entry.name).toLowerCase()] ?? 'application/octet-stream'};base64,${data.toString('base64')}`
      }
    }

    walk(path.join(cache, dir), '')
  }
  if (bytes === 0)
    throw new Error(`no assets under ${cache}/tests/visual/assets`)

  return { assets, bytes }
}

/** The helper modules beside the scenes (`textures/copyDepthRegion.ts`, ...), which scenes import relatively. */
function helperModules(scenes, cache) {
  const helpers = new Map()

  for (const scene of scenes) {
    for (const [, spec] of scene.source.matchAll(/\bfrom\s+['"](\.\/[^'"]+)['"]/g)) {
      if (/\.(?:wgsl|vert|frag|glsl)$/.test(spec))
        continue
      const file = path.resolve(path.dirname(scene.file), `${spec}.ts`)

      if (!file.startsWith(path.join(cache, 'tests/visual/scenes') + path.sep))
        throw new Error(`${scene.path} imports ${spec}, which is not a module beside it`)
      helpers.set(file, path.relative(path.join(cache, 'tests/visual'), file).split(path.sep).join('/'))
    }
  }

  return helpers
}

/**
 * Writes the generated entry: the rewritten scenes (and the helpers and
 * `types.ts` they import), the assets and snapshots as modules, the
 * `@test-utils` shim, and one test file per chunk of scenes. Returns the
 * test files.
 */
function generateWork(selected, cache, args) {
  rmSync(WORK, { recursive: true, force: true })
  mkdirSync(WORK, { recursive: true })
  const exports = pixiExports()
  const write = (rel, text) => {
    mkdirSync(path.dirname(path.join(WORK, rel)), { recursive: true })
    writeFileSync(path.join(WORK, rel), text)
  }

  // The scenes, in their directories, and what they import beside them (the same layout as upstream's `tests/visual/`, so their relative specifiers resolve as they do there).
  for (const scene of selected) {
    const output = path.join(WORK, 'scenes', scene.path)

    write(`scenes/${scene.path}`, rewriteModule(scene.source, path.dirname(scene.file), path.dirname(output), exports))
  }
  for (const [file, rel] of helperModules(selected, cache))
    write(rel, rewriteModule(readFileSync(file, 'utf8'), path.dirname(file), path.dirname(path.join(WORK, rel)), exports))
  write('types.ts', rewriteModule(readFileSync(path.join(cache, 'tests/visual/types.ts'), 'utf8'), path.join(cache, 'tests/visual'), WORK, exports))
  write('test-utils.ts', [
    '// `tests/utils/basePath.ts` and `waitForPendingHTMLText.ts` of pixijs/pixijs, as the runner serves them: the asset server is answered from memory by the harness.',
    `export const isCI = false`,
    `export const basePath = '${SERVER}utils/assets/'`,
    'export function getAsset(file: string) { return basePath + file }',
    'export async function waitForPendingHTMLText(): Promise<void> {}',
    '',
  ].join('\n'))

  // The assets and the snapshots.
  const { assets, bytes } = collectAssets(cache)
  const entries = Object.entries(assets).sort(([a], [b]) => a.localeCompare(b))

  write('assets.ts', `// The assets of the checkout, as data: URLs.\nexport const ASSETS: Record<string, string> = {\n${entries.map(([k, v]) => `  ${JSON.stringify(k)}: ${JSON.stringify(v)},`).join('\n')}\n}\n`)

  const snapshots = selected.filter(s => s.snapshot !== null).map(s => [
    s.id,
    readFileSync(s.snapshot).toString('base64'),
  ])

  write('snapshots.ts', `// The reference snapshots (<id>-webgpu.png), as base64.\nexport const SNAPSHOTS: Record<string, string> = {\n${snapshots.map(([k, v]) => `  ${JSON.stringify(k)}: ${JSON.stringify(v)},`).join('\n')}\n}\n`)

  // One test file per chunk of scenes, each on an engine of its own.
  const files = []

  for (let i = 0, n = 0; i < selected.length; i += args.chunk, n++) {
    const chunk = selected.slice(i, i + args.chunk)
    const imports = chunk.map((s, j) => `import { scene as scene${j} } from './scenes/${s.path}'`).join('\n')
    const list = chunk.map((s, j) => `  { id: ${JSON.stringify(s.id)}, category: ${JSON.stringify(s.category)}, path: ${JSON.stringify(s.path)}, scene: scene${j} },`).join('\n')

    write(`scenes-${n}.ts`, `${imports}\nimport type { VisualScene } from '../../pixi-visual/harness.ts'\n\nexport const SCENES: VisualScene[] = [\n${list}\n]\n`)
    write(`visual-${n}.test.ts`, [
      '// Made by `scripts/pixi-visual/run.mjs`: the PixiJS visual tests of one chunk of scenes.',
      // Upstream runs with the whole of `~/scene` imported, whose init modules register every pipe extension (canvasText, bitmapText, mesh, ...); the bundler shakes the ones a scene does not name itself, so they are imported here as the package's own init modules.
      ...[
        'text',
        'text-bitmap',
        'text-html',
        'mesh',
        'sprite-tiling',
        'sprite-nine-slice',
        'particle-container',
        'graphics-smooth',
      ].map(m => `import 'pixi.js/${m}'`),
      `import { prepareVisualRuntime, runVisualScenes } from '../../pixi-visual/harness.ts'`,
      `import { ASSETS } from './assets.ts'`,
      `import { SNAPSHOTS } from './snapshots.ts'`,
      '',
      '// A browser has its DOM as the scenes are imported; here it is installed first.',
      'await prepareVisualRuntime(ASSETS)',
      `const { SCENES } = await import('./scenes-${n}.ts')`,
      '',
      'runVisualScenes({ scenes: SCENES, assets: ASSETS, snapshots: SNAPSHOTS })',
      '',
    ].join('\n'))
    files.push(path.join(WORK, `visual-${n}.test.ts`))
  }

  return { files, assets: bytes, snapshots: snapshots.length }
}

// --- The run --------------------------------------------------------------------------------------

/**
 * `nsh test` of one file with the JSON reporter: its report (parsed when it
 * gave one), stopped at `timeout` (a scene that never settles must not take
 * the whole audit with it).
 */
function runNshFile(file, timeout, args) {
  return new Promise((resolve) => {
    const nshArgs = ['test', file, '--reporter', 'json']
    if (args.verbose)
      nshArgs.push('--verbose')
    const child = spawn('nsh', nshArgs, {
      cwd: ROOT,
      stdio: ['ignore', 'pipe', 'pipe'],
    })
    const started = Date.now()
    let stdout = ''
    let stderr = ''
    let timedOut = false
    const timer = setTimeout(() => {
      timedOut = true
      child.kill('SIGKILL')
    }, timeout)

    child.stdout.on('data', chunk => (stdout += chunk))
    // What the engine logs as the tests run: passed on, but for the known noise (PixiJS probing
    // video formats through a `document` that makes canvases only, which it catches itself).
    const noise = /^\s*(?:at (?:testVideoFormat|test|_detectFormats|createElement) \(bundle\.js:\d+:\d+\)|Error: document\.createElement\("video"\))/
    let pending = ''
    child.stderr.on('data', (chunk) => {
      stderr += chunk
      pending += chunk
      const lines = pending.split('\n')
      pending = lines.pop()
      if (!args.list) {
        for (const line of lines) {
          if (!noise.test(line))
            process.stderr.write(`${line}\n`)
        }
      }
    })
    child.on('close', (code, signal) => {
      clearTimeout(timer)
      if (!args.list && pending !== '' && !noise.test(pending))
        process.stderr.write(`${pending}\n`)
      let report = null

      try {
        report = JSON.parse(stdout)
      }
      catch {
        // The report is read again below, with the reason.
      }
      resolve({
        code,
        signal,
        timedOut,
        report,
        stdout,
        stderr,
        elapsed: Date.now() - started,
      })
    })
  })
}

// --- The report -----------------------------------------------------------------------------------

/** The result a failing scene's error carries, or `null`. */
function readResult(message) {
  if (typeof message !== 'string')
    return null
  const at = message.indexOf(RESULT_MARK)

  if (at < 0)
    return null
  const text = message.slice(at + RESULT_MARK.length).trim()
  try {
    return JSON.parse(text)
  }
  catch {
    // Up to the matching brace, in case the runner appended to the message.
    let depth = 0
    for (let i = 0; i < text.length; i++) {
      if (text[i] === '{')
        depth++
      else if (text[i] === '}' && --depth === 0)
        return JSON.parse(text.slice(0, i + 1))
    }

    return null
  }
}

/** The first line of an error, with what varies between runs and scenes taken out: what to bucket the failures by. */
function bucket(error) {
  return error
    .split('\n')[0]
    .replace(/0x[0-9a-f]+/g, '0x…')
    .replace(/\d+/g, 'N')
    .replace(/`[^`]*`/g, '`…`')
    .slice(0, 160)
}

/** The combined image upstream saves for a failing scene: expected, actual, diff, side by side. */
function combinedImage(expected, actual, diff) {
  const { width, height } = expected
  const gap = 4
  const out = new PNG({ width: width * 3 + gap * 2, height })

  out.data.fill(0)
  const paste = (image, x) => {
    for (let y = 0; y < height; y++)
      image.data.copy(out.data, (y * out.width + x) * 4, y * width * 4, (y + 1) * width * 4)
  }

  paste(expected, 0)
  paste(actual, width + gap)
  paste(diff, (width + gap) * 2)

  return out
}

/** Writes the diff images of the mismatching scenes, and counts the pixels with `pixelmatch` itself. */
function writeDiffs(results, selected) {
  const byId = new Map(selected.map(s => [s.id, s]))
  const diffs = path.join(REPORT, 'diffs')
  const actuals = path.join(REPORT, 'actuals')

  mkdirSync(diffs, { recursive: true })
  mkdirSync(actuals, { recursive: true })

  for (const result of results) {
    if (result.kind !== 'mismatch' || typeof result.actual !== 'string')
      continue
    const scene = byId.get(result.id)
    const expected = PNG.sync.read(readFileSync(scene.snapshot))
    const actual = PNG.sync.read(Buffer.from(result.actual, 'base64'))
    const diff = new PNG({ width: expected.width, height: expected.height })
    const options = { threshold: 0.2 }

    result.match = pixelmatch(expected.data, actual.data, diff.data, expected.width, expected.height, options)
    writeFileSync(path.join(actuals, `${result.id}.png`), PNG.sync.write(actual))
    writeFileSync(path.join(diffs, `${result.id}.png`), PNG.sync.write(combinedImage(expected, actual, diff)))
    delete result.actual
  }
}

/** The matrix printed at the end: a row per category, then the total. */
function printMatrix(summary) {
  const rows = [
    ...summary.categories,
    {
      category: 'TOTAL',
      total: summary.selected,
      passed: summary.passed,
      failed: summary.failed,
      errored: summary.errored,
      unreported: summary.unreported,
    },
  ]
  const width = Math.max(8, ...rows.map(r => r.category.length))
  const line = cells => cells.map((c, i) => String(c).padStart(i === 0
    ? width
    : i === 6
      ? 7
      : 8)).join('  ')
  const percent = r => (r.total === 0
    ? '—'
    : `${(100 * r.passed / r.total).toFixed(1)}%`)

  console.log('')
  console.log(`PixiJS ${TAG} visual tests on nsh-pixijs (webgpu, headless): ${summary.selected} scenes in ${(summary.elapsedMs / 1000).toFixed(1)} s`)
  console.log('')
  console.log(line([
    'category',
    'total',
    'passed',
    'failed',
    'errored',
    'unrep.',
    'pass%',
  ]))
  for (const row of rows) {
    console.log(line([
      row.category,
      row.total,
      row.passed,
      row.failed,
      row.errored,
      row.unreported,
      percent(row),
    ]))
  }
  console.log(`(${summary.skipped.length} scene(s) skipped: ${tally(summary.skipped.map(s => s.why))})`)
}

function tally(items) {
  const counts = new Map()

  for (const item of items)
    counts.set(item, (counts.get(item) ?? 0) + 1)

  return [
    ...counts.entries(),
  ].map(([why, n]) => `${n} ${why}`).join(', ')
}

function printCauses(results) {
  const counts = new Map()

  for (const result of results) {
    const key = result.kind === 'mismatch'
      ? 'pixel mismatch'
      : bucket(result.error ?? 'no result (the file did not run, or the test timed out)')
    counts.set(key, (counts.get(key) ?? 0) + 1)
  }
  const sorted = [
    ...counts.entries(),
  ].sort((a, b) => b[1] - a[1])

  if (sorted.length === 0)
    return
  console.log('')
  console.log('Top failure causes:')
  for (const [cause, count] of sorted.slice(0, 25))
    console.log(`  ${String(count).padStart(4)}  ${cause}`)
  if (sorted.length > 25)
    console.log(`  … ${sorted.length - 25} more`)
}

// --- Main -----------------------------------------------------------------------------------------

async function main() {
  const args = parseArgs(process.argv.slice(2))
  const cache = isFetched()
    ? cacheDir()
    : fetchPixiVisual()
  const { selected, skipped } = selectScenes(discoverScenes(cache), args)

  if (args.list) {
    for (const scene of selected)
      console.log(`${scene.category}/${scene.id}`)
    for (const scene of skipped)
      console.log(`# skipped (${scene.why}): ${scene.category}/${scene.id}`)

    return
  }
  if (selected.length === 0) {
    console.error('no scene to run')

    return
  }

  const started = Date.now()
  const { files, assets, snapshots } = generateWork(selected, cache, args)
  console.log(`pixijs ${TAG}: ${selected.length} scenes in ${files.length} test file(s), ${skipped.length} skipped; ${(assets / 1048576).toFixed(1)} MB of assets and ${snapshots} snapshots as modules`)

  // A file's budget: the engine's start and the modules' evaluation, then so much a scene.
  const budget = Math.max(120_000, 15_000 * args.chunk)
  const run = {
    report: { files: [] },
    stderr: '',
    timedOut: false,
    deadline: false,
  }
  const deadline = Date.now() + args.timeout
  try {
    for (const file of files) {
      const left = deadline - Date.now()
      if (left <= 0) {
        run.deadline = true
        break
      }
      const one = await runNshFile(file, Math.min(budget, left), args)
      run.stderr += one.stderr
      if (one.timedOut) {
        run.timedOut = true
        console.error(`${path.basename(file)}: stopped at its time budget (a scene never settled): its scenes are unreported`)
      }
      else if (one.report === null) {
        console.error(`${path.basename(file)}: nsh test gave no report (exit ${one.code}):`)
        console.error(one.stderr.slice(-2000) || one.stdout.slice(-2000))
      }
      run.report.files.push(...(one.report?.files ?? []))
    }
  }
  finally {
    if (!args.keep)
      rmSync(WORK, { recursive: true, force: true })
  }

  // The tests' outcomes by the scene each names.
  const tests = new Map()
  for (const file of run.report.files ?? []) {
    for (const t of file.tests)
      tests.set((/\[webgpu-(.+?)\.png\]/.exec(t.name) ?? [null, null])[1], t)
  }

  // The files as nsh reports them: one whose tests fell short lost its engine (a panic, an interruption).
  const chunkOf = new Map(selected.map((s, i) => [
    s.id,
    Math.floor(i / args.chunk),
  ]))
  const perChunk = new Map()
  for (const file of run.report.files ?? []) {
    const name = path.basename(file.file)
    const chunk = Number(/visual-(\d+)\.test\.ts/.exec(name)?.[1] ?? -1)
    perChunk.set(chunk, { name, total: file.tests.length })
  }
  for (const [chunk, name] of files.map((f, i) => [
    i,
    path.basename(f),
  ])) {
    const expected = selected.filter(s => chunkOf.get(s.id) === chunk).length
    const got = perChunk.get(chunk)?.total ?? 0
    if (got < expected)
      console.error(`${name}: ${got} of ${expected} tests reported (the engine stopped: see the log above)`)
  }
  const results = selected.map((scene) => {
    const t = tests.get(scene.id)
    const result = readResult(t?.failure?.message) ?? { id: scene.id }

    return {
      ...result,
      id: scene.id,
      category: scene.category,
      path: scene.path,
      // A test that passed or was skipped passes; one that failed is a mismatch or an error as its result says, a failure without one an error (a timeout, a crash of the engine).
      status: t === undefined
        ? 'unreported'
        : t.status === 'passed' || t.status === 'skipped'
          ? 'passed'
          : (result.kind === 'mismatch' || result.kind === 'error'
              ? result.kind
              : 'error'),
      elapsedMs: t?.elapsed_ms ?? null,
      error: result.kind === 'error'
        ? (result.error ?? t?.failure?.message ?? 'failed')
        : result.error,
    }
  })

  rmSync(REPORT, { recursive: true, force: true })
  mkdirSync(REPORT, { recursive: true })
  writeDiffs(results, selected)

  const count = status => results.filter(r => r.status === status).length
  const categories = [
    ...new Set(results.map(r => r.category)),
  ].sort().map((category) => {
    const of = status => results.filter(r => r.category === category && r.status === status).length

    return {
      category,
      total: results.filter(r => r.category === category).length,
      passed: of('passed'),
      failed: of('mismatch'),
      errored: of('error'),
      unreported: of('unreported'),
    }
  })
  const summary = {
    tag: TAG,
    date: new Date().toISOString(),
    platform: `${process.platform} ${process.arch}`,
    elapsedMs: Date.now() - started,
    selected: selected.length,
    passed: count('passed'),
    failed: count('mismatch'),
    errored: count('error'),
    unreported: count('unreported'),
    skipped: skipped.map(s => ({
      id: s.id,
      category: s.category,
      path: s.path,
      why: s.why,
    })),
    categories,
    scenes: results,
  }

  writeFileSync(path.join(REPORT, 'summary.json'), JSON.stringify(summary, null, 2))
  if (args.out) {
    mkdirSync(path.dirname(args.out), { recursive: true })
    writeFileSync(args.out, JSON.stringify(summary, null, 2))
  }

  printMatrix(summary)
  printCauses(results.filter(r => r.status !== 'passed'))
  console.log('')
  console.log(`report: ${path.relative(process.cwd(), path.join(REPORT, 'summary.json'))}${summary.failed + summary.errored > 0
    ? `, diffs in ${path.relative(process.cwd(), path.join(REPORT, 'diffs'))}`
    : ''}`)
  if (summary.failed + summary.errored + summary.unreported > 0)
    process.exitCode = 1
}

main().catch((error) => {
  console.error(error instanceof Error
    ? error.message
    : error)
  process.exitCode = 1
})
