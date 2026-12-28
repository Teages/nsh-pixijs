#!/usr/bin/env node
// Fetches the PixiJS visual tests for `run.mjs`: a sparse checkout of
// https://github.com/pixijs/pixijs.git at `TAG` under `.cache/`, with only
// what the runner reads (its scenes, their snapshots and assets, and the
// two files whose logic the runner mirrors, `types.ts` and `tester.ts`).
// Shallow and without blobs it is a few tens of MB; the snapshots are most
// of it. Idempotent: a checkout already at `TAG` with everything in place
// is left as it is, and one missing a path only widens.
//
//   node scripts/pixi-visual/fetch.mjs

import { spawnSync } from 'node:child_process'
import { existsSync, rmSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { fileURLToPath } from 'node:url'

/** The pixijs/pixijs tag the runner audits. */
export const TAG = 'v8.24.0'
/** The repository. */
export const REPOSITORY = 'https://github.com/pixijs/pixijs.git'
/** What the runner reads, as sparse-checkout patterns (directories with a trailing slash, single files without one). */
export const PATHS = [
  'tests/visual/scenes/',
  'tests/visual/snapshots/',
  'tests/visual/assets/',
  // The scenes' `@test-utils` `basePath` serves this one (`tests/utils/basePath.ts`).
  'tests/utils/assets/',
  '/tests/visual/types.ts',
  '/tests/visual/tester.ts',
]

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..')

/** Where the checkout at `tag` lives: `.cache/pixi-visual-<tag>/` at the repository's root. */
export function cacheDir(tag = TAG) {
  return path.join(ROOT, '.cache', `pixi-visual-${tag}`)
}

function git(args, cwd) {
  const result = spawnSync('git', args, { cwd, encoding: 'utf8' })

  if (result.error)
    throw result.error
  if (result.status !== 0) {
    throw new Error(`git ${args.join(' ')} failed (${result.status}):\n${result.stderr}`)
  }

  return result.stdout.trim()
}

/** The tag the checkout at `dir` is at, if any. */
function checkedOutTag(dir) {
  if (!existsSync(path.join(dir, '.git')))
    return null
  const result = spawnSync('git', ['describe', '--tags', '--exact-match'], { cwd: dir, encoding: 'utf8' })

  return result.status === 0
    ? result.stdout.trim()
    : null
}

/** Whether `dir` holds the checkout at `tag` with every path of `PATHS` in place. */
export function isFetched(dir = cacheDir()) {
  if (checkedOutTag(dir) !== TAG)
    return false

  return PATHS.every(p => existsSync(path.join(dir, p)))
}

/**
 * The checkout at `TAG` in `dir`, complete: cloned shallow, without blobs
 * and sparse if it is not there (or is at another tag), then widened to
 * `PATHS` (the blobs a new path needs are fetched then). Returns `dir`.
 */
export function fetchPixiVisual(dir = cacheDir(), tag = TAG) {
  if (isFetched(dir))
    return dir

  if (checkedOutTag(dir) !== tag) {
    rmSync(dir, { recursive: true, force: true })
    // One clone at the tag, with the top-level files only (`--sparse`), then the paths.
    git([
      'clone',
      '--depth',
      '1',
      '--filter=blob:none',
      '--sparse',
      '--branch',
      tag,
      REPOSITORY,
      dir,
    ])
  }
  // Cone mode takes directories alone: the single files need the non-cone list.
  git([
    'sparse-checkout',
    'set',
    '--no-cone',
    ...PATHS,
  ], dir)
  const patterns = git(['sparse-checkout', 'list'], dir).split('\n').map(p => p.trim()).filter(Boolean)

  if (checkedOutTag(dir) !== tag)
    throw new Error(`${dir} is at ${checkedOutTag(dir) ?? 'no tag'}, not ${tag}`)
  if (patterns.length !== PATHS.length)
    throw new Error(`${dir} checks out ${patterns.length} paths, not ${PATHS.length}: ${patterns.join(', ')}`)

  return dir
}

// Run directly: fetch, and say where.
if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const dir = fetchPixiVisual()

  console.log(`pixijs ${TAG} visual tests: ${path.relative(process.cwd(), dir) || dir}`)
}
