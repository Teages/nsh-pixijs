// Which engine this is: a browser's, with a DOM of its own, or NSH's QuickJS
// without one (where `bootstrap.ts` installs what `pixi.js` needs).

/**
 * Whether this engine had a browser's DOM when the module loaded: `bootstrap.ts`
 * installs stand-ins on native (`OffscreenCanvas`, `document`, ...) once
 * `ensurePixiRuntime` runs, and the answer must stay `false` there afterwards.
 */
const HAS_BROWSER_DOM = typeof document !== 'undefined' && typeof HTMLCanvasElement !== 'undefined'

/**
 * Whether this engine has a browser's DOM: there, nothing is installed (a browser has its own of everything).
 */
export function hasBrowserDom(): boolean {
  return HAS_BROWSER_DOM
}
