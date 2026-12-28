// Which engine this is: a browser's, with a DOM of its own, or NSH's QuickJS
// without one (where `bootstrap.ts` installs what `pixi.js` needs).

/**
 * Whether this engine has a browser's DOM: there, nothing is installed (a browser has its own of everything).
 */
export function hasBrowserDom(): boolean {
  return typeof globalThis.HTMLCanvasElement !== 'undefined' && typeof globalThis.document?.createElement === 'function'
}
