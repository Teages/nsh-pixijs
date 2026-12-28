// `pixi.js` ships no types for its `unsafe-eval` entry (`lib/unsafe-eval/init.mjs`:
// the renderer patches for engines without `new Function`, which import on
// their own); `src/pixi-probe.ts` references this file to import it typed.

declare module 'pixi.js/unsafe-eval'
