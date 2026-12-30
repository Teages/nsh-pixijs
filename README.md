# nsh-pixijs

PixiJS v8 integration for [Native Shell (NSH)](https://nsh.dev), running on NSH GPU surfaces natively and `<canvas>` in the browser. Requires NSH `>= 0.12` and PixiJS `^8.24.0`.

## Install

```sh
nsh add nsh-pixijs
pnpm add pixi.js@^8.24.0
```

## Usage

Import `pixi.js/unsafe-eval` and register your app's `pixi.js` module with `registerPixi()` (or pass it per view via the `pixi` prop):

```tsx
import type { Application } from 'pixi.js'
import { PixiView, registerPixi } from 'nsh-pixijs'
import * as PIXI from 'pixi.js'
import 'pixi.js/unsafe-eval'

registerPixi(PIXI)

function onReady(app: Application) {
  const graphics = new PIXI.Graphics().rect(16, 16, 96, 96).fill(0xFF8800)
  app.stage.addChild(graphics)
  return () => graphics.destroy()
}

export function Demo() {
  return <PixiView<Application> style={{ width: 240, height: 240 }} onReady={onReady} />
}
```

### Headless rendering

```ts
import type { Application } from 'pixi.js'
import { createHeadlessPixiApp, registerPixi } from 'nsh-pixijs'
import * as PIXI from 'pixi.js'
import 'pixi.js/unsafe-eval'

registerPixi(PIXI)

const headless = await createHeadlessPixiApp<Application>({
  width: 128,
  height: 128,
  background: 0x1099BB,
})
const pixels = headless.renderAndReadback() // RGBA Uint8Array
headless.destroy()
```

## License

[MIT](./LICENSE)
