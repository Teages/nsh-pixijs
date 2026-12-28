// The scene `App.tsx` shows in its `<PixiView>`: a PixiJS v8 scene with what
// the integration has to carry end to end on a real GPU: animated
// `Graphics` (a filled rounded rect, a stroked circle, a shape orbiting),
// a PNG `Sprite` (decoded from embedded bytes with `createImageBitmap`),
// a `BlurFilter` on it (filter render targets, two blur passes, a blend
// back), a `Graphics` mask (stencil) over a striped pattern, and an
// interactive circle PixiJS hit-tests itself (`eventMode: 'static'`); and
// text, which `pixi.js` draws into a canvas 2D (`NshCanvasRenderingContext2D`
// over the Rust canvas) and uploads as a texture: a Latin and CJK `Text`
// with a stroke and a drop shadow, a `Text` filled with a linear
// `FillGradient` and word-wrapped over lines, a `Text` that changes when
// the circle is pressed (the canvas pool and the texture re-upload, live),
// and a `BitmapText` in a `BitmapFont` installed at run time (its glyphs
// baked through the same canvas).
//
// The layout is in fractions of the screen, so the tests sample pixels of a
// screenshot of a view of any size: the red rect at (0.18, 0.2), the masked
// stripes at (0.22, 0.71) and the background beside them at (0.22, 0.45),
// the blurred sprite's orange core at (0.5, 0.25), the interactive circle
// at (0.75, 0.71). The texts are laid where none of those is: along the top
// right, in the band right of the orbit and above the circle, and at the
// bottom center between the mask and the circle (`TEXT_REGIONS`).

import type { Application } from 'pixi.js'
import { createImageBitmap } from 'nsh-pixijs'
import { BitmapFont, BitmapText, BlurFilter, Container, FillGradient, Graphics, Text as PixiText, Sprite, Texture } from 'pixi.js'

/** A 64 × 64 PNG: an orange core in a white ring, a blue/cyan checker, magenta and purple bands. */
const SPRITE_PNG
  = 'iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAYAAACqaXHeAAAAtUlEQVR42u3YwQ3DIAxAUcbpOB0nI3S0bEWTBULUhGKTh2T5woWv'
    + 'd6KsZalPniKAAAIIIIAAAghwNK933S7WlPuWAFkfv28CCCCAAAII6Cxg5AkhYOQhgAACCCCAgOgCPuX3mUJAxwAEEEAAAQRcEbBs'
    + 'N1uTWUDzbWcCZBZwSwACCCCAAAIIyPkfEEPAwB8hAggggAACCOgsIPL+i4DImwACCCCAAAIuBph5BBBAAAEEEODB8wV1yv9ezjgH'
    + 'pgAAAABJRU5ErkJggg=='

function pngBytes(): Uint8Array {
  return Uint8Array.from(atob(SPRITE_PNG), char => char.charCodeAt(0))
}

/** The colors the tests sample, as 0xRRGGBB. */
export const SCENE_COLORS = {
  background: 0x1099BB,
  redRect: 0xE02020,
  stripes: 0xF8F8F8,
  spriteCore: 0xFF8800,
  circle: 0x22DD44,
} as const

/** Where the tests press: the interactive circle's center, in fractions of the screen. */
export const CIRCLE_AT = { x: 0.75, y: 0.71 } as const

/** The name the demo's bitmap font is installed under. */
export const DEMO_BITMAP_FONT = 'DemoBitmap'

/** The texts' colors, as 0xRRGGBB: what the tests look for in their regions. */
export const TEXT_COLORS = {
  /** The title's fill (white), its stroke (a dark brown, nothing else in the scene is), and the gradient text's ends (yellow to magenta). */
  titleFill: 0xFFFFFF,
  titleStroke: 0x402020,
  gradientStart: 0xFFFF00,
  gradientEnd: 0xFF00FF,
  /** The `BitmapText`'s tint over the font's baked white glyphs. */
  bitmap: 0x00FFFF,
  /** The tap label's fill: white for an even count, yellow for an odd one (so a screenshot sees the re-upload). */
  tapsEven: 0xFFFFFF,
  tapsOdd: 0xFFE040,
} as const

/** A region of the screen, in fractions of its width and height. */
export interface ScreenRegion {
  x: number
  y: number
  width: number
  height: number
}

/**
 * Where each text is drawn, in fractions of the screen (their boxes, with
 * room for the stroke and the shadow): the title and the `BitmapText` along
 * the top right (the title's first two glyphs, the CJK ones, in `cjk`),
 * the tap label in the band right of the orbit and above the circle, and
 * the word-wrapped gradient text at the bottom center (as wide as its
 * widest line: the gradient runs along it).
 */
export const TEXT_REGIONS = {
  title: {
    x: 0.64,
    y: 0.06,
    width: 0.31,
    height: 0.13,
  },
  cjk: {
    x: 0.64,
    y: 0.06,
    width: 0.11,
    height: 0.13,
  },
  bitmap: {
    x: 0.64,
    y: 0.23,
    width: 0.31,
    height: 0.08,
  },
  taps: {
    x: 0.64,
    y: 0.41,
    width: 0.16,
    height: 0.07,
  },
  gradient: {
    x: 0.37,
    y: 0.74,
    width: 0.17,
    height: 0.15,
  },
} as const satisfies Record<string, ScreenRegion>

/** The gradient text: `pixi.js` wraps it onto two lines at its size (`"Gradient"`, `"wraps"`). */
export const GRADIENT_TEXT = 'Gradient wraps'

/** A text's position in whole points, so its pixels land on the target's: crisp at every `@Nx` (a fraction would have the texture sampled between texels). */
function crisp(points: number): number {
  return Math.round(points)
}

/**
 * Builds the scene in `app.stage` (ten children); `onTap` runs when the
 * interactive circle is pressed in PixiJS, and the tap label counts the
 * presses. Returns the cleanup.
 */
export async function buildPixiScene(app: Application, onTap: () => void): Promise<() => void> {
  const w = app.screen.width
  const h = app.screen.height
  const stage = app.stage

  // 1. Animated Graphics: a red rounded rect, a stroked yellow circle around the interactive one, a shape in orbit.
  const red = new Graphics().roundRect(0.03 * w, 0.04 * h, 0.31 * w, 0.33 * h, 12).fill(SCENE_COLORS.redRect)
  const orbit = new Container()
  orbit.position.set(0.5 * w, 0.5 * h)
  const shape = new Graphics().poly([0, -14, 12, 10, -12, 10]).fill(0x3050FF).stroke({ width: 2, color: 0xFFFFFF })
  shape.position.set(0.14 * h, 0)
  orbit.addChild(shape)

  // 2. A PNG sprite, decoded in Rust, blurred by a filter.
  const bitmap = await createImageBitmap(new Blob([
    pngBytes(),
  ]))
  const texture = Texture.from(bitmap)
  const sprite = new Sprite(texture)
  sprite.anchor.set(0.5)
  sprite.position.set(0.5 * w, 0.25 * h)
  const side = Math.min(w, h) * 0.27
  sprite.setSize(side, side)
  sprite.filters = [
    new BlurFilter({ strength: 6, quality: 3 }),
  ]

  // 3. A striped pattern seen through a circular Graphics mask (a stencil).
  const stripes = new Graphics()
  const band = h / 24
  for (let y = 0, i = 0; y < h; y += band, i++) {
    if (i % 2 === 0)
      stripes.rect(0, y, w, band).fill(SCENE_COLORS.stripes)
    else
      stripes.rect(0, y, w, band).fill(0x101010)
  }
  const mask = new Graphics().circle(0.22 * w, 0.71 * h, 0.19 * h).fill(0xFFFFFF)
  stripes.mask = mask

  // 4. The interactive circle: PixiJS hit-tests it and hears its presses.
  const circle = new Graphics().circle(CIRCLE_AT.x * w, CIRCLE_AT.y * h, 0.19 * h).fill(SCENE_COLORS.circle).stroke({ width: 4, color: 0xFFEE00 })
  circle.eventMode = 'static'
  circle.cursor = 'pointer'
  circle.on('pointerover', () => circle.scale.set(1.08))
  circle.on('pointerout', () => circle.scale.set(1))

  // 5. Text, drawn by `pixi.js` into the Rust canvas and uploaded as a texture.
  //    A title in Latin and CJK with a stroke and a drop shadow: the CJK glyphs fall back by script, as in a browser.
  const title = new PixiText({
    text: '你好 PixiJS',
    style: {
      fontFamily: 'Arial',
      fontSize: 20,
      fontWeight: 'bold',
      lineHeight: 26,
      fill: TEXT_COLORS.titleFill,
      stroke: { color: TEXT_COLORS.titleStroke, width: 4 },
      dropShadow: {
        color: 0x000000,
        alpha: 0.6,
        blur: 2,
        distance: 3,
        angle: Math.PI / 2,
      },
    },
  })
  title.position.set(crisp(TEXT_REGIONS.title.x * w), crisp(TEXT_REGIONS.title.y * h))

  //    A horizontal `FillGradient` (left to right across the widest line) over a text word-wrapped onto two lines.
  const gradient = new PixiText({
    text: GRADIENT_TEXT,
    style: {
      fontFamily: 'Arial',
      fontSize: 16,
      fontWeight: 'bold',
      lineHeight: 18,
      wordWrap: true,
      wordWrapWidth: 100,
      fill: new FillGradient({
        start: { x: 0, y: 0 },
        end: { x: 1, y: 0 },
        colorStops: [
          { offset: 0, color: TEXT_COLORS.gradientStart },
          { offset: 1, color: TEXT_COLORS.gradientEnd },
        ],
      }),
    },
  })
  gradient.position.set(crisp(TEXT_REGIONS.gradient.x * w), crisp(TEXT_REGIONS.gradient.y * h))

  //    The tap label: a new text and fill on every press, so its texture is made and uploaded again, live.
  let taps = 0
  const tapsLabel = new PixiText({
    text: 'Taps: 0',
    style: {
      fontFamily: 'Arial',
      fontSize: 14,
      fontWeight: 'bold',
      lineHeight: 16,
      fill: TEXT_COLORS.tapsEven,
    },
  })
  tapsLabel.position.set(crisp(TEXT_REGIONS.taps.x * w), crisp(TEXT_REGIONS.taps.y * h))
  const countTap = () => {
    taps++
    tapsLabel.text = `Taps: ${taps}`
    tapsLabel.style.fill = taps % 2 === 1
      ? TEXT_COLORS.tapsOdd
      : TEXT_COLORS.tapsEven
  }

  //    A bitmap font installed at run time, its glyphs baked through the canvas 2D, and a `BitmapText` tinted in it.
  BitmapFont.install({
    name: DEMO_BITMAP_FONT,
    style: {
      fontFamily: 'Arial',
      fontSize: 16,
      fill: 0xFFFFFF,
    },
    chars: [
      ['a', 'z'],
      ['A', 'Z'],
      ['0', '9'],
      ' ',
      ':',
    ],
  })
  const bitmapText = new BitmapText({
    text: 'Bitmap 123',
    style: {
      fontFamily: DEMO_BITMAP_FONT,
      fontSize: 16,
      fill: TEXT_COLORS.bitmap,
    },
  })
  bitmapText.position.set(crisp(TEXT_REGIONS.bitmap.x * w), crisp(TEXT_REGIONS.bitmap.y * h))

  circle.on('pointerdown', () => {
    onTap()
    countTap()
  })

  stage.addChild(stripes, mask, red, sprite, orbit, circle, title, gradient, tapsLabel, bitmapText)

  const animate = () => {
    orbit.rotation += app.ticker.deltaTime * 0.02
    shape.rotation -= app.ticker.deltaTime * 0.08
  }
  app.ticker.add(animate)

  return () => {
    app.ticker.remove(animate)
    stage.removeChildren()
    stripes.destroy()
    mask.destroy()
    red.destroy()
    orbit.destroy({ children: true })
    circle.destroy()
    sprite.destroy({ texture: true, textureSource: true })
    bitmap.close()
    title.destroy()
    gradient.destroy()
    tapsLabel.destroy()
    bitmapText.destroy()
    BitmapFont.uninstall(DEMO_BITMAP_FONT)
  }
}
