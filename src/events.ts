// The bridge from NSH's view events to `pixi.js`: a `<PixiSurfaceView>`
// (or any `<View>`) hears presses, the mouse, the wheel and touches as NSH
// reports them (`onPressDown`, `onMouseMove`, `onWheel`, `onTouchStart`...);
// the `EventSystem` of `pixi.js` listens for the DOM's (`pointerdown` on the
// canvas, `pointermove` on the document, `pointerup` on the window, `wheel`
// on the canvas). The bridge turns one into the other: synthetic
// `PointerEvent`s and `WheelEvent`s (the classes of `bootstrap.ts`), at the
// canvas's client coordinates, dispatched where `pixi.js` listens.
//
// The coordinates are exact: an NSH event's `position` is in the view's
// points, the canvas's box (`getBoundingClientRect()`) is the view's size in
// points, and `pixi.js` maps a client point to its screen through
// `canvas.width / rect.width / resolution`, which is 1 here at any `@1x`,
// `@2x` or `@3x`: the canvas is `resolution` pixels a point of its box. A
// point pressed on the view is the point `pixi.js` hit-tests.

import type { GestureResponderEvent, Modifiers, MouseEvent as NshMouseEvent, WheelEvent as NshWheelEvent, PressEvent } from 'nsh'
import type { VirtualCanvas } from './adapter'
import { globalEventTarget, PointerEvent, WheelEvent } from './bootstrap'

/** A point in NSH's view (its points), with where it is in the root view. */
interface NshPoint {
  position: { x: number, y: number }
  pagePosition: { x: number, y: number }
}

/** The handlers of the view the canvas is in, to spread onto it: `<PixiSurfaceView {...bridge.handlers} />`. */
export interface PixiEventHandlers {
  onPress?: (e: PressEvent) => void
  onPressDown?: (e: PressEvent) => void
  onPressUp?: (e: PressEvent) => void
  onMouseEnter?: (e: NshMouseEvent) => void
  onMouseMove?: (e: NshMouseEvent) => void
  onMouseLeave?: (e: NshMouseEvent) => void
  onMouseUp?: (e: NshMouseEvent) => void
  onWheel?: (e: NshWheelEvent) => void
  onTouchStart?: (e: GestureResponderEvent) => void
  onTouchMove?: (e: GestureResponderEvent) => void
  onTouchEnd?: (e: GestureResponderEvent) => void
  onTouchCancel?: (e: GestureResponderEvent) => void
}

/** A DOM button: 0 left, 1 middle, 2 right, 3 back, 4 forward. */
function domButton(button: NonNullable<NshMouseEvent['button']>): number {
  switch (button) {
    case 'left': return 0
    case 'middle': return 1
    case 'right': return 2
    case 'back': return 3
    case 'forward': return 4
  }
}

/** The DOM `buttons` bit of a button held: 1 left, 2 right, 4 middle, 8 back, 16 forward. */
function domButtonsHeld(button: NshMouseEvent['pressedButton']): number {
  switch (button) {
    case 'left': return 1
    case 'right': return 2
    case 'middle': return 4
    case 'back': return 8
    case 'forward': return 16
    default: return 0
  }
}

function modifiersOf(modifiers: Modifiers): EventModifierInit {
  return {
    ctrlKey: modifiers.control,
    altKey: modifiers.alt,
    shiftKey: modifiers.shift,
    metaKey: modifiers.platform,
  }
}

/** The state of a pointer the bridge keeps between its events. */
interface PointerState {
  x: number
  y: number
  down: boolean
}

/**
 * The bridge for one canvas: its `handlers` go on the NSH view the canvas is
 * shown in, and `setViewSize` tells it the view's size in points whenever it
 * is laid out (the canvas's client points are the view's, 1:1 when the two
 * agree, scaled when the view's points are not whole pixels).
 */
export class PixiEventBridge {
  readonly handlers: PixiEventHandlers
  private viewWidth = 1
  private viewHeight = 1
  /** The pointers seen, by id: where each was, and whether it is down. */
  private readonly pointers = new Map<number, PointerState>()
  /** A finger's press NSH reports twice, as a touch and as a press: the touch's pointerdown, to skip the press's. */
  private touchPress: { x: number, y: number, at: number } | undefined
  private touchRelease: { x: number, y: number, at: number } | undefined
  /** The last pointerdown the bridge dispatched, for a test to read. */
  lastPointerDown: { x: number, y: number, pointerType: string } | undefined

  constructor(readonly canvas: VirtualCanvas) {
    this.handlers = {
      // Nothing of its own: a press is the `pointerdown` and `pointerup` above, already heard. Declared so
      // the view is one that hears presses (the test agent's `press` looks for `onPress`, and so does what
      // the platform shows as pressable).
      onPress: () => {},
      onPressDown: (e) => {
        // A finger's: reported by onTouchStart first (it is the target's own), then here.
        if (this.touchPress !== undefined && this.isRepeat(e, this.touchPress))
          return
        this.pointer('pointerdown', this.clientPoint(e), {
          pointerType: 'mouse',
          button: 0,
          buttons: 1,
          pressure: 0.5,
        })
      },
      onPressUp: (e) => {
        if (this.touchRelease !== undefined && this.isRepeat(e, this.touchRelease))
          return
        this.pointer('pointerup', this.clientPoint(e), {
          pointerType: 'mouse',
          button: 0,
          buttons: 0,
          pressure: 0,
        })
      },
      onMouseEnter: (e) => {
        this.pointer('pointerover', this.clientPoint(e), {
          pointerType: e.pointerType,
          button: -1,
          buttons: domButtonsHeld(e.pressedButton),
          pressure: e.pressure,
          tiltX: e.tiltX,
          tiltY: e.tiltY,
          modifiers: e.modifiers,
        })
      },
      onMouseMove: (e) => {
        this.pointer('pointermove', this.clientPoint(e), {
          pointerType: e.pointerType,
          button: -1,
          buttons: domButtonsHeld(e.pressedButton),
          pressure: e.pressure,
          tiltX: e.tiltX,
          tiltY: e.tiltY,
          modifiers: e.modifiers,
          to: 'document',
        })
      },
      onMouseLeave: (e) => {
        this.pointer('pointerleave', this.clientPoint(e), {
          pointerType: e.pointerType,
          button: -1,
          buttons: domButtonsHeld(e.pressedButton),
          pressure: e.pressure,
          tiltX: e.tiltX,
          tiltY: e.tiltY,
          modifiers: e.modifiers,
        })
      },
      onMouseUp: (e) => {
        // The primary button's release is onPressUp's; another button's is this one's.
        if (e.button === 'left' || e.button === null)
          return
        this.pointer('pointerup', this.clientPoint(e), {
          pointerType: e.pointerType,
          button: domButton(e.button),
          buttons: 0,
          pressure: 0,
          tiltX: e.tiltX,
          tiltY: e.tiltY,
          modifiers: e.modifiers,
        })
      },
      onWheel: (e) => {
        this.wheel(e)
      },
      onTouchStart: e => this.touches(e, 'pointerdown'),
      onTouchMove: e => this.touches(e, 'pointermove'),
      onTouchEnd: e => this.touches(e, 'pointerup'),
      onTouchCancel: e => this.touches(e, 'pointercancel'),
    }
  }

  /** The size in points of the view the canvas is in, once laid out. */
  setViewSize(width: number, height: number): void {
    this.viewWidth = width > 0
      ? width
      : 1
    this.viewHeight = height > 0
      ? height
      : 1
  }

  /** The handlers, as props to spread on the view. */
  get props(): PixiEventHandlers {
    return this.handlers
  }

  /** A point of the view as a client point of the canvas: the canvas's screen points. */
  private clientPoint(point: NshPoint): { x: number, y: number, pageX: number, pageY: number } {
    return {
      x: point.position.x * (this.canvas.clientWidth / this.viewWidth),
      y: point.position.y * (this.canvas.clientHeight / this.viewHeight),
      pageX: point.pagePosition.x,
      pageY: point.pagePosition.y,
    }
  }

  /** Whether `e` is the press NSH reports again for a touch just seen at the same place. */
  private isRepeat(e: NshPoint, seen: { x: number, y: number, at: number }): boolean {
    return Math.abs(e.position.x - seen.x) <= 3 && Math.abs(e.position.y - seen.y) <= 3 && performance.now() - seen.at < 500
  }

  /** The fingers of a touch event as pointer events; a mouse button reported as a touch is left to the press and mouse handlers. */
  private touches(e: GestureResponderEvent, type: 'pointerdown' | 'pointermove' | 'pointerup' | 'pointercancel'): void {
    if (e.pointerType === 'mouse')
      return
    const changed = e.changedTouches.length > 0
      ? e.changedTouches
      : [e]
    for (const touch of changed) {
      const id = touch.identifier
      const state = this.pointerState(id, touch.locationX, touch.locationY)
      const point = {
        position: { x: touch.locationX, y: touch.locationY },
        pagePosition: { x: touch.pageX, y: touch.pageY },
      }
      const common = {
        pointerId: id,
        pointerType: touch.pointerType,
        isPrimary: e.touches.length <= 1,
        pressure: touch.pressure,
        tiltX: touch.tiltX,
        tiltY: touch.tiltY,
        modifiers: e.modifiers,
      }
      switch (type) {
        case 'pointerdown':
          state.down = true
          this.touchPress = {
            x: touch.locationX,
            y: touch.locationY,
            at: performance.now(),
          }
          this.touchRelease = undefined
          this.pointer(type, this.clientPoint(point), { ...common, button: 0, buttons: 1 })
          break
        case 'pointermove':
          this.pointer(type, this.clientPoint(point), {
            ...common,
            button: -1,
            buttons: state.down ? 1 : 0,
            to: 'document',
          })
          break
        case 'pointerup':
          state.down = false
          this.touchPress = undefined
          this.touchRelease = {
            x: touch.locationX,
            y: touch.locationY,
            at: performance.now(),
          }
          this.pointer(type, this.clientPoint(point), {
            ...common,
            button: 0,
            buttons: 0,
            pressure: 0,
            to: 'window',
          })
          break
        case 'pointercancel':
          state.down = false
          this.touchPress = undefined
          this.pointer(type, this.clientPoint(point), {
            ...common,
            button: 0,
            buttons: 0,
            pressure: 0,
            to: 'window',
          })
          break
      }
    }
  }

  private pointerState(id: number, x: number, y: number): PointerState {
    let state = this.pointers.get(id)
    if (state === undefined) {
      state = { x, y, down: false }
      this.pointers.set(id, state)
    }
    return state
  }

  /**
   * Dispatches a pointer event at a client point of the canvas, to the
   * canvas, to the document (as a browser's moves bubble: `pixi.js` listens
   * for `pointermove` there) or to the window (`pointerup`, released
   * wherever the pointer is by then), with the canvas as its propagation
   * path, so that the `EventSystem` sees the canvas as the target.
   */
  private pointer(
    type: 'pointerdown' | 'pointermove' | 'pointerup' | 'pointerover' | 'pointerleave' | 'pointercancel',
    at: { x: number, y: number, pageX: number, pageY: number },
    options: {
      pointerType: string
      button: number
      buttons: number
      pressure: number
      pointerId?: number
      isPrimary?: boolean
      tiltX?: number
      tiltY?: number
      modifiers?: Modifiers
      to?: 'canvas' | 'document' | 'window'
    },
  ): void {
    const id = options.pointerId ?? 1
    const state = this.pointerState(id, at.x, at.y)
    const event = new PointerEvent(type, {
      bubbles: true,
      cancelable: type !== 'pointermove' && type !== 'pointerover' && type !== 'pointerleave',
      composed: true,
      pointerId: id,
      pointerType: options.pointerType,
      isPrimary: options.isPrimary ?? options.pointerId === undefined,
      width: 1,
      height: 1,
      pressure: options.pressure,
      tiltX: options.tiltX ?? 0,
      tiltY: options.tiltY ?? 0,
      button: options.button,
      buttons: options.buttons,
      clientX: at.x,
      clientY: at.y,
      screenX: at.x,
      screenY: at.y,
      pageX: at.pageX,
      pageY: at.pageY,
      movementX: type === 'pointermove'
        ? at.x - state.x
        : 0,
      movementY: type === 'pointermove'
        ? at.y - state.y
        : 0,
      ...modifiersOf(options.modifiers ?? {
        control: false,
        alt: false,
        shift: false,
        platform: false,
        altGraph: false,
      }),
      path: [this.canvas],
    })
    state.x = at.x
    state.y = at.y
    if (type === 'pointerdown')
      this.lastPointerDown = { x: at.x, y: at.y, pointerType: options.pointerType }
    const target = options.to === 'window'
      ? globalEventTarget()
      : options.to === 'document'
        ? document
        : this.canvas
    if (target === undefined)
      throw new Error('nsh-pixijs: the runtime is not installed (await ensurePixiRuntime() before dispatching pointer events)')
    target.dispatchEvent(event)
  }

  /** A wheel over the view, as the DOM's `wheel` on the canvas. */
  private wheel(e: NshWheelEvent): void {
    const at = this.clientPoint(e)
    const event = new WheelEvent('wheel', {
      bubbles: true,
      cancelable: true,
      composed: true,
      deltaMode: e.deltaMode === 'lines'
        ? 1
        : 0,
      deltaX: e.delta.x,
      deltaY: e.delta.y,
      deltaZ: 0,
      clientX: at.x,
      clientY: at.y,
      screenX: at.x,
      screenY: at.y,
      pageX: at.pageX,
      pageY: at.pageY,
      button: -1,
      buttons: 0,
      ...modifiersOf(e.modifiers),
    })
    this.canvas.dispatchEvent(event)
  }
}
