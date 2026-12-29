import type { GestureResponderEvent, Modifiers, MouseEvent as NshMouseEvent, WheelEvent as NshWheelEvent, PressEvent, TouchPoint } from 'nsh'
import { ensurePixiRuntime } from 'nsh-pixijs'
import { beforeAll, expect, test } from 'nsh/test'
import { VirtualCanvas } from '../src/adapter'
import { PixiEventBridge } from '../src/events'
import { parseXML } from '../src/xml'

// The global `PointerEvent` and `WheelEvent` declarations are values (classes
// installed by `ensurePixiRuntime`), not DOM lib type names.
type DomPointerEvent = InstanceType<typeof PointerEvent>
type DomWheelEvent = InstanceType<typeof WheelEvent>

beforeAll(async () => {
  await ensurePixiRuntime()
})

interface CapturedEvent {
  type: string
  event: Event
  target: EventTarget
}

function listen(target: EventTarget, types: string[], captured: CapturedEvent[]): () => void {
  const listeners: [string, (event: Event) => void][] = types.map((type) => {
    const listener = (event: Event) => {
      captured.push({ type, event, target })
    }
    target.addEventListener(type, listener)
    return [type, listener]
  })
  return () => {
    for (const [type, listener] of listeners)
      target.removeEventListener(type, listener)
  }
}

const NO_MODIFIERS: Modifiers = {
  control: false,
  alt: false,
  shift: false,
  platform: false,
  altGraph: false,
}

function modifiers(overrides: Partial<Modifiers> = {}): Modifiers {
  return {
    ...NO_MODIFIERS,
    ...overrides,
  }
}

function press(x: number, y: number, pageX = x, pageY = y, mods = NO_MODIFIERS): PressEvent {
  return {
    position: { x, y },
    pagePosition: { x: pageX, y: pageY },
    modifiers: mods,
    clickCount: 1,
  }
}

function mouse(x: number, y: number, pageX = x, pageY = y, overrides: Partial<NshMouseEvent> = {}): NshMouseEvent {
  return {
    position: { x, y },
    pagePosition: { x: pageX, y: pageY },
    modifiers: NO_MODIFIERS,
    pressedButton: null,
    button: null,
    pointerType: 'mouse',
    pressure: 0,
    tiltX: 0,
    tiltY: 0,
    ...overrides,
  }
}

function wheel(
  x: number,
  y: number,
  pageX: number,
  pageY: number,
  delta: { x: number, y: number },
  options: { deltaMode?: 'points' | 'lines', modifiers?: Modifiers } = {},
): NshWheelEvent {
  return {
    position: { x, y },
    pagePosition: { x: pageX, y: pageY },
    delta,
    deltaMode: options.deltaMode ?? 'points',
    modifiers: options.modifiers ?? NO_MODIFIERS,
  }
}

function touchPoint(identifier: number, x: number, y: number, overrides: Partial<TouchPoint> = {}): TouchPoint {
  return {
    identifier,
    locationX: x,
    locationY: y,
    pageX: x + 100,
    pageY: y + 200,
    target: 42,
    timestamp: 1000 + identifier,
    pointerType: 'touch',
    pressure: 0.5,
    tiltX: 0,
    tiltY: 0,
    eraser: false,
    barrel: false,
    coalesced: [],
    ...overrides,
  }
}

function touchEvent(
  changedTouches: TouchPoint[],
  touches: TouchPoint[] = changedTouches,
  mods = NO_MODIFIERS,
): GestureResponderEvent {
  const primary = changedTouches[0] ?? touches[0]!
  const event = {
    ...primary,
    touches,
    changedTouches,
    modifiers: mods,
    stopPropagation: () => {},
  } as unknown as GestureResponderEvent
  event.nativeEvent = event
  return event
}

test('pointer, mouse and wheel events translate to CSS points at @1x, @2x and @3x', () => {
  for (const resolution of [1, 2, 3]) {
    const width = 160
    const height = 120
    const canvas = new VirtualCanvas({ width: width * resolution, height: height * resolution, resolution })
    const bridge = new PixiEventBridge(canvas)
    bridge.setViewSize(width, height)
    expect(canvas.width).toBe(width * resolution)
    expect(canvas.clientWidth).toBe(width)
    expect(canvas.clientHeight).toBe(height)

    const captured: CapturedEvent[] = []
    const detachCanvas = listen(canvas, [
      'pointerdown',
      'pointerup',
      'pointerover',
      'pointerleave',
      'wheel',
    ], captured)
    const detachDocument = listen(document, ['pointermove'], captured)
    const globalTarget = globalThis as unknown as EventTarget
    const detachGlobal = listen(globalTarget, ['pointerup'], captured)
    try {
      // Press down: client/screen coordinates are view points, independent of pixel ratio.
      bridge.handlers.onPressDown!(press(25.5, 40.25, 100, 200))
      let capture = captured[captured.length - 1]!
      expect(capture.type).toBe('pointerdown')
      expect(capture.target).toBe(canvas)
      let pointer = capture.event as DomPointerEvent
      expect(pointer instanceof PointerEvent).toBe(true)
      expect(pointer.clientX).toBe(25.5)
      expect(pointer.clientY).toBe(40.25)
      expect(pointer.screenX).toBe(25.5)
      expect(pointer.screenY).toBe(40.25)
      expect(pointer.pageX).toBe(100)
      expect(pointer.pageY).toBe(200)
      expect(pointer.pointerId).toBe(1)
      expect(pointer.pointerType).toBe('mouse')
      expect(pointer.button).toBe(0)
      expect(pointer.buttons).toBe(1)
      expect(pointer.pressure).toBe(0.5)
      expect(pointer.isPrimary).toBe(true)
      expect(pointer.composedPath()).toEqual([canvas])
      expect(bridge.lastPointerDown).toEqual({ x: 25.5, y: 40.25, pointerType: 'mouse' })

      // Press up.
      bridge.handlers.onPressUp!(press(30, 45, 130, 230))
      capture = captured[captured.length - 1]!
      expect(capture.type).toBe('pointerup')
      expect(capture.target).toBe(canvas)
      pointer = capture.event as DomPointerEvent
      expect(pointer.clientX).toBe(30)
      expect(pointer.clientY).toBe(45)
      expect(pointer.button).toBe(0)
      expect(pointer.buttons).toBe(0)
      expect(pointer.pressure).toBe(0)

      // Mouse move: bubbles to document, with movement measured in CSS points and pen fields intact.
      bridge.handlers.onMouseMove!(mouse(60, 70, 500, 600, {
        pointerType: 'pen',
        pressedButton: 'left',
        pressure: 0.8,
        tiltX: 12,
        tiltY: -8,
        modifiers: modifiers({ alt: true, platform: true }),
      }))
      capture = captured[captured.length - 1]!
      expect(capture.type).toBe('pointermove')
      expect(capture.target).toBe(document)
      pointer = capture.event as DomPointerEvent
      expect(pointer.clientX).toBe(60)
      expect(pointer.clientY).toBe(70)
      expect(pointer.pageX).toBe(500)
      expect(pointer.pageY).toBe(600)
      expect(pointer.movementX).toBe(30)
      expect(pointer.movementY).toBe(25)
      expect(pointer.pointerType).toBe('pen')
      expect(pointer.button).toBe(-1)
      expect(pointer.buttons).toBe(1)
      expect(pointer.pressure).toBe(0.8)
      expect(pointer.tiltX).toBe(12)
      expect(pointer.tiltY).toBe(-8)
      expect(pointer.altKey).toBe(true)
      expect(pointer.metaKey).toBe(true)
      expect(pointer.composedPath()).toEqual([canvas])

      // Mouse enter/leave.
      bridge.handlers.onMouseEnter!(mouse(5, 15, 105, 215, {
        pointerType: 'pen',
        pressedButton: 'right',
        pressure: 0.75,
        tiltX: 4,
        tiltY: -2,
      }))
      capture = captured[captured.length - 1]!
      expect(capture.type).toBe('pointerover')
      pointer = capture.event as DomPointerEvent
      expect(pointer.clientX).toBe(5)
      expect(pointer.clientY).toBe(15)
      expect(pointer.button).toBe(-1)
      expect(pointer.buttons).toBe(2)
      expect(pointer.pointerType).toBe('pen')
      expect(pointer.pressure).toBe(0.75)
      expect(pointer.tiltX).toBe(4)
      expect(pointer.tiltY).toBe(-2)

      bridge.handlers.onMouseLeave!(mouse(1, 2))
      capture = captured[captured.length - 1]!
      expect(capture.type).toBe('pointerleave')
      pointer = capture.event as DomPointerEvent
      expect(pointer.clientX).toBe(1)
      expect(pointer.clientY).toBe(2)

      // Right button release: left is already handled by onPressUp and is ignored here.
      const beforeAux = captured.length
      bridge.handlers.onMouseUp!(mouse(12, 22, 112, 222, { button: 'left', pointerType: 'mouse' }))
      expect(captured).toHaveLength(beforeAux)
      bridge.handlers.onMouseUp!(mouse(12, 22, 112, 222, { button: 'right', pointerType: 'mouse' }))
      capture = captured[captured.length - 1]!
      expect(capture.type).toBe('pointerup')
      expect(capture.target).toBe(canvas)
      pointer = capture.event as DomPointerEvent
      expect(pointer.button).toBe(2)
      expect(pointer.buttons).toBe(0)
      expect(pointer.pressure).toBe(0)

      // Wheel in lines and points, with modifiers and converted client points.
      bridge.handlers.onWheel!(wheel(15, 25, 115, 225, { x: -4, y: 12 }, {
        deltaMode: 'lines',
        modifiers: modifiers({ control: true }),
      }))
      capture = captured[captured.length - 1]!
      expect(capture.type).toBe('wheel')
      expect(capture.target).toBe(canvas)
      let wheelEvent = capture.event as DomWheelEvent
      expect(wheelEvent instanceof WheelEvent).toBe(true)
      expect(wheelEvent.clientX).toBe(15)
      expect(wheelEvent.clientY).toBe(25)
      expect(wheelEvent.pageX).toBe(115)
      expect(wheelEvent.pageY).toBe(225)
      expect(wheelEvent.deltaX).toBe(-4)
      expect(wheelEvent.deltaY).toBe(12)
      expect(wheelEvent.deltaZ).toBe(0)
      expect(wheelEvent.deltaMode).toBe(1)
      expect(wheelEvent.button).toBe(-1)
      expect(wheelEvent.buttons).toBe(0)
      expect(wheelEvent.ctrlKey).toBe(true)

      bridge.handlers.onWheel!(wheel(16, 26, 116, 226, { x: 1, y: 2 }, { deltaMode: 'points' }))
      wheelEvent = captured[captured.length - 1]!.event as DomWheelEvent
      expect(wheelEvent.deltaMode).toBe(0)

      // The canvas box is in points; setViewSize scales view points to that box.
      bridge.setViewSize(width * 2, height * 2)
      bridge.handlers.onPressDown!(press(20, 30))
      pointer = captured[captured.length - 1]!.event as DomPointerEvent
      expect(pointer.clientX).toBe(10)
      expect(pointer.clientY).toBe(15)
    }
    finally {
      detachCanvas()
      detachDocument()
      detachGlobal()
    }
  }
})

test('multi-touch touches map pointer ids, movement and document/window dispatch', () => {
  const canvas = new VirtualCanvas({ width: 400, height: 200, resolution: 2 })
  const bridge = new PixiEventBridge(canvas)
  bridge.setViewSize(200, 100)

  const captured: CapturedEvent[] = []
  const detachCanvas = listen(canvas, ['pointerdown', 'pointerup'], captured)
  const detachDocument = listen(document, ['pointermove'], captured)
  const globalTarget = globalThis as unknown as EventTarget
  const detachGlobal = listen(globalTarget, ['pointerup'], captured)
  try {
    const finger7 = touchPoint(7, 10, 20)
    bridge.handlers.onTouchStart!(touchEvent([finger7], [finger7]))
    expect(captured).toHaveLength(1)
    let capture = captured[0]!
    expect(capture.type).toBe('pointerdown')
    expect(capture.target).toBe(canvas)
    let pointer = capture.event as DomPointerEvent
    expect(pointer.pointerId).toBe(7)
    expect(pointer.pointerType).toBe('touch')
    expect(pointer.isPrimary).toBe(true)
    expect(pointer.clientX).toBe(10)
    expect(pointer.clientY).toBe(20)
    expect(pointer.button).toBe(0)
    expect(pointer.buttons).toBe(1)

    const finger9 = touchPoint(9, 30, 40)
    bridge.handlers.onTouchStart!(touchEvent([finger9], [finger7, finger9]))
    expect(captured).toHaveLength(2)
    capture = captured[1]!
    pointer = capture.event as DomPointerEvent
    expect(pointer.pointerId).toBe(9)
    expect(pointer.isPrimary).toBe(false)
    expect(pointer.clientX).toBe(30)
    expect(pointer.clientY).toBe(40)

    const finger9Moved = touchPoint(9, 35, 45)
    bridge.handlers.onTouchMove!(touchEvent([finger9Moved], [finger7, finger9Moved]))
    capture = captured[captured.length - 1]!
    expect(capture.type).toBe('pointermove')
    expect(capture.target).toBe(document)
    pointer = capture.event as DomPointerEvent
    expect(pointer.pointerId).toBe(9)
    expect(pointer.clientX).toBe(35)
    expect(pointer.clientY).toBe(45)
    expect(pointer.movementX).toBe(5)
    expect(pointer.movementY).toBe(5)
    expect(pointer.button).toBe(-1)
    expect(pointer.buttons).toBe(1)
    expect(pointer.isPrimary).toBe(false)

    const finger9End = touchPoint(9, 35, 45, { pressure: 0 })
    bridge.handlers.onTouchEnd!(touchEvent([finger9End], [finger7]))
    capture = captured[captured.length - 1]!
    expect(capture.type).toBe('pointerup')
    expect(capture.target).toBe(globalTarget)
    pointer = capture.event as DomPointerEvent
    expect(pointer.pointerId).toBe(9)
    expect(pointer.clientX).toBe(35)
    expect(pointer.clientY).toBe(45)
    expect(pointer.buttons).toBe(0)
    expect(pointer.pressure).toBe(0)

    const finger7End = touchPoint(7, 10, 20, { pressure: 0 })
    bridge.handlers.onTouchEnd!(touchEvent([finger7End], []))
    capture = captured[captured.length - 1]!
    expect(capture.target).toBe(globalTarget)
    pointer = capture.event as DomPointerEvent
    expect(pointer.pointerId).toBe(7)
    expect(pointer.clientX).toBe(10)
    expect(pointer.clientY).toBe(20)

    // A touch's release is also reported by onPressUp at the same place; the
    // duplicate is ignored, while a press elsewhere still dispatches.
    const beforeRepeatRelease = captured.length
    bridge.handlers.onPressUp!(press(10.5, 20.5))
    expect(captured).toHaveLength(beforeRepeatRelease)
    bridge.handlers.onPressUp!(press(80, 90))
    expect(captured).toHaveLength(beforeRepeatRelease + 1)
    expect(captured[captured.length - 1]!.event.type).toBe('pointerup')
  }
  finally {
    detachCanvas()
    detachDocument()
    detachGlobal()
  }

  // A finger's press is reported by onTouchStart first and then by onPressDown
  // at the same place: only the touch's pointerdown is dispatched.
  const otherCanvas = new VirtualCanvas({ width: 100, height: 100 })
  const otherBridge = new PixiEventBridge(otherCanvas)
  otherBridge.setViewSize(100, 100)
  const otherCaptured: CapturedEvent[] = []
  const detachOther = listen(otherCanvas, ['pointerdown'], otherCaptured)
  try {
    const finger = touchPoint(3, 20, 30)
    otherBridge.handlers.onTouchStart!(touchEvent([finger], [finger]))
    otherBridge.handlers.onPressDown!(press(21, 31))
    expect(otherCaptured).toHaveLength(1)
    expect((otherCaptured[0]!.event as DomPointerEvent).pointerId).toBe(3)
    otherBridge.handlers.onPressDown!(press(70, 80))
    expect(otherCaptured).toHaveLength(2)
    expect((otherCaptured[1]!.event as DomPointerEvent).pointerType).toBe('mouse')
  }
  finally {
    detachOther()
  }
})

test('bridged listeners detach cleanly and dispatch to no one after removal', () => {
  const canvas = new VirtualCanvas({ width: 100, height: 100 })
  const bridge = new PixiEventBridge(canvas)
  bridge.setViewSize(100, 100)

  // The bridge itself registers no persistent listeners: dispatching before any
  // listener is attached reaches no one.
  const beforeAttach: CapturedEvent[] = []
  const probe = listen(canvas, ['pointerdown'], beforeAttach)
  probe()
  bridge.handlers.onPressDown!(press(10, 10))
  expect(beforeAttach).toHaveLength(0)

  const captured: CapturedEvent[] = []
  const detachCanvas = listen(canvas, ['pointerdown', 'pointerup', 'wheel'], captured)
  const detachDocument = listen(document, ['pointermove'], captured)
  const globalTarget = globalThis as unknown as EventTarget
  const detachGlobal = listen(globalTarget, ['pointerup'], captured)
  try {
    bridge.handlers.onPressDown!(press(10, 20))
    bridge.handlers.onMouseMove!(mouse(30, 40))
    bridge.handlers.onWheel!(wheel(5, 6, 5, 6, { x: 1, y: 2 }))
    const finger = touchPoint(4, 15, 25)
    bridge.handlers.onTouchStart!(touchEvent([finger], [finger]))
    bridge.handlers.onTouchEnd!(touchEvent([
      touchPoint(4, 15, 25, { pressure: 0 }),
    ], []))
    expect(captured.map(item => item.type)).toEqual([
      'pointerdown',
      'pointermove',
      'wheel',
      'pointerdown',
      'pointerup',
    ])
    const count = captured.length

    detachCanvas()
    detachDocument()
    detachGlobal()
    bridge.handlers.onPressDown!(press(50, 60))
    bridge.handlers.onMouseMove!(mouse(70, 80))
    bridge.handlers.onWheel!(wheel(9, 9, 9, 9, { x: 3, y: 4 }))
    const finger2 = touchPoint(5, 55, 65)
    bridge.handlers.onTouchStart!(touchEvent([finger2], [finger2]))
    bridge.handlers.onTouchEnd!(touchEvent([
      touchPoint(5, 55, 65, { pressure: 0 }),
    ], []))
    expect(captured).toHaveLength(count)

    // Attaching again works with no stale state left behind on the targets.
    const reattached: CapturedEvent[] = []
    const detachCanvas2 = listen(canvas, ['pointerdown'], reattached)
    try {
      bridge.handlers.onPressDown!(press(12, 34))
      expect(reattached).toHaveLength(1)
      expect((reattached[0]!.event as DomPointerEvent).clientX).toBe(12)
      expect((reattached[0]!.event as DomPointerEvent).clientY).toBe(34)
    }
    finally {
      detachCanvas2()
    }
  }
  finally {
    detachCanvas()
    detachDocument()
    detachGlobal()
  }
})

const BITMAP_FONT_XML = `<?xml version="1.0" encoding="UTF-8"?>
<!-- A PixiJS BitmapFont .fnt XML -->
<font>
  <info face="Arial &amp; &quot;Friends&quot; &lt;3&gt;" size="32" bold="0" italic="0" unicode="1"/>
  <common lineHeight="32" base="26" scaleW="256" scaleH="256" pages="1"/>
  <pages>
    <page id="0" file="font.png"/>
  </pages>
  <chars count="2">
    <char id="65" x="0" y="0" width="16" height="20" xoffset="0" yoffset="0" xadvance="18" page="0" chnl="15"/>
    <char id="66" x="16" y="0" width="16" height="20" xoffset="1" yoffset="2" xadvance="18" page="0" chnl="15"/>
  </chars>
</font>
`

test('parseXML reads a realistic PixiJS BitmapFont document with DOM-like access', () => {
  const document = parseXML(BITMAP_FONT_XML)
  const font = document.documentElement
  expect(font.nodeType).toBe(1)
  expect(font.tagName).toBe('font')
  expect(font.parentNode).toBeNull()
  expect(document.getElementsByTagName('font')).toEqual([font])
  expect(document.getElementsByTagName('*').map(element => element.tagName)).toEqual([
    'font',
    'info',
    'common',
    'pages',
    'page',
    'chars',
    'char',
    'char',
  ])

  expect(font.children.map(child => child.tagName)).toEqual(['info', 'common', 'pages', 'chars'])
  expect(font.childNodes.length).toBeGreaterThan(font.children.length)
  expect(font.childNodes.every(child => child.parentNode === font)).toBe(true)
  expect(font.childNodes.some(child => child.nodeType === 3 && /^\s+$/.test(child.textContent))).toBe(true)

  const info = document.getElementsByTagName('info')[0]!
  expect(info.getAttribute('face')).toBe('Arial & "Friends" <3>')
  expect(info.getAttribute('size')).toBe('32')
  expect(info.getAttribute('missing')).toBeNull()
  expect(info.hasAttribute('unicode')).toBe(true)
  expect(info.hasAttribute('missing')).toBe(false)
  expect(info.attributes.unicode).toBe('1')

  const common = document.getElementsByTagName('common')[0]!
  expect(common.getAttribute('lineHeight')).toBe('32')
  expect(common.getAttribute('pages')).toBe('1')

  const pages = document.getElementsByTagName('pages')[0]!
  expect(pages.children).toHaveLength(1)
  const page = document.getElementsByTagName('page')[0]!
  expect(page.parentNode).toBe(pages)
  expect(pages.parentNode).toBe(font)
  expect(page.getAttribute('file')).toBe('font.png')
  expect(page.children).toHaveLength(0)
  expect(page.childNodes).toHaveLength(0)
  expect(page.textContent).toBe('')

  const chars = document.getElementsByTagName('chars')[0]!
  expect(chars.getAttribute('count')).toBe('2')
  expect(font.getElementsByTagName('char')).toHaveLength(2)
  const [charA, charB] = document.getElementsByTagName('char')
  expect(charA!.parentNode).toBe(chars)
  expect(charA!.getAttribute('id')).toBe('65')
  expect(charA!.getAttribute('width')).toBe('16')
  expect(charA!.getAttribute('height')).toBe('20')
  expect(charA!.getAttribute('xadvance')).toBe('18')
  expect(charB!.getAttribute('id')).toBe('66')
  expect(charB!.getAttribute('xoffset')).toBe('1')
  expect(charB!.getAttribute('yoffset')).toBe('2')
})

test('parseXML decodes entities, mixed content, CDATA, comments and the prolog', () => {
  const xml = `<?xml version="1.0" encoding="UTF-8"?>
<!-- leading comment -->
<?xml-stylesheet type="text/xsl" href="font.xsl"?>
<root attr="&amp;&lt;&gt;&quot;&apos; &#65;&#x42;&#x43;" empty="" single='&apos;quoted&apos;'>left &amp; <em>mid</em> right<child>one<![CDATA[<raw & stuff>]]>two</child><empty/><self-closing attr="value"/></root>
<!-- trailing comment -->`

  const document = parseXML(xml)
  const root = document.documentElement
  expect(root.tagName).toBe('root')
  expect(root.getAttribute('attr')).toBe('&<>"\' ABC')
  expect(root.getAttribute('empty')).toBe('')
  expect(root.hasAttribute('empty')).toBe(true)
  expect(root.getAttribute('single')).toBe('\'quoted\'')
  expect(document.getElementsByTagName('*').map(element => element.tagName)).toEqual([
    'root',
    'em',
    'child',
    'empty',
    'self-closing',
  ])

  expect(root.children.map(child => child.tagName)).toEqual(['em', 'child', 'empty', 'self-closing'])
  expect(root.childNodes.map(node => node.nodeType)).toEqual([3, 1, 3, 1, 1, 1])
  expect(root.childNodes[0]!.textContent).toBe('left & ')
  expect(root.childNodes[2]!.textContent).toBe(' right')
  expect(root.textContent).toBe('left & mid rightone<raw & stuff>two')

  const em = root.getElementsByTagName('em')[0]!
  expect(em.textContent).toBe('mid')
  expect(em.parentNode).toBe(root)
  const child = root.getElementsByTagName('child')[0]!
  expect(child.childNodes.map(node => node.nodeType)).toEqual([3, 3, 3])
  expect(child.childNodes.map(node => node.textContent)).toEqual(['one', '<raw & stuff>', 'two'])
  expect(child.textContent).toBe('one<raw & stuff>two')

  const empty = root.getElementsByTagName('empty')[0]!
  expect(empty.children).toHaveLength(0)
  expect(empty.childNodes).toHaveLength(0)
  expect(empty.textContent).toBe('')
  expect(root.getElementsByTagName('self-closing')[0]!.getAttribute('attr')).toBe('value')

  const withDoctype = parseXML('<!DOCTYPE root SYSTEM "root.dtd"><root x="1"/>')
  expect(withDoctype.documentElement.tagName).toBe('root')
  expect(withDoctype.documentElement.getAttribute('x')).toBe('1')
})

test('parseXML rejects empty, malformed and non-string input with clear errors', () => {
  expect(() => parseXML('')).toThrow(SyntaxError)
  expect(() => parseXML('')).toThrow(/no root element/)
  expect(() => parseXML('   \n\t')).toThrow(/no root element/)
  expect(() => parseXML('<?xml version="1.0"?><!-- only comments -->')).toThrow(/no root element/)
  expect(() => parseXML(42 as unknown as string)).toThrow(TypeError)
  expect(() => parseXML(null as unknown as string)).toThrow(/XML text is a string/)

  expect(() => parseXML('<a><b></b>')).toThrow(SyntaxError)
  expect(() => parseXML('<a><b></b>')).toThrow(/<\/a> is missing/)
  expect(() => parseXML('<a><b></a></b>')).toThrow(/<\/a> closes <b>/)
  expect(() => parseXML('<a attr="unterminated></a>')).toThrow(/not closed/)
  expect(() => parseXML('<a')).toThrow(/<a is not closed/)
  expect(() => parseXML('<a/><b/>')).toThrow(/after the root element/)
  expect(() => parseXML('<a></a> trailing')).toThrow(/after the root element/)
  expect(() => parseXML('<a>&unknown;</a>')).toThrow(/undeclared entity &unknown;/)
  expect(() => parseXML('<a attr="&unknown;"/>')).toThrow(/undeclared entity &unknown;/)
  expect(() => parseXML('<a>&#x110000;</a>')).toThrow(SyntaxError)
  expect(() => parseXML('<!-- never closed')).toThrow(/comment is not closed/)
  expect(() => parseXML('<a/><!-- never closed')).toThrow(/comment is not closed/)
  expect(() => parseXML('</a>')).toThrow(SyntaxError)
})

test('a DIV made by document.createElement parses SVG fragments and queries them, and DOMParser answers a document', () => {
  interface ElementLike {
    readonly nodeName: string
    readonly tagName: string
    readonly id: string
    readonly children: readonly ElementLike[]
    readonly firstElementChild: ElementLike | null
    getAttribute: (name: string) => string | null
    querySelector: (selector: string) => ElementLike | null
    querySelectorAll: (selector: string) => readonly ElementLike[]
    innerHTML: string
  }
  const div = document.createElement('div') as unknown as ElementLike
  div.innerHTML = `
    <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16">
      <defs>
        <linearGradient id="g1" gradientUnits="userSpaceOnUse">
          <stop offset="0" stop-color="red"/>
        </linearGradient>
      </defs>
      <g fill="#ff0000">
        <-- an HTML-style bogus comment the parser tolerates -->
        <path id="p1" d="M0 0h10v10H0z"/>
      </g>
    </svg>`
  const svg = div.querySelector('svg')
  expect(svg).not.toBeNull()
  expect(svg!.nodeName.toLowerCase()).toBe('svg')
  expect(svg!.getAttribute('width')).toBe('16')
  expect(svg!.firstElementChild?.nodeName.toLowerCase()).toBe('defs')
  expect(svg!.querySelectorAll('stop')).toHaveLength(1)
  expect(svg!.querySelector('#g1')?.getAttribute('gradientUnits')).toBe('userSpaceOnUse')
  expect(svg!.querySelector('.nothing')).toBeNull()
  const group = svg!.children[1]!
  expect(group.id).toBe('')
  expect(group.children).toHaveLength(1)
  expect(group.children[0]!.id).toBe('p1')
  expect(group.querySelector('path')?.getAttribute('fill')).toBeNull()
  expect(svg!.querySelector('#p1')?.getAttribute('d')).toBe('M0 0h10v10H0z')
  // The serialized innerHTML keeps the parsed markup.
  expect(div.innerHTML).toContain('<path id="p1" d="M0 0h10v10H0z"/>')

  const parser = new (globalThis as unknown as { DOMParser: new () => { parseFromString: (text: string) => { documentElement: ElementLike, getElementsByTagName: (name: string) => readonly ElementLike[] } } }).DOMParser()
  const parsed = parser.parseFromString('<root><item a="1"/></root>')
  expect(parsed.documentElement.tagName).toBe('root')
  expect(parsed.getElementsByTagName('item')[0]!.getAttribute('a')).toBe('1')

  // A video element `pixi.js` probes for codecs plays none, without throwing.
  const video = document.createElement('video') as unknown as { canPlayType: (type: string) => string }
  expect(video.canPlayType('video/mp4')).toBe('')
})
