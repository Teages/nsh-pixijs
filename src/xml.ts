// A small XML parser for `DOMAdapter.parseXML()`: what `pixi.js` reads of a
// document it parses itself (a BitmapFont `.fnt`/`.xml`: `getElementsByTagName`,
// `getAttribute`, the text of a node), without a DOM. Well-formed XML is
// returned as a minimal document (`XmlDocument`, an `XmlElement` tree with the
// DOM's names for what it has: `documentElement`, `tagName`, `attributes`,
// `childNodes`, `textContent`, `getElementsByTagName`); malformed XML throws a
// `SyntaxError` naming where it went wrong, where a browser's `DOMParser`
// would return a document with a `<parsererror>`.

/** A node of the tree: an element or text. */
export type XmlNode = XmlElement | XmlText

/** An element: its tag, its attributes and its children. */
export interface XmlElement {
  readonly nodeType: 1
  /** The tag as written (XML keeps its case). */
  readonly tagName: string
  readonly attributes: Readonly<Record<string, string>>
  readonly childNodes: readonly XmlNode[]
  /** The child elements. */
  readonly children: readonly XmlElement[]
  /** The tag as the DOM's `nodeName` reports it (`tagName` here). */
  readonly nodeName: string
  /** The tag without its namespace prefix. */
  readonly localName: string
  /** The `id` attribute, or `''`. */
  readonly id: string
  readonly firstChild: XmlNode | null
  readonly firstElementChild: XmlElement | null
  parentNode: XmlElement | null
  /** An attribute's value, or `null` when it is not set (as the DOM's). */
  getAttribute: (name: string) => string | null
  /** Whether the attribute is set. */
  hasAttribute: (name: string) => boolean
  /** The element and its descendants with `tagName`, in document order (`*`: every element). */
  getElementsByTagName: (tagName: string) => XmlElement[]
  /** The first descendant matching a simple selector (`tag`, `#id`, `.class`, combined); `null` when none. */
  querySelector: (selector: string) => XmlElement | null
  /** The descendants matching `selector` (comma-separated simple selectors), in document order. */
  querySelectorAll: (selector: string) => XmlElement[]
  /** The text of the element's descendants, concatenated. */
  readonly textContent: string
}

/** Text in the tree. */
export interface XmlText {
  readonly nodeType: 3
  readonly textContent: string
  parentNode: XmlElement | null
}

/** A document: its root element, and the elements of the whole tree by tag. */
export interface XmlDocument {
  readonly documentElement: XmlElement
  getElementsByTagName: (tagName: string) => XmlElement[]
}

class Element implements XmlElement {
  readonly nodeType = 1 as const
  readonly childNodes: XmlNode[] = []
  readonly children: XmlElement[] = []
  parentNode: XmlElement | null = null

  constructor(
    readonly tagName: string,
    readonly attributes: Readonly<Record<string, string>>,
  ) {}

  get nodeName(): string {
    return this.tagName
  }

  get localName(): string {
    const colon = this.tagName.indexOf(':')
    return colon < 0
      ? this.tagName
      : this.tagName.slice(colon + 1)
  }

  get id(): string {
    return this.attributes.id ?? ''
  }

  get firstChild(): XmlNode | null {
    return this.childNodes[0] ?? null
  }

  get firstElementChild(): XmlElement | null {
    return this.children[0] ?? null
  }

  appendChild(child: XmlNode): void {
    child.parentNode = this
    this.childNodes.push(child)
    if (child.nodeType === 1)
      this.children.push(child)
  }

  getAttribute(name: string): string | null {
    return Object.hasOwn(this.attributes, name)
      ? this.attributes[name]
      : null
  }

  hasAttribute(name: string): boolean {
    return Object.hasOwn(this.attributes, name)
  }

  getElementsByTagName(tagName: string): XmlElement[] {
    return descendants(this, tagName)
  }

  querySelector(selector: string): XmlElement | null {
    return this.querySelectorAll(selector)[0] ?? null
  }

  querySelectorAll(selector: string): XmlElement[] {
    const selectors = selector.split(',').map(part => part.trim()).filter(part => part.length > 0)
    if (selectors.length === 0)
      return []
    const found: XmlElement[] = []
    const visit = (node: XmlElement) => {
      for (const child of node.children) {
        if (selectors.some(part => matchesSelector(child, part)))
          found.push(child)
        visit(child)
      }
    }
    visit(this)
    return found
  }

  get textContent(): string {
    let text = ''
    for (const child of this.childNodes)
      text += child.textContent
    return text
  }
}

/** Whether `element` matches a simple selector: a tag name, `#id`, `.class`, or several combined. */
function matchesSelector(element: XmlElement, selector: string): boolean {
  if (selector === '*')
    return true
  let rest = selector
  const tag = /^[a-z_][\w:-]*/i.exec(rest)
  if (tag !== null) {
    if (element.tagName.toLowerCase() !== tag[0].toLowerCase())
      return false
    rest = rest.slice(tag[0].length)
  }
  while (rest.length > 0) {
    if (rest[0] === '#') {
      const id = /^#([\w-]+)/.exec(rest)
      if (id === null || element.id !== id[1])
        return false
      rest = rest.slice(id[0].length)
    }
    else if (rest[0] === '.') {
      const cls = /^\.([\w-]+)/.exec(rest)
      if (cls === null)
        return false
      const classes = (element.attributes.class ?? '').split(/\s+/)
      if (!classes.includes(cls[1]!))
        return false
      rest = rest.slice(cls[0].length)
    }
    else {
      return false
    }
  }
  return rest.length === 0
}

/** An HTML `div` over the XML parser: `innerHTML` sets its children, `querySelector` finds them. */
export interface XmlDivElement extends XmlElement {
  innerHTML: string
}

class DivElement extends Element implements XmlDivElement {
  constructor() {
    super('div', {})
  }

  get innerHTML(): string {
    return this.childNodes.map(serializeNode).join('')
  }

  set innerHTML(html: string) {
    this.childNodes.length = 0
    this.children.length = 0
    const text = String(html)
    if (text.length === 0)
      return
    const fragment = parseXML(`<div>${text}</div>`, true)
    for (const child of [...fragment.documentElement.childNodes])
      this.appendChild(child)
  }
}

/** A standalone `div` element (`document.createElement('div')`), whose `innerHTML` parses HTML/SVG fragments. */
export function createXmlDivElement(): XmlDivElement {
  return new DivElement()
}

function serializeNode(node: XmlNode): string {
  if (node.nodeType === 3)
    return node.textContent
  const attributes = Object.entries(node.attributes)
    .map(([name, value]) => ` ${name}="${value.replaceAll('&', '&amp;').replaceAll('"', '&quot;')}"`)
    .join('')
  if (node.children.length === 0 && node.textContent.length === 0)
    return `<${node.tagName}${attributes}/>`
  return `<${node.tagName}${attributes}>${node.childNodes.map(serializeNode).join('')}</${node.tagName}>`
}

class Text implements XmlText {
  readonly nodeType = 3 as const
  parentNode: XmlElement | null = null

  constructor(readonly textContent: string) {}
}

/** The descendants of `element` with `tagName` (`*`: all), in document order. */
function descendants(element: XmlElement, tagName: string): XmlElement[] {
  const found: XmlElement[] = []
  const visit = (node: XmlElement) => {
    for (const child of node.children) {
      if (tagName === '*' || child.tagName === tagName)
        found.push(child)
      visit(child)
    }
  }
  visit(element)
  return found
}

const ENTITIES: Readonly<Record<string, string>> = {
  amp: '&',
  lt: '<',
  gt: '>',
  quot: '"',
  apos: '\'',
}

/** The entities of XML, and the numeric ones. */
function decodeEntities(text: string, at: number): string {
  return text.replace(/&(#x[0-9a-fA-F]+|#\d+|\w+);/g, (entity, name: string) => {
    if (name[0] !== '#')
      return ENTITIES[name] ?? unknownEntity(entity, at)
    const code = name[1] === 'x' || name[1] === 'X'
      ? Number.parseInt(name.slice(2), 16)
      : Number.parseInt(name.slice(1), 10)
    if (!Number.isFinite(code) || code > 0x10FFFF)
      return unknownEntity(entity, at)
    return String.fromCodePoint(code)
  })
}

function unknownEntity(entity: string, at: number): string {
  throw new SyntaxError(`parseXML: undeclared entity ${entity} at offset ${at}`)
}

/**
 * Parses well-formed XML: the prolog, comments, a doctype, CDATA, elements
 * with single- or double-quoted attributes, and text with its entities
 * decoded. Mixed content keeps its order in `childNodes`.
 */
export function parseXML(xml: string, lenient = false): XmlDocument {
  if (typeof xml !== 'string')
    throw new TypeError(`parseXML: XML text is a string, not ${typeof xml}`)
  const parser = new Parser(xml, lenient)
  parser.skipProlog()
  if (parser.done())
    throw new SyntaxError('parseXML: no root element')
  const root = parser.element()
  parser.skipMisc()
  if (!parser.done())
    throw new SyntaxError(`parseXML: unexpected ${JSON.stringify(parser.rest().slice(0, 20))} after the root element at offset ${parser.at}`)
  return {
    documentElement: root,
    getElementsByTagName: (tagName: string) => (tagName === '*' || root.tagName === tagName
      ? [
          root,
          ...descendants(root, tagName),
        ]
      : descendants(root, tagName)),
  }
}

/** Reads one document from `xml`. */
class Parser {
  at = 0

  constructor(private readonly xml: string, private readonly lenient: boolean) {}

  done(): boolean {
    return this.at >= this.xml.length
  }

  rest(): string {
    return this.xml.slice(this.at)
  }

  /** Whether what is next starts with `text`; if so, skips it. */
  eat(text: string): boolean {
    if (this.rest().startsWith(text)) {
      this.at += text.length
      return true
    }
    return false
  }

  /** Whitespace between markup. */
  skipSpace(): void {
    while (this.at < this.xml.length && /\s/.test(this.xml[this.at]))
      this.at++
  }

  /** The prolog, comments, a doctype and processing instructions before (or after) an element. */
  skipMisc(): void {
    for (;;) {
      this.skipSpace()
      if (this.eat('<?')) {
        this.until('?>', 'a processing instruction')
      }
      else if (this.eat('<!--')) {
        this.until('-->', 'a comment')
      }
      else if (this.eat('<!DOCTYPE') || this.eat('<!doctype')) {
        // To the closing `>`, brackets nested.
        let depth = 1
        while (!this.done() && depth > 0) {
          const char = this.xml[this.at++]
          if (char === '<')
            depth++
          else if (char === '>')
            depth--
        }
        if (depth > 0)
          throw new SyntaxError(`parseXML: the doctype is not closed`)
      }
      else {
        return
      }
    }
  }

  skipProlog(): void {
    this.skipMisc()
  }

  /** Skips to just after `end`, which must come. */
  private until(end: string, what: string): void {
    const found = this.xml.indexOf(end, this.at)
    if (found < 0)
      throw new SyntaxError(`parseXML: ${what} is not closed`)
    this.at = found + end.length
  }

  /** A name: a tag's or an attribute's. */
  private name(what: string): string {
    const match = /^[:\w][-.:\w]*/.exec(this.rest())
    if (!match)
      throw new SyntaxError(`parseXML: expected ${what} at offset ${this.at}`)
    this.at += match[0].length
    return match[0]
  }

  /** An attribute value: quoted, its entities decoded. */
  private attributeValue(): string {
    const quote = this.xml[this.at]
    if (quote !== '"' && quote !== '\'')
      throw new SyntaxError(`parseXML: an attribute's value is quoted at offset ${this.at}`)
    const at = this.at
    this.at++
    const end = this.xml.indexOf(quote, this.at)
    if (end < 0)
      throw new SyntaxError(`parseXML: an attribute's value is not closed at offset ${at}`)
    const raw = this.xml.slice(this.at, end)
    this.at = end + 1
    return decodeEntities(raw, at)
  }

  /** An element from its `<`, with its content, to its `</tag>`. */
  element(): XmlElement {
    const start = this.at
    if (!this.eat('<'))
      throw new SyntaxError(`parseXML: expected an element at offset ${this.at}`)
    const tagName = this.name('a tag name')
    const attributes: Record<string, string> = {}
    for (;;) {
      this.skipSpace()
      if (this.done())
        throw new SyntaxError(`parseXML: <${tagName} is not closed (started at offset ${start})`)
      if (this.eat('/>')) {
        return new Element(tagName, attributes)
      }
      if (this.eat('>'))
        break
      const name = this.name('an attribute or the end of the tag')
      this.skipSpace()
      if (!this.eat('=')) {
        // XML has no attributes without values; take the DOM parser's leniency of an empty one.
        attributes[name] = ''
        continue
      }
      this.skipSpace()
      attributes[name] = this.attributeValue()
    }
    const element = new Element(tagName, attributes)
    for (;;) {
      if (this.done())
        throw new SyntaxError(`parseXML: </${tagName}> is missing (the element started at offset ${start})`)
      if (this.eat('</')) {
        const closing = this.name('the closing tag')
        this.skipSpace()
        if (closing !== tagName)
          throw new SyntaxError(`parseXML: </${closing}> closes <${tagName}> (started at offset ${start})`)
        if (!this.eat('>'))
          throw new SyntaxError(`parseXML: expected ">" after </${closing} at offset ${this.at}`)
        return element
      }
      if (this.eat('<!--')) {
        this.until('-->', 'a comment')
        continue
      }
      if (this.eat('<![CDATA[')) {
        element.appendChild(new Text(this.cdata(start)))
        continue
      }
      if (this.eat('<?')) {
        this.until('?>', 'a processing instruction')
        continue
      }
      if (this.rest()[0] === '<') {
        const next = this.xml[this.at + 1] ?? ''
        if (this.lenient && !/[:\w/!?]/.test(next)) {
          // HTML's tokenizer keeps a stray `<` as text (or eats a bogus
          // `<!--`-like run as a comment until `>`); SVG markup in `div.innerHTML`
          // has such comments (`<-- dot -->`), which the DOM ignores when
          // PixiJS reads `children`.
          const end = this.xml.indexOf('<', this.at + 1)
          const stop = end < 0
            ? this.xml.length
            : end
          element.appendChild(new Text(this.xml.slice(this.at, stop)))
          this.at = stop
          continue
        }
        element.appendChild(this.element())
      }
      else {
        element.appendChild(new Text(this.text()))
      }
    }
  }

  /** A CDATA section's text, to its `]]>`. */
  private cdata(start: number): string {
    const end = this.xml.indexOf(']]>', this.at)
    if (end < 0)
      throw new SyntaxError(`parseXML: a CDATA section is not closed (started at offset ${start})`)
    const text = this.xml.slice(this.at, end)
    this.at = end + 3
    return text
  }

  /** Text up to the next `<`, its entities decoded; a stray `&` or `<` in it is an error. */
  private text(): string {
    const at = this.at
    const end = this.xml.indexOf('<', this.at)
    if (end < 0)
      throw new SyntaxError(`parseXML: text is not closed at offset ${at}`)
    const raw = this.xml.slice(this.at, end)
    this.at = end
    return decodeEntities(raw, at)
  }
}
