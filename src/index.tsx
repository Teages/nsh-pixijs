// The TSX of `nsh-pixijs`: a helper written on top of the Rust in
// `ext/nsh-pixijs/src/lib.rs`, exported to apps as `nsh-pixijs`
// (`nsh.json` "exports").

import { signal, Text, View } from 'nsh'
import { Counter } from 'nsh-pixijs/native'

/**
 * A press adds one to a count kept in Rust.
 *
 * The component runs once, so its `Counter` is the press's state; `count`
 * mirrors the Rust value in a signal, and `increment` returns the new count.
 */
export function CounterButton(props: { label?: string }) {
  const counter = new Counter()
  const count = signal(counter.count)
  return (
    <View class="items-start gap-2">
      <Text class="text-sm text-muted-foreground">
        {props.label ?? 'Counter'}
      </Text>
      <View
        role="button"
        class="rounded-lg bg-primary px-4 py-2 active:bg-primary/90"
        onPress={() => count.set(counter.increment())}
      >
        <Text class="text-primary-foreground">{`Pressed ${count()} times`}</Text>
      </View>
    </View>
  )
}
