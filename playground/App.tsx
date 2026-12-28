import { mount, Text, View } from 'nsh'
import { CounterButton, PixiProbeStatus, PixiSurfaceDemo } from 'nsh-pixijs'
import { PixiSceneDemo } from './pixi-demo'

function App() {
  return (
    <View class="flex-1 pt-[env(safe-area-inset-top)] pr-[env(safe-area-inset-right)] pb-[env(safe-area-inset-bottom)] pl-[env(safe-area-inset-left)] items-center justify-center gap-4 bg-background">
      <Text class="text-2xl font-semibold text-foreground">
        nsh-pixijs playground
      </Text>
      <PixiSceneDemo />
      <CounterButton label="Press the Rust counter" />
      <View class="w-full max-w-[480px] items-start gap-2">
        <Text class="text-sm font-medium text-foreground">GPU surface: JS thread → wgpu → blit</Text>
        <PixiSurfaceDemo size={120} />
      </View>
      <View class="w-full max-w-[480px] items-start gap-2">
        <Text class="text-sm font-medium text-foreground">PixiJS in QuickJS</Text>
        <PixiProbeStatus height={110} />
      </View>
    </View>
  )
}

mount(App)
