# nsh-pixijs

PixiJS integration for [Native Shell (NSH)](https://nsh.dev).

This repository is an NSH module (nshm) with a mixed Rust + TSX layout: Rust in `ext/nsh-pixijs/src/lib.rs` and TSX
in `src/index.tsx`. It currently ships the minimal `Counter` / `CounterButton` placeholder from the template.

## Layout

```text
Cargo.toml                      the package: nsh-core and the [lib] path into ext/
nsh.json                        the manifest: name, version, and the TSX export
src/index.tsx                   the TSX: exports CounterButton, imports Counter from "nsh-pixijs/native"
ext/nsh-pixijs/src/lib.rs       the Rust: #[native_module("nsh-pixijs/native")], exports Counter
playground/                     the development app, wired to this package by path
```

The two manifests describe one package: `Cargo.toml`'s `name` and `version` match `nsh.json`, and `nsh-core` matches
its `"nsh"` requirement. `nsh.json` exports the TSX entry `src/index.tsx` as `nsh-pixijs`, while the Rust module is
registered as `nsh-pixijs/native` and imported from TSX under that specifier.

## Development

`playground/` is the development app, wired to this checkout by path. Run the NSH commands from there:

```sh
cd playground
nsh check
nsh run
nsh test
nsh build
```

## Checks

Rust checks run from the repository root:

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

Type checking, tests, and bundling run in the playground:

```sh
nsh check playground
nsh test playground
nsh build playground
```

Lint and format the TSX (and other supported files) with pnpm:

```sh
pnpm install
pnpm lint
pnpm fmt
```

CI runs the Rust checks, the linter, `nsh check` and `nsh build` against a throwaway app, and the playground's check,
build, and test.

## License

Published under [MIT License](./LICENSE).
