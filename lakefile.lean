import Lake
open Lake DSL

package GSA where
  srcDir := "Lean"

require mathlib from git
  "https://github.com/leanprover-community/mathlib4" @ "v4.26.0"

@[default_target]
lean_lib GSA where
  roots := #[`GSA]
  leanOptions := #[⟨`autoImplicit, false⟩]
