# Phantom Template Assets

`batch_generate.jl` expects the original QSMPhantom template files in this directory.
They are large binary `.jld2` files and are intentionally ignored by Git.

Required local files:

```text
fatexp.jld2
fatnorm.jld2
lobe.jld2
phszero.jld2
r2snorm.jld2
r2sreal.jld2
tissue_masks.jld2
wtrexp.jld2
wtrnorm.jld2
```

Copy them from the original phantom asset package before running:

```bash
julia --project=. batch_generate.jl
```
