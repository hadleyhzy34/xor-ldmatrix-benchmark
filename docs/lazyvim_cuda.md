# LazyVim CUDA Navigation

This project is set up for `clangd`-based navigation of `.cu`, `.cuh`, `.hpp`,
and `.cpp` files.

## Required Project Setup

Configure once so `build/compile_commands.json` exists:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCH=80
```

The repo-local `.clangd` file tells clangd to read that database:

```yaml
CompileFlags:
  CompilationDatabase: build
```

After reconfiguring, restart clangd from Neovim:

```vim
:LspRestart clangd
```

or restart Neovim.

## LazyVim Checks

Inside LazyVim, open a `.cu` file and run:

```vim
:LspInfo
```

Expected:

- `clangd` is attached to the `.cu` buffer
- root directory is this project folder
- filetype is `cuda` or `cu`

If no server attaches, install clangd through Mason:

```vim
:Mason
```

Then install `clangd`.

## Optional LazyVim Override

If LazyVim does not associate `.cu` files correctly, add this to your personal
Neovim config:

```lua
vim.filetype.add({
  extension = {
    cu = "cuda",
    cuh = "cuda",
  },
})
```

If clangd is attached but cannot find CUDA headers, make sure your local CUDA
path in `.clangd` matches your machine:

```yaml
--cuda-path=/usr/local/cuda-13.0
```

For this machine, CMake detected CUDA at `/usr/local/cuda-13.0`.

## One-Off Debug Command

From the project root:

```bash
clangd --check=src/transpose128.cu
```

This shows the same parse errors clangd would report inside LazyVim.
