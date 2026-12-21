# Build

```shell
cmake -S . -B cmake-build-debug -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DVulkan_ROOT="$VULKAN_SDK"
cmake --build cmake-build-debug
```

Use the same build directory for the IDE and CLI. CMake writes
`cmake-build-debug/compile_commands.json` there; it contains the target's compile
definitions and the fetched `tinyobjloader` include path. Check the `main.cpp`
entry for `VULKAN_HPP_NO_STRUCT_CONSTRUCTORS`, the `*_FILE_PATH` definitions,
and `_deps/tinyobjloader-src`.

For standalone `clangd`, point it at that build directory, for example:

```shell
clangd --compile-commands-dir=cmake-build-debug
```

# IDE

In CLion, configure the CMake profile to use `cmake-build-debug` and add the
following to **Settings | Build, Execution, Deployment | CMake**:

```shell
-DVulkan_ROOT=$VULKAN_SDK
```

Add this to the run configuration:

```shell
VK_ADD_LAYER_PATH="$VULKAN_SDK/share/vulkan/explicit_layer.d"
```

`$VULKAN_SDK` needs to be the actual path. If using another build directory,
point `clangd` to that directory's `compile_commands.json` instead.