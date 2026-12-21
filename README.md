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

# C++ resource lifetimes

`HelloTriangleApplication` owns the GLFW and Vulkan resources as members. C++
constructs members in the order they are declared and destroys them in reverse
order. `GlfwGuard` is declared first, so `glfwTerminate()` runs only after the
Vulkan RAII members have been destroyed. This keeps the window-system connection
alive while the Vulkan surface and swapchain are being released.

Most Vulkan handles use `vk::raii` wrappers, which release their handles when
their owning member is destroyed. The `cleanup()` function called at the end of
`run()` is intentionally empty; normal shutdown happens automatically when the
application object leaves scope. If initialization throws after some resources
have been created, C++ exception unwinding still destroys the fully constructed
application's members in reverse declaration order. If construction of the
application itself fails, C++ destroys only the members that were successfully
constructed.

This automatic cleanup applies to normal scope exit and C++ exception unwinding,
not abrupt process termination such as `abort()` or a segmentation fault.
Swapchain recreation is a deliberate early-teardown case: `cleanupSwapChain()`
releases the swapchain views and swapchain before replacements are created.