# Compiling from CLI

```shell
cmake -S . -B build
cmake --build build
```
# IDE
For CLion add the following to  **Settings | Build, Execution, Deployment | CMake**
```shell
-DVulkan_ROOT=$VULKAN_SDK
```
And to the run config: 
```shell
VK_ADD_LAYER_PATH="$VULKAN_SDK/share/vulkan/explicit_layer.d"
```

`$VULKAN_SDK` needs to be the actual path.