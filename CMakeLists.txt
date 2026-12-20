cmake_minimum_required(VERSION 4.5)
project(VulkanPractice LANGUAGES CXX)

find_package(Vulkan REQUIRED)
find_package(glfw3 3.3 REQUIRED)
find_program(SLANGC_EXECUTABLE NAMES slangc HINTS "$ENV{VULKAN_SDK}/bin" REQUIRED)

set(SLANG_SHADER "${CMAKE_CURRENT_SOURCE_DIR}/shader.slang")
set(SLANG_SPIRV "${CMAKE_CURRENT_BINARY_DIR}/shaders/slang.spv")

add_custom_command(
    OUTPUT "${SLANG_SPIRV}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
    COMMAND "${SLANGC_EXECUTABLE}" "${SLANG_SHADER}"
            -target spirv
            -profile spirv_1_4
            -emit-spirv-directly
            -fvk-use-entrypoint-name
            -entry vertMain
            -entry fragMain
            -o "${SLANG_SPIRV}"
    DEPENDS "${SLANG_SHADER}"
    VERBATIM
)

add_custom_target(VulkanPracticeShaders DEPENDS "${SLANG_SPIRV}")

add_executable(VulkanPractice main.cpp)
add_dependencies(VulkanPractice VulkanPracticeShaders)
target_include_directories(VulkanPractice PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_definitions(VulkanPractice PRIVATE
    VULKAN_HPP_NO_STRUCT_CONSTRUCTORS
    "SHADER_FILE_PATH=\"${SLANG_SPIRV}\""
    "TEXTURE_FILE_PATH=\"${CMAKE_CURRENT_SOURCE_DIR}/textures/texture.jpg\"")
target_compile_features(VulkanPractice PRIVATE cxx_std_20)
target_link_libraries(VulkanPractice PRIVATE Vulkan::Vulkan glfw)