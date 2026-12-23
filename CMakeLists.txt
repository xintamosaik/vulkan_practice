cmake_minimum_required(VERSION 3.25)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
project(VulkanPractice LANGUAGES CXX)

find_package(Vulkan REQUIRED)

find_package(glfw3 3.3 CONFIG QUIET)

if(NOT TARGET glfw)
    include(FetchContent)
    set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
    set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        glfw
        GIT_REPOSITORY https://github.com/glfw/glfw.git
        GIT_TAG 3.4
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(glfw)
endif()

find_package(glfw3 3.3 REQUIRED)
find_package(tinyobjloader CONFIG QUIET)

if(NOT TARGET tinyobjloader::tinyobjloader)
    include(FetchContent)
    FetchContent_Declare(
        tinyobjloader
        GIT_REPOSITORY https://github.com/tinyobjloader/tinyobjloader.git
        GIT_TAG v2.0.0rc13
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(tinyobjloader)
    add_library(tinyobjloader::tinyobjloader ALIAS tinyobjloader)
endif()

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
    "MODEL_FILE_PATH=\"${CMAKE_CURRENT_SOURCE_DIR}/models/viking_room.obj\""
    "TEXTURE_FILE_PATH=\"${CMAKE_CURRENT_SOURCE_DIR}/textures/viking_room.png\""
    "DIRT_TEXTURE_FILE_PATH=\"${CMAKE_CURRENT_SOURCE_DIR}/textures/dirt.png\""
    "SAND_TEXTURE_FILE_PATH=\"${CMAKE_CURRENT_SOURCE_DIR}/textures/sand.png\""
    "STONE_TEXTURE_FILE_PATH=\"${CMAKE_CURRENT_SOURCE_DIR}/textures/stone.png\"")
target_compile_features(VulkanPractice PRIVATE cxx_std_20)
target_link_libraries(VulkanPractice PRIVATE Vulkan::Vulkan glfw tinyobjloader::tinyobjloader)