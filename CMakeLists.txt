cmake_minimum_required(VERSION 4.5)
project(VulkanPractice LANGUAGES CXX)

find_package(Vulkan REQUIRED)
find_package(glfw3 3.3 REQUIRED)

add_executable(VulkanPractice main.cpp)
target_compile_definitions(VulkanPractice PRIVATE VULKAN_HPP_NO_STRUCT_CONSTRUCTORS)
target_compile_features(VulkanPractice PRIVATE cxx_std_20)
target_link_libraries(VulkanPractice PRIVATE Vulkan::Vulkan glfw)