#pragma once

// This header includes GLFW itself. Define GLFW_INCLUDE_VULKAN before including
// this header (or include GLFW first with that macro defined) if Vulkan
// declarations from GLFW are needed.
#include <GLFW/glfw3.h>

#include <cstdio>
#include <stdexcept>

namespace
{
    void glfwErrorCallback(int errorCode, const char* description)
    {
        std::fprintf(stderr, "GLFW error %d: %s\n", errorCode, description);
    }
}

// Owns the GLFW lifetime: it initialises GLFW in the constructor and terminates
// it in the destructor.
//
// Declare it as the first member of the application class. Members are
// destroyed in reverse declaration order, so the first one declared is
// destroyed last - after every vk::raii member. The swapchain and surface still
// reference the window system connection when their destructors run, so
// glfwTerminate() has to outlive them. It also destroys any windows that are
// still open, so no separate glfwDestroyWindow() call is needed.
//
// If glfwInit() fails, the constructor throws and the destructor never runs, so
// glfwTerminate() is correctly skipped.
struct GlfwGuard
{
    GlfwGuard()
    {
        glfwSetErrorCallback(glfwErrorCallback);
        if (!glfwInit())
        {
            throw std::runtime_error("failed to initialize GLFW!");
        }
    }

    ~GlfwGuard()
    {
        glfwTerminate();
    }
};
