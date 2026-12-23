#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#if defined(__INTELLISENSE__) || !defined(USE_CPP20_MODULES)
#	include <vulkan/vulkan_raii.hpp>
#else
import vulkan_hpp;
#endif

#define GLFW_INCLUDE_VULKAN        // REQUIRED only for GLFW CreateWindowSurface.
#include <GLFW/glfw3.h>

#include "glfw_guard.h"

#define GLM_FORCE_RADIANS
#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#define GLM_ENABLE_EXPERIMENTAL
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtx/hash.hpp>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define TINYOBJLOADER_IMPLEMENTATION
#include <tiny_obj_loader.h>

constexpr uint32_t WIDTH = 800;
constexpr uint32_t HEIGHT = 600;
const std::string MODEL_PATH = MODEL_FILE_PATH;
const std::string TEXTURE_PATH = TEXTURE_FILE_PATH;
constexpr int MAX_FRAMES_IN_FLIGHT = 2;

const std::vector<char const *> validationLayers = {
    "VK_LAYER_KHRONOS_validation"
};

#ifdef NDEBUG
constexpr bool enableValidationLayers = false;
#else
constexpr bool enableValidationLayers = true;
#endif

namespace {
    struct Vertex {
        glm::vec3 pos;
        glm::vec3 color;
        glm::vec2 texCoord;

        static vk::VertexInputBindingDescription getBindingDescription() {
            return {.binding = 0, .stride = sizeof(Vertex), .inputRate = vk::VertexInputRate::eVertex};
        }

        static std::array<vk::VertexInputAttributeDescription, 3> getAttributeDescriptions() {
            return {
                {
                    {
                        .location = 0, .binding = 0, .format = vk::Format::eR32G32B32Sfloat,
                        .offset = offsetof(Vertex, pos)
                    },
                    {
                        .location = 1, .binding = 0, .format = vk::Format::eR32G32B32Sfloat,
                        .offset = offsetof(Vertex, color)
                    },
                    {
                        .location = 2, .binding = 0, .format = vk::Format::eR32G32Sfloat,
                        .offset = offsetof(Vertex, texCoord)
                    }
                }
            };
        }

        bool operator==(const Vertex &other) const {
            return pos == other.pos && color == other.color && texCoord == other.texCoord;
        }
    };
} // namespace

template<>
struct std::hash<Vertex> {
    size_t operator()(Vertex const &vertex) const noexcept {
        return ((hash<glm::vec3>()(vertex.pos) ^ (hash<glm::vec3>()(vertex.color) << 1)) >> 1) ^ (
                   hash<glm::vec2>()(vertex.texCoord) << 1);
    }
};

namespace {
    struct UniformBufferObject {
        alignas(16) glm::mat4 model;
        alignas(16) glm::mat4 view;
        alignas(16) glm::mat4 proj;
    };

    // 3D block map for a subchunk (3×3×1 for now)
    struct BlockMap {
        static constexpr int SIZE_X = 3;
        static constexpr int SIZE_Y = 1;
        static constexpr int SIZE_Z = 3;
        std::array<uint8_t, SIZE_X * SIZE_Y * SIZE_Z> blocks{};

        uint8_t& at(const int x, const int y, const int z) {
            const std::size_t index = static_cast<std::size_t>(x)
                + static_cast<std::size_t>(z) * SIZE_X
                + static_cast<std::size_t>(y) * SIZE_X * SIZE_Z;
            return blocks[index];
        }

        [[nodiscard]] const uint8_t& at(const int x, const int y, const int z) const {
            const std::size_t index = static_cast<std::size_t>(x)
                + static_cast<std::size_t>(z) * SIZE_X
                + static_cast<std::size_t>(y) * SIZE_X * SIZE_Z;
            return blocks[index];
        }
        
        void fill(const uint8_t id) {
            blocks.fill(id);
        }
    };

    class HelloTriangleApplication {
    public:
        void run() {
            initWindow();
            initVulkan();
            mainLoop();
        }

    private:
        /**
         * WINDOW
         */
        // Declared first, so GLFW outlives every Vulkan member below. See glfw_guard.h.
        GlfwGuard glfwGuard;
        GLFWwindow *window = nullptr;

        /**
         * VULKAN
         */
        vk::raii::Context context;
        vk::raii::Instance instance = nullptr;
        vk::raii::DebugUtilsMessengerEXT debugMessenger = nullptr;
        vk::raii::SurfaceKHR surface = nullptr;
        vk::raii::PhysicalDevice physicalDevice = nullptr;
        vk::SampleCountFlagBits msaaSamples = vk::SampleCountFlagBits::e1;
        vk::raii::Device device = nullptr;
        uint32_t queueIndex = ~0;
        vk::raii::Queue queue = nullptr;

        /**
         * VULKAN +resize
         */
        vk::raii::SwapchainKHR swapChain = nullptr;
        std::vector<vk::Image> swapChainImages;
        vk::SurfaceFormatKHR swapChainSurfaceFormat;
        vk::Extent2D swapChainExtent;
        std::vector<vk::raii::ImageView> swapChainImageViews;

        /**
         * PIPELINE
         */
        vk::raii::DescriptorSetLayout descriptorSetLayout = nullptr;

        /**
         * PIPELINE +loop
         */
        vk::raii::PipelineLayout pipelineLayout = nullptr;
        vk::raii::Pipeline graphicsPipeline = nullptr;

        /**
         * RENDER +resize
         */
        vk::raii::Image colorImage = nullptr;
        vk::raii::DeviceMemory colorImageMemory = nullptr;
        vk::raii::ImageView colorImageView = nullptr;

        vk::raii::Image depthImage = nullptr;
        vk::raii::DeviceMemory depthImageMemory = nullptr;
        vk::raii::ImageView depthImageView = nullptr;

        /**
         * TEXTURE
         */
        uint32_t mipLevels = 0;  // TODO: replace for voxel engine
        vk::raii::Image textureImage = nullptr;  // TODO: replace for voxel engine
        vk::raii::DeviceMemory textureImageMemory = nullptr;  // TODO: replace for voxel engine

        /**
         * TEXTURE +loop
         */
        vk::raii::ImageView textureImageView = nullptr;  // TODO: replace for voxel engine
        vk::raii::Sampler textureSampler = nullptr;  // TODO: replace for voxel engine

        /**
         * MODEL
         */
        std::vector<Vertex> vertices;  // TODO: replace for voxel engine
        std::vector<uint32_t> indices;  // TODO: replace for voxel engine

        /**
         * BUFFER
         */
        vk::raii::DeviceMemory vertexBufferMemory = nullptr;
        vk::raii::DeviceMemory indexBufferMemory = nullptr;

        /**
         * BUFFER +loop
         */
        vk::raii::Buffer vertexBuffer = nullptr;
        vk::raii::Buffer indexBuffer = nullptr;

        /**
         * UNIFORM
         */
        std::vector<vk::raii::DeviceMemory> uniformBuffersMemory;

        /**
         * UNIFORM +loop
         */
        std::vector<vk::raii::Buffer> uniformBuffers;
        std::vector<void *> uniformBuffersMapped;

        /**
         * DESCRIPTOR
         */
        vk::raii::DescriptorPool descriptorPool = nullptr;

        /**
         * DESCRIPTOR +loop
         */
        std::vector<vk::raii::DescriptorSet> descriptorSets;

        /**
         * COMMAND
         */
        vk::raii::CommandPool commandPool = nullptr;

        /**
         * COMMAND +loop
         */
        std::vector<vk::raii::CommandBuffer> commandBuffers;

        /**
         * SYNC +loop
         */
        std::vector<vk::raii::Semaphore> presentCompleteSemaphores;
        std::vector<vk::raii::Semaphore> renderFinishedSemaphores;
        std::vector<vk::raii::Fence> inFlightFences;

        /**
         * FRAME non-init loop
         */
        uint32_t frameIndex = 0;

        // Camera state
        glm::vec3 cameraPos{0.0f, 2.0f, 5.0f};
        float yaw = -90.0f;
        float pitch = 0.0f;
        float lastMouseX = 400.0f;
        float lastMouseY = 300.0f;
        bool firstMouse = true;
        bool cursorCaptured = true;
        
        /**
         * FRAME non-init loop+resize
         */
        bool framebufferResized = false;

        // init vulkan
        std::vector<const char *> requiredDeviceExtension = {
            vk::KHRSwapchainExtensionName
        };

        void initWindow() {
            glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
            glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);

            window = glfwCreateWindow(WIDTH, HEIGHT, "Vulkan", nullptr, nullptr);
            glfwSetWindowUserPointer(window, this);
            glfwSetFramebufferSizeCallback(window, framebufferResizeCallback);
            glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
            glfwSetCursorPosCallback(window, mouseCallback);
        }

        static void framebufferResizeCallback(GLFWwindow *callbackWindow, int width, int height) {
            // ReSharper disable once CppReinterpretCastFromVoidPtr
            const auto app = reinterpret_cast<HelloTriangleApplication *>(glfwGetWindowUserPointer(callbackWindow));
            app->framebufferResized = true;
        }

        static void mouseCallback(GLFWwindow *callbackWindow, const double pos_x, const double pos_y) {
            // ReSharper disable once CppReinterpretCastFromVoidPtr
            const auto app = reinterpret_cast<HelloTriangleApplication *>(glfwGetWindowUserPointer(callbackWindow));
            app->handleMouse(pos_x, pos_y);
        }

        void handleMouse(const double pos_x, const double pos_y) {
            if (firstMouse) {
                lastMouseX = static_cast<float>(pos_x);
                lastMouseY = static_cast<float>(pos_y);
                firstMouse = false;
            }

            float offset_x = static_cast<float>(pos_x) - lastMouseX;
            float offset_y = lastMouseY - static_cast<float>(pos_y);  // reversed for Y
            lastMouseX = static_cast<float>(pos_x);
            lastMouseY = static_cast<float>(pos_y);

            constexpr float sensitivity = 0.1f;
            offset_x *= sensitivity;
            offset_y *= sensitivity;

            yaw += offset_x;
            pitch += offset_y;

            // Clamp pitch to avoid gimbal lock
            if (pitch > 89.0f) pitch = 89.0f;
            if (pitch < -89.0f) pitch = -89.0f;
        }

        void initVulkan() {
            createInstance();
            setupDebugMessenger();
            createSurface();
            pickPhysicalDevice();
            createLogicalDevice();
            createSwapChain();
            createImageViews();
            createDescriptorSetLayout();
            createGraphicsPipeline();
            createCommandPool();
            createColorResources();
            createDepthResources();
            createTextureImage();
            createTextureImageView();
            createTextureSampler();
            createModel();
            createVertexBuffer();
            createIndexBuffer();
            createUniformBuffers();
            createDescriptorPool();
            createDescriptorSets();
            createCommandBuffers();
            createSyncObjects();
        }

        void cleanupSwapChain() {
            swapChainImageViews.clear();
            swapChain = nullptr;
        }

        void recreateSwapChain() {
            int width = 0, height = 0;
            while ((width == 0 || height == 0) && !glfwWindowShouldClose(window)) {
                glfwGetFramebufferSize(window, &width, &height);
                glfwWaitEvents();
            }
            if (glfwWindowShouldClose(window)) {
                return;
            }

            device.waitIdle();

            cleanupSwapChain();
            createSwapChain();
            createImageViews();
            createColorResources();
            createDepthResources();
        }
#pragma region step1-instance-physical-device-selection
        /**
         * STEP 1 - Instance and physical device selection
         * A Vulkan application starts by setting up the Vulkan API through a VkInstance. 
         * An instance is created by describing your application and any API extensions you will be using. 
         * After creating the instance, you can query for Vulkan supported hardware and select one or more VkPhysicalDevices 
         * to use for operations. You can query for properties like VRAM size and device capabilities to select desired devices, 
         * for example to prefer using dedicated graphics cards.
         */

        /**
         * Creates the Vulkan instance, providing application metadata and enabling required
         * instance extensions and (in debug builds) validation layers.
         *
         * @see <a href="https://docs.vulkan.org/tutorial/latest/03_Drawing_a_triangle/00_Setup/01_Instance.html">Vulkan instance</a>
         * @see <a href="https://docs.vulkan.org/spec/latest/chapters/initialization.html#VkApplicationInfo">Application metadata</a>
         * @see <a href="https://docs.vulkan.org/spec/latest/chapters/extensions.html">Vulkan extensions</a>
         * @see <a href="https://docs.vulkan.org/tutorial/latest/03_Drawing_a_triangle/00_Setup/02_Validation_layers.html">Vulkan validation layers</a>
         */
        void createInstance() {
            constexpr vk::ApplicationInfo appInfo{
                .pApplicationName = "Hello Triangle",
                .applicationVersion = VK_MAKE_VERSION(1, 0, 0),
                .pEngineName = "No Engine",
                .engineVersion = VK_MAKE_VERSION(1, 0, 0),
                .apiVersion = vk::ApiVersion14
            };

            // Get the required layers
            std::vector<char const *> requiredLayers;
            if (enableValidationLayers) {
                requiredLayers.assign(validationLayers.begin(), validationLayers.end());
            }

            // Check if the required layers are supported by the Vulkan implementation.
            auto layerProperties = context.enumerateInstanceLayerProperties();
            const auto unsupportedLayerIt = std::ranges::find_if(requiredLayers,
                                                                 [&layerProperties](auto const &requiredLayer) {
                                                                     return std::ranges::none_of(layerProperties,
                                                                         [requiredLayer](auto const &layerProperty) {
                                                                             return strcmp(layerProperty.layerName,
                                                                                 requiredLayer) == 0;
                                                                         });
                                                                 });
            if (unsupportedLayerIt != requiredLayers.end()) {
                throw std::runtime_error("Required layer not supported: " + std::string(*unsupportedLayerIt));
            }

            // Get the required extensions.
            auto requiredExtensions = getRequiredInstanceExtensions();

            // Check if the required extensions are supported by the Vulkan implementation.
            auto extensionProperties = context.enumerateInstanceExtensionProperties();
            const auto unsupportedPropertyIt =
                    std::ranges::find_if(requiredExtensions,
                                         [&extensionProperties](auto const &requiredExtension) {
                                             return std::ranges::none_of(extensionProperties,
                                                                         [requiredExtension
                                                                         ](auto const &extensionProperty) {
                                                                             return strcmp(
                                                                                 extensionProperty.extensionName,
                                                                                 requiredExtension) == 0;
                                                                         });
                                         });
            if (unsupportedPropertyIt != requiredExtensions.end()) {
                throw std::runtime_error("Required extension not supported: " + std::string(*unsupportedPropertyIt));
            }

            const vk::InstanceCreateInfo createInfo{
                .pApplicationInfo = &appInfo,
                .enabledLayerCount = static_cast<uint32_t>(requiredLayers.size()),
                .ppEnabledLayerNames = requiredLayers.data(),
                .enabledExtensionCount = static_cast<uint32_t>(requiredExtensions.size()),
                .ppEnabledExtensionNames = requiredExtensions.data()
            };
            instance = vk::raii::Instance(context, createInfo);
        }

        /**
         * Creates a debug messenger in builds with validation enabled, reporting warning and
         * error messages for general, validation, and performance events.
         *
         * @see <a href="https://docs.vulkan.org/tutorial/latest/03_Drawing_a_triangle/00_Setup/02_Validation_layers.html">Vulkan validation layers</a>
         * @see <a href="https://docs.vulkan.org/refpages/latest/refpages/source/VkDebugUtilsMessengerCreateInfoEXT.html">Debug messenger create info</a>
         * @see <a href="https://docs.vulkan.org/refpages/latest/refpages/source/VkDebugUtilsMessageSeverityFlagBitsEXT.html">Debug message severity</a>
         * @see <a href="https://docs.vulkan.org/refpages/latest/refpages/source/VkDebugUtilsMessageTypeFlagBitsEXT.html">Debug message types</a>
         */
        void setupDebugMessenger() {
            if constexpr (!enableValidationLayers)
                return;

            constexpr vk::DebugUtilsMessageSeverityFlagsEXT severityFlags(
                vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning |
                vk::DebugUtilsMessageSeverityFlagBitsEXT::eError);
            constexpr vk::DebugUtilsMessageTypeFlagsEXT messageTypeFlags(
                vk::DebugUtilsMessageTypeFlagBitsEXT::eGeneral | vk::DebugUtilsMessageTypeFlagBitsEXT::ePerformance |
                vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation);
            constexpr vk::DebugUtilsMessengerCreateInfoEXT debugUtilsMessengerCreateInfoEXT{
                .messageSeverity = severityFlags,
                .messageType = messageTypeFlags,
                .pfnUserCallback = &debugCallback
            };
            debugMessenger = instance.createDebugUtilsMessengerEXT(debugUtilsMessengerCreateInfoEXT);
        }

        /**
         * Creates a Vulkan surface for the GLFW window, providing a presentation target
         * for device selection and swap-chain creation.
         *
         * @see <a href="https://www.glfw.org/docs/latest/group__vulkan.html#ga1a24536bec3f80b08ead18e28e6ae965">GLFW Vulkan window surface</a>
         * @see <a href="https://docs.vulkan.org/tutorial/latest/03_Drawing_a_triangle/01_Presentation/00_Window_surface.html">Vulkan window surface</a>
         */
        void createSurface() {
            VkSurfaceKHR _surface;
            if (glfwCreateWindowSurface(*instance, window, nullptr, &_surface) != 0) {
                throw std::runtime_error("failed to create window surface!");
            }
            surface = vk::raii::SurfaceKHR(instance, _surface);
        }

        /**
         * Checks whether a physical device supports the API version, graphics/presentation queue,
         * extensions, and features required by this application.
         *
         * @see <a href="https://docs.vulkan.org/tutorial/latest/03_Drawing_a_triangle/00_Setup/03_Physical_devices_and_queue_families.html">Physical devices and queue families</a>
         * @see <a href="https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceVulkan13Features.html">Vulkan 1.3 device features</a>
         */
        bool isDeviceSuitable(vk::raii::PhysicalDevice const &candidateDevice) {
            // Check if the candidateDevice supports the Vulkan 1.3 API version
            bool supportsVulkan1_3 = candidateDevice.getProperties().apiVersion >= VK_API_VERSION_1_3;

            // Check if any of the queue families support both graphics and presentation to our surface
            auto queueFamilies = candidateDevice.getQueueFamilyProperties();
            uint32_t qfpIndex = 0;
            bool supportsGraphicsAndPresent =
                    std::ranges::any_of(queueFamilies,
                                        [&candidateDevice, &candidateSurface = this->surface, &qfpIndex](
                                            auto const &qfp) {
                                            bool const suitable =
                                                    (qfp.queueFlags & vk::QueueFlagBits::eGraphics) && candidateDevice.
                                                    getSurfaceSupportKHR(qfpIndex, *candidateSurface);
                                            qfpIndex++;
                                            return suitable;
                                        });

            // Check if all required physicalDevice extensions are available
            auto availableDeviceExtensions = candidateDevice.enumerateDeviceExtensionProperties();
            bool supportsAllRequiredExtensions =
                    std::ranges::all_of(requiredDeviceExtension,
                                        [&availableDeviceExtensions](auto const &requiredExtension) {
                                            return std::ranges::any_of(availableDeviceExtensions,
                                                                       [requiredExtension](
                                                                           auto const &availableDeviceExtension) {
                                                                           return strcmp(
                                                                               availableDeviceExtension.
                                                                               extensionName,
                                                                               requiredExtension) == 0;
                                                                       });
                                        });

            // Check if the candidateDevice supports the required features
            auto features = candidateDevice.getFeatures2<vk::PhysicalDeviceFeatures2,
                vk::PhysicalDeviceVulkan13Features,
                vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT>();
            bool supportsRequiredFeatures = features.get<vk::PhysicalDeviceFeatures2>().features.samplerAnisotropy
                                            &&
                                            features.get<vk::PhysicalDeviceVulkan13Features>().dynamicRendering &&
                                            features.get<vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT>().
                                            extendedDynamicState;

            // Return true if the candidateDevice meets all the criteria
            return supportsVulkan1_3 && supportsGraphicsAndPresent && supportsAllRequiredExtensions &&
                   supportsRequiredFeatures;
        }

        /**
         * Selects the first enumerated physical device that meets the application's requirements,
         * or throws if no suitable device is available.
         *
         * @see <a href="https://docs.vulkan.org/tutorial/latest/03_Drawing_a_triangle/00_Setup/03_Physical_devices_and_queue_families.html">Physical device selection</a>
         * @see <a href="https://docs.vulkan.org/refpages/latest/refpages/source/vkEnumeratePhysicalDevices.html">Enumerating physical devices</a>
         */
        void pickPhysicalDevice() {
            std::vector<vk::raii::PhysicalDevice> physicalDevices = instance.enumeratePhysicalDevices();
            auto const devIter = std::ranges::find_if(physicalDevices, [&](auto const &candidateDevice) {
                return isDeviceSuitable(candidateDevice);
            });
            if (devIter == physicalDevices.end()) {
                throw std::runtime_error("failed to find a suitable GPU!");
            }
            physicalDevice = *devIter;
            msaaSamples = getMaxUsableSampleCount();
        }
#pragma endregion

#pragma region step2-logical-device-and-queue-families
        /**
         * STEP 2 - Logical device and queue families
         * After selecting the right hardware device to use, you need to create a VkDevice (logical device), 
         * where you describe more specifically which VkPhysicalDeviceFeatures you will be using, 
         * like multi viewport rendering and 64 bit floats. You also need to specify which queue families 
         * you would like to use. Most operations performed with Vulkan, like draw commands and memory operations, 
         * are asynchronously executed by submitting them to a VkQueue. Queues are allocated from queue families, 
         * where each queue family supports a specific set of operations in its queues. 
         * For example, there could be separate queue families for graphics, compute and memory transfer operations. 
         * The availability of queue families could also be used as a distinguishing factor in physical device selection. 
         * It is possible for a device with Vulkan support to not offer any graphics functionality, 
         * however all graphics cards with Vulkan support today will generally support all queue operations 
         * that we're interested in.
         */

        /**
         * Creates the logical device with the required queue and features, then retrieves its
         * graphics/presentation queue.
         *
         * @see <a href="https://docs.vulkan.org/tutorial/latest/03_Drawing_a_triangle/00_Setup/04_Logical_device_and_queues.html">Logical device and queues</a>
         * @see <a href="https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceFeatures2.html">Device feature chain</a>
         * @see <a href="https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceVulkan13Features.html">Vulkan 1.3 features</a>
         * @see <a href="https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceExtendedDynamicStateFeaturesEXT.html">Extended dynamic state</a>
         */
        void createLogicalDevice() {
            std::vector<vk::QueueFamilyProperties> queueFamilyProperties = physicalDevice.getQueueFamilyProperties();

            // get the first index into queueFamilyProperties which supports both graphics and present
            for (uint32_t qfpIndex = 0; qfpIndex < queueFamilyProperties.size(); qfpIndex++) {
                if ((queueFamilyProperties[qfpIndex].queueFlags & vk::QueueFlagBits::eGraphics) &&
                    physicalDevice.getSurfaceSupportKHR(qfpIndex, *surface)) {
                    // found a queue family that supports both graphics and present
                    queueIndex = qfpIndex;
                    break;
                }
            }
            if (queueIndex == ~0) {
                throw std::runtime_error("Could not find a queue for graphics and present -> terminating");
            }

            // query for Vulkan 1.3 features
            vk::StructureChain<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceVulkan13Features,
                vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT> featureChain = {
                {.features = {.samplerAnisotropy = true}}, // vk::PhysicalDeviceFeatures2
                {.synchronization2 = true, .dynamicRendering = true}, // vk::PhysicalDeviceVulkan13Features
                {.extendedDynamicState = true} // vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT
            };

            // create a Device
            float queuePriority = 0.5f;
            vk::DeviceQueueCreateInfo deviceQueueCreateInfo{
                .queueFamilyIndex = queueIndex, .queueCount = 1, .pQueuePriorities = &queuePriority
            };
            vk::DeviceCreateInfo deviceCreateInfo{
                .pNext = &featureChain.get<vk::PhysicalDeviceFeatures2>(),
                .queueCreateInfoCount = 1,
                .pQueueCreateInfos = &deviceQueueCreateInfo,
                .enabledExtensionCount = static_cast<uint32_t>(requiredDeviceExtension.size()),
                .ppEnabledExtensionNames = requiredDeviceExtension.data()
            };

            device = vk::raii::Device(physicalDevice, deviceCreateInfo);
            queue = vk::raii::Queue(device, queueIndex, 0);
        }

#pragma endregion

#pragma region step3-window-surface-and-swap-chain

        /**
         * STEP 3 - Window surface and swap chain
         * Unless you're only interested in offscreen rendering, you will need to create a window to present rendered images to.
         * Windows can be created with the native platform APIs or libraries like GLFW and SDL. We will be using GLFW in this tutorial,
         * but more about that in the next chapter.
         *
         * We need two more components to actually render to a window: a window surface (VkSurfaceKHR) and a swap chain (VkSwapchainKHR).
         * The KHR postfix means that these objects are part of a Vulkan extension. The Vulkan API itself is completely platform agnostic,
         * which is why we need to use the standardized WSI (Window System Interface) extension to interact with the window manager.
         * The surface is a cross-platform abstraction over windows to render to and is generally instantiated by providing a reference
         * to the native window handle, for example HWND on Windows. Luckily, the GLFW library has a built-in function to deal with
         * the platform specific details of this.
         *
         * The swap chain is a collection of render targets. Its basic purpose is to ensure that the image that we're currently rendering
         * to is different from the one that is currently on the screen. This is important to make sure that only complete images are shown.
         * Every time we want to draw a frame we have to ask the swap chain to provide us with an image to render to. When we've finished
         * drawing a frame, the image is returned to the swap chain for it to be presented to the screen at some point. The number of render
         * targets and conditions for presenting finished images to the screen depends on the present mode. Common present modes are
         * double buffering (vsync) and triple buffering. We'll look into these in the swap chain creation chapter.
         *
         * Some platforms allow you to render directly to a display without interacting with any window manager through the
         * VK_KHR_display and VK_KHR_display_swapchain extensions. These allow you to create a surface that represents the entire screen
         * and could be used to implement your own window manager, for example.
         */

        /**
         * Creates a swap chain for the window surface using its supported capabilities,
         * formats, and presentation modes, then retrieves its images.
         *
         * @see <a href="https://docs.vulkan.org/tutorial/latest/03_Drawing_a_triangle/01_Presentation/01_Swap_chain.html">Vulkan swap chain</a>
         * @see <a href="https://docs.vulkan.org/refpages/latest/refpages/source/VkSwapchainCreateInfoKHR.html">Swap-chain create info</a>
         * @see <a href="https://docs.vulkan.org/refpages/latest/refpages/source/VkSurfaceCapabilitiesKHR.html">Surface capabilities</a>
         */
        void createSwapChain() {
            const vk::SurfaceCapabilitiesKHR surfaceCapabilities = physicalDevice.getSurfaceCapabilitiesKHR(*surface);
            swapChainExtent = chooseSwapExtent(surfaceCapabilities);
            const uint32_t minImageCount = chooseSwapMinImageCount(surfaceCapabilities);

            const std::vector<vk::SurfaceFormatKHR> availableFormats = physicalDevice.getSurfaceFormatsKHR(*surface);
            swapChainSurfaceFormat = chooseSwapSurfaceFormat(availableFormats);

            const std::vector<vk::PresentModeKHR> availablePresentModes = physicalDevice.getSurfacePresentModesKHR(
                *surface);
            const vk::PresentModeKHR presentMode = chooseSwapPresentMode(availablePresentModes);

            const vk::SwapchainCreateInfoKHR swapChainCreateInfo{
                .surface = *surface,
                .minImageCount = minImageCount,
                .imageFormat = swapChainSurfaceFormat.format,
                .imageColorSpace = swapChainSurfaceFormat.colorSpace,
                .imageExtent = swapChainExtent,
                .imageArrayLayers = 1,
                .imageUsage = vk::ImageUsageFlagBits::eColorAttachment,
                .imageSharingMode = vk::SharingMode::eExclusive,
                .preTransform = surfaceCapabilities.currentTransform,
                .compositeAlpha = vk::CompositeAlphaFlagBitsKHR::eOpaque,
                .presentMode = presentMode,
                .clipped = true
            };

            swapChain = vk::raii::SwapchainKHR(device, swapChainCreateInfo);
            swapChainImages = swapChain.getImages();
        }

#pragma endregion

#pragma region step4-image-views-and-framebuffers

        /**
         * STEP 4 - Image views and framebuffers
         * To draw to an image acquired from the swap chain, we have to wrap it into a VkImageView and VkFramebuffer. An image view references a specific part of an image to be used, and a framebuffer references image views that are to be used for color, depth and stencil targets. Because there could be many different images in the swap chain, we'll preemptively create an image view and framebuffer for each of them and select the right one at draw time.
         */
        void createImageViews() {
            assert(swapChainImageViews.empty());

            swapChainImageViews.reserve(swapChainImages.size());
            for (auto &image: swapChainImages) {
                swapChainImageViews.emplace_back(
                    createImageView(image, swapChainSurfaceFormat.format, vk::ImageAspectFlagBits::eColor, 1));
            }
        }

        void createDescriptorSetLayout() {
            std::array<vk::DescriptorSetLayoutBinding, 2> bindings{
                {
                    {
                        .binding = 0, .descriptorType = vk::DescriptorType::eUniformBuffer, .descriptorCount = 1,
                        .stageFlags = vk::ShaderStageFlagBits::eVertex
                    },
                    {
                        .binding = 1, .descriptorType = vk::DescriptorType::eCombinedImageSampler, .descriptorCount = 1,
                        .stageFlags = vk::ShaderStageFlagBits::eFragment
                    }
                }
            };

            const vk::DescriptorSetLayoutCreateInfo layoutInfo{
                .bindingCount = static_cast<uint32_t>(bindings.size()), .pBindings = bindings.data()
            };
            descriptorSetLayout = vk::raii::DescriptorSetLayout(device, layoutInfo);
        }

#pragma endregion

#pragma region step5-render-passes

        /**
         * STEP 5 - Render passes
         * Render passes in Vulkan describe the type of images that are used during rendering operations,
         * how they will be used, and how their contents should be treated.
         *
         * In our initial triangle rendering application, we'll tell Vulkan that we will use a single image
         * as a color target and that we want it to be cleared to a solid color right before the drawing operation.
         * Whereas a render pass only describes the type of images, a VkFramebuffer actually binds specific images
         * to these slots.
         */
#pragma endregion

#pragma region step6-graphics-pipeline
        /**
         * STEP 6 - Graphics pipeline
         * The graphics pipeline in Vulkan is set up by creating a VkPipeline object. It describes the configurable state
         * of the graphics card, like the viewport size and depth buffer operation, and the programmable state using
         * VkShaderModule objects. The VkShaderModule objects are created from shader byte code. The driver also needs
         * to know which render targets will be used in the pipeline, which we specify by referencing the render pass.
         *
         * One of the most distinctive features of Vulkan compared to existing APIs is that almost all configuration
         * of the graphics pipeline needs to be set in advance. That means that if you want to switch to a different
         * shader or slightly change your vertex layout, then you need to entirely recreate the graphics pipeline.
         * That means that you will have to create many VkPipeline objects in advance for all the different combinations
         * you need for your rendering operations. Only some basic configuration, like viewport size and clear color,
         * can be changed dynamically. All of the state also needs to be described explicitly; there is no default
         * color blend state, for example.
         *
         * The good news is that because you're doing the equivalent of ahead-of-time compilation versus just-in-time
         * compilation, there are more optimization opportunities for the driver and runtime performance is more
         * predictable, because large state changes like switching to a different graphics pipeline are made very explicit.
         */
        void createGraphicsPipeline() {
            vk::raii::ShaderModule shaderModule = createShaderModule(readFile(SHADER_FILE_PATH));

            vk::PipelineShaderStageCreateInfo vertShaderStageInfo{
                .stage = vk::ShaderStageFlagBits::eVertex, .module = shaderModule, .pName = "vertMain"
            };
            vk::PipelineShaderStageCreateInfo fragShaderStageInfo{
                .stage = vk::ShaderStageFlagBits::eFragment, .module = shaderModule, .pName = "fragMain"
            };
            vk::PipelineShaderStageCreateInfo shaderStages[] = {vertShaderStageInfo, fragShaderStageInfo};

            auto bindingDescription = Vertex::getBindingDescription();
            auto attributeDescriptions = Vertex::getAttributeDescriptions();
            vk::PipelineVertexInputStateCreateInfo vertexInputInfo{
                .vertexBindingDescriptionCount = 1,
                .pVertexBindingDescriptions = &bindingDescription,
                .vertexAttributeDescriptionCount = static_cast<uint32_t>(attributeDescriptions.size()),
                .pVertexAttributeDescriptions = attributeDescriptions.data()
            };
            vk::PipelineInputAssemblyStateCreateInfo inputAssembly{.topology = vk::PrimitiveTopology::eTriangleList};
            vk::PipelineViewportStateCreateInfo viewportState{.viewportCount = 1, .scissorCount = 1};

            vk::PipelineRasterizationStateCreateInfo rasterizer{
                .depthClampEnable = vk::False,
                .rasterizerDiscardEnable = vk::False,
                .polygonMode = vk::PolygonMode::eFill,
                .cullMode = vk::CullModeFlagBits::eBack,
                .frontFace = vk::FrontFace::eCounterClockwise,
                .depthBiasEnable = vk::False,
                .lineWidth = 1.0f
            };

            vk::PipelineMultisampleStateCreateInfo multisampling{
                .rasterizationSamples = msaaSamples, .sampleShadingEnable = vk::False
            };

            vk::PipelineDepthStencilStateCreateInfo depthStencil{
                .depthTestEnable = vk::True,
                .depthWriteEnable = vk::True,
                .depthCompareOp = vk::CompareOp::eLess,
                .depthBoundsTestEnable = vk::False,
                .stencilTestEnable = vk::False
            };
            vk::PipelineColorBlendAttachmentState colorBlendAttachment{
                .blendEnable = vk::False,
                .colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                                  vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA
            };

            vk::PipelineColorBlendStateCreateInfo colorBlending{
                .logicOpEnable = vk::False, .logicOp = vk::LogicOp::eCopy, .attachmentCount = 1,
                .pAttachments = &colorBlendAttachment
            };

            std::vector<vk::DynamicState> dynamicStates = {vk::DynamicState::eViewport, vk::DynamicState::eScissor};
            vk::PipelineDynamicStateCreateInfo dynamicState{
                .dynamicStateCount = static_cast<uint32_t>(dynamicStates.size()), .pDynamicStates = dynamicStates.data()
            };

            vk::PipelineLayoutCreateInfo pipelineLayoutInfo{
                .setLayoutCount = 1, .pSetLayouts = &*descriptorSetLayout, .pushConstantRangeCount = 0
            };
            pipelineLayout = vk::raii::PipelineLayout(device, pipelineLayoutInfo);

            vk::Format depthFormat = findDepthFormat();

            vk::StructureChain<vk::GraphicsPipelineCreateInfo, vk::PipelineRenderingCreateInfo> pipelineCreateInfoChain
                    = {
                        {
                            .stageCount = 2,
                            .pStages = shaderStages,
                            .pVertexInputState = &vertexInputInfo,
                            .pInputAssemblyState = &inputAssembly,
                            .pViewportState = &viewportState,
                            .pRasterizationState = &rasterizer,
                            .pMultisampleState = &multisampling,
                            .pDepthStencilState = &depthStencil,
                            .pColorBlendState = &colorBlending,
                            .pDynamicState = &dynamicState,
                            .layout = pipelineLayout,
                            .renderPass = nullptr
                        },
                        {
                            .colorAttachmentCount = 1, .pColorAttachmentFormats = &swapChainSurfaceFormat.format,
                            .depthAttachmentFormat = depthFormat
                        }
                    };

            graphicsPipeline = vk::raii::Pipeline(device, nullptr,
                                                  pipelineCreateInfoChain.get<vk::GraphicsPipelineCreateInfo>());
        }

#pragma endregion

#pragma region step7-command-pools-and-command-buffers

        /**
         * STEP 7 - Command pools and command buffers
         * Many Vulkan operations that we want to execute, like drawing operations, need to be submitted to a queue.
         * These operations first need to be recorded into a VkCommandBuffer before they can be submitted. These
         * command buffers are allocated from a VkCommandPool that is associated with a specific queue family.
         *
         * To draw a simple triangle, we need to record a command buffer with the following operations:
         * - Begin the render pass
         * - Bind the graphics pipeline
         * - Draw 3 vertices
         * - End the render pass
         *
         * Because the image in the framebuffer depends on which specific image the swap chain will give us, we need
         * to record a command buffer for each possible image and select the right one at draw time. The alternative
         * would be to record the command buffer again every frame, which is not as efficient.
         */
        void createCommandPool() {
            const vk::CommandPoolCreateInfo poolInfo{
                .flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
                .queueFamilyIndex = queueIndex
            };
            commandPool = vk::raii::CommandPool(device, poolInfo);
        }

#pragma endregion

#pragma region outside-of-order-steps

        void createColorResources() {
            const vk::Format colorFormat = swapChainSurfaceFormat.format;

            std::tie(colorImage, colorImageMemory) = createImage(swapChainExtent.width,
                                                                 swapChainExtent.height,
                                                                 1,
                                                                 msaaSamples,
                                                                 colorFormat,
                                                                 vk::ImageTiling::eOptimal,
                                                                 vk::ImageUsageFlagBits::eTransientAttachment |
                                                                 vk::ImageUsageFlagBits::eColorAttachment,
                                                                 vk::MemoryPropertyFlagBits::eDeviceLocal);
            colorImageView = createImageView(colorImage, colorFormat, vk::ImageAspectFlagBits::eColor, 1);
        }

        void createDepthResources() {
            const vk::Format depthFormat = findDepthFormat();

            std::tie(depthImage, depthImageMemory) = createImage(swapChainExtent.width,
                                                                 swapChainExtent.height,
                                                                 1,
                                                                 msaaSamples,
                                                                 depthFormat,
                                                                 vk::ImageTiling::eOptimal,
                                                                 vk::ImageUsageFlagBits::eDepthStencilAttachment,
                                                                 vk::MemoryPropertyFlagBits::eDeviceLocal);
            depthImageView = createImageView(depthImage, depthFormat, vk::ImageAspectFlagBits::eDepth, 1);
        }

        [[nodiscard]] vk::Format findSupportedFormat(const std::vector<vk::Format> &candidates,
                                                     const vk::ImageTiling tiling,
                                                     const vk::FormatFeatureFlags features) const {
            for (const auto format: candidates) {
                vk::FormatProperties props = physicalDevice.getFormatProperties(format);

                if (tiling == vk::ImageTiling::eLinear && (props.linearTilingFeatures & features) == features) {
                    return format;
                }
                if (tiling == vk::ImageTiling::eOptimal && (props.optimalTilingFeatures & features) == features) {
                    return format;
                }
            }

            throw std::runtime_error("failed to find supported format!");
        }

        [[nodiscard]] vk::Format findDepthFormat() const {
            return findSupportedFormat({
                                           vk::Format::eD32Sfloat, vk::Format::eD32SfloatS8Uint,
                                           vk::Format::eD24UnormS8Uint
                                       },
                                       vk::ImageTiling::eOptimal,
                                       vk::FormatFeatureFlagBits::eDepthStencilAttachment);
        }

        void createTextureImage() {  // TODO: replace for voxel engine
            constexpr auto textureFile = DIRT_TEXTURE_FILE_PATH;

            int texWidth = 0, texHeight = 0, texChannels = 0;
            std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
                stbi_load(textureFile, &texWidth, &texHeight, &texChannels, STBI_rgb_alpha), stbi_image_free);

            if (!pixels) {
                throw std::runtime_error("failed to load texture image: " + std::string(textureFile));
            }

            const auto width = static_cast<std::size_t>(texWidth);
            const auto height = static_cast<std::size_t>(texHeight);
            constexpr std::size_t bytesPerPixel = 4;
            if (width > std::numeric_limits<std::size_t>::max() / height / bytesPerPixel) {
                throw std::length_error("texture image is too large!");
            }
            const std::size_t imageSize = width * height * bytesPerPixel;
            if constexpr (sizeof(std::size_t) > sizeof(vk::DeviceSize)) {
                if (imageSize > static_cast<std::size_t>(std::numeric_limits<vk::DeviceSize>::max())) {
                    throw std::length_error("texture image is too large!");
                }
            }
            const auto imageBufferSize = static_cast<vk::DeviceSize>(imageSize);
            mipLevels = static_cast<uint32_t>(std::floor(std::log2(std::max(texWidth, texHeight)))) + 1;

            auto [stagingBuffer, stagingBufferMemory] =
                    createBuffer(imageBufferSize, vk::BufferUsageFlagBits::eTransferSrc,
                                 vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);

            void *data = stagingBufferMemory.mapMemory(0, imageBufferSize);
            memcpy(data, pixels.get(), imageSize);
            stagingBufferMemory.unmapMemory();

            std::tie(textureImage, textureImageMemory) =
                    createImage(texWidth,
                                texHeight,
                                mipLevels,
                                vk::SampleCountFlagBits::e1,
                                vk::Format::eR8G8B8A8Srgb,
                                vk::ImageTiling::eOptimal,
                                vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst |
                                vk::ImageUsageFlagBits::eSampled,
                                vk::MemoryPropertyFlagBits::eDeviceLocal);

            vk::raii::CommandBuffer commandBuffer = beginSingleTimeCommands();
            transitionImageLayout(commandBuffer, textureImage, vk::ImageLayout::eUndefined,
                                  vk::ImageLayout::eTransferDstOptimal, mipLevels);
            copyBufferToImage(commandBuffer, stagingBuffer, textureImage, static_cast<uint32_t>(texWidth),
                              static_cast<uint32_t>(texHeight));
            generateMipmaps(commandBuffer, textureImage, vk::Format::eR8G8B8A8Srgb, texWidth, texHeight, mipLevels);
            endSingleTimeCommands(std::move(commandBuffer));
        }

        void generateMipmaps(const vk::raii::CommandBuffer &commandBuffer,  // TODO: replace for voxel engine
                             const vk::raii::Image &image,
                             const vk::Format imageFormat,
                             const int32_t texWidth,
                             const int32_t texHeight,
                             const uint32_t levelCount) const {
            // Check if image format supports linear blitting
            if (const vk::FormatProperties formatProperties = physicalDevice.getFormatProperties(imageFormat); !(formatProperties.optimalTilingFeatures & vk::FormatFeatureFlagBits::eSampledImageFilterLinear)) {
                throw std::runtime_error("texture image format does not support linear blitting!");
            }

            vk::ImageMemoryBarrier barrier = {
                .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                .dstAccessMask = vk::AccessFlagBits::eTransferRead,
                .oldLayout = vk::ImageLayout::eTransferDstOptimal,
                .newLayout = vk::ImageLayout::eTransferSrcOptimal,
                .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
                .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
                .image = image,
                .subresourceRange = {.aspectMask = vk::ImageAspectFlagBits::eColor, .levelCount = 1, .layerCount = 1}
            };

            int32_t mipWidth = texWidth;
            int32_t mipHeight = texHeight;

            for (uint32_t i = 1; i < levelCount; i++) {
                barrier.subresourceRange.baseMipLevel = i - 1;
                barrier.oldLayout = vk::ImageLayout::eTransferDstOptimal;
                barrier.newLayout = vk::ImageLayout::eTransferSrcOptimal;
                barrier.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
                barrier.dstAccessMask = vk::AccessFlagBits::eTransferRead;

                commandBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
                                              vk::PipelineStageFlagBits::eTransfer,
                                              {}, {}, {}, barrier);

                vk::ImageBlit blit = {
                    .srcSubresource = {
                        .aspectMask = vk::ImageAspectFlagBits::eColor, .mipLevel = i - 1, .layerCount = 1
                    },
                    .srcOffsets = std::array<vk::Offset3D, 2>({{}, {.x = mipWidth, .y = mipHeight, .z = 1}}),
                    .dstSubresource = {.aspectMask = vk::ImageAspectFlagBits::eColor, .mipLevel = i, .layerCount = 1},
                    .dstOffsets = std::array<vk::Offset3D, 2>({
                        {}, {.x = 1 < mipWidth ? mipWidth / 2 : 1, .y = 1 < mipHeight ? mipHeight / 2 : 1, .z = 1}
                    })
                };

                commandBuffer.blitImage(image, vk::ImageLayout::eTransferSrcOptimal, image,
                                        vk::ImageLayout::eTransferDstOptimal, blit, vk::Filter::eLinear);

                barrier.oldLayout = vk::ImageLayout::eTransferSrcOptimal;
                barrier.newLayout = vk::ImageLayout::eShaderReadOnlyOptimal;
                barrier.srcAccessMask = vk::AccessFlagBits::eTransferRead;
                barrier.dstAccessMask = vk::AccessFlagBits::eShaderRead;

                commandBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
                                              vk::PipelineStageFlagBits::eFragmentShader, {}, {}, {}, barrier);

                if (1 < mipWidth) {
                    mipWidth /= 2;
                }
                if (1 < mipHeight) {
                    mipHeight /= 2;
                }
            }

            barrier.subresourceRange.baseMipLevel = levelCount - 1;
            barrier.oldLayout = vk::ImageLayout::eTransferDstOptimal;
            barrier.newLayout = vk::ImageLayout::eShaderReadOnlyOptimal;
            barrier.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
            barrier.dstAccessMask = vk::AccessFlagBits::eShaderRead;

            commandBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
                                          vk::PipelineStageFlagBits::eFragmentShader,
                                          {}, {}, {}, barrier);
        }

        [[nodiscard]] vk::SampleCountFlagBits getMaxUsableSampleCount() const {
            const vk::PhysicalDeviceProperties physicalDeviceProperties = physicalDevice.getProperties();

            const vk::SampleCountFlags counts = physicalDeviceProperties.limits.framebufferColorSampleCounts &
                                                physicalDeviceProperties.limits.framebufferDepthSampleCounts;
            if (counts & vk::SampleCountFlagBits::e64) {
                return vk::SampleCountFlagBits::e64;
            }
            if (counts & vk::SampleCountFlagBits::e32) {
                return vk::SampleCountFlagBits::e32;
            }
            if (counts & vk::SampleCountFlagBits::e16) {
                return vk::SampleCountFlagBits::e16;
            }
            if (counts & vk::SampleCountFlagBits::e8) {
                return vk::SampleCountFlagBits::e8;
            }
            if (counts & vk::SampleCountFlagBits::e4) {
                return vk::SampleCountFlagBits::e4;
            }
            if (counts & vk::SampleCountFlagBits::e2) {
                return vk::SampleCountFlagBits::e2;
            }

            return vk::SampleCountFlagBits::e1;
        }

        void createTextureImageView() {  // TODO: replace for voxel engine
            textureImageView = createImageView(*textureImage, vk::Format::eR8G8B8A8Srgb,
                                               vk::ImageAspectFlagBits::eColor,
                                               mipLevels);
        }

        void createTextureSampler() {  // TODO: replace for voxel engine
            const vk::PhysicalDeviceProperties properties = physicalDevice.getProperties();
            const vk::SamplerCreateInfo samplerInfo{
                .magFilter = vk::Filter::eNearest,
                .minFilter = vk::Filter::eNearest,
                .mipmapMode = vk::SamplerMipmapMode::eNearest,
                .addressModeU = vk::SamplerAddressMode::eRepeat,
                .addressModeV = vk::SamplerAddressMode::eRepeat,
                .addressModeW = vk::SamplerAddressMode::eRepeat,
                .mipLodBias = 0.0f,
                .anisotropyEnable = vk::False,
                .maxAnisotropy = properties.limits.maxSamplerAnisotropy,
                .compareEnable = vk::False,
                .compareOp = vk::CompareOp::eAlways
            };
            textureSampler = vk::raii::Sampler(device, samplerInfo);
        }

        [[nodiscard]] vk::raii::ImageView createImageView(vk::Image const &image, vk::Format format,
                                                          vk::ImageAspectFlags aspectFlags, uint32_t levelCount) const {
            vk::ImageViewCreateInfo viewInfo{
                .image = image,
                .viewType = vk::ImageViewType::e2D,
                .format = format,
                .subresourceRange = {
                    .aspectMask = aspectFlags, .baseMipLevel = 0, .levelCount = levelCount, .baseArrayLayer = 0,
                    .layerCount = 1
                }
            };
            return {device, viewInfo};
        }

        [[nodiscard]] std::pair<vk::raii::Image, vk::raii::DeviceMemory>
        createImage(const uint32_t width,
                    const uint32_t height,
                    const uint32_t levelCount,
                    const vk::SampleCountFlagBits numSamples,
                    const vk::Format format,
                    const vk::ImageTiling tiling,
                    const vk::ImageUsageFlags usage,
                    const vk::MemoryPropertyFlags properties) const {
            const vk::ImageCreateInfo imageInfo{
                .imageType = vk::ImageType::e2D,
                .format = format,
                .extent = {.width = width, .height = height, .depth = 1},
                .mipLevels = levelCount,
                .arrayLayers = 1,
                .samples = numSamples,
                .tiling = tiling,
                .usage = usage,
                .sharingMode = vk::SharingMode::eExclusive,
                .initialLayout = vk::ImageLayout::eUndefined
            };

            auto image = vk::raii::Image(device, imageInfo);

            const vk::MemoryRequirements memRequirements = image.getMemoryRequirements();
            const vk::MemoryAllocateInfo allocInfo{
                .allocationSize = memRequirements.size,
                .memoryTypeIndex = findMemoryType(memRequirements.memoryTypeBits, properties)
            };
            auto imageMemory = vk::raii::DeviceMemory(device, allocInfo);
            image.bindMemory(imageMemory, 0);

            return {std::move(image), std::move(imageMemory)};
        }

        static void transitionImageLayout(
            const vk::raii::CommandBuffer &commandBuffer, vk::raii::Image const &image, const vk::ImageLayout oldLayout,
            const vk::ImageLayout newLayout, const uint32_t levelCount) {
            vk::ImageMemoryBarrier barrier{
                .oldLayout = oldLayout,
                .newLayout = newLayout,
                .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
                .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
                .image = image,
                .subresourceRange = {
                    .aspectMask = vk::ImageAspectFlagBits::eColor, .levelCount = levelCount, .layerCount = 1
                }
            };

            vk::PipelineStageFlags sourceStage;
            vk::PipelineStageFlags destinationStage;

            if (oldLayout == vk::ImageLayout::eUndefined && newLayout == vk::ImageLayout::eTransferDstOptimal) {
                barrier.srcAccessMask = {};
                barrier.dstAccessMask = vk::AccessFlagBits::eTransferWrite;

                sourceStage = vk::PipelineStageFlagBits::eTopOfPipe;
                destinationStage = vk::PipelineStageFlagBits::eTransfer;
            } else if (oldLayout == vk::ImageLayout::eTransferDstOptimal && newLayout ==
                       vk::ImageLayout::eShaderReadOnlyOptimal) {
                barrier.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
                barrier.dstAccessMask = vk::AccessFlagBits::eShaderRead;

                sourceStage = vk::PipelineStageFlagBits::eTransfer;
                destinationStage = vk::PipelineStageFlagBits::eFragmentShader;
            } else {
                throw std::invalid_argument("unsupported layout transition!");
            }
            commandBuffer.pipelineBarrier(sourceStage, destinationStage, {}, {}, {}, barrier);
        }

        static void copyBufferToImage(const vk::raii::CommandBuffer &commandBuffer, const vk::raii::Buffer &buffer,
                                      const vk::raii::Image &image, const uint32_t width, const uint32_t height) {
            const vk::BufferImageCopy region{
                .bufferOffset = 0,
                .bufferRowLength = 0,
                .bufferImageHeight = 0,
                .imageSubresource = {
                    .aspectMask = vk::ImageAspectFlagBits::eColor, .mipLevel = 0, .baseArrayLayer = 0, .layerCount = 1
                },
                .imageOffset = {.x = 0, .y = 0, .z = 0},
                .imageExtent = {.width = width, .height = height, .depth = 1}
            };
            commandBuffer.copyBufferToImage(buffer, image, vk::ImageLayout::eTransferDstOptimal, region);
        }

        void loadModel() {  // TODO: replace for voxel engine
            tinyobj::attrib_t attrib;
            std::vector<tinyobj::shape_t> shapes;
            std::vector<tinyobj::material_t> materials;
            std::string warn, err;

            if (!tinyobj::LoadObj(&attrib, &shapes, &materials, &warn, &err, MODEL_PATH.c_str())) {
                throw std::runtime_error(warn + err);
            }

            std::unordered_map<Vertex, uint32_t> uniqueVertices{};

            for (const auto &shape: shapes) {
                for (const auto &index: shape.mesh.indices) {
                    Vertex vertex{};

                    vertex.pos = {
                        attrib.vertices[3 * index.vertex_index + 0],
                        attrib.vertices[3 * index.vertex_index + 1],
                        attrib.vertices[3 * index.vertex_index + 2]
                    };

                    vertex.texCoord = {
                        attrib.texcoords[2 * index.texcoord_index + 0],
                        1.0f - attrib.texcoords[2 * index.texcoord_index + 1]
                    };

                    vertex.color = {1.0f, 1.0f, 1.0f};

                    auto [it, inserted] = uniqueVertices.insert({vertex, static_cast<uint32_t>(vertices.size())});
                    if (inserted) {
                        vertices.push_back(vertex);
                    }

                    indices.push_back(it->second);
                }
            }
        }

        void createModel() {
            constexpr glm::vec3 white{1.0f, 1.0f, 1.0f};
            
            // Create and fill block map
            BlockMap map;
            map.fill(1);  // fill with dirt (block ID 1)
            
            // Helper: add a cube at grid position (gx, gy, gz)
            auto addCube = [&](int gx, int gy, int gz) {
                const float ox = static_cast<float>(gx) - 1.0f;  // center the 3×3 grid
                const auto oy = static_cast<float>(gy);
                const float oz = static_cast<float>(gz) - 1.0f;
                const auto base = static_cast<uint32_t>(vertices.size());
                
                vertices.insert(vertices.end(), {
                    // Front face (z = +0.5)
                    Vertex{.pos = {ox-0.5f, oy-0.5f, oz+0.5f}, .color = white, .texCoord = {0, 0}},
                    Vertex{.pos = {ox+0.5f, oy-0.5f, oz+0.5f}, .color = white, .texCoord = {1, 0}},
                    Vertex{.pos = {ox+0.5f, oy+0.5f, oz+0.5f}, .color = white, .texCoord = {1, 1}},
                    Vertex{.pos = {ox-0.5f, oy+0.5f, oz+0.5f}, .color = white, .texCoord = {0, 1}},
                    // Back face (z = -0.5)
                    Vertex{.pos = {ox+0.5f, oy-0.5f, oz-0.5f}, .color = white, .texCoord = {0, 0}},
                    Vertex{.pos = {ox-0.5f, oy-0.5f, oz-0.5f}, .color = white, .texCoord = {1, 0}},
                    Vertex{.pos = {ox-0.5f, oy+0.5f, oz-0.5f}, .color = white, .texCoord = {1, 1}},
                    Vertex{.pos = {ox+0.5f, oy+0.5f, oz-0.5f}, .color = white, .texCoord = {0, 1}},
                    // Left face (x = -0.5)
                    Vertex{.pos = {ox-0.5f, oy-0.5f, oz-0.5f}, .color = white, .texCoord = {0, 0}},
                    Vertex{.pos = {ox-0.5f, oy-0.5f, oz+0.5f}, .color = white, .texCoord = {1, 0}},
                    Vertex{.pos = {ox-0.5f, oy+0.5f, oz+0.5f}, .color = white, .texCoord = {1, 1}},
                    Vertex{.pos = {ox-0.5f, oy+0.5f, oz-0.5f}, .color = white, .texCoord = {0, 1}},
                    // Right face (x = +0.5)
                    Vertex{.pos = {ox+0.5f, oy-0.5f, oz+0.5f}, .color = white, .texCoord = {0, 0}},
                    Vertex{.pos = {ox+0.5f, oy-0.5f, oz-0.5f}, .color = white, .texCoord = {1, 0}},
                    Vertex{.pos = {ox+0.5f, oy+0.5f, oz-0.5f}, .color = white, .texCoord = {1, 1}},
                    Vertex{.pos = {ox+0.5f, oy+0.5f, oz+0.5f}, .color = white, .texCoord = {0, 1}},
                    // Top face (y = +0.5)
                    Vertex{.pos = {ox-0.5f, oy+0.5f, oz+0.5f}, .color = white, .texCoord = {0, 0}},
                    Vertex{.pos = {ox+0.5f, oy+0.5f, oz+0.5f}, .color = white, .texCoord = {1, 0}},
                    Vertex{.pos = {ox+0.5f, oy+0.5f, oz-0.5f}, .color = white, .texCoord = {1, 1}},
                    Vertex{.pos = {ox-0.5f, oy+0.5f, oz-0.5f}, .color = white, .texCoord = {0, 1}},
                    // Bottom face (y = -0.5)
                    Vertex{.pos = {ox-0.5f, oy-0.5f, oz-0.5f}, .color = white, .texCoord = {0, 0}},
                    Vertex{.pos = {ox+0.5f, oy-0.5f, oz-0.5f}, .color = white, .texCoord = {1, 0}},
                    Vertex{.pos = {ox+0.5f, oy-0.5f, oz+0.5f}, .color = white, .texCoord = {1, 1}},
                    Vertex{.pos = {ox-0.5f, oy-0.5f, oz+0.5f}, .color = white, .texCoord = {0, 1}}
                });
                
                indices.insert(indices.end(), {
                    base+0,  base+1,  base+2,  base+0,  base+2,  base+3,
                    base+4,  base+5,  base+6,  base+4,  base+6,  base+7,
                    base+8,  base+9,  base+10, base+8,  base+10, base+11,
                    base+12, base+13, base+14, base+12, base+14, base+15,
                    base+16, base+17, base+18, base+16, base+18, base+19,
                    base+20, base+21, base+22, base+20, base+22, base+23
                });
            };
            
            // Iterate over block map and generate cubes for non-air blocks
            for (int z = 0; z < BlockMap::SIZE_Z; z++) {
                for (int y = 0; y < BlockMap::SIZE_Y; y++) {
                    for (int x = 0; x < BlockMap::SIZE_X; x++) {
                        if (map.at(x, y, z) != 0) {  // not air
                            addCube(x, y, z);
                        }
                    }
                }
            }
        }

        void createVertexBuffer() {
            const vk::DeviceSize bufferSize = sizeof(vertices[0]) * vertices.size();

            auto [stagingBuffer, stagingBufferMemory] =
                    createBuffer(bufferSize, vk::BufferUsageFlagBits::eTransferSrc,
                                 vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);

            void *dataStaging = stagingBufferMemory.mapMemory(0, bufferSize);
            memcpy(dataStaging, vertices.data(), bufferSize);
            stagingBufferMemory.unmapMemory();

            std::tie(vertexBuffer, vertexBufferMemory) =
                    createBuffer(
                        bufferSize, vk::BufferUsageFlagBits::eVertexBuffer | vk::BufferUsageFlagBits::eTransferDst,
                        vk::MemoryPropertyFlagBits::eDeviceLocal);

            copyBuffer(stagingBuffer, vertexBuffer, bufferSize);
        }

        [[nodiscard]] std::pair<vk::raii::Buffer, vk::raii::DeviceMemory> createBuffer(
            const vk::DeviceSize size, const vk::BufferUsageFlags usage,
            const vk::MemoryPropertyFlags properties) const {
            const vk::BufferCreateInfo bufferInfo{
                .size = size, .usage = usage, .sharingMode = vk::SharingMode::eExclusive
            };
            auto buffer = vk::raii::Buffer(device, bufferInfo);
            const vk::MemoryRequirements memRequirements = buffer.getMemoryRequirements();
            const vk::MemoryAllocateInfo allocInfo{
                .allocationSize = memRequirements.size,
                .memoryTypeIndex = findMemoryType(memRequirements.memoryTypeBits, properties)
            };
            auto bufferMemory = vk::raii::DeviceMemory(device, allocInfo);
            buffer.bindMemory(*bufferMemory, 0);
            return {std::move(buffer), std::move(bufferMemory)};
        }

        void createIndexBuffer() {
            const vk::DeviceSize bufferSize = sizeof(indices[0]) * indices.size();

            auto [stagingBuffer, stagingBufferMemory] =
                    createBuffer(bufferSize, vk::BufferUsageFlagBits::eTransferSrc,
                                 vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);

            void *data = stagingBufferMemory.mapMemory(0, bufferSize);
            memcpy(data, indices.data(), bufferSize);
            stagingBufferMemory.unmapMemory();

            std::tie(indexBuffer, indexBufferMemory) =
                    createBuffer(
                        bufferSize, vk::BufferUsageFlagBits::eIndexBuffer | vk::BufferUsageFlagBits::eTransferDst,
                        vk::MemoryPropertyFlagBits::eDeviceLocal);

            copyBuffer(stagingBuffer, indexBuffer, bufferSize);
        }

        void createUniformBuffers() {
            for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
                constexpr vk::DeviceSize bufferSize = sizeof(UniformBufferObject);
                auto [buffer, bufferMem] = createBuffer(
                    bufferSize, vk::BufferUsageFlagBits::eUniformBuffer,
                    vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
                uniformBuffers.emplace_back(std::move(buffer));
                uniformBuffersMemory.emplace_back(std::move(bufferMem));
                uniformBuffersMapped.emplace_back(uniformBuffersMemory.back().mapMemory(0, bufferSize));
            }
        }

        void createDescriptorPool() {
            std::array<vk::DescriptorPoolSize, 2> poolSize{
                {
                    {.type = vk::DescriptorType::eUniformBuffer, .descriptorCount = MAX_FRAMES_IN_FLIGHT},
                    {.type = vk::DescriptorType::eCombinedImageSampler, .descriptorCount = MAX_FRAMES_IN_FLIGHT}
                }
            };
            const vk::DescriptorPoolCreateInfo poolInfo{
                .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
                .maxSets = MAX_FRAMES_IN_FLIGHT,
                .poolSizeCount = static_cast<uint32_t>(poolSize.size()),
                .pPoolSizes = poolSize.data()
            };
            descriptorPool = vk::raii::DescriptorPool(device, poolInfo);
        }

        void createDescriptorSets() {
            std::vector<vk::DescriptorSetLayout> layouts(MAX_FRAMES_IN_FLIGHT, descriptorSetLayout);
            const vk::DescriptorSetAllocateInfo allocInfo{
                .descriptorPool = descriptorPool,
                .descriptorSetCount = static_cast<uint32_t>(layouts.size()),
                .pSetLayouts = layouts.data()
            };

            descriptorSets.clear();
            descriptorSets = device.allocateDescriptorSets(allocInfo);

            for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
                vk::DescriptorBufferInfo bufferInfo{
                    .buffer = uniformBuffers[i], .offset = 0, .range = sizeof(UniformBufferObject)
                };
                vk::DescriptorImageInfo imageInfo{
                    .sampler = textureSampler, .imageView = textureImageView,
                    .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal
                };

                std::array<vk::WriteDescriptorSet, 2> descriptorWrites{
                    {
                        {
                            .dstSet = descriptorSets[i],
                            .dstBinding = 0,
                            .dstArrayElement = 0,
                            .descriptorCount = 1,
                            .descriptorType = vk::DescriptorType::eUniformBuffer,
                            .pBufferInfo = &bufferInfo
                        },
                        {
                            .dstSet = descriptorSets[i],
                            .dstBinding = 1,
                            .dstArrayElement = 0,
                            .descriptorCount = 1,
                            .descriptorType = vk::DescriptorType::eCombinedImageSampler,
                            .pImageInfo = &imageInfo
                        }
                    }
                };
                device.updateDescriptorSets(descriptorWrites, {});
            }
        }

        [[nodiscard]] vk::raii::CommandBuffer beginSingleTimeCommands() const {
            const vk::CommandBufferAllocateInfo allocInfo{
                .commandPool = commandPool, .level = vk::CommandBufferLevel::ePrimary, .commandBufferCount = 1
            };
            vk::raii::CommandBuffer commandBuffer = std::move(vk::raii::CommandBuffers(device, allocInfo).front());

            constexpr vk::CommandBufferBeginInfo beginInfo{.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
            commandBuffer.begin(beginInfo);

            return commandBuffer;
        }

        void endSingleTimeCommands(vk::raii::CommandBuffer &&commandBuffer) const {
            commandBuffer.end();

            const vk::SubmitInfo submitInfo{.commandBufferCount = 1, .pCommandBuffers = &*commandBuffer};
            queue.submit(submitInfo, nullptr);
            queue.waitIdle();
        }

        void copyBuffer(const vk::raii::Buffer &srcBuffer, const vk::raii::Buffer &dstBuffer,
                        const vk::DeviceSize size) const {
            vk::raii::CommandBuffer commandCopyBuffer = beginSingleTimeCommands();
            commandCopyBuffer.copyBuffer(*srcBuffer, *dstBuffer, vk::BufferCopy{.size = size});
            endSingleTimeCommands(std::move(commandCopyBuffer));
        }

        [[nodiscard]] uint32_t findMemoryType(const uint32_t typeFilter, vk::MemoryPropertyFlags properties) const {
            const vk::PhysicalDeviceMemoryProperties memProperties = physicalDevice.getMemoryProperties();

            for (uint32_t i = 0; i < memProperties.memoryTypeCount; i++) {
                if ((typeFilter & (1 << i)) && (memProperties.memoryTypes[i].propertyFlags & properties) ==
                    properties) {
                    return i;
                }
            }

            throw std::runtime_error("failed to find suitable memory type!");
        }

        void createCommandBuffers() {
            commandBuffers.clear();
            const vk::CommandBufferAllocateInfo allocInfo{
                .commandPool = commandPool, .level = vk::CommandBufferLevel::ePrimary,
                .commandBufferCount = MAX_FRAMES_IN_FLIGHT
            };
            commandBuffers = vk::raii::CommandBuffers(device, allocInfo);
        }

        void recordCommandBuffer(const uint32_t imageIndex) {
            const auto &commandBuffer = commandBuffers[frameIndex];
            commandBuffer.begin({});

            // Before starting rendering, transition the swapchain image to vk::ImageLayout::eColorAttachmentOptimal
            transition_image_layout(
                swapChainImages[imageIndex],
                vk::ImageLayout::eUndefined,
                vk::ImageLayout::eColorAttachmentOptimal,
                {}, // srcAccessMask (no need to wait for previous operations)
                vk::AccessFlagBits2::eColorAttachmentWrite, // dstAccessMask
                vk::PipelineStageFlagBits2::eColorAttachmentOutput, // srcStage
                vk::PipelineStageFlagBits2::eColorAttachmentOutput, // dstStage
                vk::ImageAspectFlagBits::eColor);

            // Transition the multisampled color image to vk::ImageLayout::eColorAttachmentOptimal
            transition_image_layout(
                *colorImage,
                vk::ImageLayout::eUndefined,
                vk::ImageLayout::eColorAttachmentOptimal,
                vk::AccessFlagBits2::eColorAttachmentWrite,
                vk::AccessFlagBits2::eColorAttachmentWrite,
                vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                vk::ImageAspectFlagBits::eColor);

            // Transition the depth image to vk::ImageLayout::eDepthAttachmentOptimal
            transition_image_layout(
                *depthImage,
                vk::ImageLayout::eUndefined,
                vk::ImageLayout::eDepthAttachmentOptimal,
                vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
                vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
                vk::PipelineStageFlagBits2::eEarlyFragmentTests | vk::PipelineStageFlagBits2::eLateFragmentTests,
                vk::PipelineStageFlagBits2::eEarlyFragmentTests | vk::PipelineStageFlagBits2::eLateFragmentTests,
                vk::ImageAspectFlagBits::eDepth);

            constexpr vk::ClearValue clearColor = vk::ClearColorValue(0.0f, 0.0f, 0.0f, 1.0f);
            constexpr vk::ClearValue clearDepth = vk::ClearDepthStencilValue(1.0f, 0);

            // Color attachment (multisampled) with resolve attachment
            vk::RenderingAttachmentInfo colorAttachment = {
                .imageView = colorImageView,
                .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
                .resolveMode = vk::ResolveModeFlagBits::eAverage,
                .resolveImageView = swapChainImageViews[imageIndex],
                .resolveImageLayout = vk::ImageLayout::eColorAttachmentOptimal,
                .loadOp = vk::AttachmentLoadOp::eClear,
                .storeOp = vk::AttachmentStoreOp::eStore,
                .clearValue = clearColor
            };

            // Depth attachment
            vk::RenderingAttachmentInfo depthAttachment = {
                .imageView = depthImageView,
                .imageLayout = vk::ImageLayout::eDepthAttachmentOptimal,
                .loadOp = vk::AttachmentLoadOp::eClear,
                .storeOp = vk::AttachmentStoreOp::eDontCare,
                .clearValue = clearDepth
            };

            const vk::RenderingInfo renderingInfo = {
                .renderArea = {.offset = {.x = 0, .y = 0}, .extent = swapChainExtent},
                .layerCount = 1,
                .colorAttachmentCount = 1,
                .pColorAttachments = &colorAttachment,
                .pDepthAttachment = &depthAttachment
            };
            commandBuffer.beginRendering(renderingInfo);
            commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, *graphicsPipeline);
            // Negative height flips Y for Vulkan; see Uniform buffers.
            commandBuffer.setViewport(0, vk::Viewport(0.0f, static_cast<float>(swapChainExtent.height),
                                                      static_cast<float>(swapChainExtent.width),
                                                      -static_cast<float>(swapChainExtent.height), 0.0f, 1.0f));
            commandBuffer.setScissor(0, vk::Rect2D(vk::Offset2D(0, 0), swapChainExtent));
            commandBuffer.bindVertexBuffers(0, *vertexBuffer, {0});
            commandBuffer.bindIndexBuffer(*indexBuffer, 0, vk::IndexTypeValue<decltype(indices)::value_type>::value);
            commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, pipelineLayout, 0,
                                             *descriptorSets[frameIndex], nullptr);
            commandBuffer.drawIndexed(static_cast<uint32_t>(indices.size()), 1, 0, 0, 0);
            commandBuffer.endRendering();

            // After rendering, transition the swapchain image to vk::ImageLayout::ePresentSrcKHR
            transition_image_layout(
                swapChainImages[imageIndex],
                vk::ImageLayout::eColorAttachmentOptimal,
                vk::ImageLayout::ePresentSrcKHR,
                vk::AccessFlagBits2::eColorAttachmentWrite, // srcAccessMask
                {}, // dstAccessMask
                vk::PipelineStageFlagBits2::eColorAttachmentOutput, // srcStage
                vk::PipelineStageFlagBits2::eBottomOfPipe, // dstStage
                vk::ImageAspectFlagBits::eColor);
            commandBuffer.end();
        }

        void transition_image_layout(
            const vk::Image image,
            const vk::ImageLayout old_layout,
            const vk::ImageLayout new_layout,
            const vk::AccessFlags2 src_access_mask,
            const vk::AccessFlags2 dst_access_mask,
            const vk::PipelineStageFlags2 src_stage_mask,
            const vk::PipelineStageFlags2 dst_stage_mask,
            const vk::ImageAspectFlags image_aspect_flags) const {
            vk::ImageMemoryBarrier2 barrier = {
                .srcStageMask = src_stage_mask,
                .srcAccessMask = src_access_mask,
                .dstStageMask = dst_stage_mask,
                .dstAccessMask = dst_access_mask,
                .oldLayout = old_layout,
                .newLayout = new_layout,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = image,
                .subresourceRange = {
                    .aspectMask = image_aspect_flags,
                    .baseMipLevel = 0,
                    .levelCount = 1,
                    .baseArrayLayer = 0,
                    .layerCount = 1
                }
            };
            const vk::DependencyInfo dependency_info = {
                .dependencyFlags = {},
                .imageMemoryBarrierCount = 1,
                .pImageMemoryBarriers = &barrier
            };
            commandBuffers[frameIndex].pipelineBarrier2(dependency_info);
        }

        void createSyncObjects() {
            assert(presentCompleteSemaphores.empty() && renderFinishedSemaphores.empty() && inFlightFences.empty());

            for (size_t i = 0; i < swapChainImages.size(); i++) {
                renderFinishedSemaphores.emplace_back(device, vk::SemaphoreCreateInfo());
            }

            for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
                presentCompleteSemaphores.emplace_back(device, vk::SemaphoreCreateInfo());
                inFlightFences.emplace_back(device, vk::FenceCreateInfo{.flags = vk::FenceCreateFlagBits::eSignaled});
            }
        }

        void updateUniformBuffer(uint32_t currentImage) const {  // TODO: replace model rotation with camera controls
            // Compute camera direction from yaw/pitch
            glm::vec3 direction;
            direction.x = std::cos(glm::radians(yaw)) * std::cos(glm::radians(pitch));
            direction.y = std::sin(glm::radians(pitch));
            direction.z = std::sin(glm::radians(yaw)) * std::cos(glm::radians(pitch));
            direction = glm::normalize(direction);

            const UniformBufferObject ubo{
                .model = glm::mat4(1.0f),
                .view = lookAt(cameraPos, cameraPos + direction, glm::vec3(0.0f, 1.0f, 0.0f)),
                .proj = glm::perspective(glm::radians(45.0f),
                                         static_cast<float>(swapChainExtent.width) /
                                         static_cast<float>(swapChainExtent.height),
                                         0.1f, 100.0f)
            };

            memcpy(uniformBuffersMapped[currentImage], &ubo, sizeof(ubo));
        }
#pragma endregion

#pragma region step8-main-loop
        /**
         * STEP 8 - Main loop
         * Now that the drawing commands have been wrapped into a command buffer, the main loop is quite straightforward.
         * We first acquire an image from the swap chain with vkAcquireNextImageKHR. We can then select the appropriate
         * command buffer for that image and execute it with vkQueueSubmit. Finally, we return the image to the swap chain
         * for presentation to the screen with vkQueuePresentKHR.
         *
         * Operations that are submitted to queues are executed asynchronously. Therefore, we have to use synchronization
         * objects like semaphores to ensure a correct order of execution. Execution of the draw command buffer must be
         * set up to wait on image acquisition to finish, otherwise it may occur that we start rendering to an image that
         * is still being read for presentation on the screen. The vkQueuePresentKHR call in turn needs to wait for
         * rendering to be finished, for which we'll use a second semaphore that is signaled after rendering completes.
         */
        void mainLoop() {
            bool escPressed = false;
            auto lastTime = std::chrono::high_resolution_clock::now();
            while (!glfwWindowShouldClose(window)) {
                glfwPollEvents();

                // Delta time for frame-rate independent movement
                const auto now = std::chrono::high_resolution_clock::now();
                const float deltaTime = std::chrono::duration<float>(now - lastTime).count();
                lastTime = now;

                // Toggle cursor capture on Esc press
                if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS && !escPressed) {
                    escPressed = true;
                    cursorCaptured = !cursorCaptured;
                    glfwSetInputMode(window, GLFW_CURSOR,
                                     cursorCaptured ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
                    firstMouse = true;  // reset mouse delta on recapture
                } else if (glfwGetKey(window, GLFW_KEY_ESCAPE) != GLFW_PRESS) {
                    escPressed = false;
                }

                // WASD movement (horizontal, based on yaw)
                if (cursorCaptured) {
                    constexpr float speed = 3.0f;  // units per second
                    const float velocity = speed * deltaTime;

                    // Forward direction from yaw (horizontal, ignore pitch)
                    glm::vec3 forward{
                        std::cos(glm::radians(yaw)),
                        0.0f,
                        std::sin(glm::radians(yaw))
                    };
                    forward = glm::normalize(forward);

                    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) {
                        cameraPos += forward * velocity;
                    }
                    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) {
                        cameraPos -= forward * velocity;
                    }

                    glm::vec3 up{0.0f, 1.0f, 0.0f};
                    glm::vec3 right = glm::normalize(glm::cross(forward, up));

                    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) {
                        cameraPos -= right * velocity;  // strafe left
                    }
                    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) {
                        cameraPos += right * velocity;  // strafe right
                    }
                }

                drawFrame();
            }

            device.waitIdle();
        }

        void drawFrame() {
            // Note: inFlightFences, presentCompleteSemaphores, and commandBuffers are indexed by frameIndex,
            //       while renderFinishedSemaphores is indexed by imageIndex
            if (const auto fenceResult = device.waitForFences(*inFlightFences[frameIndex], vk::True, UINT64_MAX);
                fenceResult != vk::Result::eSuccess) {
                throw std::runtime_error("failed to wait for fence!");
            }

            vk::Result result;
            uint32_t imageIndex;
            try {
                std::tie(result, imageIndex) = swapChain.acquireNextImage(
                    UINT64_MAX, *presentCompleteSemaphores[frameIndex], nullptr);
            } catch (const vk::OutOfDateKHRError &) {
                recreateSwapChain();
                return;
            }

            if (result == vk::Result::eErrorOutOfDateKHR) {
                recreateSwapChain();
                return;
            }
            // On other success codes than eSuccess and eSuboptimalKHR we just throw an exception.
            // On any error code, acquireNextImage already threw an exception.
            if (result != vk::Result::eSuccess && result != vk::Result::eSuboptimalKHR) {
                assert(result == vk::Result::eTimeout || result == vk::Result::eNotReady);
                throw std::runtime_error("failed to acquire swap chain image!");
            }
            updateUniformBuffer(frameIndex);

            // Only reset the fence if we are submitting work
            device.resetFences(*inFlightFences[frameIndex]);

            commandBuffers[frameIndex].reset();
            recordCommandBuffer(imageIndex);

            vk::PipelineStageFlags waitDestinationStageMask(vk::PipelineStageFlagBits::eColorAttachmentOutput);
            const vk::SubmitInfo submitInfo{
                .waitSemaphoreCount = 1,
                .pWaitSemaphores = &*presentCompleteSemaphores[frameIndex],
                .pWaitDstStageMask = &waitDestinationStageMask,
                .commandBufferCount = 1,
                .pCommandBuffers = &*commandBuffers[frameIndex],
                .signalSemaphoreCount = 1,
                .pSignalSemaphores = &*renderFinishedSemaphores[imageIndex]
            };
            queue.submit(submitInfo, *inFlightFences[frameIndex]);

            const vk::PresentInfoKHR presentInfoKHR{
                .waitSemaphoreCount = 1,
                .pWaitSemaphores = &*renderFinishedSemaphores[imageIndex],
                .swapchainCount = 1,
                .pSwapchains = &*swapChain,
                .pImageIndices = &imageIndex
            };
            try {
                result = queue.presentKHR(presentInfoKHR);
            } catch (const vk::OutOfDateKHRError &) {
                framebufferResized = false;
                frameIndex = (frameIndex + 1) % MAX_FRAMES_IN_FLIGHT;
                recreateSwapChain();
                return;
            }
            if ((result == vk::Result::eSuboptimalKHR) || (result == vk::Result::eErrorOutOfDateKHR) ||
                framebufferResized) {
                framebufferResized = false;
                recreateSwapChain();
            } else {
                // There are no other success codes than eSuccess; on any error code, presentKHR already threw an exception.
                assert(result == vk::Result::eSuccess);
            }
            frameIndex = (frameIndex + 1) % MAX_FRAMES_IN_FLIGHT;
        }

#pragma endregion

#pragma region step9-i-do-not-know-what-this-is
        [[nodiscard]] vk::raii::ShaderModule createShaderModule(const std::vector<char> &code) const {
            const vk::ShaderModuleCreateInfo createInfo{
                .codeSize = code.size(), .pCode = reinterpret_cast<const uint32_t *>(code.data())
            };
            vk::raii::ShaderModule shaderModule{device, createInfo};

            return shaderModule;
        }

        static uint32_t chooseSwapMinImageCount(vk::SurfaceCapabilitiesKHR const &surfaceCapabilities) {
            auto minImageCount = std::max(3u, surfaceCapabilities.minImageCount);
            if ((0 < surfaceCapabilities.maxImageCount) && (surfaceCapabilities.maxImageCount < minImageCount)) {
                minImageCount = surfaceCapabilities.maxImageCount;
            }
            return minImageCount;
        }

        static vk::SurfaceFormatKHR chooseSwapSurfaceFormat(const std::vector<vk::SurfaceFormatKHR> &availableFormats) {
            assert(!availableFormats.empty());
            const auto formatIt = std::ranges::find_if(
                availableFormats,
                [](const auto &format) {
                    return format.format == vk::Format::eB8G8R8A8Srgb && format.colorSpace ==
                           vk::ColorSpaceKHR::eSrgbNonlinear;
                });
            return formatIt != availableFormats.end() ? *formatIt : availableFormats[0];
        }

        static vk::PresentModeKHR chooseSwapPresentMode(std::vector<vk::PresentModeKHR> const &availablePresentModes) {
            assert(
                std::ranges::any_of(availablePresentModes, [](auto presentMode) { return presentMode == vk::
                    PresentModeKHR::
                    eFifo; }));
            return std::ranges::any_of(availablePresentModes,
                                       [](const vk::PresentModeKHR value) {
                                           return vk::PresentModeKHR::eMailbox == value;
                                       })
                       ? vk::PresentModeKHR::eMailbox
                       : vk::PresentModeKHR::eFifo;
        }

        [[nodiscard]] vk::Extent2D chooseSwapExtent(vk::SurfaceCapabilitiesKHR const &capabilities) const {
            if (capabilities.currentExtent.width != std::numeric_limits<uint32_t>::max()) {
                return capabilities.currentExtent;
            }
            int width, height;
            glfwGetFramebufferSize(window, &width, &height);

            return {
                std::clamp<uint32_t>(width, capabilities.minImageExtent.width, capabilities.maxImageExtent.width),
                std::clamp<uint32_t>(height, capabilities.minImageExtent.height, capabilities.maxImageExtent.height)
            };
        }

        [[nodiscard]] static std::vector<const char *> getRequiredInstanceExtensions() {
            uint32_t glfwExtensionCount = 0;
            const auto glfwExtensions = glfwGetRequiredInstanceExtensions(&glfwExtensionCount);

            std::vector extensions(glfwExtensions, glfwExtensions + glfwExtensionCount);
            if (enableValidationLayers) {
                extensions.push_back(vk::EXTDebugUtilsExtensionName);
            }

            return extensions;
        }

        static VKAPI_ATTR vk::Bool32 VKAPI_CALL debugCallback(const vk::DebugUtilsMessageSeverityFlagBitsEXT severity,
                                                              const vk::DebugUtilsMessageTypeFlagsEXT type,
                                                              const vk::DebugUtilsMessengerCallbackDataEXT *
                                                              pCallbackData,
                                                              void *) {
            constexpr vk::DebugUtilsMessageSeverityFlagsEXT reportableSeverities(
                vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning |
                vk::DebugUtilsMessageSeverityFlagBitsEXT::eError);
            const vk::DebugUtilsMessageSeverityFlagsEXT severityFlags(severity);

            if ((severityFlags & reportableSeverities) != vk::DebugUtilsMessageSeverityFlagsEXT{}) {
                std::cerr << "validation layer: type " << to_string(type) << " msg: " << pCallbackData->pMessage <<
                        std::endl;
            }

            return vk::False;
        }

        static std::vector<char> readFile(const std::string &filename) {
            std::ifstream file(filename, std::ios::ate | std::ios::binary);

            if (!file.is_open()) {
                throw std::runtime_error("failed to open file: " + filename);
            }
            const auto fileSize = file.tellg();
            if (fileSize < 0) {
                throw std::runtime_error("failed to determine file size: " + filename);
            }
            std::vector<char> buffer(static_cast<std::size_t>(fileSize));
            file.seekg(0, std::ios::beg);
            file.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
            file.close();

            return buffer;
        }
#pragma endregion
    };

} // namespace

int main() {
    try {
        HelloTriangleApplication app;
        app.run();
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
