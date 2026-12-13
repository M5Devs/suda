/*
 * vk_loader.c — dlopen-based loader for libvulkan.so.1.
 *
 * Resolves all Vulkan function pointers at runtime so SUDA has zero hard
 * build-time dependency on Vulkan headers or libraries.
 *
 * LGPL-3.0-or-later.
 */

#include "vk_loader.h"
#include "vk_types.h"

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Global function table, zero-initialized. */
suda_vk_fn_table_t g_vk;

/* Compute-capable queue family chosen at device creation. */
uint32_t g_vk_compute_queue_family = 0;

/* The loaded libvulkan handle. */
static void *g_libvulkan_handle = NULL;

/* Helper: resolve a symbol from the loader or device. */
#define RESOLVE(fn) do { \
    g_vk.fn = (PFN_##fn)dlsym(g_libvulkan_handle, #fn); \
    if (!g_vk.fn) { \
        fprintf(stderr, "suda: failed to resolve vk%s\n", #fn); \
        return SUDA_ERROR_INVALID_VALUE; \
    } \
} while (0)

/* Resolve an instance-level function pointer via vkGetInstanceProcAddr. */
#define RESOLVE_INST(inst, fn) do { \
    g_vk.fn = (PFN_##fn)g_vk.vkGetInstanceProcAddr(inst, #fn); \
    if (!g_vk.fn) { \
        fprintf(stderr, "suda: failed to resolve instance vk%s\n", #fn); \
        return SUDA_ERROR_INVALID_VALUE; \
    } \
} while (0)

/* Resolve a device-level function pointer via vkGetDeviceProcAddr. */
#define RESOLVE_DEV(dev, fn) do { \
    g_vk.fn = (PFN_##fn)g_vk.vkGetDeviceProcAddr(dev, #fn); \
    if (!g_vk.fn) { \
        fprintf(stderr, "suda: failed to resolve device vk%s\n", #fn); \
        return SUDA_ERROR_INVALID_VALUE; \
    } \
} while (0)

suda_result_t suda_vk_load_libvulkan_impl(void)
{
    if (g_libvulkan_handle)
        return SUDA_SUCCESS;

    /* Try libvulkan.so.1 first, then libvulkan.so. */
    g_libvulkan_handle = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!g_libvulkan_handle) {
        g_libvulkan_handle = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    }
    if (!g_libvulkan_handle) {
        fprintf(stderr, "suda: failed to dlopen libvulkan.so.1: %s\n", dlerror());
        return SUDA_ERROR_INVALID_VALUE;
    }

    /* vkGetInstanceProcAddr is needed to get everything else. */
    g_vk.vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)dlsym(
        g_libvulkan_handle, "vkGetInstanceProcAddr");
    if (!g_vk.vkGetInstanceProcAddr) {
        fprintf(stderr, "suda: failed to resolve vkGetInstanceProcAddr\n");
        return SUDA_ERROR_INVALID_VALUE;
    }

    /* Resolve vkCreateInstance directly from the library handle (it is an
     * instance-level entry point but must be available before any instance
     * exists). Vulkan allows dlsym'ing it from the loader. */
    g_vk.vkCreateInstance = (PFN_vkCreateInstance)dlsym(
        g_libvulkan_handle, "vkCreateInstance");
    if (!g_vk.vkCreateInstance) {
        /* Fall back to vkGetInstanceProcAddr(NULL, ...) which also works. */
        g_vk.vkCreateInstance = (PFN_vkCreateInstance)
            g_vk.vkGetInstanceProcAddr(NULL, "vkCreateInstance");
    }
    if (!g_vk.vkCreateInstance) {
        fprintf(stderr, "suda: failed to resolve vkCreateInstance\n");
        return SUDA_ERROR_INVALID_VALUE;
    }

    /* Resolve core loader functions from the handle. */
    g_vk.vkEnumerateInstanceExtensionProperties =
        (PFN_vkEnumerateInstanceExtensionProperties)dlsym(
            g_libvulkan_handle, "vkEnumerateInstanceExtensionProperties");
    g_vk.vkEnumerateInstanceLayerProperties =
        (PFN_vkEnumerateInstanceLayerProperties)dlsym(
            g_libvulkan_handle, "vkEnumerateInstanceLayerProperties");

    return SUDA_SUCCESS;
}

suda_result_t suda_vk_load_libvulkan(void)
{
    return suda_vk_load_libvulkan_impl();
}

void suda_vk_unload_libvulkan(void)
{
    if (g_libvulkan_handle) {
        dlclose(g_libvulkan_handle);
        g_libvulkan_handle = NULL;
    }
    memset(&g_vk, 0, sizeof(g_vk));
}

int suda_vk_libvulkan_loaded(void)
{
    return g_libvulkan_handle != NULL;
}

/* Create a Vulkan instance and resolve all instance-level function pointers. */
static suda_result_t suda_vk_create_instance(VkInstance *instance)
{
    VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "su",
        .applicationVersion = 1,
        .pEngineName = "suda",
        .engineVersion = 1,
        .apiVersion = VK_API_VERSION_1_1,
    };

    VkInstanceCreateInfo create_info = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app_info,
        .enabledExtensionCount = 0,
        .ppEnabledExtensionNames = NULL,
        .enabledLayerCount = 0,
        .ppEnabledLayerNames = NULL,
    };

    uint32_t r = g_vk.vkCreateInstance(&create_info, NULL, instance);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "suda: vkCreateInstance failed: %u\n", r);
        return SUDA_ERROR_INITIALIZATION_FAILED;
    }

    /* Resolve instance-level functions via vkGetInstanceProcAddr. */
    RESOLVE_INST(*instance, vkEnumeratePhysicalDevices);
    RESOLVE_INST(*instance, vkGetPhysicalDeviceProperties);
    RESOLVE_INST(*instance, vkGetPhysicalDeviceFeatures);
    RESOLVE_INST(*instance, vkGetPhysicalDeviceQueueFamilyProperties);
    RESOLVE_INST(*instance, vkGetPhysicalDeviceMemoryProperties);
    RESOLVE_INST(*instance, vkCreateDevice);
    RESOLVE_INST(*instance, vkDestroyInstance);
    RESOLVE_INST(*instance, vkEnumerateDeviceExtensionProperties);
    RESOLVE_INST(*instance, vkGetDeviceProcAddr);

    return SUDA_SUCCESS;
}

/* Create a logical device and resolve device-level function pointers. */
static suda_result_t suda_vk_create_device(VkPhysicalDevice pdev, VkDevice *dev)
{
    /* Pick a queue family that supports compute. */
    uint32_t family_count = 0;
    g_vk.vkGetPhysicalDeviceQueueFamilyProperties(pdev, &family_count, NULL);
    if (family_count == 0) {
        fprintf(stderr, "suda: no Vulkan queue families\n");
        return SUDA_ERROR_INITIALIZATION_FAILED;
    }
    VkQueueFamilyProperties *families =
        calloc(family_count, sizeof(VkQueueFamilyProperties));
    if (!families)
        return SUDA_ERROR_OUT_OF_MEMORY;
    g_vk.vkGetPhysicalDeviceQueueFamilyProperties(pdev, &family_count, families);

    uint32_t compute_family = UINT32_MAX;
    for (uint32_t i = 0; i < family_count; i++) {
        if (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            compute_family = i;
            break;
        }
    }
    free(families);
    if (compute_family == UINT32_MAX) {
        fprintf(stderr, "suda: no compute-capable Vulkan queue family\n");
        return SUDA_ERROR_NO_DEVICE;
    }
    g_vk_compute_queue_family = compute_family;

    float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_create = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = compute_family,
        .queueCount = 1,
        .pQueuePriorities = &priority,
    };

    /* Enable 64-bit integer support when the device offers it (needed for
     * mul.wide / 64-bit byte-offset addressing). */
    VkPhysicalDeviceFeatures avail;
    VkPhysicalDeviceFeatures enabled;
    memset(&avail, 0, sizeof(avail));
    memset(&enabled, 0, sizeof(enabled));
    g_vk.vkGetPhysicalDeviceFeatures(pdev, &avail);
    enabled.shaderInt64 = avail.shaderInt64;

    VkDeviceCreateInfo create_info = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &queue_create,
        .enabledExtensionCount = 0,
        .ppEnabledExtensionNames = NULL,
        .pEnabledFeatures = &enabled,
    };

    uint32_t r = g_vk.vkCreateDevice(pdev, &create_info, NULL, dev);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "suda: vkCreateDevice failed: %u\n", r);
        return SUDA_ERROR_INITIALIZATION_FAILED;
    }

    /* Resolve device-level functions. */
    RESOLVE_DEV(*dev, vkGetDeviceQueue);
    RESOLVE_DEV(*dev, vkAllocateMemory);
    RESOLVE_DEV(*dev, vkFreeMemory);
    RESOLVE_DEV(*dev, vkMapMemory);
    RESOLVE_DEV(*dev, vkUnmapMemory);
    RESOLVE_DEV(*dev, vkCreateBuffer);
    RESOLVE_DEV(*dev, vkDestroyBuffer);
    RESOLVE_DEV(*dev, vkBindBufferMemory);
    RESOLVE_DEV(*dev, vkGetBufferMemoryRequirements);
    RESOLVE_DEV(*dev, vkCreateShaderModule);
    RESOLVE_DEV(*dev, vkDestroyShaderModule);
    RESOLVE_DEV(*dev, vkCreatePipelineLayout);
    RESOLVE_DEV(*dev, vkDestroyPipelineLayout);
    RESOLVE_DEV(*dev, vkCreateComputePipelines);
    RESOLVE_DEV(*dev, vkDestroyPipeline);
    RESOLVE_DEV(*dev, vkCreateCommandPool);
    RESOLVE_DEV(*dev, vkDestroyCommandPool);
    RESOLVE_DEV(*dev, vkAllocateCommandBuffers);
    RESOLVE_DEV(*dev, vkFreeCommandBuffers);
    RESOLVE_DEV(*dev, vkBeginCommandBuffer);
    RESOLVE_DEV(*dev, vkEndCommandBuffer);
    RESOLVE_DEV(*dev, vkCmdBindPipeline);
    RESOLVE_DEV(*dev, vkCmdBindDescriptorSets);
    RESOLVE_DEV(*dev, vkCmdDispatch);
    RESOLVE_DEV(*dev, vkCmdPipelineBarrier);
    RESOLVE_DEV(*dev, vkQueueSubmit);
    RESOLVE_DEV(*dev, vkQueueWaitIdle);
    RESOLVE_DEV(*dev, vkDeviceWaitIdle);
    RESOLVE_DEV(*dev, vkDestroyDevice);
    RESOLVE_DEV(*dev, vkCreateFence);
    RESOLVE_DEV(*dev, vkDestroyFence);
    RESOLVE_DEV(*dev, vkWaitForFences);
    RESOLVE_DEV(*dev, vkGetFenceStatus);
    RESOLVE_DEV(*dev, vkCreateSemaphore);
    RESOLVE_DEV(*dev, vkDestroySemaphore);
    RESOLVE_DEV(*dev, vkCreateDescriptorSetLayout);
    RESOLVE_DEV(*dev, vkDestroyDescriptorSetLayout);
    RESOLVE_DEV(*dev, vkCreateDescriptorPool);
    RESOLVE_DEV(*dev, vkDestroyDescriptorPool);
    RESOLVE_DEV(*dev, vkAllocateDescriptorSets);
    RESOLVE_DEV(*dev, vkFreeDescriptorSets);
    RESOLVE_DEV(*dev, vkUpdateDescriptorSets);
    RESOLVE_DEV(*dev, vkCmdCopyBuffer);
    RESOLVE_DEV(*dev, vkFlushMappedMemoryRanges);
    RESOLVE_DEV(*dev, vkInvalidateMappedMemoryRanges);

    return SUDA_SUCCESS;
}

static suda_result_t suda_vk_create_instance_and_device(VkInstance *inst,
                                                        VkPhysicalDevice *pdev,
                                                        VkDevice *dev)
{
    suda_result_t r = suda_vk_create_instance(inst);
    if (r != SUDA_SUCCESS)
        return r;

    uint32_t count = 0;
    uint32_t res = g_vk.vkEnumeratePhysicalDevices(*inst, &count, NULL);
    if (res != VK_SUCCESS || count == 0) {
        g_vk.vkDestroyInstance(*inst, NULL);
        return SUDA_ERROR_NO_DEVICE;
    }

    VkPhysicalDevice *devices = calloc(count, sizeof(VkPhysicalDevice));
    if (!devices) {
        g_vk.vkDestroyInstance(*inst, NULL);
        return SUDA_ERROR_OUT_OF_MEMORY;
    }

    res = g_vk.vkEnumeratePhysicalDevices(*inst, &count, devices);
    if (res != VK_SUCCESS) {
        free(devices);
        g_vk.vkDestroyInstance(*inst, NULL);
        return SUDA_ERROR_INITIALIZATION_FAILED;
    }

    *pdev = devices[0];
    free(devices);

    r = suda_vk_create_device(*pdev, dev);
    if (r != SUDA_SUCCESS) {
        g_vk.vkDestroyInstance(*inst, NULL);
        return r;
    }

    return SUDA_SUCCESS;
}

/* Exposed for backend init. */
suda_result_t suda_vk_create_instance_and_device_ex(VkInstance *inst,
                                                    VkPhysicalDevice *pdev,
                                                    VkDevice *dev)
{
    return suda_vk_create_instance_and_device(inst, pdev, dev);
}
