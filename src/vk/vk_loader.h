#ifndef SUDA_VK_LOADER_H
#define SUDA_VK_LOADER_H

/*
 * suda/vk/vk_loader.h — Public declarations for the Vulkan dlopen loader.
 */

#include "suda/abi.h"
#include "vk_types.h"

#ifdef __cplusplus
extern "C" {
#endif

suda_result_t suda_vk_load_libvulkan(void);
void suda_vk_unload_libvulkan(void);
int suda_vk_libvulkan_loaded(void);

/* Exposed instance/device creation used by the backend. */
suda_result_t suda_vk_create_instance_and_device_ex(VkInstance *inst,
                                                    VkPhysicalDevice *pdev,
                                                    VkDevice *dev);

#ifdef __cplusplus
}
#endif

#endif /* SUDA_VK_LOADER_H */