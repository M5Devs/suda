#ifndef SUDA_VK_TYPES_H
#define SUDA_VK_TYPES_H

/*
 * suda/vk/vk_types.h — Clean-room Vulkan type and function-pointer definitions.
 *
 * Defined locally so SUDA can dlopen() libvulkan.so.1 at runtime with zero
 * hard build-time dependency on Vulkan headers. These types mirror the Vulkan
 * API (vulkan.h) but are independently written; no Vulkan-Headers or NVIDIA
 * source is copied.
 */

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef uint32_t VkFlags;
typedef uint32_t VkBool32;
typedef uint64_t VkDeviceSize;
typedef uint32_t VkSampleCountFlags;

typedef VkFlags VkInstanceCreateFlags;
typedef VkFlags VkDeviceQueueCreateFlags;
typedef VkFlags VkDeviceCreateFlags;
typedef VkFlags VkBufferCreateFlags;
typedef VkFlags VkBufferUsageFlags;
typedef VkFlags VkShaderStageFlags;
typedef VkFlags VkPipelineStageFlags;
typedef VkFlags VkAccessFlags;
typedef VkFlags VkCommandBufferUsageFlags;
typedef VkFlags VkCommandPoolCreateFlags;
typedef VkFlags VkDescriptorPoolCreateFlags;
typedef VkFlags VkDescriptorSetLayoutCreateFlags;
typedef VkFlags VkPipelineCreateFlags;
typedef VkFlags VkPipelineShaderStageCreateFlags;
typedef VkFlags VkShaderModuleCreateFlags;
typedef VkFlags VkMemoryPropertyFlags;
typedef VkFlags VkDependencyFlags;
typedef VkFlags VkFenceCreateFlags;
typedef VkFlags VkSemaphoreCreateFlags;
typedef VkFlags VkQueueFlags;

typedef struct VkInstance_T          *VkInstance;
typedef struct VkPhysicalDevice_T    *VkPhysicalDevice;
typedef struct VkDevice_T            *VkDevice;
typedef struct VkQueue_T             *VkQueue;
typedef struct VkCommandBuffer_T     *VkCommandBuffer;
typedef struct VkCommandPool_T       *VkCommandPool;
typedef struct VkBuffer_T            *VkBuffer;
typedef struct VkDeviceMemory_T      *VkDeviceMemory;
typedef struct VkShaderModule_T      *VkShaderModule;
typedef struct VkPipeline_T          *VkPipeline;
typedef struct VkPipelineLayout_T    *VkPipelineLayout;
typedef struct VkDescriptorSetLayout_T *VkDescriptorSetLayout;
typedef struct VkDescriptorPool_T    *VkDescriptorPool;
typedef struct VkDescriptorSet_T     *VkDescriptorSet;
typedef struct VkFence_T             *VkFence;
typedef struct VkSemaphore_T         *VkSemaphore;
typedef struct VkEvent_T             *VkEvent;
typedef struct VkBufferView_T        *VkBufferView;
typedef struct VkImage_T             *VkImage;
typedef struct VkImageView_T         *VkImageView;
typedef struct VkRenderPass_T        *VkRenderPass;
typedef struct VkPipelineCache_T     *VkPipelineCache;
typedef struct VkSampler_T           *VkSampler;
typedef struct VkFramebuffer_T       *VkFramebuffer;

typedef void *(*PFN_vkVoidFunction)(void);

typedef uint32_t VkStructureType;
typedef uint32_t VkResult;
typedef uint32_t VkShaderStageFlagBits;
typedef uint32_t VkCommandBufferLevel;
typedef uint32_t VkPipelineBindPoint;
typedef uint32_t VkPhysicalDeviceType;
typedef uint32_t VkFormat;
typedef uint32_t VkDescriptorType;
typedef uint32_t VkMemoryMapFlags;
typedef uint32_t VkPipelineLayoutCreateFlags;

#define VK_NULL_HANDLE 0
#define VK_SUCCESS 0
#define VK_NOT_READY 1
#define VK_TIMEOUT 2
#define VK_EVENT_SET 3
#define VK_EVENT_RESET 4
#define VK_INCOMPLETE 5
#define VK_ERROR_OUT_OF_HOST_MEMORY -1
#define VK_ERROR_OUT_OF_DEVICE_MEMORY -2
#define VK_ERROR_INITIALIZATION_FAILED -3
#define VK_ERROR_DEVICE_LOST -4
#define VK_ERROR_MEMORY_MAP_FAILED -5
#define VK_ERROR_LAYER_NOT_PRESENT -6
#define VK_ERROR_EXTENSION_NOT_PRESENT -7
#define VK_ERROR_FEATURE_NOT_PRESENT -8
#define VK_ERROR_INCOMPATIBLE_DRIVER -9
#define VK_ERROR_TOO_MANY_OBJECTS -10
#define VK_ERROR_FORMAT_NOT_SUPPORTED -11
#define VK_ERROR_FRAGMENTED_POOL -12
#define VK_ERROR_UNKNOWN -13

#define VK_API_VERSION_1_0 0x00400000u  /* VK_MAKE_API_VERSION(0, 1, 0, 0) */
#define VK_API_VERSION_1_1 0x00401000u  /* VK_MAKE_API_VERSION(0, 1, 1, 0) */

#define VK_STRUCTURE_TYPE_APPLICATION_INFO 0
#define VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO 1
#define VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO 2
#define VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO 3
#define VK_STRUCTURE_TYPE_SUBMIT_INFO 4
#define VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO 5
#define VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE 6
#define VK_STRUCTURE_TYPE_FENCE_CREATE_INFO 8
#define VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO 9
#define VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO 12
#define VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO 16
#define VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO 18
#define VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO 29
#define VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO 30
#define VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO 32
#define VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO 33
#define VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO 34
#define VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET 35
#define VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO 39
#define VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO 40
#define VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO 42
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES 2
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES 3
#define VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES 6
#define VK_STRUCTURE_TYPE_MEMORY_PROPERTIES 7
#define VK_STRUCTURE_TYPE_MEMORY_HEAP 8
#define VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS 9

#define VK_QUEUE_GRAPHICS_BIT 0x00000001
#define VK_QUEUE_COMPUTE_BIT  0x00000002
#define VK_QUEUE_TRANSFER_BIT 0x00000004

#define VK_PHYSICAL_DEVICE_TYPE_OTHER 0
#define VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU 1
#define VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU 2
#define VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU 3
#define VK_PHYSICAL_DEVICE_TYPE_CPU 4

#define VK_SHADER_STAGE_COMPUTE_BIT 0x00000020

#define VK_DESCRIPTOR_TYPE_STORAGE_BUFFER 7
#define VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER 6

#define VK_ACCESS_SHADER_READ_BIT 0x00000004
#define VK_ACCESS_SHADER_WRITE_BIT 0x00000008
#define VK_ACCESS_HOST_WRITE_BIT 0x00000020
#define VK_ACCESS_HOST_READ_BIT 0x00000010

#define VK_BUFFER_USAGE_STORAGE_BUFFER_BIT 0x00000020
#define VK_BUFFER_USAGE_TRANSFER_SRC_BIT 0x00000001
#define VK_BUFFER_USAGE_TRANSFER_DST_BIT 0x00000002

#define VK_SHARING_MODE_EXCLUSIVE 0
#define VK_SHARING_MODE_CONCURRENT 1

#define VK_COMPONENT_SWIZZLE_IDENTITY 0
#define VK_COMPONENT_SWIZZLE_R 1
#define VK_COMPONENT_SWIZZLE_G 2
#define VK_COMPONENT_SWIZZLE_B 3
#define VK_COMPONENT_SWIZZLE_A 4

#define VK_IMAGE_ASPECT_COLOR_BIT 0x00000001

#define VK_IMAGE_LAYOUT_UNDEFINED 0
#define VK_IMAGE_LAYOUT_GENERAL 1

#define VK_PIPELINE_BIND_POINT_COMPUTE 1

#define VK_COMMAND_BUFFER_LEVEL_PRIMARY 0
#define VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT 0x00000001

#define VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT 0x00000020
#define VK_PIPELINE_STAGE_TRANSFER_BIT 0x00000008
#define VK_PIPELINE_STAGE_HOST_BIT 0x00000040

#define VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT 0x00000001
#define VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT 0x00000002
#define VK_MEMORY_PROPERTY_HOST_COHERENT_BIT 0x00000004
#define VK_MEMORY_PROPERTY_HOST_CACHED_BIT 0x00000008

#define VK_FORMAT_R32_SFLOAT 102

#define VK_TRUE 1
#define VK_FALSE 0

#define VK_FENCE_CREATE_SIGNALED_BIT 0x00000001

#define VK_MAX_EXTENSION_NAME_SIZE 256
#define VK_MAX_PHYSICAL_DEVICE_NAME_SIZE 256
#define VK_MAX_MEMORY_TYPES 32
#define VK_MAX_MEMORY_HEAPS 16

#define VK_WHOLE_SIZE (~0ULL)
#define VK_LOD_CLAMP_NONE 1000.0f
#define VK_REMAINING_MIP_LEVELS (~0U)
#define VK_REMAINING_ARRAY_LAYERS (~0U)
#define VK_QUEUE_FAMILY_IGNORED (~0U)
#define VK_SUBPASS_EXTERNAL (~0U)

#define VK_ATTACHMENT_UNUSED (~0U)

typedef struct VkApplicationInfo {
    VkStructureType    sType;
    const void        *pNext;
    const char        *pApplicationName;
    uint32_t           applicationVersion;
    const char        *pEngineName;
    uint32_t           engineVersion;
    uint32_t           apiVersion;
} VkApplicationInfo;

typedef struct VkInstanceCreateInfo {
    VkStructureType             sType;
    const void                 *pNext;
    VkInstanceCreateFlags       flags;
    const VkApplicationInfo    *pApplicationInfo;
    uint32_t                    enabledLayerCount;
    const char * const         *ppEnabledLayerNames;
    uint32_t                    enabledExtensionCount;
    const char * const         *ppEnabledExtensionNames;
} VkInstanceCreateInfo;

typedef struct VkDeviceQueueCreateInfo {
    VkStructureType                sType;
    const void                    *pNext;
    VkDeviceQueueCreateFlags       flags;
    uint32_t                       queueFamilyIndex;
    uint32_t                       queueCount;
    const float                   *pQueuePriorities;
} VkDeviceQueueCreateInfo;

typedef struct VkDeviceCreateInfo {
    VkStructureType                        sType;
    const void                            *pNext;
    VkDeviceCreateFlags                    flags;
    uint32_t                               queueCreateInfoCount;
    const VkDeviceQueueCreateInfo         *pQueueCreateInfos;
    uint32_t                               enabledLayerCount;
    const char * const                    *ppEnabledLayerNames;
    uint32_t                               enabledExtensionCount;
    const char * const                    *ppEnabledExtensionNames;
    const struct VkPhysicalDeviceFeatures *pEnabledFeatures;
} VkDeviceCreateInfo;

typedef struct VkSubmitInfo {
    VkStructureType                sType;
    const void                    *pNext;
    uint32_t                       waitSemaphoreCount;
    const VkSemaphore             *pWaitSemaphores;
    const VkPipelineStageFlags    *pWaitDstStageMask;
    uint32_t                       commandBufferCount;
    const VkCommandBuffer         *pCommandBuffers;
    uint32_t                       signalSemaphoreCount;
    const VkSemaphore             *pSignalSemaphores;
} VkSubmitInfo;

typedef struct VkMemoryAllocateInfo {
    VkStructureType sType;
    const void     *pNext;
    VkDeviceSize    allocationSize;
    uint32_t        memoryTypeIndex;
} VkMemoryAllocateInfo;

typedef struct VkBufferCreateInfo {
    VkStructureType         sType;
    const void             *pNext;
    VkBufferCreateFlags     flags;
    VkDeviceSize            size;
    VkBufferUsageFlags      usage;
    uint32_t                sharingMode;
    uint32_t                queueFamilyIndexCount;
    const uint32_t         *pQueueFamilyIndices;
} VkBufferCreateInfo;

typedef struct VkDescriptorSetLayoutBinding {
    uint32_t             binding;
    VkDescriptorType     descriptorType;
    uint32_t             descriptorCount;
    VkShaderStageFlags   stageFlags;
    const VkSampler     *pImmutableSamplers;
} VkDescriptorSetLayoutBinding;

typedef struct VkDescriptorSetLayoutCreateInfo {
    VkStructureType                       sType;
    const void                           *pNext;
    VkDescriptorSetLayoutCreateFlags      flags;
    uint32_t                              bindingCount;
    const VkDescriptorSetLayoutBinding   *pBindings;
} VkDescriptorSetLayoutCreateInfo;

typedef struct VkPipelineLayoutCreateInfo {
    VkStructureType                 sType;
    const void                     *pNext;
    VkPipelineLayoutCreateFlags     flags;
    uint32_t                        setLayoutCount;
    const VkDescriptorSetLayout    *pSetLayouts;
    uint32_t                        pushConstantRangeCount;
    const void                     *pPushConstantRanges;
} VkPipelineLayoutCreateInfo;

typedef struct VkPipelineShaderStageCreateInfo {
    VkStructureType                     sType;
    const void                         *pNext;
    VkPipelineShaderStageCreateFlags    flags;
    VkShaderStageFlagBits               stage;
    VkShaderModule                      module;
    const char                         *pName;
    const struct VkSpecializationInfo  *pSpecializationInfo;
} VkPipelineShaderStageCreateInfo;

typedef struct VkComputePipelineCreateInfo {
    VkStructureType                 sType;
    const void                     *pNext;
    VkPipelineCreateFlags           flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout                layout;
    VkPipeline                      basePipelineHandle;
    int32_t                         basePipelineIndex;
} VkComputePipelineCreateInfo;

typedef struct VkShaderModuleCreateInfo {
    VkStructureType    sType;
    const void        *pNext;
    VkShaderModuleCreateFlags flags;
    size_t             codeSize;
    const uint32_t    *pCode;
} VkShaderModuleCreateInfo;

typedef struct VkCommandPoolCreateInfo {
    VkStructureType              sType;
    const void                  *pNext;
    VkCommandPoolCreateFlags     flags;
    uint32_t                     queueFamilyIndex;
} VkCommandPoolCreateInfo;

typedef struct VkCommandBufferAllocateInfo {
    VkStructureType            sType;
    const void                *pNext;
    VkCommandPool              commandPool;
    VkCommandBufferLevel       level;
    uint32_t                   commandBufferCount;
} VkCommandBufferAllocateInfo;

typedef struct VkCommandBufferBeginInfo {
    VkStructureType                                 sType;
    const void                                     *pNext;
    VkCommandBufferUsageFlags                       flags;
    const struct VkCommandBufferInheritanceInfo    *pInheritanceInfo;
} VkCommandBufferBeginInfo;

typedef struct VkDescriptorPoolSize {
    VkDescriptorType type;
    uint32_t         descriptorCount;
} VkDescriptorPoolSize;

typedef struct VkDescriptorPoolCreateInfo {
    VkStructureType             sType;
    const void                 *pNext;
    VkDescriptorPoolCreateFlags flags;
    uint32_t                    maxSets;
    uint32_t                    poolSizeCount;
    const VkDescriptorPoolSize *pPoolSizes;
} VkDescriptorPoolCreateInfo;

typedef struct VkDescriptorSetAllocateInfo {
    VkStructureType                sType;
    const void                    *pNext;
    VkDescriptorPool               descriptorPool;
    uint32_t                       descriptorSetCount;
    const VkDescriptorSetLayout   *pSetLayouts;
} VkDescriptorSetAllocateInfo;

typedef struct VkDescriptorBufferInfo {
    VkBuffer    buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
} VkDescriptorBufferInfo;

typedef struct VkWriteDescriptorSet {
    VkStructureType            sType;
    const void                *pNext;
    VkDescriptorSet            dstSet;
    uint32_t                   dstBinding;
    uint32_t                   dstArrayElement;
    uint32_t                   descriptorCount;
    VkDescriptorType           descriptorType;
    const struct VkDescriptorImageInfo *pImageInfo;
    const VkDescriptorBufferInfo *pBufferInfo;
    const VkBufferView         *pTexelBufferView;
} VkWriteDescriptorSet;

typedef struct VkFenceCreateInfo {
    VkStructureType      sType;
    const void          *pNext;
    VkFenceCreateFlags   flags;
} VkFenceCreateInfo;

typedef struct VkSemaphoreCreateInfo {
    VkStructureType         sType;
    const void             *pNext;
    VkSemaphoreCreateFlags  flags;
} VkSemaphoreCreateInfo;

typedef struct VkBufferCopy {
    VkDeviceSize srcOffset;
    VkDeviceSize dstOffset;
    VkDeviceSize size;
} VkBufferCopy;

typedef struct VkMappedMemoryRange {
    VkStructureType sType;
    const void     *pNext;
    VkDeviceMemory  memory;
    VkDeviceSize    offset;
    VkDeviceSize    size;
} VkMappedMemoryRange;

typedef struct VkPhysicalDeviceSparseProperties {
    VkBool32 residencyStandard2DBlockShape;
    VkBool32 residencyStandard2DMultisampleBlockShape;
    VkBool32 residencyStandard3DBlockShape;
    VkBool32 residencyAlignedMipSize;
    VkBool32 residencyNonResidentStrict;
} VkPhysicalDeviceSparseProperties;

typedef struct VkPhysicalDeviceLimits {
    uint32_t              maxImageDimension1D;
    uint32_t              maxImageDimension2D;
    uint32_t              maxImageDimension3D;
    uint32_t              maxImageDimensionCube;
    uint32_t              maxImageArrayLayers;
    uint32_t              maxTexelBufferElements;
    uint32_t              maxUniformBufferRange;
    uint32_t              maxStorageBufferRange;
    uint32_t              maxPushConstantsSize;
    uint32_t              maxMemoryAllocationCount;
    uint32_t              maxSamplerAllocationCount;
    VkDeviceSize          bufferImageGranularity;
    VkDeviceSize          sparseAddressSpaceSize;
    uint32_t              maxBoundDescriptorSets;
    uint32_t              maxPerStageDescriptorSamplers;
    uint32_t              maxPerStageDescriptorUniformBuffers;
    uint32_t              maxPerStageDescriptorStorageBuffers;
    uint32_t              maxPerStageDescriptorSampledImages;
    uint32_t              maxPerStageDescriptorStorageImages;
    uint32_t              maxPerStageDescriptorInputAttachments;
    uint32_t              maxPerStageResources;
    uint32_t              maxDescriptorSetSamplers;
    uint32_t              maxDescriptorSetUniformBuffers;
    uint32_t              maxDescriptorSetUniformBuffersDynamic;
    uint32_t              maxDescriptorSetStorageBuffers;
    uint32_t              maxDescriptorSetStorageBuffersDynamic;
    uint32_t              maxDescriptorSetSampledImages;
    uint32_t              maxDescriptorSetStorageImages;
    uint32_t              maxDescriptorSetInputAttachments;
    uint32_t              maxVertexInputAttributes;
    uint32_t              maxVertexInputBindings;
    uint32_t              maxVertexInputAttributeOffset;
    uint32_t              maxVertexInputBindingStride;
    uint32_t              maxVertexOutputComponents;
    uint32_t              maxTessellationGenerationLevel;
    uint32_t              maxTessellationPatchSize;
    uint32_t              maxTessellationControlPerVertexInputComponents;
    uint32_t              maxTessellationControlPerVertexOutputComponents;
    uint32_t              maxTessellationControlPerPatchOutputComponents;
    uint32_t              maxTessellationControlTotalOutputComponents;
    uint32_t              maxTessellationEvaluationInputComponents;
    uint32_t              maxTessellationEvaluationOutputComponents;
    uint32_t              maxGeometryShaderInvocations;
    uint32_t              maxGeometryInputComponents;
    uint32_t              maxGeometryOutputComponents;
    uint32_t              maxGeometryOutputVertices;
    uint32_t              maxGeometryTotalOutputComponents;
    uint32_t              maxFragmentInputComponents;
    uint32_t              maxFragmentOutputAttachments;
    uint32_t              maxFragmentDualSrcAttachments;
    uint32_t              maxFragmentCombinedOutputResources;
    uint32_t              maxComputeSharedMemorySize;
    uint32_t              maxComputeWorkGroupCount[3];
    uint32_t              maxComputeWorkGroupInvocations;
    uint32_t              maxComputeWorkGroupSize[3];
    uint32_t              subPixelPrecisionBits;
    uint32_t              subTexelPrecisionBits;
    uint32_t              mipmapPrecisionBits;
    uint32_t              maxDrawIndexedIndexValue;
    uint32_t              maxDrawIndirectCount;
    float                 maxSamplerLodBias;
    float                 maxSamplerAnisotropy;
    uint32_t              maxViewports;
    uint32_t              maxViewportDimensions[2];
    float                 viewportBoundsRange[2];
    uint32_t              viewportSubPixelBits;
    size_t                minMemoryMapAlignment;
    VkDeviceSize          minTexelBufferOffsetAlignment;
    VkDeviceSize          minUniformBufferOffsetAlignment;
    VkDeviceSize          minStorageBufferOffsetAlignment;
    int32_t               minTexelOffset;
    uint32_t              maxTexelOffset;
    int32_t               minTexelGatherOffset;
    uint32_t              maxTexelGatherOffset;
    float                 minInterpolationOffset;
    float                 maxInterpolationOffset;
    uint32_t              subPixelInterpolationOffsetBits;
    uint32_t              maxFramebufferWidth;
    uint32_t              maxFramebufferHeight;
    uint32_t              maxFramebufferLayers;
    VkSampleCountFlags    framebufferColorSampleCounts;
    VkSampleCountFlags    framebufferDepthSampleCounts;
    VkSampleCountFlags    framebufferStencilSampleCounts;
    VkSampleCountFlags    framebufferNoAttachmentsSampleCounts;
    uint32_t              maxColorAttachments;
    VkSampleCountFlags    sampledImageColorSampleCounts;
    VkSampleCountFlags    sampledImageIntegerSampleCounts;
    VkSampleCountFlags    sampledImageDepthSampleCounts;
    VkSampleCountFlags    sampledImageStencilSampleCounts;
    VkSampleCountFlags    storageImageSampleCounts;
    uint32_t              maxSampleMaskWords;
    VkBool32              timestampComputeAndGraphics;
    float                 timestampPeriod;
    uint32_t              maxClipDistances;
    uint32_t              maxCullDistances;
    uint32_t              maxCombinedClipAndCullDistances;
    uint32_t              discreteQueuePriorities;
    float                 pointSizeRange[2];
    float                 lineWidthRange[2];
    float                 pointSizeGranularity;
    float                 lineWidthGranularity;
    VkBool32              strictLines;
    VkBool32              standardSampleLocations;
    VkDeviceSize          optimalBufferCopyOffsetAlignment;
    VkDeviceSize          optimalBufferCopyRowPitchAlignment;
    VkDeviceSize          nonCoherentAtomSize;
} VkPhysicalDeviceLimits;

typedef struct VkPhysicalDeviceProperties {
    uint32_t                            apiVersion;
    uint32_t                            driverVersion;
    uint32_t                            vendorID;
    uint32_t                            deviceID;
    VkPhysicalDeviceType                deviceType;
    char                                deviceName[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
    uint8_t                             pipelineCacheUUID[16];
    VkPhysicalDeviceLimits              limits;
    VkPhysicalDeviceSparseProperties    sparseProperties;
} VkPhysicalDeviceProperties;

typedef struct VkPhysicalDeviceFeatures {
    VkBool32 robustBufferAccess;
    VkBool32 fullDrawIndexUint32;
    VkBool32 imageCubeArray;
    VkBool32 independentBlend;
    VkBool32 geometryShader;
    VkBool32 tessellationShader;
    VkBool32 sampleRateShading;
    VkBool32 dualSrcBlend;
    VkBool32 logicOp;
    VkBool32 multiDrawIndirect;
    VkBool32 drawIndirectFirstInstance;
    VkBool32 depthClamp;
    VkBool32 depthBiasClamp;
    VkBool32 fillModeNonSolid;
    VkBool32 depthBounds;
    VkBool32 wideLines;
    VkBool32 largePoints;
    VkBool32 alphaToOne;
    VkBool32 multiViewport;
    VkBool32 samplerAnisotropy;
    VkBool32 textureCompressionETC2;
    VkBool32 textureCompressionASTC_LDR;
    VkBool32 textureCompressionBC;
    VkBool32 occlusionQueryPrecise;
    VkBool32 pipelineStatisticsQuery;
    VkBool32 vertexPipelineStoresAndAtomics;
    VkBool32 fragmentStoresAndAtomics;
    VkBool32 shaderTessellationAndGeometryPointSize;
    VkBool32 shaderImageGatherExtended;
    VkBool32 shaderStorageImageExtendedFormats;
    VkBool32 shaderStorageImageMultisample;
    VkBool32 shaderStorageImageReadWithoutFormat;
    VkBool32 shaderStorageImageWriteWithoutFormat;
    VkBool32 shaderUniformBufferArrayDynamicIndexing;
    VkBool32 shaderSampledImageArrayDynamicIndexing;
    VkBool32 shaderStorageBufferArrayDynamicIndexing;
    VkBool32 shaderStorageImageArrayDynamicIndexing;
    VkBool32 shaderClipDistance;
    VkBool32 shaderCullDistance;
    VkBool32 shaderFloat64;
    VkBool32 shaderInt64;
    VkBool32 shaderInt16;
    VkBool32 shaderResourceResidency;
    VkBool32 shaderResourceMinLod;
    VkBool32 sparseBinding;
    VkBool32 sparseResidencyBuffer;
    VkBool32 sparseResidencyImage2D;
    VkBool32 sparseResidencyImage3D;
    VkBool32 sparseResidency2Samples;
    VkBool32 sparseResidency4Samples;
    VkBool32 sparseResidency8Samples;
    VkBool32 sparseResidency16Samples;
    VkBool32 sparseResidencyAliased;
    VkBool32 variableMultisampleRate;
    VkBool32 inheritedQueries;
} VkPhysicalDeviceFeatures;

typedef struct VkQueueFamilyProperties {
    VkQueueFlags    queueFlags;
    uint32_t        queueCount;
    uint32_t        timestampValidBits;
    uint32_t        minImageTransferGranularity_width;
    uint32_t        minImageTransferGranularity_height;
    uint32_t        minImageTransferGranularity_depth;
} VkQueueFamilyProperties;

typedef struct VkMemoryType {
    VkMemoryPropertyFlags propertyFlags;
    uint32_t              heapIndex;
} VkMemoryType;

typedef struct VkMemoryHeap {
    VkDeviceSize size;
    VkMemoryPropertyFlags flags;
} VkMemoryHeap;

typedef struct VkPhysicalDeviceMemoryProperties {
    uint32_t        memoryTypeCount;
    VkMemoryType    memoryTypes[VK_MAX_MEMORY_TYPES];
    uint32_t        memoryHeapCount;
    VkMemoryHeap    memoryHeaps[VK_MAX_MEMORY_HEAPS];
} VkPhysicalDeviceMemoryProperties;

typedef struct VkMemoryRequirements {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t     memoryTypeBits;
} VkMemoryRequirements;

typedef struct VkExtent3D {
    uint32_t width;
    uint32_t height;
    uint32_t depth;
} VkExtent3D;

typedef struct VkExtensionProperties {
    char        extensionName[VK_MAX_EXTENSION_NAME_SIZE];
    uint32_t    specVersion;
} VkExtensionProperties;

typedef struct VkLayerProperties {
    char        layerName[VK_MAX_EXTENSION_NAME_SIZE];
    uint32_t    specVersion;
    uint32_t    implementationVersion;
    char        description[VK_MAX_EXTENSION_NAME_SIZE];
} VkLayerProperties;

typedef struct VkAllocationCallbacks VkAllocationCallbacks;

typedef PFN_vkVoidFunction (*PFN_vkGetInstanceProcAddr)(VkInstance instance,
                                                        const char *pName);

typedef uint32_t (*PFN_vkEnumerateInstanceExtensionProperties)
    (const char *pLayerName, uint32_t *pCount,
     VkExtensionProperties *pProperties);

typedef uint32_t (*PFN_vkEnumerateInstanceLayerProperties)
    (uint32_t *pCount, VkLayerProperties *pProperties);

typedef uint32_t (*PFN_vkCreateInstance)
    (const VkInstanceCreateInfo *pCreateInfo,
     const VkAllocationCallbacks *pAllocator,
     VkInstance *pInstance);

typedef void (*PFN_vkDestroyInstance)(VkInstance instance,
                                      const VkAllocationCallbacks *pAllocator);

typedef uint32_t (*PFN_vkEnumeratePhysicalDevices)
    (VkInstance instance, uint32_t *pPhysicalDeviceCount,
     VkPhysicalDevice *pPhysicalDevices);

typedef void (*PFN_vkGetPhysicalDeviceProperties)
    (VkPhysicalDevice physicalDevice,
     VkPhysicalDeviceProperties *pProperties);

typedef void (*PFN_vkGetPhysicalDeviceFeatures)
    (VkPhysicalDevice physicalDevice,
     VkPhysicalDeviceFeatures *pFeatures);

typedef void (*PFN_vkGetPhysicalDeviceQueueFamilyProperties)
    (VkPhysicalDevice physicalDevice,
     uint32_t *pQueueFamilyPropertyCount,
     VkQueueFamilyProperties *pQueueFamilyProperties);

typedef void (*PFN_vkGetPhysicalDeviceMemoryProperties)
    (VkPhysicalDevice physicalDevice,
     VkPhysicalDeviceMemoryProperties *pMemoryProperties);

typedef uint32_t (*PFN_vkCreateDevice)
    (VkPhysicalDevice physicalDevice,
     const VkDeviceCreateInfo *pCreateInfo,
     const VkAllocationCallbacks *pAllocator,
     VkDevice *pDevice);

typedef void (*PFN_vkDestroyDevice)(VkDevice device,
                                    const VkAllocationCallbacks *pAllocator);

typedef uint32_t (*PFN_vkGetDeviceQueue)(VkDevice device,
                                         uint32_t queueFamilyIndex,
                                         uint32_t queueIndex,
                                         VkQueue *pQueue);

typedef uint32_t (*PFN_vkAllocateMemory)(VkDevice device,
                                         const VkMemoryAllocateInfo *pAllocateInfo,
                                         const VkAllocationCallbacks *pAllocator,
                                         VkDeviceMemory *pMemory);

typedef void (*PFN_vkFreeMemory)(VkDevice device, VkDeviceMemory memory,
                                 const VkAllocationCallbacks *pAllocator);

typedef uint32_t (*PFN_vkMapMemory)(VkDevice device, VkDeviceMemory memory,
                                    VkDeviceSize offset, VkDeviceSize size,
                                    VkMemoryMapFlags flags, void **ppData);

typedef void (*PFN_vkUnmapMemory)(VkDevice device, VkDeviceMemory memory);

typedef uint32_t (*PFN_vkCreateBuffer)(VkDevice device,
                                       const VkBufferCreateInfo *pCreateInfo,
                                       const VkAllocationCallbacks *pAllocator,
                                       VkBuffer *pBuffer);

typedef void (*PFN_vkDestroyBuffer)(VkDevice device, VkBuffer buffer,
                                    const VkAllocationCallbacks *pAllocator);

typedef uint32_t (*PFN_vkBindBufferMemory)(VkDevice device, VkBuffer buffer,
                                           VkDeviceMemory memory,
                                           VkDeviceSize memoryOffset);

typedef void (*PFN_vkGetBufferMemoryRequirements)(VkDevice device,
                                                  VkBuffer buffer,
                                                  VkMemoryRequirements *pMemoryRequirements);

typedef uint32_t (*PFN_vkCreateShaderModule)(VkDevice device,
                                             const VkShaderModuleCreateInfo *pCreateInfo,
                                             const VkAllocationCallbacks *pAllocator,
                                             VkShaderModule *pShaderModule);

typedef void (*PFN_vkDestroyShaderModule)(VkDevice device, VkShaderModule shaderModule,
                                          const VkAllocationCallbacks *pAllocator);

typedef uint32_t (*PFN_vkCreatePipelineLayout)(VkDevice device,
                                               const VkPipelineLayoutCreateInfo *pCreateInfo,
                                               const VkAllocationCallbacks *pAllocator,
                                               VkPipelineLayout *pPipelineLayout);

typedef void (*PFN_vkDestroyPipelineLayout)(VkDevice device,
                                            VkPipelineLayout pipelineLayout,
                                            const VkAllocationCallbacks *pAllocator);

typedef uint32_t (*PFN_vkCreateComputePipelines)(VkDevice device,
                                                 VkPipelineCache pipelineCache,
                                                 uint32_t createInfoCount,
                                                 const VkComputePipelineCreateInfo *pCreateInfos,
                                                 const VkAllocationCallbacks *pAllocator,
                                                 VkPipeline *pPipelines);

typedef void (*PFN_vkDestroyPipeline)(VkDevice device, VkPipeline pipeline,
                                      const VkAllocationCallbacks *pAllocator);

typedef uint32_t (*PFN_vkCreateCommandPool)(VkDevice device,
                                            const VkCommandPoolCreateInfo *pCreateInfo,
                                            const VkAllocationCallbacks *pAllocator,
                                            VkCommandPool *pCommandPool);

typedef void (*PFN_vkDestroyCommandPool)(VkDevice device, VkCommandPool commandPool,
                                         const VkAllocationCallbacks *pAllocator);

typedef uint32_t (*PFN_vkAllocateCommandBuffers)(VkDevice device,
                                                 const VkCommandBufferAllocateInfo *pAllocateInfo,
                                                 VkCommandBuffer *pCommandBuffers);

typedef void (*PFN_vkFreeCommandBuffers)(VkDevice device, VkCommandPool commandPool,
                                         uint32_t commandBufferCount,
                                         const VkCommandBuffer *pCommandBuffers);

typedef uint32_t (*PFN_vkBeginCommandBuffer)(VkCommandBuffer commandBuffer,
                                             const VkCommandBufferBeginInfo *pBeginInfo);

typedef uint32_t (*PFN_vkEndCommandBuffer)(VkCommandBuffer commandBuffer);

typedef uint32_t (*PFN_vkCmdBindPipeline)(VkCommandBuffer commandBuffer,
                                          VkPipelineBindPoint pipelineBindPoint,
                                          VkPipeline pipeline);

typedef uint32_t (*PFN_vkCmdBindDescriptorSets)(VkCommandBuffer commandBuffer,
                                                VkPipelineBindPoint pipelineBindPoint,
                                                VkPipelineLayout layout,
                                                uint32_t firstSet,
                                                uint32_t setCount,
                                                const VkDescriptorSet *pDescriptorSets,
                                                uint32_t dynamicOffsetCount,
                                                const uint32_t *pDynamicOffsets);

typedef uint32_t (*PFN_vkCmdDispatch)(VkCommandBuffer commandBuffer,
                                      uint32_t groupCountX,
                                      uint32_t groupCountY,
                                      uint32_t groupCountZ);

typedef uint32_t (*PFN_vkCmdPipelineBarrier)(VkCommandBuffer commandBuffer,
                                             VkPipelineStageFlags srcStageMask,
                                             VkPipelineStageFlags dstStageMask,
                                             VkDependencyFlags dependencyFlags,
                                             uint32_t memoryBarrierCount,
                                             const void *pMemoryBarriers,
                                             uint32_t bufferMemoryBarrierCount,
                                             const void *pBufferMemoryBarriers,
                                             uint32_t imageMemoryBarrierCount,
                                             const void *pImageMemoryBarriers);

typedef uint32_t (*PFN_vkQueueSubmit)(VkQueue queue,
                                      uint32_t submitCount,
                                      const VkSubmitInfo *pSubmits,
                                      VkFence fence);

typedef uint32_t (*PFN_vkQueueWaitIdle)(VkQueue queue);

typedef uint32_t (*PFN_vkDeviceWaitIdle)(VkDevice device);

typedef uint32_t (*PFN_vkCreateFence)(VkDevice device,
                                      const VkFenceCreateInfo *pCreateInfo,
                                      const VkAllocationCallbacks *pAllocator,
                                      VkFence *pFence);

typedef void (*PFN_vkDestroyFence)(VkDevice device, VkFence fence,
                                   const VkAllocationCallbacks *pAllocator);

typedef uint32_t (*PFN_vkWaitForFences)(VkDevice device,
                                        uint32_t fenceCount,
                                        const VkFence *pFences,
                                        VkBool32 waitAll,
                                        uint64_t timeout);

typedef uint32_t (*PFN_vkGetFenceStatus)(VkDevice device, VkFence fence);

typedef uint32_t (*PFN_vkCreateSemaphore)(VkDevice device,
                                          const VkSemaphoreCreateInfo *pCreateInfo,
                                          const VkAllocationCallbacks *pAllocator,
                                          VkSemaphore *pSemaphore);

typedef void (*PFN_vkDestroySemaphore)(VkDevice device, VkSemaphore semaphore,
                                       const VkAllocationCallbacks *pAllocator);

typedef uint32_t (*PFN_vkEnumerateDeviceExtensionProperties)
    (VkPhysicalDevice physicalDevice, const char *pLayerName,
     uint32_t *pCount, VkExtensionProperties *pProperties);

typedef PFN_vkVoidFunction (*PFN_vkGetDeviceProcAddr)(VkDevice device,
                                                      const char *pName);

typedef uint32_t (*PFN_vkCreateDescriptorSetLayout)
    (VkDevice device, const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
     const VkAllocationCallbacks *pAllocator, VkDescriptorSetLayout *pSetLayout);

typedef void (*PFN_vkDestroyDescriptorSetLayout)
    (VkDevice device, VkDescriptorSetLayout descriptorSetLayout,
     const VkAllocationCallbacks *pAllocator);

typedef uint32_t (*PFN_vkCreateDescriptorPool)
    (VkDevice device, const VkDescriptorPoolCreateInfo *pCreateInfo,
     const VkAllocationCallbacks *pAllocator, VkDescriptorPool *pDescriptorPool);

typedef void (*PFN_vkDestroyDescriptorPool)
    (VkDevice device, VkDescriptorPool descriptorPool,
     const VkAllocationCallbacks *pAllocator);

typedef uint32_t (*PFN_vkAllocateDescriptorSets)
    (VkDevice device, const VkDescriptorSetAllocateInfo *pAllocateInfo,
     VkDescriptorSet *pDescriptorSets);

typedef uint32_t (*PFN_vkFreeDescriptorSets)
    (VkDevice device, VkDescriptorPool descriptorPool,
     uint32_t descriptorSetCount, const VkDescriptorSet *pDescriptorSets);

typedef void (*PFN_vkUpdateDescriptorSets)
    (VkDevice device, uint32_t descriptorWriteCount,
     const VkWriteDescriptorSet *pDescriptorWrites,
     uint32_t descriptorCopyCount, const void *pDescriptorCopies);

typedef void (*PFN_vkCmdCopyBuffer)
    (VkCommandBuffer commandBuffer, VkBuffer srcBuffer, VkBuffer dstBuffer,
     uint32_t regionCount, const VkBufferCopy *pRegions);

typedef uint32_t (*PFN_vkFlushMappedMemoryRanges)
    (VkDevice device, uint32_t memoryRangeCount,
     const VkMappedMemoryRange *pMemoryRanges);

typedef uint32_t (*PFN_vkInvalidateMappedMemoryRanges)
    (VkDevice device, uint32_t memoryRangeCount,
     const VkMappedMemoryRange *pMemoryRanges);

typedef struct suda_vk_fn_table {
    PFN_vkGetInstanceProcAddr           vkGetInstanceProcAddr;
    PFN_vkEnumerateInstanceExtensionProperties vkEnumerateInstanceExtensionProperties;
    PFN_vkEnumerateInstanceLayerProperties vkEnumerateInstanceLayerProperties;
    PFN_vkCreateInstance                 vkCreateInstance;
    PFN_vkDestroyInstance                vkDestroyInstance;
    PFN_vkEnumeratePhysicalDevices       vkEnumeratePhysicalDevices;
    PFN_vkGetPhysicalDeviceProperties    vkGetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceFeatures      vkGetPhysicalDeviceFeatures;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties
                                         vkGetPhysicalDeviceQueueFamilyProperties;
    PFN_vkGetPhysicalDeviceMemoryProperties
                                         vkGetPhysicalDeviceMemoryProperties;
    PFN_vkCreateDevice                   vkCreateDevice;
    PFN_vkDestroyDevice                  vkDestroyDevice;
    PFN_vkGetDeviceQueue                 vkGetDeviceQueue;
    PFN_vkAllocateMemory                 vkAllocateMemory;
    PFN_vkFreeMemory                     vkFreeMemory;
    PFN_vkMapMemory                      vkMapMemory;
    PFN_vkUnmapMemory                    vkUnmapMemory;
    PFN_vkCreateBuffer                   vkCreateBuffer;
    PFN_vkDestroyBuffer                  vkDestroyBuffer;
    PFN_vkBindBufferMemory               vkBindBufferMemory;
    PFN_vkGetBufferMemoryRequirements    vkGetBufferMemoryRequirements;
    PFN_vkCreateShaderModule             vkCreateShaderModule;
    PFN_vkDestroyShaderModule            vkDestroyShaderModule;
    PFN_vkCreatePipelineLayout           vkCreatePipelineLayout;
    PFN_vkDestroyPipelineLayout          vkDestroyPipelineLayout;
    PFN_vkCreateComputePipelines         vkCreateComputePipelines;
    PFN_vkDestroyPipeline                vkDestroyPipeline;
    PFN_vkCreateCommandPool              vkCreateCommandPool;
    PFN_vkDestroyCommandPool             vkDestroyCommandPool;
    PFN_vkAllocateCommandBuffers         vkAllocateCommandBuffers;
    PFN_vkFreeCommandBuffers             vkFreeCommandBuffers;
    PFN_vkBeginCommandBuffer             vkBeginCommandBuffer;
    PFN_vkEndCommandBuffer               vkEndCommandBuffer;
    PFN_vkCmdBindPipeline                vkCmdBindPipeline;
    PFN_vkCmdBindDescriptorSets          vkCmdBindDescriptorSets;
    PFN_vkCmdDispatch                    vkCmdDispatch;
    PFN_vkCmdPipelineBarrier             vkCmdPipelineBarrier;
    PFN_vkQueueSubmit                    vkQueueSubmit;
    PFN_vkQueueWaitIdle                  vkQueueWaitIdle;
    PFN_vkDeviceWaitIdle                 vkDeviceWaitIdle;
    PFN_vkCreateFence                    vkCreateFence;
    PFN_vkDestroyFence                   vkDestroyFence;
    PFN_vkWaitForFences                  vkWaitForFences;
    PFN_vkGetFenceStatus                 vkGetFenceStatus;
    PFN_vkCreateSemaphore                vkCreateSemaphore;
    PFN_vkDestroySemaphore               vkDestroySemaphore;
    PFN_vkEnumerateDeviceExtensionProperties
                                         vkEnumerateDeviceExtensionProperties;
    PFN_vkGetDeviceProcAddr              vkGetDeviceProcAddr;
    PFN_vkCreateDescriptorSetLayout      vkCreateDescriptorSetLayout;
    PFN_vkDestroyDescriptorSetLayout     vkDestroyDescriptorSetLayout;
    PFN_vkCreateDescriptorPool           vkCreateDescriptorPool;
    PFN_vkDestroyDescriptorPool          vkDestroyDescriptorPool;
    PFN_vkAllocateDescriptorSets         vkAllocateDescriptorSets;
    PFN_vkFreeDescriptorSets             vkFreeDescriptorSets;
    PFN_vkUpdateDescriptorSets           vkUpdateDescriptorSets;
    PFN_vkCmdCopyBuffer                  vkCmdCopyBuffer;
    PFN_vkFlushMappedMemoryRanges        vkFlushMappedMemoryRanges;
    PFN_vkInvalidateMappedMemoryRanges   vkInvalidateMappedMemoryRanges;
} suda_vk_fn_table_t;

/* Size guards — if any of these fail, Vulkan ABI struct layout is wrong and
 * writing through vkGetPhysicalDevice* / vkGetPhysicalDeviceProperties will
 * smash the stack. */
_Static_assert(sizeof(VkPhysicalDeviceProperties) == 824,
               "VkPhysicalDeviceProperties must be 824 bytes on x86_64");
_Static_assert(sizeof(VkPhysicalDeviceFeatures) == 220,
               "VkPhysicalDeviceFeatures must be 220 bytes");
_Static_assert(sizeof(VkPhysicalDeviceLimits) == 504,
               "VkPhysicalDeviceLimits must be 504 bytes");
_Static_assert(sizeof(VkPhysicalDeviceSparseProperties) == 20,
               "VkPhysicalDeviceSparseProperties must be 20 bytes");
_Static_assert(sizeof(VkPhysicalDeviceMemoryProperties) == 520,
               "VkPhysicalDeviceMemoryProperties must be 520 bytes");

extern suda_vk_fn_table_t g_vk;
extern uint32_t g_vk_compute_queue_family;

#ifdef __cplusplus
}
#endif

#endif /* SUDA_VK_TYPES_H */
