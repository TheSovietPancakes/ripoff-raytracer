#include <bits/time.h>
#define VK_USE_PLATFORM_XCB_KHR
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#define WIDTH 1080
#define HEIGHT 1080
#define SPHERES_LEN 3

#define RED "\033[31m"
#define GREEN "\033[32m"
#define YELLOW "\033[33m"
#define BLUE "\033[34m"
#define MAGENTA "\033[35m"
#define CYAN "\033[36m"
#define WHITE "\033[37m"
#define RESET "\033[0m"

#define UNLIKELY(x) (__builtin_expect((x), 0))
#define LIKELY(x) (__builtin_expect((x), 1))

typedef struct {
  float albedo[4];
  float emissionColor[4];
  float emission;
  float _pad[3];
} Material;

typedef struct {
  Material material;
  float position[4];
  float radius;
  float _pad[3];
} Sphere;
_Static_assert(sizeof(Sphere) % 16 == 0, "Sphere size is not a multiple of 16");
_Static_assert(sizeof(Material) % 16 == 0, "Material size is not a multiple of 16");
// -------------------- helpers --------------------
static char* read_file(const char* restrict path, size_t* restrict size) {
  FILE* f = fopen(path, "rb");
  if (!f)
    return NULL;
  int result = fseek(f, 0, SEEK_END);
  if (result != 0) {
    fclose(f);
    return NULL;
  }
  *size = ftell(f);
  rewind(f);
  char* data = malloc(*size);
  if (!data) {
    fclose(f);
    fprintf(stderr, "Failed to allocate memory for file %s\n", path);
    return NULL;
  }
  unsigned long bytes_read = fread(data, 1, *size, f);
  if (bytes_read != *size) {
    free(data);
    fclose(f);
    fprintf(stderr, "Failed to read file %s\n", path);
    return NULL;
  }
  result = fclose(f);
  if (result != 0) {
    free(data);
    fprintf(stderr, "Failed to close file %s\n", path);
    return NULL;
  }
  return data;
}
static uint32_t find_memory_type(VkPhysicalDevice restrict phys, uint32_t typeFilter, VkMemoryPropertyFlags props) {
  VkPhysicalDeviceMemoryProperties memProps;
  vkGetPhysicalDeviceMemoryProperties(phys, &memProps);
  for (uint32_t i = 0; i < memProps.memoryTypeCount; i++) {
    if ((typeFilter & (1 << i)) && (memProps.memoryTypes[i].propertyFlags & props) == props) {
      return i;
    }
  }
  return UINT32_MAX;
}
// -------------------- bmp ---------------------
static void write_bmp(const char* restrict path, const void* restrict data, int width, int height) {
  FILE* f = fopen(path, "wb");
  if (!f) {
    fprintf(stderr, "Failed to open %s for writing\n", path);
    return;
  }

  // BMP header
  typedef struct {
    uint32_t biSize;
    int32_t biWidth;
    int32_t biHeight;
    uint16_t biPlanes;
    uint16_t biBitCount;
    uint32_t biCompression;
    uint32_t biSizeImage;
    int32_t biXPelsPerMeter;
    int32_t biYPelsPerMeter;
    uint32_t biClrUsed;
    uint32_t biClrImportant;
  } __attribute__((packed)) DIB;
  DIB dib = {.biSize = sizeof(dib),
             .biWidth = width,
             .biHeight = height,
             .biPlanes = 1,
             .biBitCount = 24,
             .biCompression = 0,
             .biSizeImage = 0,
             .biXPelsPerMeter = 0,
             .biYPelsPerMeter = 0,
             .biClrUsed = 0,
             .biClrImportant = 0};
  typedef struct {
    uint16_t bfType;
    uint32_t bfSize;
    uint16_t bfReserved1;
    uint16_t bfReserved2;
    uint32_t bfOffBits;
  } __attribute__((packed)) BMPHeader;
  BMPHeader header = {.bfType = 0x4D42, // "BM"
                      .bfSize = sizeof(header) + width * height * 3,
                      .bfReserved1 = 0,
                      .bfReserved2 = 0,
                      .bfOffBits = sizeof(header) + sizeof(dib)};

  fwrite(&header, sizeof(header), 1, f);
  // Write DIB header too (OS/2 1.x)

  fwrite(&dib, sizeof(dib), 1, f);

  // BMP data (BGR format)
  const uint32_t* pixels = (const uint32_t*)data;
  for (int y = height - 1; y >= 0; y--) {
    for (int x = 0; x < width; x++) {
      uint32_t px = pixels[y * width + x];
      fputc(px & 255, f);         // B
      fputc((px >> 8) & 255, f);  // G
      fputc((px >> 16) & 255, f); // R
    }
  }

  fclose(f);
}
//--------------------- extension callback ---------------------
// static VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT type,
//                                                     const VkDebugUtilsMessengerCallbackDataEXT* data, void* userData) {
//   fprintf(stderr, "Validation: %s\n", data->pMessage);
//   return VK_FALSE;
// }

static inline uint64_t get_time_ns() {
  static struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1000000000ULL + ts.tv_nsec;
}

#define len(arr) (sizeof((arr)) / sizeof((arr)[0]))
// -------------------- main --------------------
int main() {
  // const char* layers[] = {"VK_LAYER_KHRONOS_validation"}; // Debugging :D
  // const char* extensions[] = {"VK_EXT_DEBUG_UTILS_EXTENSION_NAME"};
  const char* layers[] = {};
  const char* extensions[] = {};
  VkInstance instance;
  VkDevice device;
  VkPhysicalDevice phys;
  VkQueue queue;
  uint32_t queueFamily = UINT32_MAX;
  // ---- instance ----
  VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                              .enabledLayerCount = len(layers),
                              .ppEnabledLayerNames = layers,
                              .enabledExtensionCount = len(extensions),
                              .ppEnabledExtensionNames = extensions};
  VkResult result;
  result = vkCreateInstance(&ici, NULL, &instance);
  if UNLIKELY (result != VK_SUCCESS) {
    fprintf(stderr, RED "Failed to create Vulkan instance\n" RESET);
    return 1;
  }
  // ---- debugging!!!! -----
  // VkDebugUtilsMessengerCreateInfoEXT debugInfo = {
  //     .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,

  //     .messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT |
  //                        VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,

  //     .messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
  //                    VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,

  //     .pfnUserCallback = debugCallback};

  // PFN_vkCreateDebugUtilsMessengerEXT CreateDebugUtilsMessengerEXT =
  //     (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT");

  // VkDebugUtilsMessengerEXT messenger;

  // CreateDebugUtilsMessengerEXT(instance, &debugInfo, NULL, &messenger);
  // ---- pick physical device ----
  uint32_t dev_count = 0;
  result = vkEnumeratePhysicalDevices(instance, &dev_count, NULL);
  if UNLIKELY (result != VK_SUCCESS) {
    fprintf(stderr, RED "Failed to enumerate physical devices\n" RESET);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  VkPhysicalDevice* devs = malloc(sizeof(VkPhysicalDevice) * dev_count);
  if UNLIKELY (!devs) {
    fprintf(stderr, RED "Failed to allocate memory for physical devices\n" RESET);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  result = vkEnumeratePhysicalDevices(instance, &dev_count, devs);
  if UNLIKELY (result != VK_SUCCESS) {
    fprintf(stderr, RED "Failed to enumerate physical devices\n" RESET);
    free(devs);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  if UNLIKELY (dev_count == 0) {
    fprintf(stderr, RED "No physical devices found\n" RESET);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  printf(GREEN "Found " YELLOW "%d" GREEN " physical devices\n" RESET, dev_count);
  printf("KEY: " BLUE "[D] discrete" RESET " : " MAGENTA "[I] integrated\n");
  for (uint32_t i = 0; i < dev_count; i++) {
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(devs[i], &props);
    if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
      printf(BLUE "[D]" RESET " ");
    } else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
      printf(MAGENTA "[I]" RESET " ");
    } else {
      printf(YELLOW "[?]" RESET " ");
    }
    printf(YELLOW "%d" RESET " - %s\n", i, props.deviceName);
  }
  uint32_t user_choice = 0; // !!
  while (user_choice >= dev_count) {
    printf(GREEN "Enter your choice" RESET " " YELLOW "[0-%d]" RESET ": ", dev_count - 1);
    if (scanf("%d", &user_choice) != 1) {
      // If read 0 characters, meaning user entered nothing,
      // use device idx 0 as default
      user_choice = 0;
      break;
    }
  }
  phys = devs[user_choice];
  free(devs);
  // ---- find compute queue ----
  uint32_t qcount = UINT32_MAX;
  vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcount, NULL);
  if UNLIKELY (qcount == UINT32_MAX) {
    fprintf(stderr, RED "Failed to get queue family properties\n" RESET);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  if UNLIKELY (qcount == 0) {
    fprintf(stderr, RED "No queue families found\n" RESET);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  VkQueueFamilyProperties* qprops = malloc(sizeof(VkQueueFamilyProperties) * qcount);
  if UNLIKELY (!qprops) {
    fprintf(stderr, RED "Failed to allocate memory for queue family properties\n" RESET);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcount, qprops);
  if UNLIKELY (!qprops) {
    fprintf(stderr, RED "Failed to get queue family properties\n" RESET);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  for (uint32_t i = 0; i < qcount; i++) {
    if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
      queueFamily = i;
      break;
    }
  }
  free(qprops);
  // ---- device ----
  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = queueFamily, .queueCount = 1, .pQueuePriorities = &prio};
  VkDeviceCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci};
  result = vkCreateDevice(phys, &dci, NULL, &device);
  if UNLIKELY (result != VK_SUCCESS) {
    fprintf(stderr, RED "Failed to create device\n" RESET);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  vkGetDeviceQueue(device, queueFamily, 0, &queue);
  if UNLIKELY (!queue) {
    fprintf(stderr, RED "Failed to get device queue\n" RESET);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  // ---- output pixel buffer ----
  VkBuffer buffer;
  VkDeviceMemory memory;
  VkBufferCreateInfo bci = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = WIDTH * HEIGHT * 4, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT};
  result = vkCreateBuffer(device, &bci, NULL, &buffer);
  if UNLIKELY (result != VK_SUCCESS) {
    fprintf(stderr, RED "Failed to create output buffer\n" RESET);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  VkMemoryRequirements req = {0};
  vkGetBufferMemoryRequirements(device, buffer, &req);
  uint32_t memType = find_memory_type(phys, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  if UNLIKELY (memType == UINT32_MAX) {
    fprintf(stderr, RED "Failed to find suitable memory type for output buffer\n" RESET);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  VkMemoryAllocateInfo mai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = memType};
  result = vkAllocateMemory(device, &mai, NULL, &memory);
  if UNLIKELY (result != VK_SUCCESS) {
    fprintf(stderr, RED "Failed to allocate memory for output buffer\n" RESET);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  result = vkBindBufferMemory(device, buffer, memory, 0);
  if UNLIKELY (result != VK_SUCCESS) {
    fprintf(stderr, RED "Failed to bind memory to output buffer\n" RESET);
    vkFreeMemory(device, memory, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  // ---- input sphere buffer ----
  VkBuffer sphere_buffer;
  VkDeviceMemory sphere_memory;
  VkBufferCreateInfo sbci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = SPHERES_LEN * sizeof(Sphere), .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT};
  result = vkCreateBuffer(device, &sbci, NULL, &sphere_buffer);
  if UNLIKELY (result != VK_SUCCESS) {
    fprintf(stderr, RED "Failed to create input sphere buffer\n" RESET);
    vkDestroyBuffer(device, buffer, NULL);
    vkFreeMemory(device, memory, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  VkMemoryRequirements sreq = {0};
  vkGetBufferMemoryRequirements(device, sphere_buffer, &sreq);
  uint32_t s_memType = find_memory_type(phys, sreq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  if UNLIKELY (s_memType == UINT32_MAX) {
    fprintf(stderr, RED "Failed to find suitable memory type for input sphere buffer\n" RESET);
    vkDestroyBuffer(device, buffer, NULL);
    vkFreeMemory(device, memory, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  VkMemoryAllocateInfo smai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = sreq.size, .memoryTypeIndex = s_memType};
  result = vkAllocateMemory(device, &smai, NULL, &sphere_memory);
  if UNLIKELY (result != VK_SUCCESS) {
    fprintf(stderr, RED "Failed to allocate memory for input sphere buffer\n" RESET);
    vkDestroyBuffer(device, buffer, NULL);
    vkFreeMemory(device, memory, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  result = vkBindBufferMemory(device, sphere_buffer, sphere_memory, 0);
  if UNLIKELY (result != VK_SUCCESS) {
    fprintf(stderr, RED "Failed to bind memory to input sphere buffer\n" RESET);
    vkDestroyBuffer(device, buffer, NULL);
    vkFreeMemory(device, memory, NULL);
    vkFreeMemory(device, sphere_memory, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  // ---- descriptor sets ----
  VkDescriptorSetLayoutBinding binding = {
      .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
  VkDescriptorSetLayoutBinding sphere_binding = {
      .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
  VkDescriptorSetLayoutCreateInfo dslci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .bindingCount = 2,
                                           .pBindings = (VkDescriptorSetLayoutBinding[]){binding, sphere_binding}};
  VkDescriptorSetLayout dsl;
  result = vkCreateDescriptorSetLayout(device, &dslci, NULL, &dsl);
  if UNLIKELY (result != VK_SUCCESS) {
    fprintf(stderr, RED "Failed to create descriptor set layout\n" RESET);
    vkDestroyBuffer(device, buffer, NULL);
    vkDestroyBuffer(device, sphere_buffer, NULL);
    vkFreeMemory(device, memory, NULL);
    vkFreeMemory(device, sphere_memory, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  VkDescriptorPoolSize poolSizes[2] = {{.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1},
                                       {.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1}};
  VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 2, .pPoolSizes = poolSizes};
  VkDescriptorPool descPool;
  result = vkCreateDescriptorPool(device, &dpci, NULL, &descPool);
  if UNLIKELY (result != VK_SUCCESS) {
    fprintf(stderr, RED "Failed to create descriptor pool\n" RESET);
    vkDestroyBuffer(device, buffer, NULL);
    vkDestroyBuffer(device, sphere_buffer, NULL);
    vkFreeMemory(device, memory, NULL);
    vkFreeMemory(device, sphere_memory, NULL);
    vkDestroyDescriptorSetLayout(device, dsl, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = descPool, .descriptorSetCount = 1, .pSetLayouts = &dsl};
  VkDescriptorSet descSet;
  result = vkAllocateDescriptorSets(device, &dsai, &descSet);
  if UNLIKELY (result != VK_SUCCESS) {
    fprintf(stderr, RED "Failed to allocate descriptor set\n" RESET);
    vkDestroyBuffer(device, buffer, NULL);
    vkDestroyBuffer(device, sphere_buffer, NULL);
    vkFreeMemory(device, memory, NULL);
    vkFreeMemory(device, sphere_memory, NULL);
    vkDestroyDescriptorSetLayout(device, dsl, NULL);
    vkDestroyDescriptorPool(device, descPool, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  VkDescriptorBufferInfo outInfo = {.buffer = buffer, .offset = 0, .range = VK_WHOLE_SIZE};
  VkDescriptorBufferInfo sphereInfo = {.buffer = sphere_buffer, .offset = 0, .range = VK_WHOLE_SIZE};
  VkWriteDescriptorSet writes[2] = {0};
  writes[0] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                     .dstSet = descSet,
                                     .dstBinding = 0,
                                     .descriptorCount = 1,
                                     .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                     .pBufferInfo = &outInfo};

  writes[1] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                     .dstSet = descSet,
                                     .dstBinding = 1,
                                     .descriptorCount = 1,
                                     .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                     .pBufferInfo = &sphereInfo};

  vkUpdateDescriptorSets(device, 2, writes, 0, NULL);
  // ---- fill sphere buffer ----
  Sphere spheres[SPHERES_LEN] = {0};
  spheres[2] = (Sphere){.position = {0.0f, 0.0f, 5.0f, 0.0f},
                        .radius = 1.0f,
                        .material = {.albedo = {0.0f, 0.0f, 0.0f, 0.0f}, .emission = 2.0f, .emissionColor = {1.0, 1.0, 1.0, 0.0}}};
  spheres[1] = (Sphere){.position = {2.0f, 1.0f, 10.0f, 0.0f},
                        .radius = 0.6f,
                        .material = {.albedo = {1.0f, 0.0f, 0.0f, 0.0f}, .emission = 0.0f, .emissionColor = {0.0, 0.0, 0.0, 0.0}}};
  spheres[0] = (Sphere){.position = {-2.0f, 0.0f, 8.0f, 0.0f},
                        .radius = 0.3f,
                        .material = {.albedo = {0.0f, 1.0f, 0.0f, 0.0f}, .emission = 0.0f, .emissionColor = {0.0, 0.0, 0.0, 0.0}}};
  void* mapped;
  result = vkMapMemory(device, sphere_memory, 0, VK_WHOLE_SIZE, 0, &mapped);
  if UNLIKELY (result != VK_SUCCESS) {
    fprintf(stderr, RED "Failed to map memory for input sphere buffer\n" RESET);
    vkDestroyBuffer(device, buffer, NULL);
    vkDestroyBuffer(device, sphere_buffer, NULL);
    vkFreeMemory(device, memory, NULL);
    vkFreeMemory(device, sphere_memory, NULL);
    vkDestroyDescriptorSetLayout(device, dsl, NULL);
    vkDestroyDescriptorPool(device, descPool, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  memcpy(mapped, spheres, sizeof(spheres));
  vkUnmapMemory(device, sphere_memory);
  // ---- push constants ----
  VkPushConstantRange pcr = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(int)};
  // ---- pipeline ----
  size_t shaderSize;
  char* shaderCode = read_file("shader.spv", &shaderSize);
  if (!shaderCode || shaderSize == 0) {
    fprintf(stderr, RED "Failed to read shader file\n" RESET);
    vkDestroyBuffer(device, buffer, NULL);
    vkDestroyBuffer(device, sphere_buffer, NULL);
    vkFreeMemory(device, memory, NULL);
    vkFreeMemory(device, sphere_memory, NULL);
    vkDestroyDescriptorSetLayout(device, dsl, NULL);
    vkDestroyDescriptorPool(device, descPool, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  VkShaderModuleCreateInfo smci = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = shaderSize, .pCode = (uint32_t*)shaderCode};
  VkShaderModule shader;
  result = vkCreateShaderModule(device, &smci, NULL, &shader);
  if UNLIKELY (result != VK_SUCCESS) {
    fprintf(stderr, RED "Failed to create shader module\n" RESET);
    vkDestroyBuffer(device, buffer, NULL);
    vkDestroyBuffer(device, sphere_buffer, NULL);
    vkFreeMemory(device, memory, NULL);
    vkFreeMemory(device, sphere_memory, NULL);
    vkDestroyDescriptorSetLayout(device, dsl, NULL);
    vkDestroyDescriptorPool(device, descPool, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    free(shaderCode);
    return 1;
  }
  free(shaderCode);
  VkPipelineLayoutCreateInfo plci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                     .setLayoutCount = 1,
                                     .pSetLayouts = &dsl,
                                     .pushConstantRangeCount = 1,
                                     .pPushConstantRanges = &pcr};
  VkPipelineLayout layout;
  result = vkCreatePipelineLayout(device, &plci, NULL, &layout);
  if UNLIKELY (result != VK_SUCCESS) {
    fprintf(stderr, RED "Failed to create pipeline layout\n" RESET);
    vkDestroyBuffer(device, buffer, NULL);
    vkDestroyBuffer(device, sphere_buffer, NULL);
    vkFreeMemory(device, memory, NULL);
    vkFreeMemory(device, sphere_memory, NULL);
    vkDestroyDescriptorSetLayout(device, dsl, NULL);
    vkDestroyDescriptorPool(device, descPool, NULL);
    vkDestroyShaderModule(device, shader, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  VkPipelineShaderStageCreateInfo stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = shader, .pName = "main"};
  VkComputePipelineCreateInfo cpci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .stage = stage, .layout = layout};
  VkPipeline pipeline;
  result = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, NULL, &pipeline);
  if UNLIKELY (result != VK_SUCCESS) {
    fprintf(stderr, RED "Failed to create compute pipeline\n" RESET);
    vkDestroyBuffer(device, buffer, NULL);
    vkDestroyBuffer(device, sphere_buffer, NULL);
    vkFreeMemory(device, memory, NULL);
    vkFreeMemory(device, sphere_memory, NULL);
    vkDestroyDescriptorSetLayout(device, dsl, NULL);
    vkDestroyDescriptorPool(device, descPool, NULL);
    vkDestroyShaderModule(device, shader, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  // ---- command buffer ----
  VkCommandPoolCreateInfo poolInfo = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = queueFamily};
  VkCommandPool cmdPool;
  result = vkCreateCommandPool(device, &poolInfo, NULL, &cmdPool);
  if UNLIKELY (result != VK_SUCCESS) {
    fprintf(stderr, RED "Failed to create command pool\n" RESET);
    vkDestroyBuffer(device, buffer, NULL);
    vkDestroyBuffer(device, sphere_buffer, NULL);
    vkFreeMemory(device, memory, NULL);
    vkFreeMemory(device, sphere_memory, NULL);
    vkDestroyDescriptorSetLayout(device, dsl, NULL);
    vkDestroyDescriptorPool(device, descPool, NULL);
    vkDestroyShaderModule(device, shader, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  VkCommandBufferAllocateInfo cmdai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                       .commandPool = cmdPool,
                                       .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                       .commandBufferCount = 1};
  VkCommandBuffer cmd;
  result = vkAllocateCommandBuffers(device, &cmdai, &cmd);
  if UNLIKELY (result != VK_SUCCESS) {
    fprintf(stderr, RED "Failed to allocate command buffers\n" RESET);
    vkDestroyBuffer(device, buffer, NULL);
    vkDestroyBuffer(device, sphere_buffer, NULL);
    vkFreeMemory(device, memory, NULL);
    vkFreeMemory(device, sphere_memory, NULL);
    vkDestroyDescriptorSetLayout(device, dsl, NULL);
    vkDestroyDescriptorPool(device, descPool, NULL);
    vkDestroyShaderModule(device, shader, NULL);
    vkDestroyCommandPool(device, cmdPool, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  result = vkBeginCommandBuffer(cmd, &bi);
  if UNLIKELY (result != VK_SUCCESS) {
    fprintf(stderr, RED "Failed to begin command buffer\n" RESET);
    vkDestroyBuffer(device, buffer, NULL);
    vkDestroyBuffer(device, sphere_buffer, NULL);
    vkFreeMemory(device, memory, NULL);
    vkFreeMemory(device, sphere_memory, NULL);
    vkDestroyDescriptorSetLayout(device, dsl, NULL);
    vkDestroyDescriptorPool(device, descPool, NULL);
    vkDestroyShaderModule(device, shader, NULL);
    vkDestroyCommandPool(device, cmdPool, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &descSet, 0, NULL);
  int sphereCount = SPHERES_LEN;
  vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(int), &sphereCount);
  // NOTE: This is because if the w/h is not divisible by 16,
  // NOTE: the edges will not get work and thus be black.
  uint32_t groupCountW = (WIDTH + 15) / 16;
  uint32_t groupCountH = (HEIGHT + 15) / 16;
  vkCmdDispatch(cmd, groupCountW, groupCountH, 1);
  result = vkEndCommandBuffer(cmd);
  if UNLIKELY (result != VK_SUCCESS) {
    fprintf(stderr, RED "Failed to end command buffer\n" RESET);
    vkDestroyBuffer(device, buffer, NULL);
    vkDestroyBuffer(device, sphere_buffer, NULL);
    vkFreeMemory(device, memory, NULL);
    vkFreeMemory(device, sphere_memory, NULL);
    vkDestroyDescriptorSetLayout(device, dsl, NULL);
    vkDestroyDescriptorPool(device, descPool, NULL);
    vkDestroyShaderModule(device, shader, NULL);
    vkDestroyCommandPool(device, cmdPool, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  // ---- submit ----
  printf(GREEN "Submitting and awaiting results...\n" RESET);
  VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
  uint64_t begin_ns = get_time_ns();
  result = vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
  if UNLIKELY (result != VK_SUCCESS) {
    fprintf(stderr, RED "Failed to submit command buffer\n" RESET);
    vkDestroyBuffer(device, buffer, NULL);
    vkDestroyBuffer(device, sphere_buffer, NULL);
    vkFreeMemory(device, memory, NULL);
    vkFreeMemory(device, sphere_memory, NULL);
    vkDestroyDescriptorSetLayout(device, dsl, NULL);
    vkDestroyDescriptorPool(device, descPool, NULL);
    vkDestroyShaderModule(device, shader, NULL);
    vkDestroyCommandPool(device, cmdPool, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 1; 
  }
  result = vkQueueWaitIdle(queue);
  uint64_t end_ns = get_time_ns();
  if UNLIKELY (result != VK_SUCCESS) {
    fprintf(stderr, RED "Failed to wait for queue idle\n" RESET);
    vkDestroyBuffer(device, buffer, NULL);
    vkDestroyBuffer(device, sphere_buffer, NULL);
    vkFreeMemory(device, memory, NULL);
    vkFreeMemory(device, sphere_memory, NULL);
    vkDestroyDescriptorSetLayout(device, dsl, NULL);
    vkDestroyDescriptorPool(device, descPool, NULL);
    vkDestroyShaderModule(device, shader, NULL);
    vkDestroyCommandPool(device, cmdPool, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  // ---- read back ----
  void* data;
  result = vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &data);
  if UNLIKELY (result != VK_SUCCESS) {
    fprintf(stderr, RED "Failed to map memory\n" RESET);
    vkDestroyBuffer(device, buffer, NULL);
    vkDestroyBuffer(device, sphere_buffer, NULL);
    vkFreeMemory(device, memory, NULL);
    vkFreeMemory(device, sphere_memory, NULL);
    vkDestroyDescriptorSetLayout(device, dsl, NULL);
    vkDestroyDescriptorPool(device, descPool, NULL);
    vkDestroyShaderModule(device, shader, NULL);
    vkDestroyCommandPool(device, cmdPool, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 1;
  }
  const char* out_file = "out.bmp";
  write_bmp(out_file, data, WIDTH, HEIGHT);
  printf("Wrote results to: %s\n", out_file);
  vkUnmapMemory(device, memory);
  vkFreeMemory(device, memory, NULL);
  vkFreeMemory(device, sphere_memory, NULL);
  vkDestroyDescriptorPool(device, descPool, NULL);
  vkDestroyCommandPool(device, cmdPool, NULL);
  vkDestroyPipeline(device, pipeline, NULL);
  vkDestroyPipelineLayout(device, layout, NULL);
  vkDestroyShaderModule(device, shader, NULL);
  vkDestroyDescriptorSetLayout(device, dsl, NULL);
  vkDestroyBuffer(device, buffer, NULL);
  vkDestroyBuffer(device, sphere_buffer, NULL);
  vkDestroyDevice(device, NULL);
  vkDestroyInstance(instance, NULL);
  printf("Total time: %llu ns\n", (unsigned long long)(end_ns - begin_ns));
  return 0;
}