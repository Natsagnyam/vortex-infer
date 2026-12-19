#define _POSIX_C_SOURCE 200809L
#include <vulkan/vulkan.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define VK_CHECK(expr)                                                               \
    do {                                                                             \
        VkResult _res = (expr);                                                      \
        if (_res != VK_SUCCESS) {                                                    \
            fprintf(stderr, "Vulkan error %d at %s:%d (%s)\n",                       \
                    (int)_res, __FILE__, __LINE__, #expr);                           \
            exit(1);                                                                 \
        }                                                                            \
    } while (0)

static uint32_t *read_spv(const char *path, size_t *out_size) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror(path);
        exit(1);
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        perror("fseek");
        fclose(f);
        exit(1);
    }
    long sz = ftell(f);
    if (sz <= 0 || (sz % 4) != 0) {
        fprintf(stderr, "Invalid SPIR-V size (%ld bytes) in %s\n", sz, path);
        fclose(f);
        exit(1);
    }
    rewind(f);

    uint32_t *buf = (uint32_t *)malloc((size_t)sz);
    if (!buf) {
        fprintf(stderr, "Out of memory reading %s\n", path);
        fclose(f);
        exit(1);
    }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        perror("fread");
        free(buf);
        fclose(f);
        exit(1);
    }
    fclose(f);
    *out_size = (size_t)sz;
    return buf;
}

static uint32_t find_mem(VkPhysicalDevice pd, uint32_t bits, VkMemoryPropertyFlags req) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((bits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & req) == req)) {
            return i;
        }
    }
    fprintf(stderr, "No suitable Vulkan memory type (bits=0x%x, req=0x%x)\n", bits, req);
    exit(1);
}

static double now_ns_monotonic(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

int main(void) {
    const uint32_t N = 1024;
    const uint32_t LOCAL_SIZE = 256;
    const uint32_t WARMUP_ITERS = 5;
    const uint32_t MEASURE_ITERS = 50;
    const VkDeviceSize BYTES = (VkDeviceSize)N * sizeof(float);

    // 1. Instance
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vk_vecadd",
        .applicationVersion = VK_MAKE_VERSION(1, 0, 0),
        .apiVersion = VK_API_VERSION_1_1
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app
    };
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, NULL, &inst));

    // 2. Physical device (prefer discrete GPU, e.g., GTX 950 via NVK)
    uint32_t gcount = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &gcount, NULL));
    if (gcount == 0) {
        fprintf(stderr, "No Vulkan physical devices found\n");
        return 1;
    }
    VkPhysicalDevice *gpus = (VkPhysicalDevice *)calloc(gcount, sizeof(VkPhysicalDevice));
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &gcount, gpus));

    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props;
    memset(&props, 0, sizeof(props));
    for (uint32_t i = 0; i < gcount; i++) {
        VkPhysicalDeviceProperties candidate;
        vkGetPhysicalDeviceProperties(gpus[i], &candidate);
        if (candidate.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            pd = gpus[i];
            props = candidate;
            break;
        }
    }
    if (pd == VK_NULL_HANDLE) {
        pd = gpus[0];
        vkGetPhysicalDeviceProperties(pd, &props);
    }
    free(gpus);

    printf("Using GPU: %s (timestampPeriod=%.3f ns)\n",
           props.deviceName, (double)props.limits.timestampPeriod);

    // 3. Compute queue family
    uint32_t qcount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qcount, NULL);
    VkQueueFamilyProperties *qf = (VkQueueFamilyProperties *)calloc(qcount, sizeof(VkQueueFamilyProperties));
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qcount, qf);

    uint32_t qfam = UINT32_MAX;
    for (uint32_t i = 0; i < qcount; i++) {
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            qfam = i;
            break;
        }
    }
    if (qfam == UINT32_MAX) {
        fprintf(stderr, "No compute-capable queue family found\n");
        free(qf);
        return 1;
    }
    uint32_t ts_valid_bits = qf[qfam].timestampValidBits;
    free(qf);

    // 4. Device & queue
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = qfam,
        .queueCount = 1,
        .pQueuePriorities = &prio
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci
    };
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(pd, &dci, NULL, &dev));

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qfam, 0, &queue);

    // 5. Pre-allocate 3 storage buffers once at startup (host-visible coherent for quick smoke tests)
    VkBuffer bufs[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceMemory mems[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    float *ptrs[3] = {NULL, NULL, NULL};

    for (int i = 0; i < 3; i++) {
        VkBufferCreateInfo bci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = BYTES,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE
        };
        VK_CHECK(vkCreateBuffer(dev, &bci, NULL, &bufs[i]));

        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(dev, bufs[i], &mr);
        uint32_t mt = find_mem(pd, mr.memoryTypeBits,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

        VkMemoryAllocateInfo mai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = mr.size,
            .memoryTypeIndex = mt
        };
        VK_CHECK(vkAllocateMemory(dev, &mai, NULL, &mems[i]));
        VK_CHECK(vkBindBufferMemory(dev, bufs[i], mems[i], 0));
        VK_CHECK(vkMapMemory(dev, mems[i], 0, BYTES, 0, (void **)&ptrs[i]));
    }

    for (uint32_t i = 0; i < N; i++) {
        ptrs[0][i] = (float)i * 0.5f;
        ptrs[1][i] = (float)i * 1.5f;
        ptrs[2][i] = 0.0f;
    }

    // 6. Shader module + compute pipeline
    size_t spv_sz = 0;
    uint32_t *spv = read_spv("vecadd.spv", &spv_sz);
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_sz,
        .pCode = spv
    };
    VkShaderModule sm = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &smci, NULL, &sm));
    free(spv);

    VkDescriptorSetLayoutBinding bind[3];
    for (int i = 0; i < 3; i++) {
        bind[i] = (VkDescriptorSetLayoutBinding){
            .binding = (uint32_t)i,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT
        };
    }
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3,
        .pBindings = bind
    };
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));

    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl
    };
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .layout = pl,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = sm,
            .pName = "main"
        }
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe));

    // 7. Descriptor set
    VkDescriptorPoolSize ps = {
        .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 3
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &ps
    };
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dp));

    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dp,
        .descriptorSetCount = 1,
        .pSetLayouts = &dsl
    };
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &ds));

    VkDescriptorBufferInfo dbis[3];
    VkWriteDescriptorSet writes[3];
    for (int i = 0; i < 3; i++) {
        dbis[i] = (VkDescriptorBufferInfo){ .buffer = bufs[i], .offset = 0, .range = BYTES };
        writes[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = ds,
            .dstBinding = (uint32_t)i,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &dbis[i]
        };
    }
    vkUpdateDescriptorSets(dev, 3, writes, 0, NULL);

    // 8. Command pool, command buffer, and timestamp query pool
    VkCommandPoolCreateInfo cpci2 = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = qfam
    };
    VkCommandPool cpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cpci2, NULL, &cpool));

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cpool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1
    };
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));

    const uint32_t ts_slots = MEASURE_ITERS * 2;
    VkQueryPool qpool = VK_NULL_HANDLE;
    if (ts_valid_bits > 0 && props.limits.timestampPeriod > 0.0f) {
        VkQueryPoolCreateInfo qpci = {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = ts_slots
        };
        VK_CHECK(vkCreateQueryPool(dev, &qpci, NULL, &qpool));
    }

    // Record reusable command buffer (no allocation inside hot loop)
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT
    };
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    if (qpool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cb, qpool, 0, ts_slots);
    }
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    vkCmdDispatch(cb, (N + LOCAL_SIZE - 1) / LOCAL_SIZE, 1, 1);
    VK_CHECK(vkEndCommandBuffer(cb));

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb
    };

    // Warmup
    for (uint32_t i = 0; i < WARMUP_ITERS; i++) {
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    }
    VK_CHECK(vkQueueWaitIdle(queue));

    // Measured submits (wall time)
    double t0 = now_ns_monotonic();
    for (uint32_t i = 0; i < MEASURE_ITERS; i++) {
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    }
    VK_CHECK(vkQueueWaitIdle(queue));
    double t1 = now_ns_monotonic();

    // Separate per-dispatch timestamp recording for pure GPU window
    double gpu_total_ns = 0.0;
    uint32_t gpu_samples = 0;
    if (qpool != VK_NULL_HANDLE) {
        VkCommandBufferBeginInfo tbi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        VK_CHECK(vkBeginCommandBuffer(cb, &tbi));
        vkCmdResetQueryPool(cb, qpool, 0, ts_slots);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
        for (uint32_t i = 0; i < MEASURE_ITERS; i++) {
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, i * 2);
            vkCmdDispatch(cb, (N + LOCAL_SIZE - 1) / LOCAL_SIZE, 1, 1);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, i * 2 + 1);
        }
        VK_CHECK(vkEndCommandBuffer(cb));

        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));

        uint64_t *ts_out = (uint64_t *)calloc(ts_slots, sizeof(uint64_t));
        VkResult qres = vkGetQueryPoolResults(
            dev, qpool, 0, ts_slots,
            ts_slots * sizeof(uint64_t), ts_out, sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT
        );
        if (qres == VK_SUCCESS) {
            uint64_t mask = (ts_valid_bits == 64) ? ~0ULL : ((1ULL << ts_valid_bits) - 1ULL);
            for (uint32_t i = 0; i < MEASURE_ITERS; i++) {
                uint64_t a = ts_out[i * 2] & mask;
                uint64_t b = ts_out[i * 2 + 1] & mask;
                if (b >= a) {
                    gpu_total_ns += (double)(b - a) * (double)props.limits.timestampPeriod;
                    gpu_samples++;
                }
            }
        }
        free(ts_out);
    }

    // 9. Verify against CPU reference
    float max_diff = 0.0f;
    for (uint32_t i = 0; i < N; i++) {
        float diff = fabsf(ptrs[2][i] - (ptrs[0][i] + ptrs[1][i]));
        if (diff > max_diff) max_diff = diff;
    }

    double avg_wall_us = ((t1 - t0) / (double)MEASURE_ITERS) / 1e3;
    printf("NVK compute OK: N=%u, max_diff=%.3e, avg_submit_wait=%.3f us",
           N, max_diff, avg_wall_us);
    if (gpu_samples > 0) {
        double avg_gpu_us = (gpu_total_ns / (double)gpu_samples) / 1e3;
        printf(", avg_gpu_ts=%.3f us", avg_gpu_us);
    }
    printf("\n");

    // 10. Clean teardown
    VK_CHECK(vkDeviceWaitIdle(dev));
    if (qpool != VK_NULL_HANDLE) vkDestroyQueryPool(dev, qpool, NULL);
    vkDestroyCommandPool(dev, cpool, NULL);
    vkDestroyDescriptorPool(dev, dp, NULL);
    vkDestroyPipeline(dev, pipe, NULL);
    vkDestroyPipelineLayout(dev, pl, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkDestroyShaderModule(dev, sm, NULL);
    for (int i = 0; i < 3; i++) {
        vkUnmapMemory(dev, mems[i]);
        vkDestroyBuffer(dev, bufs[i], NULL);
        vkFreeMemory(dev, mems[i], NULL);
    }
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);

    return (max_diff == 0.0f) ? 0 : 1;
}
