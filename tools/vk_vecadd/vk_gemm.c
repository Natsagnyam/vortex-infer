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

typedef struct {
    uint32_t M;
    uint32_t N;
    uint32_t K;
} GemmDims;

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

static int try_load_weights_f32(const char *path, float *dst, size_t expected_floats) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return 0;
    }
    long sz = ftell(f);
    if (sz != (long)(expected_floats * sizeof(float))) {
        fprintf(stderr, "Note: %s is %ld bytes (expected %zu), using synthetic B\n",
                path, sz, expected_floats * sizeof(float));
        fclose(f);
        return 0;
    }
    rewind(f);
    size_t nread = fread(dst, sizeof(float), expected_floats, f);
    fclose(f);
    return nread == expected_floats;
}

static void cpu_gemm_ref(const float *A, const float *B, float *C,
                         uint32_t M, uint32_t N, uint32_t K) {
    for (uint32_t i = 0; i < M; i++) {
        for (uint32_t j = 0; j < N; j++) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; k++) {
                acc += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = acc;
        }
    }
}

int main(int argc, char **argv) {
    const uint32_t TILE = 16;
    const uint32_t WARMUP_ITERS = 2;
    const uint32_t MEASURE_ITERS = 10;

    GemmDims dims = { 512u, 512u, 512u };
    int verify = 1;
    uint32_t pos_args[3] = {0, 0, 0};
    int pos_count = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--no-verify") == 0) {
            verify = 0;
        } else if (pos_count < 3) {
            pos_args[pos_count++] = (uint32_t)strtoul(argv[i], NULL, 10);
        }
    }
    if (pos_count == 3) {
        dims.M = pos_args[0];
        dims.N = pos_args[1];
        dims.K = pos_args[2];
    }

    const size_t elems_A = (size_t)dims.M * dims.K;
    const size_t elems_B = (size_t)dims.K * dims.N;
    const size_t elems_C = (size_t)dims.M * dims.N;
    const VkDeviceSize bytes_A = (VkDeviceSize)(elems_A * sizeof(float));
    const VkDeviceSize bytes_B = (VkDeviceSize)(elems_B * sizeof(float));
    const VkDeviceSize bytes_C = (VkDeviceSize)(elems_C * sizeof(float));

    // 1. Instance
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vk_gemm",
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
        VkPhysicalDeviceProperties cand;
        vkGetPhysicalDeviceProperties(gpus[i], &cand);
        if (cand.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            pd = gpus[i];
            props = cand;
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
        fprintf(stderr, "No compute queue family found\n");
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

    // 5. Pre-allocate A, B, C buffers once at startup
    VkBuffer bufs[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceMemory mems[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    float *ptrs[3] = {NULL, NULL, NULL};
    VkDeviceSize sizes[3] = {bytes_A, bytes_B, bytes_C};

    for (int i = 0; i < 3; i++) {
        VkBufferCreateInfo bci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = sizes[i],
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
        VK_CHECK(vkMapMemory(dev, mems[i], 0, sizes[i], 0, (void **)&ptrs[i]));
    }

    for (size_t i = 0; i < elems_A; i++) {
        ptrs[0][i] = (float)((int)(i % 17) - 8) * 0.03125f;
    }
    if (try_load_weights_f32("../../weights_f32.bin", ptrs[1], elems_B)) {
        printf("Loaded B from ../../weights_f32.bin (%zu floats)\n", elems_B);
    } else {
        for (size_t i = 0; i < elems_B; i++) {
            ptrs[1][i] = (float)((int)(i % 13) - 6) * 0.03125f;
        }
        printf("Using synthetic B (%zu floats)\n", elems_B);
    }
    memset(ptrs[2], 0, (size_t)bytes_C);

    // 6. Shader + pipeline with push constants for {M, N, K}
    size_t spv_sz = 0;
    uint32_t *spv = read_spv("gemm_tiled.spv", &spv_sz);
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

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = sizeof(GemmDims)
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr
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
    VkDescriptorPoolSize ps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 3 };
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
        dbis[i] = (VkDescriptorBufferInfo){ .buffer = bufs[i], .offset = 0, .range = sizes[i] };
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

    // 8. Command pool, command buffer, query pool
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

    uint32_t gx = (dims.N + TILE - 1u) / TILE;
    uint32_t gy = (dims.M + TILE - 1u) / TILE;

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT
    };
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(GemmDims), &dims);
    vkCmdDispatch(cb, gx, gy, 1);
    VK_CHECK(vkEndCommandBuffer(cb));

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb
    };

    for (uint32_t i = 0; i < WARMUP_ITERS; i++) {
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    }
    VK_CHECK(vkQueueWaitIdle(queue));

    double t0 = now_ns_monotonic();
    for (uint32_t i = 0; i < MEASURE_ITERS; i++) {
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    }
    VK_CHECK(vkQueueWaitIdle(queue));
    double t1 = now_ns_monotonic();

    double gpu_total_ns = 0.0;
    uint32_t gpu_samples = 0;
    if (qpool != VK_NULL_HANDLE) {
        VkCommandBufferBeginInfo tbi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        VK_CHECK(vkBeginCommandBuffer(cb, &tbi));
        vkCmdResetQueryPool(cb, qpool, 0, ts_slots);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(GemmDims), &dims);
        for (uint32_t i = 0; i < MEASURE_ITERS; i++) {
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, i * 2);
            vkCmdDispatch(cb, gx, gy, 1);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, i * 2 + 1);
        }
        VK_CHECK(vkEndCommandBuffer(cb));

        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));

        uint64_t *ts_out = (uint64_t *)calloc(ts_slots, sizeof(uint64_t));
        if (vkGetQueryPoolResults(dev, qpool, 0, ts_slots, ts_slots * sizeof(uint64_t),
                                  ts_out, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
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

    // 9. Verify against CPU reference (skipped with --no-verify)
    float max_diff = -1.0f;
    if (verify) {
        float *ref_C = (float *)calloc(elems_C, sizeof(float));
        cpu_gemm_ref(ptrs[0], ptrs[1], ref_C, dims.M, dims.N, dims.K);
        max_diff = 0.0f;
        for (size_t i = 0; i < elems_C; i++) {
            float d = fabsf(ptrs[2][i] - ref_C[i]);
            if (d > max_diff) max_diff = d;
        }
        free(ref_C);
    }

    double flops = 2.0 * (double)dims.M * (double)dims.N * (double)dims.K;
    double avg_wall_ms = ((t1 - t0) / (double)MEASURE_ITERS) / 1e6;
    if (verify) {
        printf("NVK GEMM OK (%ux%ux%u): max_diff=%.3e, avg_submit_wait=%.3f ms",
               dims.M, dims.N, dims.K, max_diff, avg_wall_ms);
    } else {
        printf("NVK GEMM OK (%ux%ux%u): max_diff=skipped, avg_submit_wait=%.3f ms",
               dims.M, dims.N, dims.K, avg_wall_ms);
    }
    if (gpu_samples > 0) {
        double avg_gpu_ms = (gpu_total_ns / (double)gpu_samples) / 1e6;
        double gflops = (flops / (avg_gpu_ms * 1e-3)) / 1e9;
        printf(", avg_gpu_ts=%.3f ms (%.2f GFLOP/s)", avg_gpu_ms, gflops);
    }
    printf("\n");

    // 10. Teardown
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
    return 0;
}
