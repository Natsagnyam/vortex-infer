#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

#define LANES 262144u
#define STEPS 8u
#define ITERS 200u
#define BIAS  16

typedef struct {
    uint32_t count;
    int32_t  bias;
    uint32_t write_bias;
} PushConst;

static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static uint32_t *read_spv(const char *path, size_t *out_bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror(path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    rewind(f);
    assert(sz > 0 && (sz % 4) == 0);
    uint32_t *buf = (uint32_t *)malloc((size_t)sz);
    assert(buf != NULL);
    assert(fread(buf, 1, (size_t)sz, f) == (size_t)sz);
    fclose(f);
    *out_bytes = (size_t)sz;
    return buf;
}

static uint32_t find_mem_type(VkPhysicalDevice gpu, uint32_t bits,
                              VkMemoryPropertyFlags req) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(gpu, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((bits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & req) == req)) {
            return i;
        }
    }
    fprintf(stderr, "No matching Vulkan memory type\n");
    exit(1);
}

static void create_buf(VkDevice dev, VkPhysicalDevice gpu, VkDeviceSize size,
                       VkBuffer *buf, VkDeviceMemory *mem, void **mapped) {
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    assert(vkCreateBuffer(dev, &bci, NULL, buf) == VK_SUCCESS);

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, *buf, &req);

    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = find_mem_type(
            gpu, req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
    };
    assert(vkAllocateMemory(dev, &mai, NULL, mem) == VK_SUCCESS);
    assert(vkBindBufferMemory(dev, *buf, *mem, 0) == VK_SUCCESS);
    assert(vkMapMemory(dev, *mem, 0, size, 0, mapped) == VK_SUCCESS);
}

int main(void) {
    const int32_t pattern[STEPS] = {0, 64, 128, 128, 64, -32, -64, 96};
    assert(pattern[0] == 0);

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vk_lag_tc1",
        .apiVersion = VK_API_VERSION_1_1,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance inst;
    assert(vkCreateInstance(&ici, NULL, &inst) == VK_SUCCESS);

    uint32_t gpu_count = 0;
    assert(vkEnumeratePhysicalDevices(inst, &gpu_count, NULL) == VK_SUCCESS && gpu_count > 0);
    VkPhysicalDevice *gpus = (VkPhysicalDevice *)malloc(sizeof(VkPhysicalDevice) * gpu_count);
    assert(vkEnumeratePhysicalDevices(inst, &gpu_count, gpus) == VK_SUCCESS);
    VkPhysicalDevice gpu = gpus[0];

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(gpu, &props);
    float ts_period_ns = props.limits.timestampPeriod;
    printf("GPU: %s (timestampPeriod=%.3f ns)\n", props.deviceName, ts_period_ns);

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qf_count, NULL);
    VkQueueFamilyProperties *qfs = (VkQueueFamilyProperties *)malloc(sizeof(VkQueueFamilyProperties) * qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qf_count, qfs);

    uint32_t qfam = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; i++) {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qfs[i].timestampValidBits > 0) {
            qfam = i;
            break;
        }
    }
    assert(qfam != UINT32_MAX);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo dqci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = qfam,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &dqci,
    };
    VkDevice dev;
    assert(vkCreateDevice(gpu, &dci, NULL, &dev) == VK_SUCCESS);

    VkQueue queue;
    vkGetDeviceQueue(dev, qfam, 0, &queue);

    VkDeviceSize buf_bytes = (VkDeviceSize)LANES * sizeof(int32_t);
    VkBuffer b_in, b_state, b_out;
    VkDeviceMemory m_in, m_state, m_out;
    void *p_in = NULL, *p_state = NULL, *p_out = NULL;
    create_buf(dev, gpu, buf_bytes, &b_in, &m_in, &p_in);
    create_buf(dev, gpu, buf_bytes, &b_state, &m_state, &p_state);
    create_buf(dev, gpu, buf_bytes, &b_out, &m_out, &p_out);

    VkDescriptorSetLayoutBinding bindings[3] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3,
        .pBindings = bindings,
    };
    VkDescriptorSetLayout dsl;
    assert(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl) == VK_SUCCESS);

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = sizeof(PushConst),
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    VkPipelineLayout pl;
    assert(vkCreatePipelineLayout(dev, &plci, NULL, &pl) == VK_SUCCESS);

    size_t spv_bytes = 0;
    uint32_t *spv_code = read_spv("lag_tc1.spv", &spv_bytes);
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_bytes,
        .pCode = spv_code,
    };
    VkShaderModule sm;
    assert(vkCreateShaderModule(dev, &smci, NULL, &sm) == VK_SUCCESS);

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = sm,
            .pName = "main",
        },
        .layout = pl,
    };
    VkPipeline pipe;
    assert(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe) == VK_SUCCESS);

    VkDescriptorPoolSize dps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &dps,
    };
    VkDescriptorPool dp;
    assert(vkCreateDescriptorPool(dev, &dpci, NULL, &dp) == VK_SUCCESS);

    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dp,
        .descriptorSetCount = 1,
        .pSetLayouts = &dsl,
    };
    VkDescriptorSet ds;
    assert(vkAllocateDescriptorSets(dev, &dsai, &ds) == VK_SUCCESS);

    VkDescriptorBufferInfo dbis[3] = {
        {b_in, 0, buf_bytes},
        {b_state, 0, buf_bytes},
        {b_out, 0, buf_bytes},
    };
    VkWriteDescriptorSet writes[3] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &dbis[0], NULL},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &dbis[1], NULL},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &dbis[2], NULL},
    };
    vkUpdateDescriptorSets(dev, 3, writes, 0, NULL);

    VkCommandPoolCreateInfo cp_ci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = qfam,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    };
    VkCommandPool cp;
    assert(vkCreateCommandPool(dev, &cp_ci, NULL, &cp) == VK_SUCCESS);

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cp,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cb;
    assert(vkAllocateCommandBuffers(dev, &cbai, &cb) == VK_SUCCESS);

    VkQueryPoolCreateInfo qpci = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = 2,
    };
    VkQueryPool qp;
    assert(vkCreateQueryPool(dev, &qpci, NULL, &qp) == VK_SUCCESS);

    uint32_t groups = (LANES + 255u) / 256u;
    double sum_wall_ms = 0.0;
    double sum_gpu_ms  = 0.0;

    for (uint32_t it = 0; it < ITERS; it++) {
        memset(p_state, 0, buf_bytes);

        double t0 = now_ms();
        for (uint32_t s = 0; s < STEPS; s++) {
            int32_t val = pattern[s];
            int32_t *in_ptr = (int32_t *)p_in;
            for (uint32_t i = 0; i < LANES; i++) in_ptr[i] = val;

            PushConst pc = {.count = LANES, .bias = BIAS, .write_bias = 0u};

            VkCommandBufferBeginInfo cbbi = {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            };
            assert(vkBeginCommandBuffer(cb, &cbbi) == VK_SUCCESS);
            vkCmdResetQueryPool(cb, qp, 0, 2);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
            vkCmdDispatch(cb, groups, 1, 1);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
            assert(vkEndCommandBuffer(cb) == VK_SUCCESS);

            VkSubmitInfo si = {
                .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                .commandBufferCount = 1,
                .pCommandBuffers = &cb,
            };
            assert(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS);
            assert(vkQueueWaitIdle(queue) == VK_SUCCESS);

            uint64_t ts[2] = {0, 0};
            assert(vkGetQueryPoolResults(
                dev, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS);
            sum_gpu_ms += (double)(ts[1] - ts[0]) * (double)ts_period_ns / 1e6;

            if (it == ITERS - 1u) {
                int32_t y0 = ((int32_t *)p_out)[0];
                printf("  step %u: in=%5d  lag_out=%5d  out+BIAS=%5d\n",
                       s, val, y0, y0 + BIAS);
            }
        }
        sum_wall_ms += now_ms() - t0;
    }

    printf("NVK lag_tc1 (LANES=%u, STEPS=%u, ITERS=%u)\n", LANES, STEPS, ITERS);
    printf("  avg_submit_wait = %.4f ms/iter\n", sum_wall_ms / (double)ITERS);
    printf("  avg_gpu_ts      = %.4f ms/iter\n", sum_gpu_ms  / (double)ITERS);

    free(spv_code);
    free(qfs);
    free(gpus);
    vkDestroyQueryPool(dev, qp, NULL);
    vkDestroyCommandPool(dev, cp, NULL);
    vkDestroyDescriptorPool(dev, dp, NULL);
    vkDestroyPipeline(dev, pipe, NULL);
    vkDestroyShaderModule(dev, sm, NULL);
    vkDestroyPipelineLayout(dev, pl, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkUnmapMemory(dev, m_in);
    vkUnmapMemory(dev, m_state);
    vkUnmapMemory(dev, m_out);
    vkDestroyBuffer(dev, b_in, NULL);
    vkDestroyBuffer(dev, b_state, NULL);
    vkDestroyBuffer(dev, b_out, NULL);
    vkFreeMemory(dev, m_in, NULL);
    vkFreeMemory(dev, m_state, NULL);
    vkFreeMemory(dev, m_out, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    return 0;
}
