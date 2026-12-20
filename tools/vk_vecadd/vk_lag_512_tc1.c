#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

#define LANES (512u * 512u)
#define STEPS 512u
#define BIAS  16
#define ITERS 5u

typedef struct {
    uint32_t lanes;
    uint32_t steps;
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
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    rewind(f);
    assert(sz > 0 && (sz % 4) == 0);
    uint32_t *buf = (uint32_t *)malloc((size_t)sz);
    assert(buf && fread(buf, 1, (size_t)sz, f) == (size_t)sz);
    fclose(f);
    *out_bytes = (size_t)sz;
    return buf;
}

static uint32_t find_mem_type(VkPhysicalDevice gpu, uint32_t bits,
                              VkMemoryPropertyFlags req) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(gpu, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((bits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & req) == req))
            return i;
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

static int32_t cpu_ref_lane0(const int32_t *pat, uint32_t steps) {
    int32_t prev = 0;
    for (uint32_t s = 0; s < steps; s++) {
        int32_t out = prev + ((pat[s] - prev) >> 1);
        prev = out;
    }
    return prev;
}

int main(void) {
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vk_lag_512_tc1",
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
    float ts_period = props.limits.timestampPeriod;
    printf("GPU: %s (timestampPeriod=%.3f ns)\n", props.deviceName, ts_period);

    uint32_t qfc = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qfc, NULL);
    VkQueueFamilyProperties *qfs = (VkQueueFamilyProperties *)malloc(sizeof(VkQueueFamilyProperties) * qfc);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qfc, qfs);
    uint32_t qfam = UINT32_MAX;
    for (uint32_t i = 0; i < qfc; i++) {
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

    VkDeviceSize lane_bytes = (VkDeviceSize)LANES * sizeof(int32_t);
    VkDeviceSize pat_bytes  = (VkDeviceSize)STEPS * sizeof(int32_t);

    VkBuffer b_pat, b_prev, b_out;
    VkDeviceMemory m_pat, m_prev, m_out;
    void *p_pat = NULL, *p_prev = NULL, *p_out = NULL;
    create_buf(dev, gpu, pat_bytes,  &b_pat,  &m_pat,  &p_pat);
    create_buf(dev, gpu, lane_bytes, &b_prev, &m_prev, &p_prev);
    create_buf(dev, gpu, lane_bytes, &b_out,  &m_out,  &p_out);

    const int32_t base_pat[8] = {0, 64, 128, 128, 64, -32, -64, 96};
    for (uint32_t s = 0; s < STEPS; s++) ((int32_t *)p_pat)[s] = base_pat[s & 7u];
    assert(((int32_t *)p_pat)[0] == 0);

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

    VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConst)};
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    VkPipelineLayout pl;
    assert(vkCreatePipelineLayout(dev, &plci, NULL, &pl) == VK_SUCCESS);

    size_t spv_sz = 0;
    uint32_t *spv = read_spv("lag_512_tc1.spv", &spv_sz);
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_sz,
        .pCode = spv,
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
        {b_pat,  0, pat_bytes},
        {b_prev, 0, lane_bytes},
        {b_out,  0, lane_bytes},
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

    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    assert(vkCreateFence(dev, &fci, NULL, &fence) == VK_SUCCESS);

    uint32_t groups = (LANES + 255u) / 256u;
    double sum_wall = 0.0, sum_gpu = 0.0;
    PushConst pc = {.lanes = LANES, .steps = STEPS, .bias = BIAS, .write_bias = 0u};

    for (uint32_t it = 0; it < ITERS; it++) {
        memset(p_prev, 0, lane_bytes);
        memset(p_out,  0, lane_bytes);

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

        assert(vkResetFences(dev, 1, &fence) == VK_SUCCESS);
        double t0 = now_ms();
        VkSubmitInfo si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb,
        };
        assert(vkQueueSubmit(queue, 1, &si, fence) == VK_SUCCESS);
        assert(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS);
        sum_wall += now_ms() - t0;

        uint64_t ts[2] = {0, 0};
        assert(vkGetQueryPoolResults(
            dev, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS);
        sum_gpu += (double)(ts[1] - ts[0]) * (double)ts_period / 1e6;
    }

    int32_t ref_out = cpu_ref_lane0((const int32_t *)p_pat, STEPS);
    int32_t *out_arr = (int32_t *)p_out;
    uint32_t mismatches = 0;
    for (uint32_t i = 0; i < LANES; i++) {
        if (out_arr[i] != ref_out) mismatches++;
    }

    printf("NVK 512x512x512 lag_tc1 (ITERS=%u, caller-owned state):\n", ITERS);
    printf("  avg_submit_wait = %.4f ms/iter\n", sum_wall / ITERS);
    printf("  avg_gpu_ts      = %.4f ms/iter\n", sum_gpu / ITERS);
    printf("  lane 0 lag_out=%d  out+BIAS=%d  mismatches=%u\n",
           out_arr[0], out_arr[0] + BIAS, mismatches);


    const int32_t *pat_arr  = (const int32_t *)p_pat;
    const int32_t *prev_arr = (const int32_t *)p_prev;

    printf("Vulkan lag CLI trace (lane 0, BIAS=%d):\n", BIAS);
    printf("  in[0..7]   =");
    for (uint32_t s = 0; s < 8u && s < STEPS; s++) printf(" %d", pat_arr[s]);
    printf("\n");
    printf("  out[0..7]   =");
    for (uint32_t i = 0; i < 8u && i < LANES; i++) printf(" %d", out_arr[i]);
    printf("\n");
    printf("  (in[%u]=%d)\n", STEPS - 1u, pat_arr[STEPS - 1u]);
    printf("  prev_out[0]=%d  out[0]=%d  out[0]+BIAS=%d\n",
           prev_arr[0], out_arr[0], out_arr[0] + BIAS);
    printf("  lanes[0..7] out =");
    for (uint32_t i = 0; i < 8u && i < LANES; i++) printf(" %d", out_arr[i]);
    printf("\n");

    int32_t step_prev = 0;
    int32_t step_out[8] = {0};
    for (uint32_t s = 0; s < 8u && s < STEPS; s++) {
        int32_t cur = step_prev + ((pat_arr[s] - step_prev) >> 1);
        step_out[s] = cur;
        step_prev = cur;
    }

    printf("  step_out[0..7] =");
    for (uint32_t s = 0; s < 8u; s++) printf(" %d", step_out[s]);
    printf("\n");


    printf("=== TimeConst = 1 (BIAS = %d) ===\n", BIAS);
    {
        int32_t v_prev = 0;
        uint32_t show_steps = (STEPS < 8u) ? STEPS : 8u;
        for (uint32_t s = 0; s < show_steps; s++) {
            int32_t in_val = pat_arr[s];
            int32_t v_out  = v_prev + ((in_val - v_prev) >> 1);
            v_prev = v_out;
            printf("  step %u: in=%5d  lag_out=%5d  out+BIAS=%5d\n",
                   s, in_val, v_out, v_out + BIAS);
        }
    }
    free(spv); free(qfs); free(gpus);
    vkDestroyFence(dev, fence, NULL);
    vkDestroyQueryPool(dev, qp, NULL);
    vkDestroyCommandPool(dev, cp, NULL);
    vkDestroyDescriptorPool(dev, dp, NULL);
    vkDestroyPipeline(dev, pipe, NULL);
    vkDestroyShaderModule(dev, sm, NULL);
    vkDestroyPipelineLayout(dev, pl, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkUnmapMemory(dev, m_pat); vkUnmapMemory(dev, m_prev); vkUnmapMemory(dev, m_out);
    vkDestroyBuffer(dev, b_pat, NULL); vkDestroyBuffer(dev, b_prev, NULL); vkDestroyBuffer(dev, b_out, NULL);
    vkFreeMemory(dev, m_pat, NULL); vkFreeMemory(dev, m_prev, NULL); vkFreeMemory(dev, m_out, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    return mismatches ? 1 : 0;
}
