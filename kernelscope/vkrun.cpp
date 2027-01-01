// Runs one compute shader on a real GPU through Vulkan and reports how long it took.
//
//   vkrun JOB_DIR [device index]
//
// JOB_DIR/job.txt:  groups X Y Z | repeat N | buffer BINDING | push
// Files: k.spv, in.BINDING, push. Results go to out.BINDING, timings to standard output as JSON.
#include <vulkan/vulkan.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

static void check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) fprintf(stderr, "%s failed (VkResult %d)\n", what, (int)r), exit(1);
}
#define CHECK(x) check(x, #x)

static std::vector<char> slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) fprintf(stderr, "cannot read %s\n", path.c_str()), exit(1);
    return {std::istreambuf_iterator<char>(f), {}};
}

struct Buffer {
    uint32_t binding;
    std::vector<char> data;
    VkBuffer device, in, out;
    void *in_ptr, *out_ptr;
};

int main(int argc, char** argv) {
    if (argc < 2) return fprintf(stderr, "usage: vkrun JOB_DIR [device]\n"), 2;
    const std::string dir = std::string(argv[1]) + "/";
    const uint32_t want = argc > 2 ? atoi(argv[2]) : 0;
    uint32_t groups[3] = {1, 1, 1}, repeat = 1;
    std::vector<Buffer> bufs;
    std::vector<char> push;
    std::ifstream job(dir + "job.txt");
    for (std::string line, key; std::getline(job, line);) {
        std::istringstream s(line);
        s >> key;
        if (key == "groups") s >> groups[0] >> groups[1] >> groups[2];
        if (key == "repeat") s >> repeat;
        if (key == "push") push = slurp(dir + "push");
        if (key == "buffer") {
            Buffer b{};
            s >> b.binding;
            b.data = slurp(dir + "in." + std::to_string(b.binding));
            bufs.push_back(std::move(b));
        }
    }

    uint32_t n = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> ext(n);
    vkEnumerateInstanceExtensionProperties(nullptr, &n, ext.data());
    auto has = [&](const char* name) {
        for (auto& e : ext) if (!strcmp(e.extensionName, name)) return true;
        return false;
    };
    std::vector<const char*> names;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    if (has("VK_KHR_portability_enumeration")) names.push_back("VK_KHR_portability_enumeration"), ici.flags = 1;  // ENUMERATE_PORTABILITY, missing from older headers
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_2;
    ici.pApplicationInfo = &app, ici.enabledExtensionCount = (uint32_t)names.size(), ici.ppEnabledExtensionNames = names.data();
    VkInstance inst;
    CHECK(vkCreateInstance(&ici, nullptr, &inst));
    CHECK(vkEnumeratePhysicalDevices(inst, &n, nullptr));
    std::vector<VkPhysicalDevice> phys(n);
    CHECK(vkEnumeratePhysicalDevices(inst, &n, phys.data()));
    if (want >= n) return fprintf(stderr, "no Vulkan device %u (found %u)\n", want, n), 1;
    VkPhysicalDevice pd = phys[want];
    VkPhysicalDeviceProperties prop;
    vkGetPhysicalDeviceProperties(pd, &prop);

    vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, nullptr);
    ext.resize(n);
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, ext.data());
    names.clear();
    if (has("VK_KHR_portability_subset")) names.push_back("VK_KHR_portability_subset");
    VkPhysicalDeviceShaderClockFeaturesKHR clock{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR};
    VkPhysicalDevice16BitStorageFeatures s16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
    VkPhysicalDeviceFeatures2 feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &s16};
    if (has("VK_KHR_shader_clock")) names.push_back("VK_KHR_shader_clock"), s16.pNext = &clock;
    vkGetPhysicalDeviceFeatures2(pd, &feat);

    vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, nullptr);
    std::vector<VkQueueFamilyProperties> qf(n);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, qf.data());
    uint32_t family = 0;
    while (family < n && !(qf[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) family++;
    if (family == n) return fprintf(stderr, "no compute queue\n"), 1;
    const uint32_t bits = qf[family].timestampValidBits;

    float prio = 1;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = family, qci.queueCount = 1, qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &feat};
    dci.queueCreateInfoCount = 1, dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = (uint32_t)names.size(), dci.ppEnabledExtensionNames = names.data();
    VkDevice dev;
    CHECK(vkCreateDevice(pd, &dci, nullptr, &dev));
    VkQueue queue;
    vkGetDeviceQueue(dev, family, 0, &queue);

    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    auto make = [&](VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags want_flags, void** ptr) {
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        ci.size = size, ci.usage = usage;
        VkBuffer b;
        CHECK(vkCreateBuffer(dev, &ci, nullptr, &b));
        VkMemoryRequirements r;
        vkGetBufferMemoryRequirements(dev, b, &r);
        uint32_t t = 0;
        while (t < mp.memoryTypeCount && !(r.memoryTypeBits >> t & 1 && (mp.memoryTypes[t].propertyFlags & want_flags) == want_flags)) t++;
        if (t == mp.memoryTypeCount) fprintf(stderr, "no suitable memory\n"), exit(1);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = r.size, ai.memoryTypeIndex = t;
        VkDeviceMemory m;
        CHECK(vkAllocateMemory(dev, &ai, nullptr, &m));
        CHECK(vkBindBufferMemory(dev, b, m, 0));
        if (ptr) CHECK(vkMapMemory(dev, m, 0, VK_WHOLE_SIZE, 0, ptr));
        return b;
    };
    const auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    std::vector<VkDescriptorSetLayoutBinding> lb;
    for (Buffer& b : bufs) {
        b.device = make(b.data.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, nullptr);
        b.in = make(b.data.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host, &b.in_ptr);
        b.out = make(b.data.size(), VK_BUFFER_USAGE_TRANSFER_DST_BIT, host, &b.out_ptr);
        memcpy(b.in_ptr, b.data.data(), b.data.size());
        lb.push_back({b.binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    }

    VkDescriptorSetLayoutCreateInfo lci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    lci.bindingCount = (uint32_t)lb.size(), lci.pBindings = lb.data();
    VkDescriptorSetLayout sl;
    CHECK(vkCreateDescriptorSetLayout(dev, &lci, nullptr, &sl));
    VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)push.size()};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1, pli.pSetLayouts = &sl, pli.pushConstantRangeCount = !push.empty(), pli.pPushConstantRanges = &pr;
    VkPipelineLayout pl;
    CHECK(vkCreatePipelineLayout(dev, &pli, nullptr, &pl));
    const auto code = slurp(dir + "k.spv");
    VkShaderModuleCreateInfo mci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mci.codeSize = code.size(), mci.pCode = (const uint32_t*)code.data();
    VkShaderModule mod;
    CHECK(vkCreateShaderModule(dev, &mci, nullptr, &mod));
    VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr};
    pci.layout = pl;
    VkPipeline pipe;
    CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe));

    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (uint32_t)bufs.size()};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 1, dpi.poolSizeCount = 1, dpi.pPoolSizes = &ps;
    VkDescriptorPool dp;
    CHECK(vkCreateDescriptorPool(dev, &dpi, nullptr, &dp));
    VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dai.descriptorPool = dp, dai.descriptorSetCount = 1, dai.pSetLayouts = &sl;
    VkDescriptorSet set;
    CHECK(vkAllocateDescriptorSets(dev, &dai, &set));
    for (Buffer& b : bufs) {
        VkDescriptorBufferInfo bi{b.device, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = set, w.dstBinding = b.binding, w.descriptorCount = 1, w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, w.pBufferInfo = &bi;
        vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
    }

    VkQueryPool qp = VK_NULL_HANDLE;
    if (bits) {
        VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpi.queryType = VK_QUERY_TYPE_TIMESTAMP, qpi.queryCount = 2;
        CHECK(vkCreateQueryPool(dev, &qpi, nullptr, &qp));
    }
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.queueFamilyIndex = family;
    VkCommandPool cp;
    CHECK(vkCreateCommandPool(dev, &cpi, nullptr, &cp));
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = cp, cai.commandBufferCount = 3;
    VkCommandBuffer cb[3];
    CHECK(vkAllocateCommandBuffers(dev, &cai, cb));
    // three submissions, so that the dispatch is timed without the copies
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    for (int k = 0; k < 3; k++) {
        CHECK(vkBeginCommandBuffer(cb[k], &bi));
        VkMemoryBarrier all{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
        if (k == 1) {
            if (qp) vkCmdResetQueryPool(cb[k], qp, 0, 2), vkCmdWriteTimestamp(cb[k], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
            vkCmdBindPipeline(cb[k], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets(cb[k], VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set, 0, nullptr);
            if (!push.empty()) vkCmdPushConstants(cb[k], pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)push.size(), push.data());
            vkCmdDispatch(cb[k], groups[0], groups[1], groups[2]);
            if (qp) vkCmdWriteTimestamp(cb[k], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
        } else {
            for (Buffer& b : bufs) {
                VkBufferCopy c{0, 0, b.data.size()};
                vkCmdCopyBuffer(cb[k], k ? b.device : b.in, k ? b.out : b.device, 1, &c);
            }
        }
        vkCmdPipelineBarrier(cb[k], VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &all, 0, nullptr, 0, nullptr);
        CHECK(vkEndCommandBuffer(cb[k]));
    }
    printf("{\"device\": \"%s\", \"clock\": %s, \"timer\": \"%s\", \"ns\": [", prop.deviceName, clock.shaderSubgroupClock ? "true" : "false", bits ? "gpu" : "host");
    for (uint32_t r = 0; r < repeat; r++) {
        double ns = 0;
        for (int k = 0; k < 3; k++) {
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1, si.pCommandBuffers = &cb[k];
            auto t0 = std::chrono::steady_clock::now();
            CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
            CHECK(vkQueueWaitIdle(queue));
            if (k == 1) ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
        }
        if (qp) {
            uint64_t t[2];
            CHECK(vkGetQueryPoolResults(dev, qp, 0, 2, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
            const uint64_t mask = bits == 64 ? ~0ull : (1ull << bits) - 1;
            ns = double((t[1] - t[0]) & mask) * prop.limits.timestampPeriod;
        }
        printf("%s%.1f", r ? ", " : "", ns);
    }
    printf("]}\n");
    for (Buffer& b : bufs) std::ofstream(dir + "out." + std::to_string(b.binding), std::ios::binary).write((const char*)b.out_ptr, b.data.size());
    return fflush(stdout), 0;  // the process ends here, so the driver frees everything
}
