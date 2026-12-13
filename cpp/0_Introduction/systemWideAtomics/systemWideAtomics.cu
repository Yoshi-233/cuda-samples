/* Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *  * Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *  * Neither the name of NVIDIA CORPORATION nor the names of its
 *    contributors may be used to endorse or promote products derived
 *    from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 * PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 * OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

/* A program demonstrating trivial use of system-wide atomics on migratable
 * memory.
 */

/*
 * 顺着同一个数组下标读这三个函数，就能把 GPU 运算、CPU 运算和最终校验一一对上。
 *   atomicKernel       GPU 的每个线程对 atom_arr[0] 到 atom_arr[9] 各做一种操作。
 *   atomicKernel_CPU   一个 CPU 线程用循环处理另一批编号，继续更新同一个数组。
 *   verify             CPU 用局部变量计算参考值，检查两端合起来的结果。
 * 例如下标 0 始终用于加法。GPU 和 CPU 各加 8,192,000，最后应为 16,384,000。
 */

#include <cstdio>
#include <ctime>
#include <cuda_runtime.h>
/* 样例工程 Common 目录中的辅助函数负责选卡、检查 CUDA 返回值并定义跳过测试的退出码。 */
#include <helper_cuda.h>
#include <math.h>
#include <stdint.h>

/* 用三目运算符选出较小值或较大值。这两个宏只负责算出候选值，CPU 的原子写入由后面的 CAS 完成。 */
#define min(a, b) (a) < (b) ? (a) : (b)
#define max(a, b) (a) > (b) ? (a) : (b)

/* GPU 的每个 tid 和 CPU 外层循环的每个 i 都要重复 50 轮，每轮按顺序访问 10 个数组元素。 */
#define LOOP_NUM 50

/*
 * __global__ 表示由 CPU 启动、在 GPU 上运行的核函数。先分清调用者和原子操作的作用范围。
 *   atomicAdd_block    保证范围覆盖同一 block 内的线程。
 *   atomicAdd          保证范围覆盖同一张 GPU 的线程，包括不同 block。
 *   atomicAdd_system   在设备和内存支持时，保证范围可扩展到 CPU 和 GPU 等系统参与者。
 *
 * 加上 _system 后，执行这条指令的仍是 GPU 线程。CPU 需要另外调用自己的原子接口。
 * 当双方使用兼容的原子操作更新同一地址时，效果等同于这些更新按某个顺序逐个发生。
 * 这里的 CUDA 原子函数采用 relaxed 内存顺序，不能靠它们等待核函数结束或保护其他地址。
 */
__global__ void atomicKernel(int *atom_arr)
{
    /* 64 个 block × 每块 256 个线程。tid 取 0 到 16383。blockIdx.x = 1 时，首线程的 tid 为 256。 */
    unsigned int tid = blockDim.x * blockIdx.x + threadIdx.x;

    /*
     * 每个线程都会访问全部 10 个元素，数组下标区分运算种类，tid 为部分运算提供输入值。
     * 这一组接口都会返回操作前的旧值。这里直接忽略返回值，只检查它们留在数组中的结果。
     */
    for (int i = 0; i < LOOP_NUM; i++) {
        // Atomic addition
        /*
         * [0] &atom_arr[0] 取计数器地址，每次原子地加 10。若原值为 20，这次返回 20 并写入 30。
         * 仅 GPU 就有 16384 × 50 = 819200 次加法，对最终结果贡献 8192000。
         */
        atomicAdd_system(&atom_arr[0], 10);

        // Atomic exchange
        /*
         * [1] 无条件用 tid 替换旧值。先后次序由实际执行决定，最后写入的编号未必最大。
         * 例如线程 8 先写入 8，线程 3 后写入 3，则第二次返回 8，内存变成 3。
         */
        atomicExch_system(&atom_arr[1], tid);

        // Atomic maximum
        /* [2] 保留旧值和 tid 中较大的一个。GPU 的最大候选值是 16383，之后更小的编号无法覆盖它。 */
        atomicMax_system(&atom_arr[2], tid);

        // Atomic minimum
        /* [3] 保留较小值。本例从 0 开始，所有编号都非负，所以这个位置一直保持 0。 */
        atomicMin_system(&atom_arr[3], tid);

        // Atomic increment (modulo 17+1)
        /*
         * [4] 17 是上限，每次只加 1。旧值大于或等于 17 时，下一个值回到 0。
         *     0 → 1 → ... → 16 → 17 → 0，共有 18 个状态，可用于循环编号。
         * atomicInc 和 atomicDec 接收 unsigned int *，所以将当前元素的地址转成对应指针类型。
         */
        atomicInc_system((unsigned int *)&atom_arr[4], 17);

        // Atomic decrement
        /*
         * [5] 旧值为 0 或大于 137 时写入 137，其余情况减 1。
         *     0 → 137 → 136 → ... → 2 → 1 → 0，一个周期有 138 步。
         */
        atomicDec_system((unsigned int *)&atom_arr[5], 137);

        // Atomic compare-and-swap
        /*
         * [6] 只有旧值等于 tid - 1 时才写入 tid。例如值为 5 时，线程 8 尝试失败，线程 6 能改成 6。
         * tid 是无符号数，tid = 0 时减 1 会回绕到全 1，匹配不了初始值 0。第一次推进靠线程 1。
         * 每轮只尝试一次，失败就继续做后面的位运算。外层重复 50 轮也不保证所有编号依次成功。
         */
        atomicCAS_system(&atom_arr[6], tid - 1, tid);

        // Bitwise atomic instructions

        // Atomic AND
        /*
         * [7] 按位与，两个对应位都是 1 才留下 1。2 × tid + 7 始终为奇数，最低位总是 1。
         * 例如初值 0xff 的低 8 位为 11111111，先与 7 得 00000111，再与 9 得 00000001。
         */
        atomicAnd_system(&atom_arr[7], 2 * tid + 7);

        // Atomic OR
        /*
         * [8] 按位或，任一对应位为 1 就置 1。例如 tid = 3 时，1 << 3 得到二进制 1000。
         * 注意本例的 int 为 32 位，tid >= 32 时原式移位越界，C++ 不保证结果。
         * 如果目标是让编号循环设置 32 个不同的位，可用 1u << (tid % 32) 构造掩码。
         * CPU 端和 verify 中的表达式也要按同一规则处理，原子性本身不能修正移位越界。
         */
        atomicOr_system(&atom_arr[8], 1 << tid);

        // Atomic XOR
        /*
         * [9] 按位异或，对应位不同才得到 1。一个数异或相同的掩码两次就会恢复原值。
         * 每个 tid 出现 50 次，恰好能两两抵消。异或满足交换律和结合律，交错执行也不影响结果。
         */
        atomicXor_system(&atom_arr[9], tid);
    }
}

/*
 * 这里是普通的主机函数，__sync_* 是由 CPU 执行的编译器内置原子操作。
 * 两边拿到同一个 atom_arr，GPU 通过带 _system 的接口更新它，CPU 通过下面的接口更新它。
 * 这些 __sync_* 操作作用于指定地址，不会像 cudaDeviceSynchronize 那样等待 GPU 任务完成。
 */
void atomicKernel_CPU(int *atom_arr, int no_of_threads)
{
    /*
     * no_of_threads 是 GPU 线程总数 16384。这里由调用函数的一个 CPU 线程顺序执行两层循环。
     *   GPU 的 tid 取 0 到 16383，CPU 的 i 从 16384 接着数到 32767。
     *   两端各处理 16384 个编号，合起来正好覆盖 [0, 32768)，所以后面 verify 的 len 为 32768。
     */
    for (int i = no_of_threads; i < 2 * no_of_threads; i++) {
        /* i 对应 GPU 的 tid，j 才是重复次数。每个 i 都用同一组输入重复 50 轮。 */
        for (int j = 0; j < LOOP_NUM; j++) {
            // Atomic addition
            /* [0] 对应 atomicAdd_system。返回加法前的旧值，CPU 对结果再贡献 16384 × 50 × 10。 */
            __sync_fetch_and_add(&atom_arr[0], 10);

            // Atomic exchange
            /*
             * [1] 在本机 x86-64 上，这里原子地写入 i 并返回旧值，对应 GPU 的 atomicExch_system。
             * 这里没有等待获取锁的循环。若 CPU 在 GPU 完成后才开始，最后一次写入的就是 32767。
             */
            __sync_lock_test_and_set(&atom_arr[1], i);

            // Atomic maximum
            /*
             * [2] GPU 有现成的 atomicMax_system。这段 CPU 代码用 CAS 循环把求最大值和更新连起来。
             * expected 保存本轮预期值，old 保存 CAS 实际读到的旧值。do ... while 至少尝试一次。
             */
            int old, expected;
            do {
                /*
                 * 下标 2 到 5 都用普通读取取得初值。本机先等 GPU 完成，此时没有并发写入。
                 * 若两端同时修改同一元素，普通读仍有数据竞争风险。可改用兼容的原子读取得初值，
                 * 例如在本机的 GCC 环境中用 __atomic_load_n(&atom_arr[2], __ATOMIC_RELAXED)。
                 */
                expected = atom_arr[2];

                /*
                 * 参数依次是目标地址、期望值和候选新值。只有实际值仍等于 expected 才写入候选值。
                 * 例如 GPU 完成后这个位置为 16383，CPU 的第一个 i 为 16384，候选值就是 16384。
                 * 若 CAS 返回 16383，说明写入成功。返回值与 expected 不符时，下一轮重新取值再算。
                 */
                old      = __sync_val_compare_and_swap(&atom_arr[2], expected, max(expected, i));
            } while (old != expected);

            // Atomic minimum
            /* [3] 只把候选值换成 min(expected, i)。和上面的最大值一样，比较失败就要重新计算。 */
            do {
                expected = atom_arr[3];
                old      = __sync_val_compare_and_swap(&atom_arr[3], expected, min(expected, i));
            } while (old != expected);

            // Atomic increment (modulo 17+1)
            /*
             * [4] 对应 atomicInc_system。三目运算符先判断是否到达上限，再选择写 0 或旧值加 1。
             * 例如 expected 为 16、17 时，候选值分别为 17、0。CAS 失败时本次递增还没有生效。
             */
            int limit = 17;
            do {
                expected = atom_arr[4];
                old      = __sync_val_compare_and_swap(&atom_arr[4], expected, (expected >= limit) ? 0 : expected + 1);
            } while (old != expected);

            // Atomic decrement
            /*
             * [5] 对应 atomicDec_system。|| 表示逻辑或，旧值为 0 或超出上限都会回到 137。
             * 其余情况下候选值为 expected - 1。例如从 1 递减两次，依次得到 0 和 137。
             */
            limit = 137;
            do {
                expected = atom_arr[5];
                old      = __sync_val_compare_and_swap(
                    &atom_arr[5], expected, ((expected == 0) || (expected > limit)) ? limit : expected - 1);
            } while (old != expected);

            // Atomic compare-and-swap
            /*
             * [6] 这次 CAS 本身就是测试目标。每轮只尝试将 i - 1 改为 i，失败也直接继续。
             * CPU 的第一个 i 是 16384，需要看到 16383 才能接上 GPU 的更新。
             * 如果 GPU 已经结束且结果小于 16383，后面的 CPU 编号也都无法满足比较条件。
             */
            __sync_val_compare_and_swap(&atom_arr[6], i - 1, i);

            // Bitwise atomic instructions

            // Atomic AND
            /* [7] 取出旧值并按位与。所有输入仍是奇数，所以最低位的 1 会保留下来。 */
            __sync_fetch_and_and(&atom_arr[7], 2 * i + 7);

            // Atomic OR
            /* [8] CPU 的 i 从 16384 开始，已超过 32 位移位范围。循环选位时可用 1u << (i % 32)。 */
            __sync_fetch_and_or(&atom_arr[8], 1 << i);

            // Atomic XOR
            // 11th element should be 0xff
            /* [9] 下标从 0 开始，实际是第 10 个元素。每个 i 都异或 50 次，最终恢复到初值 0xff。 */
            __sync_fetch_and_xor(&atom_arr[9], i);
        }
    }
}

////////////////////////////////////////////////////////////////////////////////
//! Compute reference data set
//! Each element is multiplied with the number of threads / array length
//! @param reference  reference data, computed but preallocated
//! @param idata      input data as provided to device
//! @param len        number of elements in reference / idata
////////////////////////////////////////////////////////////////////////////////
/*
 * verify 在 CPU 上串行校验最终结果，不再修改共享数组。读这里时以实际函数签名和 main 的调用为准。
 *   testData   指向 atom_arr，始终只有 10 个 int，每个下标对应一种运算。
 *   len        两端参与计算的编号总数，2 × 64 × 256 = 32768。需计入每轮时再乘以 LOOP_NUM。
 *   val        CPU 在本地计算出的参考值，随后与 testData 中对应的实际值比较。
 * 返回类型为 int。任一检查失败就打印运算名并返回 false（0），全部通过才返回 true（1）。
 */
int verify(int *testData, const int len)
{
    int val = 0;

    /*
     * [0] 加法的每次更新都算数，所以循环次数要乘 LOOP_NUM。
     *   GPU     16384 × 50 × 10 =  8192000
     *   CPU     16384 × 50 × 10 =  8192000
     *   合计    32768 × 50 × 10 = 16384000
     */
    for (int i = 0; i < len * LOOP_NUM; ++i) {
        val += 10;
    }

    /* 如果不相等，打印期望值 val 和实际值 testData[0]，停止后续检查。 */
    if (val != testData[0]) {
        printf("atomicAdd failed val = %d testData = %d\n", val, testData[0]);
        return false;
    }

    val = 0;

    /*
     * [1] 交换的最终值是最后一次写入的编号。并发时无法预先指定哪个编号最后写入，
     * 所以这里只检查 0 <= testData[1] < 32768。在本机先 GPU 后 CPU 的路径中，实测为 32767。
     */
    bool found = false;

    for (int i = 0; i < len; ++i) {
        // second element should be a member of [0, len)
        /* 找到相同编号就标记为真并跳出当前 for。break 后仍会继续校验其他数组元素。 */
        if (i == testData[1]) {
            found = true;
            break;
        }
    }

    if (!found) {
        printf("atomicExch failed\n");
        return false;
    }

    /*
     * [2] 1 << 8 等于 256，取负得到 -256，低于所有合法编号，适合作为这次求最大值的初值。
     * 同一个数比较 50 次和比较 1 次的最大值相同，因此只需遍历 len 个编号，结果为 32767。
     */
    val = -(1 << 8);

    for (int i = 0; i < len; ++i) {
        // third element should be len-1
        val = max(val, i);
    }

    if (val != testData[2]) {
        printf("atomicMax failed\n");
        return false;
    }

    /* [3] 用 256 做局部参考值的初值，第一次遇到编号 0 就降到 0，此后不会再变小。 */
    val = 1 << 8;

    for (int i = 0; i < len; ++i) {
        val = min(val, i);
    }

    if (val != testData[3]) {
        printf("atomicMin failed\n");
        return false;
    }

    /*
     * [4] 从 0 开始循环递增，共做 32768 × 50 = 1638400 次，0 到 17 每 18 次回到起点。
     * 等效结果为 1638400 % 18 = 4。本机实测 GPU 结束后是 2，CPU 接着算完变成 4。
     */
    int limit = 17;
    val       = 0;

    for (int i = 0; i < len * LOOP_NUM; ++i) {
        val = (val >= limit) ? 0 : val + 1;
    }

    if (val != testData[4]) {
        printf("atomicInc failed\n");
        return false;
    }

    /*
     * [5] 从 0 开始循环递减，周期是 138。1638400 % 138 = 64，相当于从 0 回退 64 步。
     * 第一步到 137，再退 63 步到 74。本机实测 GPU 结束后是 106，两端完成后是 74。
     */
    limit = 137;
    val   = 0;

    for (int i = 0; i < len * LOOP_NUM; ++i) {
        val = ((val == 0) || (val > limit)) ? limit : val - 1;
    }

    if (val != testData[5]) {
        printf("atomicDec failed\n");
        return false;
    }

    /*
     * [6] 清掉检查交换操作时留下的 found，再单独检查 CAS 的结果是否属于 [0, 32768)。
     * CAS 有可能因为期望值不匹配而跳过写入。两次实测分别停在 2623 和 2943，都能通过检查。
     * 这里只验证结果在合法范围内，不能由此推断所有 CAS 都成功了。
     */
    found = false;

    for (int i = 0; i < len; ++i) {
        // seventh element should be a member of [0, len)
        if (i == testData[6]) {
            found = true;
            break;
        }
    }

    if (!found) {
        printf("atomicCAS failed\n");
        return false;
    }

    /*
     * [7] 重复与上同一个掩码不会改变第一次按位与的结果，所以每个编号只需验证一次。
     * 0xff & 7 & 9 已经等于 1，后面的 2 × i + 7 都是奇数，结果保持为 1。
     */
    val = 0xff;

    for (int i = 0; i < len; ++i) {
        // 8th element should be 1
        val &= (2 * i + 7);
    }

    if (val != testData[7]) {
        printf("atomicAnd failed\n");
        return false;
    }

    /*
     * [8] 重复置同一位只需验证一次。注意下面的英文注释与 32 位 int 的位数不符。
     * 0xff 只有低 8 位为 1。如果按编号对 32 取余后用无符号数移位，32 位都会被置为 1。
     * 本机实测 testData[8] 为 -1（32 位全为 1），移位检查器在 i = 32 时仍会报错。
     * 原式 i >= 32 时有未定义行为，即使两端结果和参考值碰巧一致，也不能证明写法正确。
     */
    val = 0;

    for (int i = 0; i < len; ++i) {
        // 9th element should be 0xff
        val |= (1 << i);
    }

    if (val != testData[8]) {
        printf("atomicOr failed\n");
        return false;
    }

    /*
     * [9] 实际计算里每个编号异或 50 次，偶数次会抵消，结果为初值 0xff（255）。
     * 校验代码却只把每个编号异或一次。它能得到同样的结果还有另一个原因。
     * 从 0 开始，每四个连续编号为一组，0 ^ 1 ^ 2 ^ 3 = 0，4 ^ 5 ^ 6 ^ 7 = 0，以此类推。
     * 32768 恰好是 4 的倍数。修改编号范围或循环次数后，要重新核对这个简化是否仍然成立。
     */
    val = 0xff;

    for (int i = 0; i < len; ++i) {
        // 11th element should be 0xff
        val ^= i;
    }

    if (val != testData[9]) {
        printf("atomicXor failed\n");
        return false;
    }

    return true;
}

int main(int argc, char **argv)
{
    // set device
    cudaDeviceProp device_prop;

    /*
     * findCudaDevice 处理 --device 参数并选中 GPU，返回设备编号 dev_id。
     * cudaGetDeviceProperties 将这张卡的属性写入 device_prop，用 . 读取各个成员。
     * checkCudaErrors 检查括号内 CUDA 接口的返回值，调用失败时报告具体位置。
     */
    int            dev_id = findCudaDevice(argc, (const char **)argv);
    checkCudaErrors(cudaGetDeviceProperties(&device_prop, dev_id));

    /*
     * ① 能否使用托管内存。managedMemory 为 1 表示支持 cudaMallocManaged。
     * ! 表示逻辑取反。若不支持，就向标准错误流 stderr 打印原因，并用 EXIT_WAIVED 跳过测试。
     * Common/helper_cuda.h 将 EXIT_WAIVED 定义为 2，用来区分环境不满足条件和计算结果错误。
     */
    if (!device_prop.managedMemory) {
        // This samples requires being run on a device that supports Unified Memory
        fprintf(stderr, "Unified Memory not supported on this device\n");
        exit(EXIT_WAIVED);
    }

    /*
     * ② 设备当前是否允许 CUDA 计算。cudaDeviceGetAttribute 每次只查询一个属性，
     * 参数依次为接收结果的变量地址、要查询的属性和设备编号。
     *   cudaComputeModeDefault          默认模式，允许多个进程使用设备。
     *   cudaComputeModeExclusiveProcess  只允许一个进程持有计算上下文，进程内可以有多个线程。
     *   cudaComputeModeProhibited       禁止计算，命中下方判断就退出。
     * 本机 RTX 4070 Ti SUPER 的 computeMode 为 0，对应默认模式。
     */
    int computeMode;
    checkCudaErrors(cudaDeviceGetAttribute(&computeMode, cudaDevAttrComputeMode, dev_id));
    if (computeMode == cudaComputeModeProhibited) {
        // This sample requires being run with a default or process exclusive mode
        fprintf(stderr,
                "This sample requires a device in either default or process "
                "exclusive mode\n");
        exit(EXIT_WAIVED);
    }

    /*
     * ③ 是否支持 CPU 与 GPU 并发访问托管内存。这里先记录结果，等核函数启动后再决定是否同步。
     * 本机 WSL 环境中 managedMemory = 1、concurrentManagedAccess = 0。
     * 因此能共用同一份托管内存，但本例要让 GPU 先算完，CPU 再接着访问。
     */
    int concurrentManagedAccess;
    checkCudaErrors(cudaDeviceGetAttribute(&concurrentManagedAccess, cudaDevAttrConcurrentManagedAccess, dev_id));

    /*
     * ④ 检查 GPU 计算能力。这里要用带 _system 后缀的系统级原子操作，样例要求至少 SM 6.0。
     * device_prop.major 是主版本号。RTX 4070 Ti SUPER 的计算能力为 8.9，主版本 8 通过检查。
     * 硬件达到门槛后，是否能让两端同时更新托管内存，还要看上面查到的并发访问属性。
     */
    if (device_prop.major < 6) {
        printf("%s: requires a minimum CUDA compute 6.0 capability, waiving "
               "testing.\n",
               argv[0]);
        exit(EXIT_WAIVED);
    }

    /*
     * numThreads 是每个 block 的线程数，numBlocks 是 block 数，乘积为 16384。
     * numData 只决定数组长度。10 种操作各占一个 int，所有线程更新同一组 10 个元素。
     */
    unsigned int numThreads = 256;
    unsigned int numBlocks  = 64;
    unsigned int numData    = 10;

    int *atom_arr;

    /*
     * pageableMemoryAccess 决定能否让 GPU 直接使用系统分配的普通可分页内存。
     * 它决定下面如何分配，concurrentManagedAccess 则决定后面何时允许 CPU 开始计算。
     */
    if (device_prop.pageableMemoryAccess) {
        printf("CAN access pageable memory\n");
        /* 支持时，用 malloc 分配 10 × sizeof(int) = 40 字节，并把返回的 void * 转为 int *。 */
        atom_arr = (int *)malloc(sizeof(int) * numData);
    }
    else {
        printf("CANNOT access pageable memory\n");
        /*
         * 本机该属性为 0，进入这条路径。&atom_arr 是 int **，让 CUDA 把分配好的地址写回。
         * CPU 和 GPU 使用同一个指针，CUDA 管理数据所在位置，因此看不到显式 cudaMemcpy。
         */
        checkCudaErrors(cudaMallocManaged(&atom_arr, sizeof(int) * numData));
    }

    /* 先由 CPU 把 10 个 int 清零，为计数、循环递增、递减和 CAS 等操作提供初值。 */
    for (unsigned int i = 0; i < numData; i++)
        atom_arr[i] = 0;

    // To make the AND and XOR tests generate something other than 0...
    /*
     * 链式赋值从右向左进行，先给 [9] 赋值，再给 [7] 赋相同的值。0xff 是十进制 255。
     * 若 [7] 从 0 开始，无论与上什么数都为 0。[9] 用非零初值便于观察异或后能否恢复原值。
     */
    atom_arr[7] = atom_arr[9] = 0xff;

    /* 在默认流中启动 GPU 核函数。CPU 提交完就能往下走，这一行返回时 GPU 可能还没有算完。 */
    atomicKernel<<<numBlocks, numThreads>>>(atom_arr);

    // Do device synchronize for devices that don't support concurrent managed access such as WSL.
    /*
     * 第一次同步有条件。属性为 0 时，CPU 必须在访问本例的托管数组前等 GPU 完成。
     * 属性为 1 时跳过这里，CPU 可在 GPU 运行期间开始自己的循环，两端有机会重叠执行。
     * 加上 _system 只指定原子操作的作用范围，不能让系统自动获得并发访问托管内存的能力。
     */
    if (!concurrentManagedAccess) {
        checkCudaErrors(cudaDeviceSynchronize());
    }

    /* 普通 C++ 调用。第二个参数是 64 × 256 = 16384，既是 CPU 的起始编号，也是外层循环次数。 */
    atomicKernel_CPU(atom_arr, numBlocks * numThreads);

    /* 第二次同步无条件执行。CPU 函数已经返回，这里再确认 GPU 也完成了，之后才可以读最终结果。 */
    checkCudaErrors(cudaDeviceSynchronize());

    // Compute & verify reference solution
    /* 两端各处理 16384 个编号，合计 32768。verify 根据运算规则决定是否乘以重复次数 50。 */
    int testResult = verify(atom_arr, 2 * numThreads * numBlocks);

    /* 释放方式要与分配方式配对。malloc 对应 free，cudaMallocManaged 对应 cudaFree。 */
    if (device_prop.pageableMemoryAccess) {
        free(atom_arr);
    }
    else {
        cudaFree(atom_arr);
    }

    /* 三目运算符根据校验结果选择提示文字和退出码。verify 返回 1 表示通过，进程成功退出码为 0。 */
    printf("systemWideAtomics completed, returned %s \n", testResult ? "OK" : "ERROR!");
    exit(testResult ? EXIT_SUCCESS : EXIT_FAILURE);
}
