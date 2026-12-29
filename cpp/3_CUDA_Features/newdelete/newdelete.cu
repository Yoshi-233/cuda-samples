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

// 阅读顺序　从 main 的三组测试进入。先沿第一组的 vectorCreate、containerFill、containerConsume、
// containerDelete 走一遍，再对照 placementNew 和 complexVector。两个构造函数和 push、pop 都在 container.hpp。
// 同目录 newdelete.html 可以逐步查看分配与释放、模拟不同的入栈顺序，并检查全是 -1 时原校验会怎样判断。
//
// 本例里的“共享对象”有两种范围。第一组在设备堆上建一个对象，多个 block 和后续核函数都能访问它。
// 第二、三组在 __shared__ 存储中就地构造，只有本 block 的线程能通过这里的共享指针访问。
// This sample demonstrates dynamic global memory allocation through device C++
// new and delete operators and virtual function declarations available with
// CUDA 4.0.

#include <cooperative_groups.h>
#include <stdio.h>

namespace cg = cooperative_groups;
#include <algorithm>
#include <helper_cuda.h>
#include <stdlib.h>
#include <vector>

const char *sSDKsample = "newdelete";

#include "container.hpp"

////////////////////////////////////////////////////////////////////////////////
//
// Kernels to allocate and instantiate Container objects on the device heap
//
////////////////////////////////////////////////////////////////////////////////

// 【1.1　创建堆对象】主机传入 d_container 的值。g_container 指向设备内存中存放一个 Container<int>* 的槽。
// 如果只传一个普通对象指针，再给形参本身赋值，改到的只是当前线程里的副本。写 *g_container 才会留下新地址。
__global__ void vectorCreate(Container<int> **g_container, int max_size)
{
    // The Vector object and the data storage are allocated in device heap memory.
    // This makes it persistent for the lifetime of the CUDA context.
    // The grid has only one thread as only a single object instance is needed.

    // 这里执行两次设备端分配。外层 new 为 Vector<int> 对象分配空间并调用构造函数，
    // 构造函数中的 new int[max_size] 再为元素分配空间。派生类指针转成基类指针后保存在槽里。
    // 对象可以跨核函数使用，直到设备端 delete 或上下文销毁。本例没有完整处理设备堆分配失败的情况。
    *g_container = new Vector<int>(max_size);
}

////////////////////////////////////////////////////////////////////////////////
//
// Kernels to fill and consume shared Container objects.
//
////////////////////////////////////////////////////////////////////////////////

// 【1.2　集中压栈】主机启动 128 个 block，每块 128 个线程。所有 block 访问的是同一个设备堆对象。
// 先解引用一次取得基类指针，再用 -> 通过虚函数接口调用 Vector<int>::push。
__global__ void containerFill(Container<int> **g_container)
{
    // All threads of the grid cooperatively populate the shared Container object
    // with data.
    // 注意条件只选每块的线程 0。128 × 128 个线程中仅 128 个会执行 push，压入的值是 0～127。
    // 例如 block 6 的线程 0 压入 6。实际写在数组的哪个位置取决于它在 atomicAdd 中取得的旧栈顶。
    if (threadIdx.x == 0) {
        (*g_container)->push(blockIdx.x);
    }
}

// 【1.3　集中弹栈】与上一步在同一个流依次启动，只有全部 block 完成压栈后，本核函数才会开始。
// 这一步没有 threadIdx.x == 0 的限制，16384 个线程各尝试取一个元素。
__global__ void containerConsume(Container<int> **g_container, int *d_result)
{
    // All threads of the grid cooperatively consume the data from the shared
    // Container object.
    // 例如 blockIdx.x = 2、threadIdx.x = 6，idx = 2 × 128 + 6 = 262。这个下标只决定写回位置，
    // 取到哪个栈元素由 pop 的原子操作决定。取得的值可能是 6，也可能是别的块压入的值，甚至可能取不到。
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    int v;

    // 成功则把 v 写入本线程独占的输出槽，失败则写 -1。按测试设计，预期有 128 个有效值和 16256 个 -1。
    if ((*g_container)->pop(v)) {
        d_result[idx] = v;
    }
    else {
        d_result[idx] = -1;
    }
}

////////////////////////////////////////////////////////////////////////////////
//
// Kernel to delete shared Container objects.
//
////////////////////////////////////////////////////////////////////////////////

// 【1.4　回收堆对象】只启动一个线程，避免重复析构。delete *g_container 会通过虚析构先释放 m_data 数组，
// 再释放对象。g_container 指向的槽仍然存在，保存的旧地址已经失效，后面主机只释放槽，不再解引用。
__global__ void containerDelete(Container<int> **g_container) { delete *g_container; }

////////////////////////////////////////////////////////////////////////////////
//
// Kernels to using of placement new to put shared Vector objects and data in
// shared memory
//
////////////////////////////////////////////////////////////////////////////////

// 【2　共享内存里的 int 栈】testPlacementNew 只启动 1 个 block、1024 个线程。
// 把“提供存储”和“调用构造函数”分开看。前者由下面的共享内存声明完成，后者由线程 0 执行。
__global__ void placementNew(int *d_result)
{
    // Handle to thread block group
    cg::thread_block         cta = cg::this_thread_block();
    // s_buffer 按对象本身的大小留出字节，s_data 另留 1024 个 int，共 4096 字节，两者都要求 8 字节对齐。
    // s_vector 是共享指针变量，让本块其他线程拿到构造好的对象地址。三者都有本 block 独立的一份。
    __shared__ unsigned char __align__(8) s_buffer[sizeof(Vector<int>)];
    __shared__ int           __align__(8) s_data[1024];
    __shared__ Vector<int> *s_vector;

    // The first thread of the block initializes the shared Vector object.
    // The placement new operator enables the Vector object and the data array top
    // be placed in shared memory.
    if (threadIdx.x == 0) {
        // new (s_buffer) 指定对象的构造地址，后面的 (1024, s_data) 是传给第二个构造函数的参数。
        // 构造函数再通过 placement new 在 s_data 上构造元素数组。对象和数组这次都不占用设备堆。
        s_vector = new (s_buffer) Vector<int>(1024, s_data);
    }

    // 第一次块同步保护初始化。所有线程都要到达这里，确保读 s_vector 和 m_top 前线程 0 已完成构造。
    cg::sync(cta);

    // 按位与 1 取最低位，结果为 0 就是偶数。线程 0、2、4、6、…、1022 会压入 0、1、2、3、…、511。
    // 跟踪线程 6。它压入 6 >> 1 = 3，若原子加取得旧栈顶 1，便写 s_data[2] = 3。这只是可能的顺序之一。
    if ((threadIdx.x & 1) == 0) {
        s_vector->push(threadIdx.x >> 1);
    }

    // Need to sync as the vector implementation does not support concurrent
    // push/pop operations.
    // 第二次块同步保护元素内容。原子加只给写入者分配下标，必须等所有偶数线程写完数组，才允许任何线程 pop。
    // 两次同步都在条件分支外。没有参与 push 的奇数线程也要到达这里。
    cg::sync(cta);

    int v;

    // 1024 个线程各弹一次。预期 512 次成功，512 次写 -1。即使线程 6 之前压入了 3，也不保证自己取回 3。
    // 若某个线程在原子减时得到旧栈顶 2，沿用上例，它就读到 s_data[2]，把 3 写到自己的输出下标。
    if (s_vector->pop(v)) {
        d_result[threadIdx.x] = v;
    }
    else {
        d_result[threadIdx.x] = -1;
    }

    // 块结束时共享存储失效。本例没有调用 delete，也没有调用会 delete[] m_data 的析构函数。
    // 共享存储失效不等于 C++ 自动为 placement new 的对象执行析构。这里没有另外持有需要释放的外部资源。
    // Note: deleting objects placed in shared memory is not necessary (lifetime
    // of shared memory is that of the block)
}

// 第三组将模板参数从 int 替换成一个有四个字段的结构体。每项 16 字节，1024 项共 16 KiB。
struct ComplexType_t
{
    int   a;
    int   b;
    float c;
    float d;
};

// 【3　共享内存里的结构体栈】和第二组一样，只有一个 block。存储和指针的类型一起改成 Vector<ComplexType_t>。
__global__ void complexVector(int *d_result)
{
    // Handle to thread block group
    cg::thread_block         cta = cg::this_thread_block();
    __shared__ unsigned char __align__(8) s_buffer[sizeof(Vector<ComplexType_t>)];
    __shared__ ComplexType_t __align__(8) s_data[1024];
    __shared__ Vector<ComplexType_t> *s_vector;

    // The first thread of the block initializes the shared Vector object.
    // The placement new operator enables the Vector object and the data array top
    // be placed in shared memory.
    if (threadIdx.x == 0) {
        // 线程 0 在 s_buffer 放置容器对象，传入 s_data 作为元素数组的存储，随后全块等待初始化完成。
        s_vector = new (s_buffer) Vector<ComplexType_t>(1024, s_data);
    }

    cg::sync(cta);

    if ((threadIdx.x & 1) == 0) {
        // 本例 gridDim.x = 1、blockIdx.x = 0、blockDim.x = 1024。以线程 6 为例，
        // a = 6 >> 1 = 3，b = 0，c = 6 / 1024.0f = 0.005859375，d = 0 / 1.0f = 0。
        // 这里显式转为 float 后再做除法，否则整数 6 / 1024 会得到 0。
        ComplexType_t data;
        data.a = threadIdx.x >> 1;
        data.b = blockIdx.x;
        data.c = threadIdx.x / (float)(blockDim.x);
        data.d = blockIdx.x / (float)(gridDim.x);

        s_vector->push(data);
    }

    // 等待所有写入完成，包括整个结构体的各个字段。即使后面只检查字段 a，也要遵守相同的阶段边界。
    cg::sync(cta);

    ComplexType_t v;

    if (s_vector->pop(v)) {
        // 弹出的是整个结构体，只有 v.a 被写入 d_result。检查通过也不能说明字段 b、c、d 都正确。
        d_result[threadIdx.x] = v.a;
    }
    else {
        d_result[threadIdx.x] = -1;
    }

    // Note: deleting objects placed in shared memory is not necessary (lifetime
    // of shared memory is that of the block)
}

////////////////////////////////////////////////////////////////////////////////
//
// Host code
//
////////////////////////////////////////////////////////////////////////////////

// 【三组共用的主机校验】N 是总输出槽数。弹栈的原子更新顺序与写回线程号没有固定对应关系，
// 所以 CPU 把结果排序后再检查。测试使用非负数作为有效数据，-1 专门表示一次失败的 pop。
bool checkResult(int *d_result, int N)
{
    std::vector<int> h_result;
    h_result.resize(N);

    // d_result 由主机通过 cudaMalloc 申请，内容是各线程写出的 int。这里拷回结果数组，不去复制设备堆对象。
    // h_result 是 CPU 上的 std::vector，和上面 GPU 上的示例类 Vector 是两个不同的类型。
    checkCudaErrors(cudaMemcpy(&h_result[0], d_result, N * sizeof(int), cudaMemcpyDeviceToHost));
    std::sort(h_result.begin(), h_result.end());

    // 预期第一组排序后是 16256 个 -1，再接 0～127。第二、三组分别是 512 个 -1，再接 0～511。
    // 下面的原始校验只验证已有序列的连续性，没有收到期望的成功次数。详见同目录交互图的“结果校验”。
    bool success = true;
    bool test    = false;

    int value = 0;

    for (int i = 0; i < N; ++i) {
        // 跳过开头的 -1。遇到第一个有效值后，test 保持 true，接下来的每一项都要和 value 比较。
        if (h_result[i] != -1) {
            test = true;
        }

        // && 短路时不会计算 value++。全为 -1 时一次比较也不会发生，success 仍为 true。
        // 例如 N = 8 且应有 4 个有效值，末尾只有 0、1、2 或多出一个 4，原检查也会通过。
        // 完整校验还要知道应有几项，从而逐个核对 -1 的数量和后面的完整序列。这里保留原样供对照。
        if (test && (value++) != h_result[i]) {
            success = false;
        }
    }

    return success;
}

// 【第一组主机流程】调用前已提交 vectorCreate。d_container 是对象指针所在槽的地址，
// d_result 是独立的输出数组。销毁对象后仍然可以拷回 d_result 校验。
bool testContainer(Container<int> **d_container, int blocks, int threads)
{
    int *d_result;
    cudaMalloc(&d_result, blocks * threads * sizeof(int));

    // 同一默认流中依次执行 create → fill → consume → delete。分开两个核函数提供跨 block 的阶段边界。
    // 块内的 __syncthreads() 只等待本块，无法用它保证其余 127 个 block 都已把元素写完。
    containerFill<<<blocks, threads>>>(d_container);
    containerConsume<<<blocks, threads>>>(d_container, d_result);
    containerDelete<<<1, 1>>>(d_container);
    // CPU 在这里等此前提交给设备的工作完成，也可在此处检查异步错误。核函数之间的顺序由同一条流保证。
    checkCudaErrors(cudaDeviceSynchronize());

    bool success = checkResult(d_result, blocks * threads);

    // 这里只释放 16384 个 int 的输出数组。保存对象地址的单独指针槽由 main 释放。
    cudaFree(d_result);

    return success;
}

// 【第二组主机流程】只给输出数组申请显存。容器、数据和指针用核函数内的静态共享内存。
// 一个 block、1024 个线程，核函数把结果按 threadIdx.x 写回。若扩展成多个块，还要为各块分配独立输出区间。
bool testPlacementNew(int threads)
{
    int *d_result;
    cudaMalloc(&d_result, threads * sizeof(int));

    placementNew<<<1, threads>>>(d_result);
    checkCudaErrors(cudaDeviceSynchronize());

    bool success = checkResult(d_result, threads);

    cudaFree(d_result);

    return success;
}

// 【第三组主机流程】尽管在 GPU 上压入的是结构体，写回的仍是 a 字段，所以 d_result 的元素类型仍为 int。
bool testComplexType(int threads)
{
    int *d_result;
    cudaMalloc(&d_result, threads * sizeof(int));

    complexVector<<<1, threads>>>(d_result);
    checkCudaErrors(cudaDeviceSynchronize());

    bool success = checkResult(d_result, threads);

    cudaFree(d_result);

    return success;
}

////////////////////////////////////////////////////////////////////////////////
//
// MAIN
//
////////////////////////////////////////////////////////////////////////////////

// 【阅读入口】第一组复习二级指针、设备堆和虚析构。第二组看 placement new 和块同步。第三组只换元素类型。
int main(int argc, char **argv)
{
    printf("%s Starting...\n\n", sSDKsample);

    // use command-line specified CUDA device, otherwise use device with highest
    // Gflops/s
    findCudaDevice(argc, (const char **)argv);

    // set the heap size for device size new/delete to 128 MB
    // 在用到设备堆的核函数启动之前，向运行时请求 128 × 2²⁰ 字节，即 128 MiB 的设备堆上限。
    // 设备端 new / new[] 从设备堆分配。这里设置的是整个上下文的限额，每个线程并没有单独得到 128 MiB。
    // cudaDeviceSetLimit 返回状态码，实际限额可用 cudaDeviceGetLimit 查询。主机 cudaMalloc 的分配另计。
    checkCudaErrors(cudaDeviceSetLimit(cudaLimitMallocHeapSize, 128 * (1 << 20)));

    // 区分三个层次。&d_container 是主机指针变量的地址，供 cudaMalloc 写入分配结果。
    // d_container 得到设备上一个槽的地址。在核函数中，*g_container 才是以后放在该槽中的对象指针。
    // 这里只要一个指针大小，64 位环境通常是 8 字节。按槽内类型写 sizeof(*d_container) 更直接。
    // 原例写 sizeof(Container<int> **)，在本例平台上两种指针的大小相同。
    Container<int> **d_container;
    checkCudaErrors(cudaMalloc(&d_container, sizeof(Container<int> **)));

    bool bTest       = false;
    int  test_passed = 0;

    printf(" > Container = Vector test ");
    // 只有一个线程执行 new Vector<int>(16384)，其数组容量为 16384，实际只压入 128 个编号。
    // 下一行参数 128、128 分别是 block 数和每个 block 的线程数，由 testContainer 继续提交使用对象的核函数。
    vectorCreate<<<1, 1>>>(d_container, 128 * 128);
    bTest = testContainer(d_container, 128, 128);
    printf(bTest ? "OK\n\n" : "NOT OK\n\n");
    test_passed += (bTest ? 1 : 0);

    // 配对回收。容器析构中 delete[] 释放数组，containerDelete 里的 delete 释放对象，
    // 此处 cudaFree 只释放最初由 cudaMalloc 分配的指针槽。对象和数组均不应交给主机 cudaFree。
    checkCudaErrors(cudaFree(d_container));

    printf(" > Container = Vector, using placement new on SMEM buffer test ");
    // 本组没有跨核函数传递对象。每个 block 在自己的 s_buffer 构造对象，退出前先把弹栈结果写入全局内存。
    bTest = testPlacementNew(1024);
    printf(bTest ? "OK\n\n" : "NOT OK\n\n");
    test_passed += (bTest ? 1 : 0);

    printf(" > Container = Vector, with user defined datatype test ");
    // 同样是 1024 个线程、512 次 push，换成自定义结构体后只校验 a 字段。
    bTest = testComplexType(1024);
    printf(bTest ? "OK\n\n" : "NOT OK\n\n");
    test_passed += (bTest ? 1 : 0);

    // 每组 checkResult 返回 true 就加 1，三组都通过时程序返回成功。结合原校验的边界情况理解这行输出。
    printf("Test Summary: %d/3 succesfully run\n", test_passed);

    exit(test_passed == 3 ? EXIT_SUCCESS : EXIT_FAILURE);
}
