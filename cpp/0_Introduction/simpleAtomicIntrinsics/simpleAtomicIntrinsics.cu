/* Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

/* A simple program demonstrating why atomic operations are needed, using the
 * atomic intrinsics atomicAdd, atomicMax, and atomicCAS.
 *
 * 1,000,000 threads write into an array of only 10 integers (each thread maps
 * to a slot with index % ARRAY_SIZE), so ~100,000 threads update every element
 * at the same time. A plain update like g[i] = g[i] + 1 is three separate
 * steps: read the value, modify it, write it back. When two threads interleave
 * (both read the same old value, both write back the same result), one update
 * silently overwrites the other and is lost. This is a race condition: the
 * result depends on thread timing, not program logic, and changes every run.
 *
 * Each operation is therefore run four ways: a non-atomic kernel that loses
 * most of its updates to these race conditions, and three atomic kernels that
 * do the read-modify-write as one indivisible operation and give the exact
 * result — first with the CUDA atomic intrinsics, then with
 * cuda::std::atomic_ref from CCCL (the std::atomic API in device code), and
 * finally with cuda::atomic_ref from CCCL (the CUDA-specific variant that
 * natively supports CUDA thread scopes).
 */

/*
 * 阅读这 12 个核函数时，先看函数名前半段，再看后缀。
 *   increment   每个线程加 1，观察并发更新会不会丢失。
 *   max         每个线程提交自己的编号，保留每个位置收到的最大值。
 *   cas         仍然是加 1，这次用比较并交换（Compare And Swap）实现，观察冲突时如何重试。
 *
 * 每组都按同样的顺序演示四种写法。无后缀的版本故意制造数据竞争，随后分别用
 * CUDA 内置函数（_atomic）、标准 C++ 风格接口（_atomic_std）和 CUDA 扩展接口（_atomic_cuda）。
 */

// includes, system
#include <stdio.h>

// Includes CUDA
/* 提供 CUDA 运行时接口，以及 atomicAdd、atomicMax、atomicCAS 等可以在核函数中调用的内置函数。 */
#include <cuda_runtime.h>

// Includes CCCL: std::atomic as usable in device code (cuda::std::atomic_ref)
/* cuda::std::atomic_ref 让已有的普通变量可以通过标准 C++ 风格的成员函数做原子操作。 */
#include <cuda/std/atomic>

// cuda::atomic_ref<T>: like cuda::std::atomic_ref but CUDA-specific, supports thread scopes
/* cuda::atomic_ref 还允许用模板参数指定线程作用范围，并提供 fetch_max、fetch_min 等扩展。 */
#include <cuda/atomic>

// and cuda::ceil_div for computing the launch grid size
#include <cuda/cmath>


// Launch configuration: many threads hammering a small array
/*
 * 每次启动 1000 个 block，每个 block 有 1000 个线程，全网格共 1,000,000 个线程。
 * 所有 block 共同更新显存里的 10 个 int。每个元素一共收到 100,000 次操作，
 * 这是整个网格累计的次数。GPU 会分批调度这些线程，实际执行顺序由硬件决定。
 */
#define NUM_THREADS 1000000
#define BLOCK_WIDTH 1000
#define ARRAY_SIZE  10

// Increment without atomics: threads race on shared elements and lose updates
/*
 * 第一组  每个线程给一个计数器加 1。__global__ 标记由 CPU 启动、在 GPU 上执行的核函数。
 * g 接收 main 中的设备指针 d_array。这里大家共享的是全局内存里的数组，跨 block 也可见。
 */
__global__ void increment(int *g)
{
    /* 一维网格的全局线程编号。例如 blockIdx.x = 2、threadIdx.x = 17，tid = 2017。 */
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    // ceil_div rounds up the grid, this may launch extra threads
    // Adding this guard to ignore extra threads
    /* 如果向上取整多启动了线程，必须让它们跳过计数，否则多出来的线程也会通过取余参与更新。 */
    if (tid < NUM_THREADS) {
        // each thread increments one element, wrapping at ARRAY_SIZE
        /*
         * % 取余把线程分到 10 个位置，tid 每增加 10 就会再次选中同一个元素。
         *   tid = 0, 10, 20, ... , 999990  → g[0]
         *   tid = 1, 11, 21, ... , 999991  → g[1]
         *   tid = 9, 19, 29, ... , 999999  → g[9]
         * 例如 tid = 17 和 2017 来自不同 block，却都要改 g[7]。
         */
        int i = tid % ARRAY_SIZE;

        /*
         * 普通加法可以拆成读取旧值、加 1、写回。假设 g[0] 起初为 5，可能出现这样的交错。
         *   线程 0     读到 5，算出 6                  写回 6
         *   线程 10                  读到 5，算出 6             写回 6
         * 两次加法只留下了一次更新。改成 g[i]++ 或 g[i] += 1 也有同样的问题。
         * 这是数据竞争，在 CUDA C++ 中属于未定义行为。即便某次输出碰巧正确，也不能依赖它。
         */
        g[i]  = g[i] + 1;
    }
}

// Increment with atomicAdd: read-modify-write is one indivisible operation
/*
 * atomicAdd 把一次读、改、写合成一次原子更新。在作用范围覆盖所有参与线程的前提下，
 * 对同一地址的这些更新效果等同于按某个顺序串行执行。谁先谁后不由 tid 决定。
 * 例如两个线程从 5 开始各加 1，排在前面的读到 5 并写入 6，另一个读到 6 并写入 7。
 * 线程的其他指令仍能并行，访问不同元素也无需共用这一顺序。原子操作不会让所有线程互相等待。
 */
__global__ void increment_atomic(int *g)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < NUM_THREADS) {
        int i = tid % ARRAY_SIZE;

        /*
         * 本例调用 int atomicAdd(int *address, int val)。&g[i] 取元素地址，1 是增量。
         * 返回值是这次加法之前的旧值。比如原值为 10，atomicAdd(&g[i], 5) 返回 10，写入 15。
         * 做直方图或统计次数时只关心最后的计数，所以这里直接忽略返回值。
         */
        atomicAdd(&g[i], 1);

        /*
         * 另一个常见用法是让多个线程向同一个输出数组追加数据。假设 counter 是指向同一个
         * 全局计数器的 int *，初值为 0，output 有足够空间，只有需要输出的线程执行下面两行。
         *
         *   int index = atomicAdd(counter, 1);
         *   output[index] = value;
         *
         * 假设这次更新计数器的顺序是线程 7、3、9、1。
         *   线程编号 tid       7    3    9    1
         *   返回旧值 index     0    1    2    3
         *   更新后的计数       1    2    3    4
         *
         * 同一个整数只做加 1，期间没有重置、溢出或其他修改，N 次调用就会返回 0 到 N-1 各一次。
         * 这样每个线程都分到唯一位置，但 output 中的数据未必按 tid 排列。
         * 本例 g[0] 到 g[9] 是十个独立计数器，第一次更新各自都能返回 0，不能混作全局下标。
         * 100 万个线程共用一个计数器可得到 0 到 999999，分十组则每组都从 0 到 99999。
         * 取到下标只说明位置已分配。output[index] 的写入发生在后面，读结果前仍需正确同步。
         */
    }
}

// Increment with cuda::std::atomic_ref: wraps the plain int in g[] and exposes
// the exact std::atomic API (fetch_add, load, store, ...) inside device code
__global__ void increment_atomic_std(int *g)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < NUM_THREADS) {
        int i = tid % ARRAY_SIZE;

        /*
         * cuda::std::atomic_ref<int> 是对现有 int 的原子引用。构造函数接收 int &，
         * 所以传入 g[i] 本身。前面的 atomicAdd 接收 int *，才需要写 &g[i]。
         * 每个线程都有自己的局部变量 ref，索引相同的 ref 仍然操作同一个显存元素。
         * 若用 cuda::std::atomic<int>，则对象本身就要按原子类型构造。
         */
        cuda::std::atomic_ref<int> ref(g[i]);

        /*
         * fetch_add(1) 在一次原子操作中完成加 1，也返回旧值。需要下标时可接收这个返回值。
         * 注意 ref.store(ref.load() + 1) 有两次独立的原子访问，中间仍可能被其他线程插入更新。
         * 所有并发访问该元素的线程都要遵守原子访问规则，不能让部分线程继续普通读写 g[i]。
         */
        ref.fetch_add(1);

        /*
         * 同一个 int 引用还有这些常用接口。
         *   ref.load()         读取当前值，后续其他线程仍能修改它。
         *   ref.store(10)      写入 10，返回类型为 void。
         *   ref.exchange(10)   无条件换成 10 并返回旧值，对应 CUDA 内置函数 atomicExch。
         *   ref.fetch_sub(1)   原子减 1 并返回旧值。
         *   ref.fetch_and(m)   按位与，常用来清除指定位。fetch_or 可置位，fetch_xor 可翻转位。
         *   compare_exchange_weak 和 compare_exchange_strong 按条件替换，后两组会用到前者。
         */
    }
}

// Increment with cuda::atomic_ref: like cuda::std::atomic_ref but CUDA-specific
// and natively supports CUDA thread scopes
__global__ void increment_atomic_cuda(int *g)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < NUM_THREADS) {
        int i = tid % ARRAY_SIZE;

        /*
         * cuda::atomic_ref 的第二个模板参数指定线程作用范围，即哪些线程之间需要保证原子性。
         *   cuda::thread_scope_block    同一 block 内的线程。
         *   cuda::thread_scope_device   同一 GPU 上的线程，可跨 block。
         *   cuda::thread_scope_system   系统内满足硬件和内存条件的参与者，可涉及 CPU 和其他 GPU。
         * 本例多个 block 访问同一 g[i]，block 范围不够，device 已足够。
         * 两个 atomic_ref 版本按源码的默认写法都是 system 范围。作用范围本身不改变内存位置。
         * 内置加法通过函数名区分范围，分别为 atomicAdd_block、atomicAdd 和 atomicAdd_system。
         */
        cuda::atomic_ref<int> ref(g[i]);

        /*
         * 内存顺序决定原子操作对其他内存访问的排序约束。两种 ref.fetch_add(1) 默认都是
         * memory_order_seq_cst。若只需要把次数统计正确，不通过计数器发布其他数据，
         * 就可显式选择 device 范围和 relaxed 顺序，与无后缀 atomicAdd 在这两点上对应。
         *
         *   cuda::atomic_ref<int, cuda::thread_scope_device> count(g[i]);
         *   count.fetch_add(1, cuda::std::memory_order_relaxed);
         */
        ref.fetch_add(1);

        /*
         * 常用内存顺序均在 cuda::std 命名空间中。
         *   memory_order_relaxed   保留当前操作的原子性，不额外约束其他地址的读写顺序。
         *   memory_order_release   生产者写好数据后，用 release 操作发布就绪标志。
         *   memory_order_acquire   消费者用 acquire 读到该次发布的标志后，再使用对应数据。
         *   memory_order_acq_rel   在一次读改写中同时使用 acquire 和 release 语义。
         *   memory_order_seq_cst   参与线程对所有使用这一顺序的原子操作还要看到一致的先后次序。
         * 本例只做计数。若要通过原子变量发布其他数据，还要选择能覆盖通信双方的作用范围。
         */
    }
}

// Max without atomics: another thread can write between the compare and the
// store, so a smaller value can overwrite a larger one
/* 第二组  仍按 tid % 10 分组，每组保留最大的线程编号。tid 既决定分组，也充当候选值。 */
__global__ void max(int *g)
{
    // each thread contributes its global index as the value
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < NUM_THREADS) {
        int i = tid % ARRAY_SIZE;

        /*
         * 假设 g[0] = 10。线程 20 和 30 都先读到 10，两个 if 判断都成立。
         * 若线程 30 先写入 30，线程 20 稍后才写入 20，较大的值就被覆盖了。
         * 比较和赋值之间有竞争窗口，不能仅靠 if 保证这个元素只增不减。
         */
        if (g[i] < tid)
            g[i] = tid;
    }
}

// Max with atomicMax: the compare and the store happen as one operation
__global__ void max_atomic(int *g)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < NUM_THREADS) {
        int i = tid % ARRAY_SIZE;

        /*
         * int atomicMax(int *address, int val) 原子地保留旧值和候选值中较大的一个，并返回旧值。
         * 假设旧值为 50，依次提交 30、80、60，观察每次返回值和操作后内存中的值。
         *   候选值 val     30    80    60
         *   返回旧值       50    50    80
         *   更新后         50    80    80
         * 前两次都返回了 50。即使操作等效串行，原子性本身也不保证返回值唯一。
         * 求最小值可用 atomicMin。初值也要合适，例如全是负数时，求最大值不能随手从 0 开始。
         */
        atomicMax(&g[i], tid);
    }
}

// Max with cuda::std::atomic_ref: std::atomic has no fetch_max, so max is
// built the standard C++ way — a compare_exchange loop that stops as soon as
// the stored value is already >= ours
__global__ void max_atomic_std(int *g)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < NUM_THREADS) {
        int i = tid % ARRAY_SIZE;

        cuda::std::atomic_ref<int> ref(g[i]);

        /* 原子读取一次，得到本线程的局部变量 expected。读取后，其他线程仍然可以更新 g[i]。 */
        int expected = ref.load();

        /*
         * && 从左向右短路求值。只有 expected < tid 时，才值得尝试把更大的 tid 写进去。
         *   ① expected >= tid   已有的值足够大，跳过右侧调用，直接结束。
         *   ② 比较交换成功      g[i] 已更新为 tid，函数返回 true，取反后为 false，结束循环。
         *   ③ 比较交换失败      函数把这次实际读到的值写回 expected，再从左侧重新判断。
         *
         * 例如线程 30 读到 10，准备写入 30。如果别的线程抢先写入 20，失败后会拿 20 再试。
         * 如果别的线程抢先写入 40，失败后 expected 就是 40，下一次比较 40 < 30 为假，直接退出。
         * 读写和重试条件都在 while 的括号里完成，所以循环体可以留空。
         */
        while (expected < tid && !ref.compare_exchange_weak(expected, tid)) {
        }
    }
}

// Max with cuda::atomic_ref: same compare_exchange loop as the _std variant
__global__ void max_atomic_cuda(int *g)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < NUM_THREADS) {
        int i = tid % ARRAY_SIZE;

        cuda::atomic_ref<int> ref(g[i]);

        /*
         * 这里保留和 _std 版相同的 CAS 循环，便于逐句比较两种引用。
         * 若只需求最大值，CUDA 13.2 的 cuda::atomic_ref<int> 还提供了 fetch_max 扩展。
         * 下面这一行就可以替代本函数中的 load 和整个 while 循环。
         *
         *   int old = ref.fetch_max(tid);
         *
         * 和 atomicMax 一样返回旧值。只比较数值结果时两者效果相同，默认范围和内存顺序有区别。
         */
        int expected = ref.load();
        while (expected < tid && !ref.compare_exchange_weak(expected, tid)) {
        }
    }
}

// Increment written as compare-and-swap, without atomics: the value can change
// between the compare and the swap, so increments are lost
/* 第三组  回到加 1 的任务。比较第一组的专用加法与这里的条件更新，结果目标相同，过程不同。 */
__global__ void cas(int *g)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < NUM_THREADS) {
        int i = tid % ARRAY_SIZE;

        /*
         * 这里把读取、比较、写入手动分成三步。即使两次读取都得到了 5，if 判断也通过了，
         * 仍可能有别的线程在赋值前把值改成 6。此时本线程再写入 6，就少记了这次加 1。
         * 如果 if 本身就失败了，这个版本也会直接放弃本次加法。
         */
        int expected = g[i];        // read
        if (g[i] == expected)       // compare
            g[i] = expected + 1;    // swap (not atomic with the compare!)
    }
}

// Increment with an atomicCAS retry loop: the classic pattern for building
// any atomic operation out of compare-and-swap. atomicCAS returns the value
// it found: if another thread interfered, the swap did not happen and we retry
__global__ void cas_atomic(int *g)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < NUM_THREADS) {
        int i = tid % ARRAY_SIZE;

        /*
         * old 先提供一个初始猜测。注意样例这行是普通读取，若与其他线程的原子修改并发，
         * 按 CUDA C++ 内存模型仍有数据竞争。写自己的版本时可用下面的初始化避免这次普通读。
         *
         *   int old = 0;
         *
         * 这里即使猜错也没关系，第一次 atomicCAS 会返回它实际读到的值，下一轮就有新依据。
         */
        int old = g[i];
        int assumed;

        /* do ... while 至少尝试一次。assumed 保存本轮猜测，old 将被 CAS 返回的旧值覆盖。 */
        do {
            assumed = old;

            /*
             * int atomicCAS(int *address, int compare, int val) 原子地完成比较和条件写入。
             *   &g[i]        目标地址。
             *   assumed      期望值。只有内存中的值与它相等，才允许写入。
             *   assumed + 1  希望写入的新值。若比较失败，内存保持不变。
             * 无论成功还是失败，返回值都是这次操作实际读到的旧值。返回值本身并非成功标志。
             */
            old     = atomicCAS(&g[i], assumed, assumed + 1);

            /*
             * 两个线程都想把 5 加到 6，假设线程 A 抢先。
             *   A 第一次   assumed = 5，CAS 返回 5，写入 6。old == assumed，成功退出。
             *   B 第一次   assumed = 5，CAS 返回 6，没有写入。old != assumed，需要重试。
             *   B 第二次   assumed = 6，CAS 返回 6，写入 7。old == assumed，成功退出。
             * 判断的是 CAS 返回的旧值和本轮猜测是否相等。无需再次读取可能已经变化的 g[i]。
             */
        } while (old != assumed);
    }
}

// Increment with cuda::std::atomic_ref compare_exchange: the std::atomic way
// to write a CAS retry loop. On failure, expected is updated with the value
// actually found, so the loop just retries with fresh data
__global__ void cas_atomic_std(int *g)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < NUM_THREADS) {
        int i = tid % ARRAY_SIZE;

        cuda::std::atomic_ref<int> ref(g[i]);

        /* 先通过原子引用读取初始值。每个线程有独立的 expected，代表自己上一次观察到的值。 */
        int expected = ref.load();

        /*
         * compare_exchange_weak(expected, desired) 的第一个参数按引用传递，第二个是新值。
         *   成功   返回 true，写入 desired。前面的 ! 将 true 变为 false，退出循环。
         *   失败   返回 false，同时用本次读到的值更新 expected，!false 让循环再试一次。
         *
         * 例如 expected = 5，但 g[i] 已经是 8。第一次试图写 6 会失败，expected 自动变成 8，
         * 下一轮重新计算 expected + 1，就会尝试把 8 更新为 9。每个线程必须成功加一次才能退出。
         * 与 atomicCAS 相比，C++ 接口直接返回成功与否，并通过 expected 带回失败时观察到的值。
         */
        while (!ref.compare_exchange_weak(expected, expected + 1)) {
        }

        /*
         * weak 允许值相等时偶发失败，适合本来就需要重试的循环。
         * strong 不会出现这种伪失败，适合只尝试一次并根据返回值决定后续动作。
         * 比较时实际值与期望值不符，strong 也会失败。换成 strong 仍需重试才能完成这次加法。
         */
    }
}

// CAS increment with cuda::atomic_ref: same retry loop as the _std variant
__global__ void cas_atomic_cuda(int *g)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < NUM_THREADS) {
        int i = tid % ARRAY_SIZE;

        cuda::atomic_ref<int> ref(g[i]);
        int expected = ref.load();

        /*
         * 这个循环与 _std 版本一样。CAS 的价值在于可以自行定义如何从旧值算出新值。
         * 例如要原子地完成 x = 2 × x + 1，假设结果在 int 范围内，可以这样替换下面的循环。
         *
         *   while (!ref.compare_exchange_weak(expected, 2 * expected + 1)) {
         *   }
         *
         * 每次失败都要根据新的 expected 重新计算目标值。若只做加法或求最大值，优先选
         * atomicAdd、atomicMax 或相应的 fetch_add、fetch_max，避免大量线程反复猜测和重试。
         */
        while (!ref.compare_exchange_weak(expected, expected + 1)) {
        }
    }
}

// Print every element of the array
/* 这是 CPU 函数，接收从显存拷回的 h_array。数组传参后只剩指针，所以另传 size 指明元素数量。 */
void print_array(int *array, int size)
{
    printf("{ ");
    for (int i = 0; i < size; i++)
        printf("%d ", array[i]);
    printf("}\n");
}

// Program main
int main(int argc, char **argv)
{
    printf("=== Atomic vs. non-atomic operations (intrinsics, cuda::std::atomic_ref, cuda::atomic_ref) ===\n\n");

    // Select device 0 as the active GPU
    /* 样例固定使用 0 号 GPU。这里的 devID 与前面每个核函数中的全局线程编号 tid 无关。 */
    int devID = 0;
    cudaSetDevice(devID);

    // Query compute capability (major.minor) and number of SMs on the device
    int major = 0, minor = 0, smCount = 0;

    /*
     * 三次查询分别把计算能力的主版本、次版本和流多处理器数量写回第一个参数。
     * 例如本机的 RTX 4070 Ti SUPER 返回 8、9、66，即计算能力 8.9，共 66 个 SM。
     * 下面的网格大小由任务数决定，启动 1000 个 block 不要求 GPU 同时拥有 1000 个 SM。
     */
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, devID);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, devID);
    cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, devID);

    // Print device info
    printf("GPU Device %d: with compute capability %d.%d and Number of SMs %d\n\n", devID, major, minor, smCount);

    // enough blocks to cover all threads, rounding up if not evenly divisible
    /*
     * cuda::ceil_div 做整数除法并向上取整。这里 1,000,000 / 1000 正好得到 1000 个 block。
     * 若改为 1,000,001 个线程，则需要 1001 个 block，最后 999 个线程由 tid 检查挡住。
     */
    int numBlocks = cuda::ceil_div(NUM_THREADS, BLOCK_WIDTH);
    printf("%d total threads in %d blocks writing into %d array elements\n\n",
           NUM_THREADS, numBlocks, ARRAY_SIZE);

    // declare and allocate host memory
    /* h_array 在 CPU 端保存结果。ARRAY_SIZE 是元素个数，ARRAY_BYTES 是总字节数，10 × 4 = 40。 */
    int       h_array[ARRAY_SIZE];
    const int ARRAY_BYTES = ARRAY_SIZE * sizeof(int);

    // declare and allocate GPU memory (zeroed with cudaMemset before each run)
    int *d_array;

    /*
     * &d_array 的类型是 int **，示例转为 void **，让 cudaMalloc 把显存首地址写回 d_array。
     * 这 40 字节是所有 block 可见的全局内存。12 个核函数复用这块空间，每次测试前先清零。
     */
    cudaMalloc((void **)&d_array, ARRAY_BYTES);

    // CUDA events record timestamps on the GPU stream to measure device time
    /* start 和 stop 是两个可重复记录的事件。创建只得到句柄，流执行到记录点时才产生时间戳。 */
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float elapsed_ms;

    // ----- add: every thread adds 1, each element should reach 100000 -----
    /* 每个元素分到 100000 个线程，正确结果是十个计数器各为 100000，总和等于线程数 1000000。 */
    printf("[add] expected: every element = %d\n", NUM_THREADS / ARRAY_SIZE);

    /* cudaMemset 按字节填充。把 40 个字节都填为 0，就将 10 个 int 全部清零。 */
    cudaMemset((void *)d_array, 0, ARRAY_BYTES);

    /* 省略 stream 参数即使用默认流，执行顺序是清零、记录 start、运行核函数、记录 stop。 */
    cudaEventRecord(start);
    increment<<<numBlocks, BLOCK_WIDTH>>>(d_array);
    cudaEventRecord(stop);

    /* CPU 等到 stop 已被记录再计算毫秒差。计时区间只包住这次核函数，清零和拷回均在区间外。 */
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsed_ms, start, stop);

    /* 从 GPU 拷回十个结果。等待核函数完成可以保证结果已就绪，但无法补回执行时丢失的更新。 */
    cudaMemcpy(h_array, d_array, ARRAY_BYTES, cudaMemcpyDeviceToHost);

    /*
     * %-36s 让名字靠左对齐，字段宽度至少 36 个字符。%g 以紧凑格式打印浮点耗时。
     * 在 RTX 4070 Ti SUPER 上用 100 万线程实测的一次输出中，普通加法的十个结果都是 16，
     * 后面三种原子加法则都是 100000。16 只是那次运行的观察值，无法由线程数推算出来。
     */
    printf("%-36s (%g ms): ", "non-atomic", elapsed_ms);
    print_array(h_array, ARRAY_SIZE);

    cudaMemset((void *)d_array, 0, ARRAY_BYTES);

    cudaEventRecord(start);
    /* 这次同一位置上的每次加 1 都会生效。计数和直方图通常可直接使用 atomicAdd。 */
    increment_atomic<<<numBlocks, BLOCK_WIDTH>>>(d_array);
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsed_ms, start, stop);
    cudaMemcpy(h_array, d_array, ARRAY_BYTES, cudaMemcpyDeviceToHost);

    printf("%-36s (%g ms): ", "atomicAdd()", elapsed_ms);
    print_array(h_array, ARRAY_SIZE);

    cudaMemset((void *)d_array, 0, ARRAY_BYTES);

    cudaEventRecord(start);
    /* 改用标准 C++ 风格的 fetch_add，底层数组仍由原来的 10 个普通 int 组成。 */
    increment_atomic_std<<<numBlocks, BLOCK_WIDTH>>>(d_array);
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsed_ms, start, stop);
    cudaMemcpy(h_array, d_array, ARRAY_BYTES, cudaMemcpyDeviceToHost);

    printf("%-36s (%g ms): ", "cuda::std::atomic_ref::fetch_add()", elapsed_ms);
    print_array(h_array, ARRAY_SIZE);

    cudaMemset((void *)d_array, 0, ARRAY_BYTES);

    cudaEventRecord(start);
    /* CUDA 扩展版本没有显式指定范围和顺序，与 _std 版本一样使用 system 范围和 seq_cst 顺序。 */
    increment_atomic_cuda<<<numBlocks, BLOCK_WIDTH>>>(d_array);
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsed_ms, start, stop);
    cudaMemcpy(h_array, d_array, ARRAY_BYTES, cudaMemcpyDeviceToHost);

    printf("%-36s (%g ms): ", "cuda::atomic_ref::fetch_add()", elapsed_ms);
    print_array(h_array, ARRAY_SIZE);

    // ----- max: every thread offers its index, element i should reach
    // the largest index that maps to it: NUM_THREADS - ARRAY_SIZE + i -----
    /*
     * 最后一组十个连续编号是 999990 到 999999，分别落到 g[0] 到 g[9]。
     * 所以 g[i] 的最大值应当是 999990 + i。这个公式用到了本例总线程数能被数组长度整除。
     */
    printf("\n[max] expected: element i = %d + i\n", NUM_THREADS - ARRAY_SIZE);

    cudaMemset((void *)d_array, 0, ARRAY_BYTES);

    cudaEventRecord(start);
    /* 普通 if 的结果可能看起来很接近正确值。例如一次实测 g[0] 为 998230，仍小于应得的 999990。 */
    max<<<numBlocks, BLOCK_WIDTH>>>(d_array);
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsed_ms, start, stop);
    cudaMemcpy(h_array, d_array, ARRAY_BYTES, cudaMemcpyDeviceToHost);

    printf("%-46s (%g ms): ", "non-atomic", elapsed_ms);
    print_array(h_array, ARRAY_SIZE);

    cudaMemset((void *)d_array, 0, ARRAY_BYTES);

    cudaEventRecord(start);
    /* 每个有效线程直接提交一次 atomicMax，由原子操作决定是否需要替换旧值。 */
    max_atomic<<<numBlocks, BLOCK_WIDTH>>>(d_array);
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsed_ms, start, stop);
    cudaMemcpy(h_array, d_array, ARRAY_BYTES, cudaMemcpyDeviceToHost);

    printf("%-46s (%g ms): ", "atomicMax()", elapsed_ms);
    print_array(h_array, ARRAY_SIZE);

    cudaMemset((void *)d_array, 0, ARRAY_BYTES);

    cudaEventRecord(start);
    /* _std 版本先 load，只有候选 tid 更大时才尝试 CAS，失败后可放弃已不够大的候选值。 */
    max_atomic_std<<<numBlocks, BLOCK_WIDTH>>>(d_array);
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsed_ms, start, stop);
    cudaMemcpy(h_array, d_array, ARRAY_BYTES, cudaMemcpyDeviceToHost);

    printf("%-46s (%g ms): ", "cuda::std::atomic_ref::compare_exchange_weak()", elapsed_ms);
    print_array(h_array, ARRAY_SIZE);

    cudaMemset((void *)d_array, 0, ARRAY_BYTES);

    cudaEventRecord(start);
    /* _cuda 版本也走 CAS 循环。这里测得的是循环耗时，不能当成直接调用 fetch_max 的耗时。 */
    max_atomic_cuda<<<numBlocks, BLOCK_WIDTH>>>(d_array);
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsed_ms, start, stop);
    cudaMemcpy(h_array, d_array, ARRAY_BYTES, cudaMemcpyDeviceToHost);

    printf("%-46s (%g ms): ", "cuda::atomic_ref::compare_exchange_weak()", elapsed_ms);
    print_array(h_array, ARRAY_SIZE);

    // ----- CAS: increment built from compare-and-swap, same expected
    // result as add -----
    /* 第三组和第一组的目标完全相同。直接对照这两组的结果和耗时，就能观察 CAS 重试的代价。 */
    printf("\n[CAS] expected: every element = %d\n", NUM_THREADS / ARRAY_SIZE);

    cudaMemset((void *)d_array, 0, ARRAY_BYTES);

    cudaEventRecord(start);
    /* 单独的比较和赋值仍有竞争。函数名虽然叫 cas，这个版本并没有调用任何原子接口。 */
    cas<<<numBlocks, BLOCK_WIDTH>>>(d_array);
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsed_ms, start, stop);
    cudaMemcpy(h_array, d_array, ARRAY_BYTES, cudaMemcpyDeviceToHost);

    printf("%-46s (%g ms): ", "non-atomic", elapsed_ms);
    print_array(h_array, ARRAY_SIZE);

    cudaMemset((void *)d_array, 0, ARRAY_BYTES);

    cudaEventRecord(start);
    /* 内置 atomicCAS 返回旧值，重试循环把它与本轮的 assumed 比较，判断是否成功。 */
    cas_atomic<<<numBlocks, BLOCK_WIDTH>>>(d_array);
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsed_ms, start, stop);
    cudaMemcpy(h_array, d_array, ARRAY_BYTES, cudaMemcpyDeviceToHost);

    printf("%-46s (%g ms): ", "atomicCAS()", elapsed_ms);
    print_array(h_array, ARRAY_SIZE);

    cudaMemset((void *)d_array, 0, ARRAY_BYTES);

    cudaEventRecord(start);
    /* compare_exchange_weak 直接返回 bool，失败时把本轮读到的值带回 expected。 */
    cas_atomic_std<<<numBlocks, BLOCK_WIDTH>>>(d_array);
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsed_ms, start, stop);
    cudaMemcpy(h_array, d_array, ARRAY_BYTES, cudaMemcpyDeviceToHost);

    printf("%-46s (%g ms): ", "cuda::std::atomic_ref::compare_exchange_weak()", elapsed_ms);
    print_array(h_array, ARRAY_SIZE);

    cudaMemset((void *)d_array, 0, ARRAY_BYTES);

    cudaEventRecord(start);
    /* 同样要求每个线程成功加 1。若多个线程都猜 5，只有一个能把 5 变成 6，其余线程要重试。 */
    cas_atomic_cuda<<<numBlocks, BLOCK_WIDTH>>>(d_array);
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsed_ms, start, stop);
    cudaMemcpy(h_array, d_array, ARRAY_BYTES, cudaMemcpyDeviceToHost);

    printf("%-46s (%g ms): ", "cuda::atomic_ref::compare_exchange_weak()", elapsed_ms);
    print_array(h_array, ARRAY_SIZE);

    /*
     * 如何看耗时  下面是一次缩小规模的对照实验，方便把正确性和开销分开看。
     * RTX 4070 Ti SUPER，CUDA 13.2，临时把 NUM_THREADS 改为 10000，仍然只更新 10 个元素。
     * 每个元素应加到 1000。共运行 11 次，下表记录各组核函数耗时的中位数，单位为毫秒。
     *
     *   实现方式                  直接加 1          CAS 循环加 1
     *   CUDA 内置函数               0.026               0.645
     *   cuda::std::atomic_ref       0.019               6.198
     *   cuda::atomic_ref            0.018               6.658
     *
     * 实验中普通加法的 g[0] 只得到 1，三种原子加法均得到 1000。竞争越集中，CAS 越容易重试。
     * 线程规模、数据分布、内存顺序和硬件都会影响耗时，上表不能直接推算百万线程的运行时间。
     * 样例下面的英文提示是固定输出。程序只打印结果，没有自动逐项比较，也没有自动统计中位数。
     */
    printf("\nThe non-atomic kernels lose updates when threads race on the same\n");
    printf("element; the atomic kernels match the expected values exactly.\n");

    // free GPU memory allocation and timing events, then exit
    /* 用 cudaEventDestroy 销毁事件，用 cudaFree 释放显存。CPU 端局部数组 h_array 无需手动释放。 */
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_array);
    return 0;
}
