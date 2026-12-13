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

/*
 * This sample implements a simple task consumer using threads and streams
 * with all data in Unified Memory, and tasks consumed by both host and device
 */

/*
 * 本例把 40 个独立的矩阵乘向量任务分给 4 个 CPU 工作线程。
 * 每个线程拿到任务后，小矩阵自己算，大矩阵交给 GPU 上的 cuBLAS 算。
 * 每个任务有独立的输入和输出，因此 CPU 和 GPU 可以同时处理不同任务。
 */

// system includes
#include <algorithm>
#include <cstdio>
#include <ctime>
#include <vector>

/*
 * 编译时二选一。定义 USE_PTHREADS 就由程序创建和管理 POSIX 线程，否则使用 OpenMP。
 * 在 Linux 上用 nvcc 配合 GCC 编译时，-Xcompiler=-fopenmp 让主机编译器处理 omp 指令。
 * 下文的 execute 和 main 都用同一个宏选择对应的实现。
 */
#ifdef USE_PTHREADS
#include <pthread.h>
#else
#include <omp.h>
#endif
#include <stdlib.h>

// cuBLAS
/* cuBLAS 提供 GPU 线性代数运算。这里直接调用双精度矩阵乘向量接口，无需自己写核函数。 */
#include <cublas_v2.h>

// utilities
/* checkCudaErrors 检查 CUDA 或 cuBLAS 的返回状态，失败时报告调用位置。它本身不等待 GPU。 */
#include <helper_cuda.h>

#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
// SRAND48 and DRAND48 don't exist on windows, but these are the equivalent
// functions
/* Windows 上用标准库模拟这两个函数。double(rand()) 先把整数转成 double，除法才保留小数。 */
void   srand48(long seed) { srand((unsigned int)seed); }
double drand48() { return double(rand()) / RAND_MAX; }
#endif

const char *sSDKname = "UnifiedMemoryStreams";

// simple task
/*
 * T 是元素类型的占位符。main 使用 Task<double>，因此这里的 T * 都是 double *。
 * size 是方阵的边长，id 是任务编号。例如 size = 64 时，矩阵有 4096 个元素，
 * 输入向量和输出向量各有 64 个元素。Task 用三个指针记录这些数组的首地址。
 */
template <typename T> struct Task
{
    unsigned int size, id;

    /* data 对应矩阵 A，result 对应输出向量 y，vector 对应输入向量 x。 */
    T           *data;
    T           *result;
    T           *vector;

    /*
     * 默认构造函数。冒号后是成员初始化列表，先把大小和编号设为 0，三个指针设为空。
     * main 创建 TaskList(N) 时调用这个版本，稍后再用 allocate 给每个任务分配不同大小的数组。
     */
    Task()
        : size(0)
        , id(0)
        , data(NULL)
        , result(NULL)
        , vector(NULL) {};

    /* 另一个构造函数允许直接写 Task<double> t(64)，创建时就分配空间，但不会填充输入数据。 */
    Task(unsigned int s)
        : size(s)
        , id(0)
        , data(NULL)
        , result(NULL)
    {
        // allocate unified memory -- the operation performed in this example will
        // be a DGEMV
        /*
         * cudaMallocManaged 申请 CPU 和 GPU 都能访问的托管内存。两边共用同一组指针。
         * &data 是指针变量的地址，类型为 T **，CUDA 通过它写回分配结果。
         * 第二个参数按字节计数，sizeof(T) 是单个元素的字节数。
         * 第三个参数默认 cudaMemAttachGlobal，允许各流使用。后面会按任务调整关联方式。
         */
        checkCudaErrors(cudaMallocManaged(&data, sizeof(T) * size * size));

        /* 两个向量只需各自分配 size 个元素。每次调用得到一块独立的内存。 */
        checkCudaErrors(cudaMallocManaged(&result, sizeof(T) * size));
        checkCudaErrors(cudaMallocManaged(&vector, sizeof(T) * size));

        /* 在这里等待当前设备此前提交的工作完成。这是样例的同步选择，并非每次分配都要同步。 */
        checkCudaErrors(cudaDeviceSynchronize());
    }

    /* 析构函数在 Task 对象销毁时运行。成员指针指向的三块内存由这个对象负责释放。 */
    ~Task()
    {
        // ensure all memory is deallocated
        /* 先确保 GPU 已经用完这些数组。cudaMallocManaged 分配的内存用 cudaFree 释放。 */
        checkCudaErrors(cudaDeviceSynchronize());
        checkCudaErrors(cudaFree(data));
        checkCudaErrors(cudaFree(result));
        checkCudaErrors(cudaFree(vector));
    }

    /* main 实际走这条路径。两个形参都按值传入，const 表示函数内不修改这两个形参。 */
    void allocate(const unsigned int s, const unsigned int unique_id)
    {
        // allocate unified memory outside of constructor
        id   = unique_id;
        size = s;

        /*
         * 这里的统一内存和 simpleZeroCopy 都能省去显式 cudaMemcpy，但数据的位置有区别。
         *   映射主机内存   数据留在主机内存，独立显卡通过 PCIe 直接读写。
         *   统一内存       CUDA 管理数据的位置，必要时可在主机内存和显存之间迁移。
         * 申请内存时还没有写入矩阵数据。下面 CPU 填好 data 后，GPU 可直接使用同一个 data。
         * 数据驻留显存期间，GPU 反复访问能利用显存带宽。两端频繁轮流访问则可能增加迁移开销。
         */
        checkCudaErrors(cudaMallocManaged(&data, sizeof(T) * size * size));

        /* 例如 size = 64 且 T 为 double，矩阵占 64 × 64 × 8 = 32768 字节，每个向量占 512 字节。 */
        checkCudaErrors(cudaMallocManaged(&result, sizeof(T) * size));
        checkCudaErrors(cudaMallocManaged(&vector, sizeof(T) * size));

        /* CPU 即将写入托管内存，样例先等待设备空闲。分配统一内存后，仍要安排好两端的访问顺序。 */
        checkCudaErrors(cudaDeviceSynchronize());

        // populate data with random elements
        /* 矩阵按一段连续的一维数组存储。Linux 下 drand48() 每次返回 [0, 1) 内的伪随机数。 */
        for (unsigned int i = 0; i < size * size; i++) {
            data[i] = drand48();
        }

        /* 0. 是 double 类型的零。先清空输出 y，再填入输入 x，两者都只有 size 个元素。 */
        for (unsigned int i = 0; i < size; i++) {
            result[i] = 0.;
            vector[i] = drand48();
        }
    }
};

#ifdef USE_PTHREADS
/*
 * pthread_create 只能给入口函数传一个 void * 参数，因此先把线程要用的信息放在结构体中。
 * tid 是线程编号，TaskListPtr 指向分给它的第一个任务，taskSize 表示要连续处理几个任务。
 * streams 和 handles 指向所有线程共用的数组，各线程通过自己的编号选择其中的元素。
 */
struct threadData_t
{
    int             tid;
    Task<double>   *TaskListPtr;
    cudaStream_t   *streams;
    cublasHandle_t *handles;
    int             taskSize;
};

/* typedef 给已有类型取别名，此后 threadData 和 struct threadData_t 表示同一类型。 */
typedef struct threadData_t threadData;
#endif

// simple host dgemv: assume data is in row-major format and square
/*
 * GEMV 表示矩阵乘向量，一般形式为 y = α × A × x + β × y。
 * 这里的 CPU 版本只实现了本例用到的方阵和 α = 1 的情况，函数体没有使用 m 和 alpha。
 * 调用时 m = n = t.size，beta = 0，所以最终只需计算 y = A × x。
 */
template <typename T> void gemv(int m, int n, T alpha, T *A, T *x, T beta, T *result)
{
    // rows
    /* 外层每次选取矩阵的一行，算出输出向量的一个元素 result[i]。 */
    for (int i = 0; i < n; i++) {
        /* 先保留原结果的 beta 倍。本例初始值为 0，beta 也为 0，从零开始累加。 */
        result[i] *= beta;

        /*
         * 行优先存储时，跳过前 i 行共 i × n 个元素，再向右偏移 j 个元素就得到 A[i][j]。
         * 内层把第 i 行和 x 做点积。例如这一行是 [4, 5, 6]，x 是 [1, 2, 3]，
         * 那么 result[i] 最终为 4 × 1 + 5 × 2 + 6 × 3 = 32。
         */
        for (int j = 0; j < n; j++) {
            result[i] += A[i * n + j] * x[j];
        }
    }
}

// execute a single task on either host or device depending on size
#ifdef USE_PTHREADS
/*
 * pthread 版本的 execute 是线程入口。参数和返回值都用 void *，符合 pthread_create 的要求。
 * 每个线程只进入这里一次，随后在下面的 for 循环里处理分给自己的一整批任务。
 */
void *execute(void *inpArgs)
{
    /*
     * 把通用指针转回传入时的结构体指针。dataPtr->tid 等价于 (*dataPtr).tid。
     * 下面只复制两个数组的首地址和线程编号，没有重新创建流或 cuBLAS 句柄。
     */
    threadData     *dataPtr = (threadData *)inpArgs;
    cudaStream_t   *stream  = dataPtr->streams;
    cublasHandle_t *handle  = dataPtr->handles;
    int             tid     = dataPtr->tid;

    for (int i = 0; i < dataPtr->taskSize; i++) {
        /*
         * i 是线程负责的这一段里的局部下标。比如线程 2 从第 20 号任务开始，i = 3 取到任务 23。
         * 声明中的 & 表示引用，t 就是原任务的别名，避免复制带有内存指针和析构函数的 Task。
         */
        Task<double> &t = dataPtr->TaskListPtr[i];

        /* 100 是样例选的边长阈值。小矩阵的计算量少，交给 GPU 的调度和数据迁移开销可能更高。 */
        if (t.size < 100) {
            // perform on host
            printf("Task [%d], thread [%d] executing on host (%d)\n", t.id, tid, t.size);

            // attach managed memory to a (dummy) stream to allow host access while
            // the device is running
            /*
             * 为 CPU 计算做准备。三块内存分别由 cudaMallocManaged 分配，需逐块设置访问方式。
             *   stream[0]          用来排入关联操作的辅助流，由 main 显式创建。
             *   t.data             这次关联的内存首地址，后两次依次换成输入向量和输出向量。
             *   0                  表示整块托管内存，覆盖本次分配的全部元素。
             *   cudaMemAttachHost  约定由 CPU 使用这些内存，GPU 可以同时计算其他任务。
             * 这个调用排入的是访问关联操作，不能据此判断数据已被拷贝或迁移到哪个位置。
             */
            checkCudaErrors(cudaStreamAttachMemAsync(stream[0], t.data, 0, cudaMemAttachHost));
            checkCudaErrors(cudaStreamAttachMemAsync(stream[0], t.vector, 0, cudaMemAttachHost));
            checkCudaErrors(cudaStreamAttachMemAsync(stream[0], t.result, 0, cudaMemAttachHost));

            // necessary to ensure Async cudaStreamAttachMemAsync calls have finished
            /* 上面是异步提交。只等辅助流上此前排入的操作完成，其他流仍可以执行 GPU 计算。 */
            checkCudaErrors(cudaStreamSynchronize(stream[0]));

            // call the host operation
            /* 关联生效后，当前 CPU 线程在这里直接做矩阵乘向量，算完才进入下一轮循环。 */
            gemv(t.size, t.size, 1.0, t.data, t.vector, 0.0, t.result);
        }
        else {
            // perform on device
            printf("Task [%d], thread [%d] executing on device (%d)\n", t.id, tid, t.size);

            /* cuBLAS 默认从主机地址读取标量。这里定义两个 double，后面用 &one 和 &zero 传地址。 */
            double one  = 1.0;
            double zero = 0.0;

            // attach managed memory to my stream
            /*
             * handle 保存 cuBLAS 的执行设置。cublasSetStream 指定通过该句柄提交的计算在哪条流执行。
             * 0 号位置留给辅助流，所以 tid = 2 的工作线程选择 handle[3] 和 stream[3]。
             */
            checkCudaErrors(cublasSetStream(handle[tid + 1], stream[tid + 1]));

            /*
             * cudaMemAttachSingle 表示本例约定 GPU 只能通过这一条流访问当前任务的数据。
             * 关联约束的是访问范围。程序需要遵守约定，CUDA 不会替其他流自动加锁。
             */
            checkCudaErrors(cudaStreamAttachMemAsync(stream[tid + 1], t.data, 0, cudaMemAttachSingle));
            checkCudaErrors(cudaStreamAttachMemAsync(stream[tid + 1], t.vector, 0, cudaMemAttachSingle));
            checkCudaErrors(cudaStreamAttachMemAsync(stream[tid + 1], t.result, 0, cudaMemAttachSingle));

            // call the device operation
            /*
             * D 表示 double，gemv 表示矩阵乘向量。按参数顺序读这次调用。
             *   handle[tid + 1]      使用刚才选好流的 cuBLAS 句柄。
             *   CUBLAS_OP_N          对 cuBLAS 按列优先解释的矩阵不做转置。
             *   t.size, t.size       矩阵的行数和列数。
             *   &one, t.data, t.size 系数 α 的地址、矩阵首地址、相邻两列起点相隔的元素数。
             *   t.vector, 1          输入向量首地址，步长为 1，即连续读取。
             *   &zero, t.result, 1   系数 β 的地址、输出向量首地址、写入步长。
             * 同一条流按提交顺序先完成三次关联再执行计算，CPU 无需在两者之间等待。
             */
            checkCudaErrors(cublasDgemv(
                handle[tid + 1], CUBLAS_OP_N, t.size, t.size, &one, t.data, t.size, t.vector, 1, &zero, t.result, 1));
        }
    }

    /*
     * 结束当前 CPU 工作线程，返回空指针给等待它的线程。此前提交的 GPU 工作仍可能在运行，
     * main 会在 pthread_join 之后再用 cudaDeviceSynchronize 等待设备。
     */
    pthread_exit(NULL);
}
#else
/*
 * OpenMP 版本每次只处理一个任务，外层的并行 for 负责继续分配任务。
 * Task<T> &t 直接引用 TaskList[i]。tid 是当前 CPU 线程在组内的编号，与任务编号 t.id 无关。
 * 例如线程 2 可以先处理任务 7，随后再拿到任务 15，两次调用都使用同一个 tid。
 */
template <typename T> void execute(Task<T> &t, cublasHandle_t *handle, cudaStream_t *stream, int tid)
{
    /* t.size 是方阵的边长。例如 99 × 99 由 CPU 算，100 × 100 就走下面的 GPU 分支。 */
    if (t.size < 100) {
        // perform on host
        printf("Task [%d], thread [%d] executing on host (%d)\n", t.id, tid, t.size);

        // attach managed memory to a (dummy) stream to allow host access while the
        // device is running
        /*
         * 本机 RTX 4070 Ti SUPER 在 WSL 下的 concurrentManagedAccess 为 0。
         * 对默认全局关联的托管内存，GPU 正忙时 CPU 端的访问会受到限制。
         * 程序通过辅助流 stream[0] 排入 cudaMemAttachHost，承诺 GPU 不使用这个小任务的内存。
         * 第三个参数 0 表示整块分配。矩阵、输入、输出各自独立，所以要关联三次。
         */
        checkCudaErrors(cudaStreamAttachMemAsync(stream[0], t.data, 0, cudaMemAttachHost));
        checkCudaErrors(cudaStreamAttachMemAsync(stream[0], t.vector, 0, cudaMemAttachHost));
        checkCudaErrors(cudaStreamAttachMemAsync(stream[0], t.result, 0, cudaMemAttachHost));

        // necessary to ensure Async cudaStreamAttachMemAsync calls have finished
        /* CPU 直接执行下面的 gemv，不会自动排在 CUDA 流中。必须先等三次异步关联生效。 */
        checkCudaErrors(cudaStreamSynchronize(stream[0]));

        // call the host operation
        /* 这里只等了辅助流，所以 CPU 算自己的矩阵时，其他 GPU 流可以继续处理大矩阵。 */
        gemv(t.size, t.size, 1.0, t.data, t.vector, 0.0, t.result);
    }
    else {
        // perform on device
        printf("Task [%d], thread [%d] executing on device (%d)\n", t.id, tid, t.size);

        /* 取这两个 double 变量的地址作为 α 和 β。α = 1，β = 0，计算时无需累加旧结果。 */
        double one  = 1.0;
        double zero = 0.0;

        // attach managed memory to my stream
        /* 每个 CPU 工作线程有自己的 cuBLAS 句柄。下标加 1 是为了跳过预留给 CPU 分支的辅助流。 */
        checkCudaErrors(cublasSetStream(handle[tid + 1], stream[tid + 1]));

        /*
         * 用 cudaMemAttachSingle 把三块托管内存分别关联到指定流。GPU 只通过这条流访问它们。
         * 后面的 cuBLAS 也向同一条流提交任务，流内已有顺序保证，无需像 CPU 分支那样先同步。
         */
        checkCudaErrors(cudaStreamAttachMemAsync(stream[tid + 1], t.data, 0, cudaMemAttachSingle));
        checkCudaErrors(cudaStreamAttachMemAsync(stream[tid + 1], t.vector, 0, cudaMemAttachSingle));
        checkCudaErrors(cudaStreamAttachMemAsync(stream[tid + 1], t.result, 0, cudaMemAttachSingle));

        // call the device operation
        /*
         * cublasDgemv 在 GPU 上计算双精度的 y = α × A × x + β × y。
         *   t.data 是 A，前两个 t.size 是行数和列数，紧跟 t.data 的 t.size 是列间跨度。
         *   t.vector 是 x，t.result 是 y，两个 1 都表示相邻向量元素在内存中相隔一个 double。
         *
         * 注意矩阵布局。CPU 的 gemv 按行读取，cuBLAS 的 CUBLAS_OP_N 按列优先解释原数组。
         * 例如同一段 [1, 2, 3, 4]，CPU 看到的第一行是 [1, 2]，cuBLAS 看到的是 [1, 3]。
         * 取 x = [1, 2] 时，CPU 算得 [5, 11]，这里的 cublasDgemv 算得 [7, 10]。
         * 对同一份行优先方阵做两端对照时，GPU 端可用 CUBLAS_OP_T 抵消这个转置。
         * 本例每个任务只走其中一条路径，最后也没有比较两种结果。
         */
        checkCudaErrors(cublasDgemv(
            handle[tid + 1], CUBLAS_OP_N, t.size, t.size, &one, t.data, t.size, t.vector, 1, &zero, t.result, 1));
    }
}
#endif

// populate a list of tasks with random sizes
/* 外层 std::vector 是 CPU 上的任务容器，引用传参让下面的初始化直接作用于 main 中的对象。 */
template <typename T> void initialise_tasks(std::vector<Task<T>> &TaskList)
{
    /* TaskList.size() 是任务个数，TaskList[i].size 才是第 i 个任务的矩阵边长。 */
    for (unsigned int i = 0; i < TaskList.size(); i++) {
        // generate random size
        int size;

        /*
         * Linux 下 drand48() 乘 1000.0 再转为 int，截去小数后落在 0 到 999。
         * std::max 把小于 64 的值都提高到 64，所以 64 出现的概率更高。
         * 例如 0.032 生成边长 64，0.125 生成边长 125，分别交给 CPU 和 GPU。
         */
        size = std::max((int)(drand48() * 1000.0), 64);

        /* 给第 i 个任务分配矩阵和两个向量，同时将 i 记录为任务编号。 */
        TaskList[i].allocate(size, i);
    }
}

int main(int argc, char **argv)
{
    // set device
    cudaDeviceProp device_prop;

    /*
     * findCudaDevice 来自 Common/helper_cuda.h。指定 --device=0 时选 0 号卡，
     * 省略参数时按估算的计算吞吐量选卡。返回的 dev_id 是设备编号，和 CPU 线程编号 tid 无关。
     */
    int            dev_id = findCudaDevice(argc, (const char **)argv);

    /* &device_prop 让 CUDA 把设备属性写入结构体，再通过下方的 .managedMemory 读取成员。 */
    checkCudaErrors(cudaGetDeviceProperties(&device_prop, dev_id));

    /*
     * managedMemory 表示能否使用托管内存，concurrentManagedAccess 则描述 CPU 和 GPU
     * 能否并发访问托管内存。支持前者并不保证支持后者，本例只要求前者。
     * 若不支持，EXIT_WAIVED 表示当前设备不满足演示条件，跳过这个样例。
     */
    if (!device_prop.managedMemory) {
        // This samples requires being run on a device that supports Unified Memory
        fprintf(stderr, "Unified Memory not supported on this device\n");

        exit(EXIT_WAIVED);
    }

    int computeMode;
    /* 单独查询计算模式。cudaComputeModeProhibited 表示这张卡禁止运行 CUDA 计算任务。 */
    checkCudaErrors(cudaDeviceGetAttribute(&computeMode, cudaDevAttrComputeMode, dev_id));
    if (computeMode == cudaComputeModeProhibited) {
        // This sample requires being run with a default or process exclusive mode
        fprintf(stderr,
                "This sample requires a device in either default or process "
                "exclusive mode\n");

        exit(EXIT_WAIVED);
    }

    // randomise task sizes
    /* time(NULL) 取当前时间，转换成整数作为伪随机种子。相同的种子会产生相同的随机序列。 */
    int seed = (int)time(NULL);
    srand48(seed);

    // set number of threads
    /* 这里设置的是 CPU 工作线程数。GPU 核函数的 grid 和 block 由 cuBLAS 内部选择。 */
    const int nthreads = 4;

    // number of streams = number of threads
    /*
     * new[] 先为两组句柄各分配 4 + 1 个位置。真正的流和 cuBLAS 上下文由下方循环创建。
     *   streams[0]       CPU 分支共用的辅助流，负责排入内存关联操作。
     *   streams[1..4]    分别对应 CPU 线程 0..3 提交的 GPU 任务。
     *   handles[1..4]    各线程独立使用，避免互相覆盖 cuBLAS 的流设置。handles[0] 没有参与计算。
     * 一个线程可以在自己的流里依次提交多个任务。不同流的工作有机会在 GPU 上重叠执行。
     */
    cudaStream_t   *streams = new cudaStream_t[nthreads + 1];
    cublasHandle_t *handles = new cublasHandle_t[nthreads + 1];

    for (int i = 0; i < nthreads + 1; i++) {
        /* 下标 0 也执行了 cudaStreamCreate，因此 streams[0] 是单独创建的流，和默认流 0 不同。 */
        checkCudaErrors(cudaStreamCreate(&streams[i]));

        /* cublasCreate 写回一个库句柄。真正把句柄与流配对的是 execute 中的 cublasSetStream。 */
        checkCudaErrors(cublasCreate(&handles[i]));
    }

    // create list of N tasks
    /* 先默认构造 40 个 Task<double>，再逐个分配托管内存并填充数据，此时还没开始多线程计算。 */
    unsigned int              N = 40;
    std::vector<Task<double>> TaskList(N);
    initialise_tasks(TaskList);

    printf("Executing tasks on host / device\n");

// run through all tasks using threads and streams
#ifdef USE_PTHREADS
    /*
     * pthread 方式适合需要自己管理线程入口、参数和退出时机的场合。
     * threads 保存 4 个 CPU 线程的标识，InputToThreads 为每个线程留一份独立的启动参数。
     */
    pthread_t   threads[nthreads];
    threadData *InputToThreads = new threadData[nthreads];

    for (int i = 0; i < nthreads; i++) {
        /*
         * 这个循环还在主线程上运行。cudaSetDevice 只设置调用线程的当前设备。
         * 本例在单卡上使用 0 号卡。多卡时若要让新线程使用非默认卡，还需在线程入口中选卡。
         */
        checkCudaErrors(cudaSetDevice(dev_id));

        /* 每个线程拿到不同的 tid，但 streams 和 handles 都指向 main 创建的那两组数组。 */
        InputToThreads[i].tid     = i;
        InputToThreads[i].streams = streams;
        InputToThreads[i].handles = handles;

        /*
         * 这里用 / 做整数除法，判断商是否为 0。任务数少于线程数时，此分支会给每个线程分 0 个。
         * 本例 40 / 4 = 10，所以进入 else，按连续区间提前分配，每个线程负责 10 个任务。
         *   tid 0 → 0 到 9     tid 1 → 10 到 19     tid 2 → 20 到 29     tid 3 → 30 到 39
         */
        if ((TaskList.size() / nthreads) == 0) {
            InputToThreads[i].taskSize    = (TaskList.size() / nthreads);
            InputToThreads[i].TaskListPtr = &TaskList[i * (TaskList.size() / nthreads)];
        }
        else {
            if (i == nthreads - 1) {
                /*
                 * 最后一个线程负责剩余任务。% 是取余，本例 40 % 4 = 0，起点是 3 × 10 = 30。
                 * 注意原式把余数同时加进了数量和起始下标。如果改成 42 个任务，最后一段会从 32
                 * 开始处理 12 个任务，漏掉 30、31 并越界访问 42、43。当前的 40 个任务恰好整除。
                 */
                InputToThreads[i].taskSize = (TaskList.size() / nthreads) + (TaskList.size() % nthreads);
                InputToThreads[i].TaskListPtr =
                    &TaskList[i * (TaskList.size() / nthreads) + (TaskList.size() % nthreads)];
            }
            else {
                /* &TaskList[...] 取得这一段的首地址，线程入口中就可以从局部下标 0 开始遍历。 */
                InputToThreads[i].taskSize    = (TaskList.size() / nthreads);
                InputToThreads[i].TaskListPtr = &TaskList[i * (TaskList.size() / nthreads)];
            }
        }

        /*
         * 依次传入线程标识的写回地址、默认线程属性、入口函数地址、该线程的参数地址。
         * 新线程可以马上开始 execute，主线程则继续创建下一个线程。
         */
        pthread_create(&threads[i], NULL, &execute, &InputToThreads[i]);
    }

    /* 先启动全部线程再逐个等待。NULL 表示不取线程返回值，join 也不会替我们等 GPU 流。 */
    for (int i = 0; i < nthreads; i++) {
        pthread_join(threads[i], NULL);
    }
#else
    /*
     * OpenMP 适合本例这种各轮互相独立的循环。运行库管理 CPU 线程，程序指定线程数和分工方式。
     * omp_set_num_threads(4) 为后续并行区域设置期望的线程数，实际人数还受运行时配置影响。
     * 如果只想设置一个循环，也可以在 parallel for 后加 num_threads(4)。
     */
    omp_set_num_threads(nthreads);

    /*
     * #pragma omp 是给编译器的 OpenMP 指令。并行化独立循环时，最常用的是 parallel for。
     *   parallel      让组内各线程执行一遍代码块。只用它包住普通循环，4 个线程会各跑 40 次。
     *   for           把循环迭代分给组内线程。两者合用，4 个线程合计执行 40 次，每个 i 只算一次。
     *
     * schedule 决定线程如何领取迭代。这里的一个迭代就是调用一次 execute。
     *   static       预先分成大致等长的连续区间，适合每轮耗时接近的向量加法。
     *   dynamic      默认一次领 1 个，execute 返回就可再领。本例矩阵大小不同，适合动态分配。
     *   dynamic, 5   一次领 5 个，减少领取次数，但最后可能有线程较早空闲。
     *   guided       开始时分配较大的批次，剩余迭代越少，批次通常也越小。
     * GPU 分支在提交计算后就可以返回，OpenMP 分配下一轮时不会检查哪条 CUDA 流先算完。
     */
#pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < TaskList.size(); i++) {
        /*
         * 此处已经在工作线程中。cudaSetDevice 为发起调用的 CPU 线程选择 GPU。
         * dev_id 对所有线程相同，4 个 CPU 线程都可以向这张卡提交任务。
         */
        checkCudaErrors(cudaSetDevice(dev_id));

        /*
         * omp_get_thread_num() 返回当前线程在组内的编号。4 个线程时 tid 取 0 到 3。
         * omp_get_num_threads() 返回组内实际线程数，在串行区域调用得到 1。
         * omp_get_max_threads() 可在进入并行区之前查看后续默认线程数的上限。
         * omp_get_num_procs() 返回可用的处理器数量，和本例设置的线程数是两个概念。
         */
        int tid = omp_get_thread_num();

        /*
         * i 是当前任务下标，tid 是领取它的线程编号。例如 i = 17、tid = 2 时，
         * 当前线程处理 TaskList[17]，走 GPU 分支时使用 handles[3] 和 streams[3]。
         *
         * shared       线程共享原对象。TaskList、handles、streams 在循环外创建，由所有线程共用。
         * private      各线程有独立副本，不继承原值。本例 i 自动私有，tid 也是线程自己的局部变量。
         * firstprivate 和 private 类似，额外用进入并行区前的值初始化每份副本。
         * 本例每轮写入不同的 result，线程之间无需为计算结果加锁。
         */
        execute(TaskList[i], handles, streams, tid);
    }

    /*
     * 如果要在这个并行循环里统计任务数，多个线程直接对共享计数器做 ++ 会产生数据竞争。
     *   reduction(+:count)   加在 parallel for 后面。各线程分别累加，循环结束时再求和。
     *   #pragma omp atomic   放在 count++ 前面，保护这一次对共享计数器的更新。
     *   #pragma omp critical 保护一段需要互斥执行的代码，例如向同一个容器追加记录。
     *
     * parallel for 结束时线程会合，主线程随后继续。若单独编写 parallel 代码块，
     * 可用 single 让组内一个线程做一次初始化，用 barrier 让全组在指定位置互相等待。
     */
#endif

    /*
     * pthread_join 或 OpenMP 并行区结束只保证 CPU 线程已完成计算或提交工作。
     * cuBLAS 提交的 GPU 任务仍可能在运行。这里再等待当前设备上的工作全部完成，
     * 才能安全清理资源。若用 omp_get_wtime() 统计总耗时，结束时间也应在这次同步后读取。
     */
    cudaDeviceSynchronize();

    // Destroy CUDA Streams, cuBlas handles
    /* 逐个销毁流和 cuBLAS 上下文。new[] 分配的句柄数组本身还需另用 delete[] 释放。 */
    for (int i = 0; i < nthreads + 1; i++) {
        cudaStreamDestroy(streams[i]);
        cublasDestroy(handles[i]);
    }

    // Free TaskList
    /*
     * 临时构造一个空的 std::vector，再和 TaskList 交换内容。临时对象在这条语句结束时销毁，
     * 原来的 40 个 Task 随之逐个析构，每个 ~Task() 都会释放自己持有的三块托管内存。
     */
    std::vector<Task<double>>().swap(TaskList);

    printf("All Done!\n");
    exit(EXIT_SUCCESS);
}
