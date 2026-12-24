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

// System includes
#include <assert.h>
#include <climits>
#include <stdio.h>
#include <vector>

// CUDA runtime
#include <cuda_runtime.h>

// helper functions and utilities to work with CUDA
#include <helper_cuda.h>
#include <helper_functions.h>

// 建议先从 main 的第 3 条路径进入 createNegateSquaresGraphExplicitly，找到每个数组的最后一次读取。
// 再读第 1、2 条路径，看双流和捕获怎样表达同一组依赖。最后比较第 4～6 条路径由谁释放负平方。
// 同目录的 graphMemoryNodes.html 可逐个点击 11 个节点、尝试提前释放，并对照两种漏等事件的结果。
#define THREADS_PER_BLOCK  512
#define ALLOWABLE_VARIANCE 1.e-6f
#define NUM_ELEMENTS       8000000

// Stores the square of each input element in output array
__global__ void squareArray(const float *input, float *output, int numElements)
{
    // 下标从 0 开始。第 1 号块的线程 3 处理 idx = 1 × 512 + 3 = 515，距数组起点 515 × 4 = 2060 字节。
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // 尾块可能有多余线程。只有落在 [0, numElements) 内的线程才读输入和写输出。
    if (idx < numElements) {
        // 用一个固定输入跟踪数据流。若 d_input[515] 为 0.5，本线程把 0.25 写到 d_square[515]。
        output[idx] = input[idx] * input[idx];
    }
}

// Stores the negative of each input element in output array
__global__ void negateArray(const float *input, float *output, int numElements)
{
    // 第二次启动核函数时重新计算下标。相同的块号、线程号对应同一元素，两次执行通过显存传值。
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < numElements) {
        // 这一次 input 指向 d_square，output 指向 d_negSquare。读到 0.25，写出 −0.25，无需再读 d_input。
        output[idx] = input[idx] * -1;
    }
}

// 同一个结构体用在两处。hostArrays 描述主机上的三份数组，deviceRefArrays 只填设备校验用到的字段。
// 指针指向哪一侧的内存要看分配它的 API。把结构体按值传给核函数只复制字段，不会复制整个数组。
struct negSquareArrays
{
    float *input;
    float *square;
    float *negSquare;
    // numElements 按元素计，bytes 是单个数组的字节数，numBlocks 是一维网格的块数。
    int    numElements;
    size_t bytes;
    size_t numBlocks;
};

void fillRandomly(float *array, int numElements)
{
    for (int n = 0; n < numElements; n++) {
        // 除数转为 float 才会做浮点除法。原例取 [0, 1] 的随机数，注释里的 0.5 等是便于手算的输入。
        array[n] = rand() / (float)RAND_MAX;
    }
}

void resetOutputArrays(negSquareArrays *hostArrays)
{
    // 两轮之间只改写主机的两份输出，保留同一份输入。这样上轮拷回的正确结果不会直接留给下一轮。
    fillRandomly(hostArrays->square, hostArrays->numElements);
    fillRandomly(hostArrays->negSquare, hostArrays->numElements);
}

void prepareHostArrays(negSquareArrays *hostArrays)
{
    hostArrays->numElements = NUM_ELEMENTS;
    // 默认一份数组为 8,000,000 × 4 = 32,000,000 字节，约 30.52 MiB。后面三种图分配都用这个长度。
    size_t bytes            = hostArrays->numElements * sizeof(float);

    // 正确的块数应向上取整。先算能填满多少个 512 线程的块，再看元素数是否还有余数。
    size_t numBlocks = hostArrays->numElements / (size_t)THREADS_PER_BLOCK;
    // 留意原例这里检查的是 numBlocks 的余数。默认整除得到 15,625，原判断又加 1，最后一块全被边界挡住。
    // 对 262,145 个元素则得到 512 块，漏掉下标 262,144。应检查 numElements % THREADS_PER_BLOCK。
    // 学习分支保留原例，块数和校验返回值的修复见 NVIDIA/cuda-samples 的 PR #500。
    if ((numBlocks % (size_t)THREADS_PER_BLOCK) != 0) {
        numBlocks++;
    }

    // 主机侧由 malloc 分配普通可分页内存，最后由 free 回收。它们与下文在设备上分配的三个数组分别管理。
    hostArrays->input     = (float *)malloc(bytes);
    hostArrays->square    = (float *)malloc(bytes);
    hostArrays->negSquare = (float *)malloc(bytes);
    hostArrays->bytes     = bytes;
    hostArrays->numBlocks = numBlocks;

    // 初次填充后，prepareRefArrays 还会用 CPU 重算两份输出，把其中的负平方复制给设备作为校验基准。
    fillRandomly(hostArrays->input, hostArrays->numElements);
    fillRandomly(hostArrays->square, hostArrays->numElements);
    fillRandomly(hostArrays->negSquare, hostArrays->numElements);
}

// main 第 6 条路径会单独建一张释放图。传入的是计算图确定的设备虚拟地址，建图这一刻并不执行释放。
void createFreeGraph(cudaGraphExec_t *graphExec, float *dPtr)
{
    cudaGraph_t     graph;
    cudaGraphNode_t freeNode;

    checkCudaErrors(cudaGraphCreate(&graph, 0));

    // 这张图只有一个节点，图内前驱为空。图外的先后关系来自同一条流上先提交校验、后提交这张图。
    checkCudaErrors(cudaGraphAddMemFreeNode(&freeNode, graph, NULL, 0, (void *)dPtr));

    // graphExec 接收能启动的实例。实例化完成后可以销毁构图对象，调用者用完后再销毁实例。
    checkCudaErrors(cudaGraphInstantiate(graphExec, graph, NULL, NULL, 0));
    checkCudaErrors(cudaGraphDestroy(graph));
}

/**
 * Demonstrates explicitly creating a CUDA graph including memory nodes.
 * createNegateSquaresGraphWithStreamCapture constructs an equivalent graph
 * using stream capture.
 *
 * If d_negSquare_out is non null, then:
 * 1) d_negSquare will not be freed;
 * 2) the value of d_negSquare_out will be set to d_negSquare.
 *
 * Diagram of the graph constructed by createNegateSquaresGraphExplicitly:
 *
 * alloc d_input
 *       |
 * alloc d_square
 *       |
 * Memcpy a to device
 *       |
 * launch kernel squareArray ------->---- Memcpy d_square to host
 *       |                                      |
 * free d_input                                 |
 *       |                                      |
 * allocate d_negSquare                         |
 *       |                                      |
 * launch kernel negateArray -------->--- free d_square
 *       |
 * Memcpy d_negSquare to host
 *       |
 * free d_negSquare
 */
// 同一函数构造两种图。第 3 条路径省略第四个参数，三个数组都在图内释放。
// 第 4～6 条路径共用另一张图，它把负平方的设备地址写回调用者，允许图执行完后继续使用这份结果。
void createNegateSquaresGraphExplicitly(cudaGraphExec_t *graphExec,
                                        int              device,
                                        negSquareArrays *hostArrays,
                                        float          **d_negSquare_out = NULL)
{
    // Array buffers on device
    // 三个局部变量存设备地址。为方便跟踪，把本次实验中输入的起始地址记作 P，平方的记作 Q。
    float *d_input, *d_square, *d_negSquare;

    // Memory allocation parameters
    // allocParams 同时传入分配要求并接收地址。先清零未使用字段，之后每次添加分配节点都会更新 dptr。
    cudaMemAllocNodeParams allocParams;
    memset(&allocParams, 0, sizeof(allocParams));
    allocParams.bytesize                = hostArrays->bytes;
    // 要把分配类型和位置连起来看。下面指定 Device 和设备编号，得到的是所选 GPU 上的设备内存。
    // 类型名里的 Pinned 容易让人想起 cudaMallocHost。后者给 CPU 分配锁页缓冲区，用途不同。
    allocParams.poolProps.allocType     = cudaMemAllocationTypePinned;
    allocParams.poolProps.location.id   = device;
    allocParams.poolProps.location.type = cudaMemLocationTypeDevice;

    // Kernel launch parameters
    // 两个逐元素核函数都用同一组网格和块尺寸，稍后只替换 func 和 kernelParams。
    cudaKernelNodeParams kernelNodeParams = {0};
    kernelNodeParams.gridDim              = dim3(hostArrays->numBlocks, 1, 1);
    kernelNodeParams.blockDim             = dim3(THREADS_PER_BLOCK, 1, 1);
    // 两个核函数都不需要动态共享内存。下文通过实参地址数组传参，extra 留空。
    kernelNodeParams.sharedMemBytes       = 0;
    kernelNodeParams.extra                = NULL;

    // graph 是正在构造的图。下面各个 cudaGraphNode_t 标识图中的操作，用来指定前驱和检查依赖。
    cudaGraph_t     graph;
    cudaGraphNode_t allocNodeInput, allocNodeSquare, allocNodeNegSquare;
    cudaGraphNode_t copyNodeInput, copyNodeSquare, copyNodeNegSquare;
    cudaGraphNode_t squareKernelNode, negateKernelNode;
    cudaGraphNode_t freeNodeInput, freeNodeSquare;

    // Buffer for storing graph node dependencies
    // 释放 d_square 要等两个节点，用 vector 暂存它们的句柄。只有一个前驱时直接传该句柄的地址即可。
    std::vector<cudaGraphNode_t> nodeDependencies;

    checkCudaErrors(cudaGraphCreate(&graph, 0));

    // 先看参数顺序。&allocNodeInput 接收新节点，graph 是所属图，NULL 和 0 表示没有前驱。
    // 函数返回 cudaError_t 交给 checkCudaErrors 检查，设备虚拟地址从最后一个参数的 dptr 字段取得。
    checkCudaErrors(cudaGraphAddMemAllocNode(&allocNodeInput, graph, NULL, 0, &allocParams));
    // CPU 现在就可以记下 P，供后面构造拷贝和核函数节点使用。GPU 执行到分配节点时，本轮分配才生效。
    d_input = (float *)allocParams.dptr;

    // To keep the graph structure simple (fewer branching dependencies),
    // allocNodeSquare should depend on allocNodeInput
    // 让分配平方排在分配输入之后，便于后面的拷贝只挂一个前驱。两个数组在计算平方时要同时有效。
    checkCudaErrors(cudaGraphAddMemAllocNode(&allocNodeSquare, graph, &allocNodeInput, 1, &allocParams));
    // 结构体里的 dptr 已变成 Q。前面保存的 d_input 仍是 P，两个指针变量各保存自己的值。
    d_square = (float *)allocParams.dptr;

    // copyNodeInput needs to depend on allocNodeInput because copyNodeInput
    // writes to d_input. It does so here indirectly through allocNodeSquare.
    // 参数依次指定新节点、图、前驱数组和数量，接着是目标、源、字节数和方向。这里从主机写入 P。
    // 分配输入 → 分配平方 → 拷入输入。虽然只传 &allocNodeSquare，拷贝也间接等到了 allocNodeInput。
    checkCudaErrors(cudaGraphAddMemcpyNode1D(&copyNodeInput,
                                             graph,
                                             &allocNodeSquare,
                                             1,
                                             d_input,
                                             hostArrays->input,
                                             hostArrays->bytes,
                                             cudaMemcpyHostToDevice));

    // 每个槽位保存主机上实参变量的地址。CUDA 取出两个设备指针值和一个 int，按形参顺序交给 squareArray。
    // 例如 &d_input 指向存放 P 的主机变量。核函数的 input 收到 P，随后才在设备上读取 input[515]。
    void *squareKernelArgs[3]     = {(void *)&d_input, (void *)&d_square, (void *)&(hostArrays->numElements)};
    kernelNodeParams.func         = (void *)squareArray;
    kernelNodeParams.kernelParams = (void **)squareKernelArgs;

    // Square kernel depends on copyNodeInput to ensure all data is on the device
    // before kernel launch.
    // 这一步把计算平方排到输入拷贝之后。GPU 执行完成时，Q 中已包含全部平方，P 中的输入已用完。
    checkCudaErrors(cudaGraphAddKernelNode(&squareKernelNode, graph, &copyNodeInput, 1, &kernelNodeParams));

    // 第一个读取 Q 的操作把平方回传主机。它只等计算平方，不需要提前等后面取负或负平方回传。
    checkCudaErrors(cudaGraphAddMemcpyNode1D(&copyNodeSquare,
                                             graph,
                                             &squareKernelNode,
                                             1,
                                             hostArrays->square,
                                             d_square,
                                             hostArrays->bytes,
                                             cudaMemcpyDeviceToHost));

    // Free of d_input depends on the square kernel to ensure that d_input is not
    // freed while being read by the kernel. It also depends on the alloc of
    // d_input via squareKernelNode > copyNodeInput > allocNodeSquare >
    // allocNodeInput.
    // 另一条分支从释放 P 开始。最后一个读取 P 的操作是 squareArray，回传平方仍在读 Q 也不影响释放 P。
    checkCudaErrors(cudaGraphAddMemFreeNode(&freeNodeInput, graph, &squareKernelNode, 1, d_input));

    // Allocation of C depends on free of A so CUDA can reuse the virtual address.
    // 这里先释放输入再分配负平方，这样两份数组的有效时间不会重叠，CUDA 有机会复用虚拟地址 P。
    checkCudaErrors(cudaGraphAddMemAllocNode(&allocNodeNegSquare, graph, &freeNodeInput, 1, &allocParams));
    // 同时有效的组合从“输入 + 平方”变成“平方 + 负平方”。三份图内数组的有效字节数峰值为 64,000,000。
    // 这个数没有包括设备参考数组、分配粒度和缓存。具体物理内存占用可对照下一例 graphMemoryFootprint。
    d_negSquare = (float *)allocParams.dptr;

    // 建图时就可以比较地址。T400 上两者相等，其他运行可能得到不同地址。地址相同不能证明底层物理页相同。
    // 即使新分配也用 P，旧输入的内容已经失效。只有等 negateArray 写完才能读取新数组里的负平方。
    if (d_negSquare == d_input) {
        printf("Check verified that d_negSquare and d_input share a virtual "
               "address.\n");
    }

    // 这里 input 和 output 的角色变了。处理下标 515 的线程从 Q 读出 0.25，向新分配的数组写入 −0.25。
    void *negateKernelArgs[3]     = {(void *)&d_square, (void *)&d_negSquare, (void *)&(hostArrays->numElements)};
    kernelNodeParams.func         = (void *)negateArray;
    kernelNodeParams.kernelParams = (void **)negateKernelArgs;

    // 直接等负平方分配即可。沿着前驱回溯，还经过释放输入、计算平方，因此这里一定能读到已写好的 Q。
    checkCudaErrors(cudaGraphAddKernelNode(&negateKernelNode, graph, &allocNodeNegSquare, 1, &kernelNodeParams));

    // 释放 Q 时必须同时满足两件事。copyNodeSquare 已把 Q 拷回主机，negateKernelNode 已从 Q 读取完毕。
    // 若拷贝先结束，取负可能还在读。若取负先结束，拷贝也可能还在读。两项之间无需互等。
    nodeDependencies.push_back(copyNodeSquare);
    nodeDependencies.push_back(negateKernelNode);
    // data() 给出两个前驱句柄的起始地址，size() 为 2。两条依赖边都指向 freeNodeSquare。
    checkCudaErrors(
        cudaGraphAddMemFreeNode(&freeNodeSquare, graph, nodeDependencies.data(), nodeDependencies.size(), d_square));
    // 清空的是主机端暂存列表。刚才添加到图里的两条边仍然存在。
    nodeDependencies.clear();

    // 负平方回传只读取负结果，和释放 Q 都可以在各自的前驱完成后推进。两个回传的目标是不同主机数组。
    checkCudaErrors(cudaGraphAddMemcpyNode1D(&copyNodeNegSquare,
                                             graph,
                                             &negateKernelNode,
                                             1,
                                             hostArrays->negSquare,
                                             d_negSquare,
                                             hostArrays->bytes,
                                             cudaMemcpyDeviceToHost));

    // 省略第四个参数时走这里。必须等最后一次回传读完再释放负平方，图外只能使用拷回主机的副本。
    if (d_negSquare_out == NULL) {
        cudaGraphNode_t freeNodeNegSquare;
        // T400 上默认显式图有 11 个节点、11 条边。3 次分配、3 次拷贝、2 次计算、3 次释放。
        checkCudaErrors(cudaGraphAddMemFreeNode(&freeNodeNegSquare, graph, &copyNodeNegSquare, 1, d_negSquare));
    }
    else {
        // 若 main 传的是 &d_negSquare，这里通过二级指针把设备地址写回 main 里的指针变量，不拷贝数组。
        // 此路径少一个释放节点和一条边，实测 10 个节点、10 条边。最后一次设备访问完成后由图外负责释放。
        *d_negSquare_out = d_negSquare;
    }

    // 实例化时固定这组操作和依赖。销毁构图对象后，调用者仍可通过 *graphExec 启动，直到销毁该实例。
    checkCudaErrors(cudaGraphInstantiate(graphExec, graph, NULL, NULL, 0));
    checkCudaErrors(cudaGraphDestroy(graph));
}

/**
 * Adds work to a CUDA stream which negates the square of values in the input
 * array.
 *
 * If d_negSquare_out is non null, then:
 * 1) d_negSquare will not be freed;
 * 2) the value of d_negSquare_out will be set to d_negSquare.
 *
 * Diagram of the stream operations in doNegateSquaresInStream
 * ---------------------------------------------------------------------
 * | STREAM                             | STREAM2                      |
 * ---------------------------------------------------------------------
 *
 * alloc d_input
 *       |
 * alloc d_square
 *       |
 * Memcpy a to device
 *       |
 * launch kernel squareArray
 *       |
 * record squareKernelCompleteEvent -->-- wait squareKernelCompleteEvent
 *       |                                      |
 * free d_input                                 |
 *       |                                      |
 * allocate d_negSquare                   Memcpy d_square to host
 *       |                                      |
 * launch kernel negateArray                    |
 *       |                                      |
 * record negateKernelCompleteEvent -->-- wait negateKernelCompleteEvent
 *       |                                      |
 * Memcpy d_negSquare to host                   |
 *       |                                free d_square
 * free d_negSquare                             |
 *       |                                      |
 * wait squareFreeEvent --------------<---- record squareFreeEvent
 */
// 双流版同时服务两个入口。main 直接调用时提交实际工作，捕获函数调用时把同一批操作录进图中。
void doNegateSquaresInStream(cudaStream_t stream1, negSquareArrays *hostArrays, float **d_negSquare_out = NULL)
{
    // 对照上方示意图，沿同一列向下看提交顺序，跨列箭头对应下面三组 Record 和 Wait。
    float       *d_input, *d_square, *d_negSquare;
    cudaStream_t stream2;
    cudaEvent_t  squareKernelCompleteEvent, negateKernelCompleteEvent, squareFreeEvent;

    // stream1 由调用者提供。这里新建的 stream2 负责回传平方和释放平方，最后仍要把工作汇合回 stream1。
    // NonBlocking 控制与传统默认流的隐式同步。两条显式流之间的依赖仍要靠事件告诉 CUDA。
    checkCudaErrors(cudaStreamCreateWithFlags(&stream2, cudaStreamNonBlocking));

    // 事件分别标记平方写完、取负读完、平方释放完。这里只用事件安排顺序，没有读取事件时间戳。
    checkCudaErrors(cudaEventCreate(&squareKernelCompleteEvent));
    checkCudaErrors(cudaEventCreate(&negateKernelCompleteEvent));
    checkCudaErrors(cudaEventCreate(&squareFreeEvent));

    // Virtual addresses are assigned synchronously when cudaMallocAsync is
    // called, thus there is no performace benefit gained by separating the
    // allocations into two streams.
    // 主机拿到两个设备地址后可以立即把它们填入后续命令。设备上的分配、使用和释放按流顺序发生。
    // 若 stream1 正在录制，下面的 cudaMallocAsync 和 cudaFreeAsync 也会变成图里的内存节点。
    checkCudaErrors(cudaMallocAsync(&d_input, hostArrays->bytes, stream1));
    checkCudaErrors(cudaMallocAsync(&d_square, hostArrays->bytes, stream1));

    // 拷贝和平方都在 stream1 上，先写 d_input 再读它。这里无需让 CPU 等输入拷贝结束。
    checkCudaErrors(cudaMemcpyAsync(d_input, hostArrays->input, hostArrays->bytes, cudaMemcpyHostToDevice, stream1));
    squareArray<<<hostArrays->numBlocks, THREADS_PER_BLOCK, 0, stream1>>>(d_input, d_square, hostArrays->numElements);
    // 事件①记录在平方之后。到这个位置时，d_square[515] 已写入 0.25，整批平方都可以读取。
    checkCudaErrors(cudaEventRecord(squareKernelCompleteEvent, stream1));

    // stream2 后续的平方回传需要等事件①。它只等记录点之前的工作，不会顺带等后面取负或回传负平方。
    // 捕获时也正是这次等待把 stream2 加入 stream1 的图，第二条流不需要自己再调用 BeginCapture。
    checkCudaErrors(cudaStreamWaitEvent(stream2, squareKernelCompleteEvent, 0));
    // 这次回传和 stream1 的取负都只读 d_square，要求平方先写好，但两个读取者之间没有顺序要求。
    // 主机数组来自 malloc，可分页内存的异步拷贝可能使 CPU 阻塞。实际能否和计算重叠要看运行时间线。
    checkCudaErrors(cudaMemcpyAsync(hostArrays->square, d_square, hostArrays->bytes, cudaMemcpyDeviceToHost, stream2));

    // 释放输入排在平方之后。stream2 还要读的是 d_square，释放 d_input 不会破坏它的回传。
    checkCudaErrors(cudaFreeAsync(d_input, stream1));
    checkCudaErrors(cudaMallocAsync(&d_negSquare, hostArrays->bytes, stream1));
    // 先前的平方和刚才的分配都在同一条流。线程 515 从 d_square 取 0.25，向 d_negSquare 写入 −0.25。
    negateArray<<<hostArrays->numBlocks, THREADS_PER_BLOCK, 0, stream1>>>(
        d_square, d_negSquare, hostArrays->numElements);
    // 事件②标出 stream1 最后一次读取 d_square 的位置。它跟在取负之后，放在负平方回传之前。
    checkCudaErrors(cudaEventRecord(negateKernelCompleteEvent, stream1));
    // 回传只用 d_negSquare。让 stream2 等事件②即可，无需让它多等这次负平方回传。
    checkCudaErrors(
        cudaMemcpyAsync(hostArrays->negSquare, d_negSquare, hostArrays->bytes, cudaMemcpyDeviceToHost, stream1));
    // 默认把释放排在同一流的回传之后。若调用者要求继续使用设备结果，就跳过释放并把指针传回去。
    if (d_negSquare_out == NULL) {
        checkCudaErrors(cudaFreeAsync(d_negSquare, stream1));
    }
    else {
        *d_negSquare_out = d_negSquare;
    }

    // stream2 先完成自己排在前面的平方回传，再等 stream1 的取负完成。至此两个读者都用完了 d_square。
    // 把这行挪到回传之前会让两个读者串行。直接删掉则可能提前释放。T400 上删掉后捕获仍成功，
    // 但图只有 10 条边，少的正是 negateKernelNode → freeNodeSquare。对照实验只查询图，没有启动。
    checkCudaErrors(cudaStreamWaitEvent(stream2, negateKernelCompleteEvent, 0));
    // 与显式建图的两个前驱对照，回传完成靠同流顺序保证，取负完成靠事件②保证。
    checkCudaErrors(cudaFreeAsync(d_square, stream2));
    // 事件③排在释放之后，向 stream1 表明辅助流在本轮承担的任务都已完成。
    checkCudaErrors(cudaEventRecord(squareFreeEvent, stream2));

    // 方向反过来了。stream1 等 stream2。直接执行时，main 只需同步 stream1 就能等到两条流这段工作结束。
    // 捕获时，所有加入录制的分支都要汇合回发起流。T400 上单独删掉这行，结束捕获报告
    // cudaErrorStreamCaptureUnjoined（904），没有生成图。与漏等事件②的表现不同。
    checkCudaErrors(cudaStreamWaitEvent(stream1, squareFreeEvent, 0));

    // 这几个句柄只在函数内用于提交和建立依赖。销毁流和事件不等于主机已经等到数据可读。
    // stream1 属于调用者，这里只清理自己创建的 stream2 和三个事件，保留已经建立的依赖关系。
    checkCudaErrors(cudaStreamDestroy(stream2));
    checkCudaErrors(cudaEventDestroy(squareKernelCompleteEvent));
    checkCudaErrors(cudaEventDestroy(negateKernelCompleteEvent));
    checkCudaErrors(cudaEventDestroy(squareFreeEvent));
}

/**
 * Demonstrates creating a CUDA graph including memory nodes using stream
 * capture. createNegateSquaresGraphExplicitly constructs an equivalent graph
 * without stream capture.
 */
void createNegateSquaresGraphWithStreamCapture(cudaGraphExec_t *graphExec,
                                               negSquareArrays *hostArrays,
                                               float          **d_negSquare_out = NULL)
{
    cudaGraph_t  graph;
    cudaStream_t stream;

    // 为录制单独创建一条流。main 后续把可执行图交给另一条流启动，录制和执行无需使用同一个流句柄。
    checkCudaErrors(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // 捕获从这里开始。Global 约束捕获期间潜在不安全的调用，第二条流通过等待事件①加入此图。
    checkCudaErrors(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    // 此处复用刚才的函数。录制阶段记录节点和依赖，真正的平方、取负和数据传输在图启动时发生。
    doNegateSquaresInStream(stream, hostArrays, d_negSquare_out);
    // 仍在发起捕获的流上取回图。事件③已将另一条流的工作汇合回来。
    checkCudaErrors(cudaStreamEndCapture(stream, &graph));

    // T400 上查询默认捕获图得到 11 个节点和 11 条边，与显式建图逐条一致。事件在这里表达的是依赖。
    checkCudaErrors(cudaGraphInstantiate(graphExec, graph, NULL, NULL, 0));
    // 录制流和构图对象已完成任务，调用者通过 graphExec 保留并启动这份实例。
    checkCudaErrors(cudaStreamDestroy(stream));
    checkCudaErrors(cudaGraphDestroy(graph));
}

void prepareRefArrays(negSquareArrays *hostArrays, negSquareArrays *deviceRefArrays, bool **foundValidationFailure)
{
    // CPU 准备的参考结果与 CUDA 图独立。设备校验只需要负平方数组以及元素数量。
    deviceRefArrays->bytes       = hostArrays->bytes;
    deviceRefArrays->numElements = hostArrays->numElements;

    // 输入固定时，只需算一次参考答案。例如输入 0.5 时，主机先算出 0.25，再得到 −0.25。
    for (int i = 0; i < hostArrays->numElements; i++) {
        hostArrays->square[i]    = hostArrays->input[i] * hostArrays->input[i];
        hostArrays->negSquare[i] = hostArrays->square[i] * -1;
    }

    // 图外单独申请 32,000,000 字节并拷入参考结果，供第 4～6 条路径共用，直到 main 末尾才释放。
    checkCudaErrors(cudaMalloc((void **)&deviceRefArrays->negSquare, deviceRefArrays->bytes));
    checkCudaErrors(
        cudaMemcpy(deviceRefArrays->negSquare, hostArrays->negSquare, hostArrays->bytes, cudaMemcpyHostToDevice));

    // 失败标志用统一内存，GPU 可写，CPU 在同步后检查。cudaMallocManaged 不保证里面的 bool 初值为 false。
    // 原例未显式初始化，首次读取前应将 **foundValidationFailure 设为 false。注意这里接收的是二级指针。
    checkCudaErrors(cudaMallocManaged((void **)foundValidationFailure, sizeof(bool)));
}

// 如果本轮发现错误，打印失败并将标志复位，让下一轮可以独立检查。
int checkValidationFailure(bool *foundValidationFailure)
{
    if (*foundValidationFailure) {
        printf("Validation FAILURE!\n\n");
        *foundValidationFailure = false;
        // 注意 main 没有接收这六处检查的返回值，原版打印失败也可能以状态 0 退出。运行时要看每轮日志。
        return EXIT_FAILURE;
    }
    else {
        printf("Validation PASSED!\n\n");
        return EXIT_SUCCESS;
    }
}

// 第 4～6 条路径在计算图外再次读设备结果。同一条流保证图的写入已经完成，释放必须排在校验之后。
__global__ void validateGPU(float *d_negSquare, negSquareArrays devRefArrays, bool *foundValidationFailure)
{
    int   idx = blockIdx.x * blockDim.x + threadIdx.x;
    float ref, diff;

    if (idx < devRefArrays.numElements) {
        // 取 idx = 515，参考值和计算值均为 −0.25 时，差为 0，参考值平方为 0.0625，这个线程不会写失败标志。
        ref  = devRefArrays.negSquare[idx];
        diff = d_negSquare[idx] - ref;
        // 这里比较相对误差的平方。参考值非零时，阈值 1e−6 对应相对误差约 1e−3。参考值为零时需另行处理。
        diff *= diff;
        ref *= ref;
        if (diff / ref > ALLOWABLE_VARIANCE) {
            *foundValidationFailure = true;
        }
    }
}

// CPU 用原始输入重算负平方，检查回传的 negSquare。原例这里没有逐项校验中间输出 square。
void validateHost(negSquareArrays *hostArrays, bool *foundValidationFailure)
{
    float ref, diff;

    for (int i = 0; i < hostArrays->numElements; i++) {
        ref  = hostArrays->input[i] * hostArrays->input[i] * -1;
        diff = hostArrays->negSquare[i] - ref;
        diff *= diff;
        ref *= ref;
        if (diff / ref > ALLOWABLE_VARIANCE) {
            *foundValidationFailure = true;
        }
    }
}

int main(int argc, char **argv)
{
    // main 依次演示六条路径。前三条比较同一批工作的提交方式，后三条比较计算图外怎样释放结果。
    negSquareArrays hostArrays, deviceRefArrays;
    cudaStream_t    stream;
    // graphExec 用于计算，graphExecFreeC 仅在最后一轮执行一次释放。两个实例的用途和销毁时机要分开看。
    cudaGraphExec_t graphExec, graphExecFreeC;

    // Declare pointers for GPU buffers
    // 这里的 d_negSquare 保存构图函数通过第四个参数传回的设备地址，主机不能直接解引用。
    float *d_negSquare            = NULL;
    bool  *foundValidationFailure = NULL;

    // 随机种子取自时间。原例六轮复用同一份输入，交互页另列的三个不同输入来自临时对照实验。
    srand(time(0));
    int device = findCudaDevice(argc, (const char **)argv);

    int driverVersion             = 0;
    int deviceSupportsMemoryPools = 0;

    cudaDriverGetVersion(&driverVersion);
    printf("Driver version is: %d.%d\n", driverVersion / 1000, (driverVersion % 100) / 10);

    // 版本编码 11040 表示 CUDA 11.4。再查询设备是否支持内存池，任一条件不满足都会跳过本示例。
    if (driverVersion < 11040) {
        printf("Waiving execution as driver does not support Graph Memory Nodes\n");
        exit(EXIT_WAIVED);
    }

    cudaDeviceGetAttribute(&deviceSupportsMemoryPools, cudaDevAttrMemoryPoolsSupported, device);
    if (!deviceSupportsMemoryPools) {
        printf("Waiving execution as device does not support Memory Pools\n");
        exit(EXIT_WAIVED);
    }
    else {
        printf("Setting up sample.\n");
    }

    // 输入和参考数组只准备一次。图上的拷贝节点保存主机地址，最后一次使用完成之前必须保持这些数组有效。
    prepareHostArrays(&hostArrays);
    prepareRefArrays(&hostArrays, &deviceRefArrays, &foundValidationFailure);
    checkCudaErrors(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    printf("Setup complete.\n\n");

    // 第 1 条路径直接向两条流提交任务。函数内最后的事件③保证同步主流时也覆盖辅助流的平方回传和释放。
    printf("Running negateSquares in a stream.\n");
    doNegateSquaresInStream(stream, &hostArrays);
    checkCudaErrors(cudaStreamSynchronize(stream));
    printf("Validating negateSquares in a stream...\n");
    // CPU 在同步后才读取输出。接下来的 resetOutputArrays 改写两个输出缓冲区，便于发现下一轮未写入。
    validateHost(&hostArrays, foundValidationFailure);
    checkValidationFailure(foundValidationFailure);
    resetOutputArrays(&hostArrays);

    // 第 2 条路径先捕获同样的两条流，再由主机提交一次图。调用捕获函数本身还没有执行那两个核函数。
    printf("Running negateSquares in a stream-captured graph.\n");
    createNegateSquaresGraphWithStreamCapture(&graphExec, &hostArrays);
    checkCudaErrors(cudaGraphLaunch(graphExec, stream));
    checkCudaErrors(cudaStreamSynchronize(stream));
    printf("Validating negateSquares in a stream-captured graph...\n");
    validateHost(&hostArrays, foundValidationFailure);
    checkValidationFailure(foundValidationFailure);
    resetOutputArrays(&hostArrays);

    // 第 3 条路径手动建图。省略第四个参数意味着图内完成全部释放，图执行结束后只检查主机副本。
    printf("Running negateSquares in an explicitly constructed graph.\n");
    // 注意原例复用 graphExec 变量会覆盖先前的实例句柄。独立管理时应在每个旧实例用完后先销毁再赋新值。
    createNegateSquaresGraphExplicitly(&graphExec, device, &hostArrays);
    checkCudaErrors(cudaGraphLaunch(graphExec, stream));
    checkCudaErrors(cudaStreamSynchronize(stream));
    printf("Validating negateSquares in an explicitly constructed graph...\n");
    validateHost(&hostArrays, foundValidationFailure);
    checkValidationFailure(foundValidationFailure);
    resetOutputArrays(&hostArrays);

    // Each of the three examples below free d_negSquare outside the graph. As
    // demonstrated by validateGPU, d_negSquare can be accessed by outside the
    // graph before d_negSquare is freed.

    // 第 4 条路径开始，共用一份会把结果留在图外的计算图。注意下面三个 cudaGraphLaunch 各自重新执行分配。
    printf("Running negateSquares with d_negSquare freed outside the stream.\n");
    // 传 &d_negSquare 让构图函数回写设备地址。回到 main 时只有地址，启动图后才会产生本轮数据。
    createNegateSquaresGraphExplicitly(&graphExec, device, &hostArrays, &d_negSquare);
    checkCudaErrors(cudaGraphLaunch(graphExec, stream));
    // validateGPU 与图提交在同一条流，等整张计算图结束后直接读设备结果。这里没有把主机副本传回 GPU。
    validateGPU<<<hostArrays.numBlocks, THREADS_PER_BLOCK, 0, stream>>>(
        d_negSquare, deviceRefArrays, foundValidationFailure);
    // Since cudaFree is synchronous, the stream must synchronize before freeing
    // d_negSquare to ensure d_negSquare no longer being accessed.
    // 第 4 条路径的顺序是计算图 → 校验 → CPU 同步 → cudaFree。对这种图分配，调用者要先确认所有访问完成。
    checkCudaErrors(cudaStreamSynchronize(stream));
    checkCudaErrors(cudaFree(d_negSquare));
    printf("Validating negateSquares with d_negSquare freed outside the "
           "stream...\n");
    // 这里继续看 CPU 侧拷回的副本。设备分配已结束，主机数组仍由 main 持有，二者的生存期不同。
    validateHost(&hostArrays, foundValidationFailure);
    checkValidationFailure(foundValidationFailure);
    resetOutputArrays(&hostArrays);

    // 第 5 条路径重放同一实例。再次执行分配节点后，同一个虚拟地址对应新一轮分配，上一轮的内容不能沿用。
    printf("Running negateSquares with d_negSquare freed outside the graph.\n");
    checkCudaErrors(cudaGraphLaunch(graphExec, stream));
    validateGPU<<<hostArrays.numBlocks, THREADS_PER_BLOCK, 0, stream>>>(
        d_negSquare, deviceRefArrays, foundValidationFailure);
    // 和上一轮对比，释放本身排在 stream 上校验之后。CPU 可先提交 cudaFreeAsync，再同步并读取失败标志。
    checkCudaErrors(cudaFreeAsync(d_negSquare, stream));
    checkCudaErrors(cudaStreamSynchronize(stream));
    printf("Validating negateSquares with d_negSquare freed outside the graph...\n");
    checkValidationFailure(foundValidationFailure);
    resetOutputArrays(&hostArrays);

    // 第 6 条路径把释放也封装成一张独立的图。计算图、validateGPU 和释放图依次排入 stream。
    printf("Running negateSquares with d_negSquare freed in a different graph.\n");
    // 创建释放图只需已知的设备虚拟地址，因此可以放在计算图启动之前，实际释放要等下面的第二次图启动。
    createFreeGraph(&graphExecFreeC, d_negSquare);
    checkCudaErrors(cudaGraphLaunch(graphExec, stream));
    validateGPU<<<hostArrays.numBlocks, THREADS_PER_BLOCK, 0, stream>>>(
        d_negSquare, deviceRefArrays, foundValidationFailure);
    // 释放图内零个前驱，图外的同流提交顺序保证 validateGPU 已读完 d_negSquare。
    checkCudaErrors(cudaGraphLaunch(graphExecFreeC, stream));
    // 所以第 4～6 条路径是同一个地址、三次分配、每次各释放一次。第 5、6 条路径直接检查 GPU 写入的标志。
    checkCudaErrors(cudaStreamSynchronize(stream));
    printf("Validating negateSquares with d_negSquare freed in a different "
           "graph...\n");
    checkValidationFailure(foundValidationFailure);

    printf("Cleaning up sample.\n");
    // 回收当前持有的两个实例。前几轮曾被覆盖的 graphExec 句柄不会随这个变量的最后一次销毁而自动回收。
    checkCudaErrors(cudaGraphExecDestroy(graphExec));
    checkCudaErrors(cudaGraphExecDestroy(graphExecFreeC));
    checkCudaErrors(cudaStreamDestroy(stream));
    // 统一内存标志和设备参考结果均由图外分配，各自 cudaFree。三份主机数组来自 malloc，下面用 free。
    checkCudaErrors(cudaFree(foundValidationFailure));
    checkCudaErrors(cudaFree(deviceRefArrays.negSquare));
    free(hostArrays.input);
    free(hostArrays.square);
    free(hostArrays.negSquare);
    printf("Cleanup complete. Exiting sample.\n");
}
