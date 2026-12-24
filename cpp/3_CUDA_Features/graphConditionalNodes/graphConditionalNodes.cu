/* Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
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
 * This file demonstrates the usage of conditional graph nodes with
 * a series of *simple* example graphs.
 *
 * For more information on conditional nodes, see the programming guide:
 *
 *   https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#conditional-graph-nodes
 *
 */

// System includes
#include <cassert>
#include <cstdio>

// CUDA runtime
#include <cuda_runtime.h>

// helper functions and utilities to work with CUDA
#include <helper_cuda.h>
#include <helper_functions.h>

// 阅读顺序建议从 main 看五次调用，再把 IF、IF/ELSE、SWITCH 放在一起比较，最后对照两种 WHILE。
// 同目录的 graphConditionalNodes.html 可以切换输入、逐轮看打印值，还能对比缺一条边的图。
// 每个示例都重新给节点命名。先认出哪一个字母代表条件节点，再看方括号里有哪些核函数。
// CPU 预先把可能执行的分支都放进图。执行时由 GPU 上的条件值决定走哪条路径，无需每轮传回 CPU。
/*
 * Create a graph containing two nodes.
 * The first node, A, is a kernel and the second node, B, is a conditional IF node.
 * The kernel sets the condition variable to true if a device memory location
 * contains an odd number. Otherwise the condition variable is set to false.
 * There is a single kernel, C, within the conditional body which prints a message.
 *
 * A -> B [ C ]
 *
 */

// 第一种图的设计是 A → B [ C ]。A 写条件，B 做 IF 判断，C 是条件成立时才执行的核函数。
__global__ void ifGraphKernelA(char *dPtr, cudaGraphConditionalHandle handle)
{
    // In this example, condition is set if *dPtr is odd
    // 这里整个 grid 只有一个线程。线程 0 从显存读一个字节，取最低位得到奇偶性。
    // 输入 2 的二进制末两位是 10，按位与 01 得 0。输入 3 时末两位是 11，按位与 01 得 1。
    unsigned int value = *dPtr & 0x01;
    // 写入 handle 对应的图条件，供 B 判断。原来的 *dPtr 仍然是 2 或 3，两个存储位置要分开看。
    cudaGraphSetConditional(handle, value);
    printf("GPU: Handle set to %d\n", value);
}

// This kernel will only be executed if the condition is true
// C 的工作只有打印。若 IF 判假，GPU 跳过整个子图，连这一次核函数启动也省掉。
__global__ void ifGraphKernelC(void) { printf("GPU: Hello from the GPU! The condition was true.\n"); }

// Setup and launch the graph
void simpleIfGraph(void)
{
    // graph 保存节点与依赖，graphExec 是实例化后可重复启动的对象。
    // kernelNode 和 conditionalNode 分别标识父图中的 A 和 B，后面可以拿它们来连边。
    cudaGraph_t     graph;
    cudaGraphExec_t graphExec;
    cudaGraphNode_t kernelNode;
    cudaGraphNode_t conditionalNode;

    void *kernelArgs[2];

    // Allocate a byte of device memory to use as input
    char *dPtr;
    // dPtr 是主机变量，保存设备地址。分配在图外进行，两次启动都读同一地址，内容可由主机改写。
    checkCudaErrors(cudaMalloc((void **)&dPtr, 1));

    printf("simpleIfGraph: Building graph...\n");
    // 先建一张空图。这里的 0 是创建标志位，随后才逐个添加节点。
    cudaGraphCreate(&graph, 0);

    // Create conditional handle.
    cudaGraphConditionalHandle handle;
    // 句柄与这张图关联。这里没有指定每次启动的默认值，第一次判断前必须有节点写入条件。
    // 创建只取得句柄，真正写条件的是 GPU 执行 A 时调用的 cudaGraphSetConditional。
    cudaGraphConditionalHandleCreate(&handle, graph);

    // Use a kernel upstream of the conditional to set the handle value
    // 类型决定使用 cudaGraphNodeParams 中的哪个成员。这里填 kernel，下面创建 B 时改填 conditional。
    cudaGraphNodeParams params = {cudaGraphNodeTypeKernel};
    params.kernel.func         = (void *)ifGraphKernelA;
    // grid 和 block 的 x、y、z 都是 1，相当于 ifGraphKernelA<<<1, 1>>>(dPtr, handle)。
    params.kernel.blockDim.x = params.kernel.blockDim.y = params.kernel.blockDim.z = 1;
    params.kernel.gridDim.x = params.kernel.gridDim.y = params.kernel.gridDim.z = 1;
    // kernelArgs 按形参顺序存放主机端实参的地址。CUDA 从 &dPtr 拿到设备指针值，从 &handle 拿到句柄值。
    // 传给核函数的是这两个值。若把 dPtr 直接放进 kernelArgs[0]，就把设备地址当成了主机实参的地址。
    params.kernel.kernelParams                                                  = kernelArgs;
    kernelArgs[0]                                                               = &dPtr;
    kernelArgs[1]                                                               = &handle;
    // A 是父图起点。前驱数组为空、数量为 0，输出参数 kernelNode 接收新节点的句柄。
    checkCudaErrors(cudaGraphAddNode(&kernelNode, graph, NULL, NULL, 0, &params));

    // B 自己执行条件判断，不用给它填核函数或线程块大小。它与 A 引用同一个 handle。
    cudaGraphNodeParams cParams = {cudaGraphNodeTypeConditional};
    cParams.conditional.handle  = handle;
    cParams.conditional.type    = cudaGraphCondTypeIf;
    // size 是条件节点拥有的子图数。这里只有一个真分支，假时直接跳过。
    cParams.conditional.size    = 1;
    // 注意原例的第三个参数传了 &kernelNode，第五个参数 numDependencies 却是 0。
    // CUDA 按数量读取前驱，因此这行实际让 A、B 成为两个起点，不能保证 A 先写条件。
    // 要得到图示的 A → B，应传 &kernelNode, NULL, 1。中间的 NULL 表示使用默认的边属性。
    // 学习分支保留原调用，下文按补齐 A → B 后的语义推演。单看打印恰好正确无法验证依赖。
    checkCudaErrors(cudaGraphAddNode(&conditionalNode, graph, &kernelNode, NULL, 0, &cParams));

    // 成功添加 B 后，CUDA 通过 phGraph_out 返回可填充的子图。下标从 0 开始，这里只有 [0]。
    cudaGraph_t bodyGraph = cParams.conditional.phGraph_out[0];

    // Populate the body of the conditional node
    // bodyGraph 是容纳 C 的整张子图，bodyNode 是 C 这一个节点。子图可以装多个有依赖的节点。
    cudaGraphNode_t bodyNode;
    params.kernel.func         = (void *)ifGraphKernelC;
    // 复用描述 A 的参数结构，保留单线程配置。C 没有形参，所以要清掉原先指向两个实参的指针。
    params.kernel.kernelParams = nullptr;
    // C 是子图内的起点，局部前驱数写 0 合理。只有 B 选中这个子图，C 才有机会执行。
    checkCudaErrors(cudaGraphAddNode(&bodyNode, bodyGraph, NULL, NULL, 0, &params));

    // 父图和子图都填完后一起实例化。两轮输入共用这一个 graphExec，无需根据奇偶重新建图。
    checkCudaErrors(cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0));

    // Initialize device memory and launch the graph
    // cudaMemset 的后两个参数是每字节写入的值、字节数。在默认流上写 1 字节的 0，A 取最低位得 0。
    checkCudaErrors(cudaMemset(dPtr, 0, 1)); // Set dPtr to 0
    printf("Host: Launching graph with device memory set to 0\n");
    // 第二个参数 0 表示默认流。这次启动排在同一流的 memset 后面，按设计 B 判断为假，跳过 C。
    checkCudaErrors(cudaGraphLaunch(graphExec, 0));
    // CPU 在这里等当前设备此前提交的工作完成，再准备第二轮输入。这次等待无法替图内部补上 A → B。
    checkCudaErrors(cudaDeviceSynchronize());

    // Initialize device memory and launch the graph
    // 第二轮只修改同一个字节。A 读到 1，按设计 B 选择子图 0，C 打印一次。
    checkCudaErrors(cudaMemset(dPtr, 1, 1)); // Set dPtr to 1
    printf("Host: Launching graph with device memory set to 1\n");
    checkCudaErrors(cudaGraphLaunch(graphExec, 0));
    checkCudaErrors(cudaDeviceSynchronize());

    // Cleanup
    // 两次启动都已结束。先销毁可执行图，再销毁图及其条件子图。条件句柄随图管理。
    checkCudaErrors(cudaGraphExecDestroy(graphExec));
    checkCudaErrors(cudaGraphDestroy(graph));
    // dPtr 由图外的 cudaMalloc 分配，仍由调用者在最后一次使用完成后释放。
    checkCudaErrors(cudaFree(dPtr));

    printf("simpleIfGraph: Complete\n\n");
}

/*
 * Create a graph containing a single conditional while node.
 * The default value of the conditional variable is set to true, so this
 * effectively becomes a do-while loop as the conditional body will always
 * execute at least once. The body of the conditional contains 3 kernel nodes:
 * A [ B -> C -> D ]
 * Nodes B and C are just dummy nodes for demonstrative purposes. Node D
 * will decrement a device memory location and set the condition value to false
 * when the value reaches zero, terminating the loop.
 * In this example, stream capture is used to populate the conditional body.
 */

// This kernel will only be executed if the condition is true
// 这一例换了字母含义。父图只有一个 WHILE 节点 A，它的整个循环体是 B → C → D。
// B 和 C 各调用一次这个函数。即使两个节点使用同一个核函数，它们也是每轮的两次独立执行。
__global__ void doWhileEmptyKernel(void)
{
    printf("GPU: doWhileEmptyKernel()\n");
    return;
}

__global__ void doWhileLoopKernel(char *dPtr, cudaGraphConditionalHandle handle)
{
    // 一轮走到 D 时，唯一的线程先把显存中的计数减 1，再用新值判断。初值 3 对应 3 → 2 → 1 → 0。
    // 这里按正初值设计。若一开始给 0，仍会进入第一轮并先做减法，不能拿它表达“循环零次”。
    if (--(*dPtr) == 0) {
        // 只在减到 0 时关闭条件。前几轮不会写 handle，原来的 1 一直有效。
        cudaGraphSetConditional(handle, 0);
    }
    // 打印发生在递减之后。上面的初值 3 打印 2、1、0，最后的 0 也能看到。
    printf("GPU: counter = %d\n", *dPtr);
}

void simpleDoWhileGraph(void)
{
    cudaGraph_t     graph;
    cudaGraphExec_t graphExec;
    cudaGraphNode_t conditionalNode;

    // Allocate a byte of device memory to use as input
    char *dPtr;
    checkCudaErrors(cudaMalloc((void **)&dPtr, 1));

    printf("simpleDoWhileGraph: Building graph...\n");
    checkCudaErrors(cudaGraphCreate(&graph, 0));

    cudaGraphConditionalHandle handle;
    // cudaGraphCondAssignDefault 让每次启动整张图时把条件设为 1。每轮回到 WHILE 时保留上轮写入的值。
    // 因此首轮必进，行为类似 do-while。这里的 1 管“进不进”，下面写到 *dPtr 的 10 管“做几轮”。
    checkCudaErrors(cudaGraphConditionalHandleCreate(&handle, graph, 1, cudaGraphCondAssignDefault));

    cudaGraphNodeParams cParams = {cudaGraphNodeTypeConditional};
    cParams.conditional.handle  = handle;
    // WHILE 在进入循环体前检查条件，每次整个子图完成后再检查。只要仍为非零，就重复执行这个子图。
    cParams.conditional.type    = cudaGraphCondTypeWhile;
    cParams.conditional.size    = 1;
    // 这里的前驱数 0 合理。父图只有 A，条件由启动时的默认值初始化，无需先执行另一个节点。
    checkCudaErrors(cudaGraphAddNode(&conditionalNode, graph, NULL, NULL, 0, &cParams));

    // size 为 1，所以只有一张循环体子图。每轮按相同顺序执行其中三个节点。
    cudaGraph_t bodyGraph = cParams.conditional.phGraph_out[0];

    cudaStream_t captureStream;
    checkCudaErrors(cudaStreamCreate(&captureStream));

    // BeginCaptureToGraph 把随后提交的任务录入已有的 bodyGraph。两个空指针和 0 表示没有初始前驱。
    // Global 是捕获期间对潜在不安全操作的限制范围。被录入的三个核函数都显式指定了 captureStream。
    checkCudaErrors(
        cudaStreamBeginCaptureToGraph(captureStream, bodyGraph, nullptr, nullptr, 0, cudaStreamCaptureModeGlobal));
    // 现在 CPU 只录制一轮 B → C → D。同一条流给出先后顺序，录制期间不会打印，更不会提前把计数减掉。
    doWhileEmptyKernel<<<1, 1, 0, captureStream>>>();
    doWhileEmptyKernel<<<1, 1, 0, captureStream>>>();
    doWhileLoopKernel<<<1, 1, 0, captureStream>>>(dPtr, handle);
    // 结束录制。已有 bodyGraph 句柄，所以这里无需再用输出参数接收图。
    checkCudaErrors(cudaStreamEndCapture(captureStream, nullptr));
    // 录制流完成了建图任务，可以销毁。真正运行时，下面把整张父图提交给默认流。
    checkCudaErrors(cudaStreamDestroy(captureStream));

    checkCudaErrors(cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0));

    // Initialize device memory and launch the graph
    // 10 写入一个字节。第 1 轮 D 把 10 改成 9，条件仍为 1。第 10 轮把 1 改成 0，条件也变为 0。
    checkCudaErrors(cudaMemset(dPtr, 10, 1)); // Set dPtr to 10
    printf("Host: Launching graph with loop counter set to 10\n");
    // CPU 只启动一次图。GPU 共执行 10 轮，每轮打印两次占位信息和一次计数，计数依次为 9 到 0。
    checkCudaErrors(cudaGraphLaunch(graphExec, 0));
    // CPU 在图外等所有轮次做完。轮与轮之间的判断在设备上完成，主机无需轮询 dPtr。
    checkCudaErrors(cudaDeviceSynchronize());

    // Cleanup
    checkCudaErrors(cudaGraphExecDestroy(graphExec));
    checkCudaErrors(cudaGraphDestroy(graph));
    checkCudaErrors(cudaFree(dPtr));

    printf("simpleDoWhileGraph: Complete\n\n");
}

/*
 * Create a graph containing a conditional while loop using stream capture.
 * This demonstrates how to insert a conditional node into a stream which is
 * being captured. The graph consists of a kernel node, A, followed by a
 * conditional while node, B, followed by a kernel node, D. The conditional
 * body is populated by a single kernel node, C:
 *
 * A -> B [ C ] -> D
 *
 * The same kernel will be used for both nodes A and C. This kernel will test
 * a device memory location and set the condition when the location is non-zero.
 * We must run the kernel before the loop as well as inside the loop in order
 * to behave like a while loop as opposed to a do-while loop. We need to evaluate
 * the device memory location before the conditional node is evaluated in order
 * to set the condition variable properly. Because we're using a kernel upstream
 * of the conditional node, there is no need to use the handle default value to
 * initialize the conditional value.
 */

// 这一例的父图是 A → B [ C ] → D。A 和 C 调用同一个函数，A 在循环外，只有 C 会跟着 WHILE 重复。
__global__ void capturedWhileKernel(char *dPtr, cudaGraphConditionalHandle handle)
{
    // 和前一例相反，线程 0 先打印旧值。若输入 3，A 打印 3，随后两轮 C 分别打印 2、1。
    printf("GPU: counter = %d\n", *dPtr);
    // 先检查再减，保证输入为 0 时仍然是 0。输入为 1 时，A 已把它减为 0，不再需要执行 C。
    if (*dPtr) {
        (*dPtr)--;
    }
    // 每次都写入递减后的值，包括 0。WHILE 把任何非零值都当真，所以 3 这组的条件依次为 2、1、0。
    // 最后一轮 C 把 1 改为 0，B 结束循环，没有下一次 C 负责打印这个 0。
    cudaGraphSetConditional(handle, *dPtr);
}

// D 在父图中。无论 C 重复多少次，甚至一次也不执行，B 完成后 D 都只执行一次。
__global__ void capturedWhileEmptyKernel(void)
{
    printf("GPU: capturedWhileEmptyKernel()\n");
    return;
}

void capturedWhileGraph(void)
{
    cudaGraph_t     graph;
    cudaGraphExec_t graphExec;

    // status 表示流现在是否在捕获。dependencies 和 numDependencies 描述下一项流操作应等待的节点集合。
    // 节点数组由 CUDA 管理，下一次修改捕获状态前就应使用查询结果。调用者无需 free 该数组。
    cudaStreamCaptureStatus status;
    const cudaGraphNode_t  *dependencies;
    size_t                  numDependencies;

    // Allocate a byte of device memory to use as input
    char *dPtr;
    checkCudaErrors(cudaMalloc((void **)&dPtr, 1));

    printf("capturedWhileGraph: Building graph...\n");
    cudaStream_t captureStream;
    checkCudaErrors(cudaStreamCreate(&captureStream));

    // 这次先从空的父图开始录制，稍后用普通建图 API 插入 B，最后再录制 B 内部的子图。
    checkCudaErrors(cudaStreamBeginCapture(captureStream, cudaStreamCaptureModeGlobal));

    // Obtain the handle of the graph
    // 第一次查询要拿到正在捕获的 graph，才能把条件句柄建在同一张图中。此刻还没有前驱，数量为 0。
    checkCudaErrors(
        cudaStreamGetCaptureInfo(captureStream, &status, NULL, &graph, &dependencies, NULL, &numDependencies));

    // Create the conditional handle
    cudaGraphConditionalHandle handle;
    // 这里省去默认值，因为每次都会先运行 A 写入条件。下面建立 A → B 的依赖是这个前提成立的关键。
    checkCudaErrors(cudaGraphConditionalHandleCreate(&handle, graph));

    // Insert kernel node A
    // 录下 A。运行时 A 既检查输入，也消耗一次计数，所以循环体执行次数比正初值少一次。
    capturedWhileKernel<<<1, 1, 0, captureStream>>>(dPtr, handle);

    // Obtain the handle for node A
    // 第二次查询要拿到下一项操作的前驱。刚录完 A，本例 dependencies[0] 指向 A，numDependencies 为 1。
    // 若有多条流汇合，前驱可能不止一个，所以下面把数组和实际个数一起传给 cudaGraphAddNode。
    checkCudaErrors(
        cudaStreamGetCaptureInfo(captureStream, &status, NULL, &graph, &dependencies, NULL, &numDependencies));

    // Insert conditional node B
    cudaGraphNode_t     conditionalNode;
    cudaGraphNodeParams cParams = {cudaGraphNodeTypeConditional};
    cParams.conditional.handle  = handle;
    cParams.conditional.type    = cudaGraphCondTypeWhile;
    // size = 1 表示 B 有一张循环体子图。下一行的 numDependencies = 1 则表示 B 只等 A。
    cParams.conditional.size    = 1;
    // 手动把 B 加到父图，并让 B 等 A 执行完、条件写好后再判断。这样建立了 A → B。
    checkCudaErrors(cudaGraphAddNode(&conditionalNode, graph, dependencies, NULL, numDependencies, &cParams));

    // 先记下空的循环体句柄。在结束父图的流捕获之后，再给这张子图填入 C。
    cudaGraph_t bodyGraph = cParams.conditional.phGraph_out[0];

    // Update stream capture dependencies to account for the node we manually added
    // 这一步决定谁等 B。刚才直接往 graph 加节点，captureStream 记录的前驱还停留在 A。
    // cudaStreamSetCaptureDependencies 将流的前驱集合从 {A} 替换成 {B}，随后录制 D 才会得到 B → D。
    // 若省略，图中会有 A → B 和 A → D。二者都等 A，但没有边要求 D 等到循环结束。
    checkCudaErrors(cudaStreamUpdateCaptureDependencies(
        captureStream, &conditionalNode, NULL, 1, cudaStreamSetCaptureDependencies));

    // Insert kernel node D
    // D 录在父图的 captureStream 上。它等待的是整个 B，包括 C 执行的最后一轮。
    capturedWhileEmptyKernel<<<1, 1, 0, captureStream>>>();

    // 结束捕获并取回父图。到这里只确定了 A → B → D 的顺序，尚未启动任何图。
    checkCudaErrors(cudaStreamEndCapture(captureStream, &graph));
    checkCudaErrors(cudaStreamDestroy(captureStream));

    // Populate conditional body graph using stream capture
    // 另一条流只负责把任务录进已有的 bodyGraph。两条流各自完成建图任务，运行时无需再让它们互等。
    cudaStream_t bodyStream;
    checkCudaErrors(cudaStreamCreate(&bodyStream));

    // 这张子图里还没有节点，初始前驱数量为 0。是否进入子图由父图的 B 决定。
    checkCudaErrors(
        cudaStreamBeginCaptureToGraph(bodyStream, bodyGraph, nullptr, nullptr, 0, cudaStreamCaptureModeGlobal));

    // Insert kernel node C
    // 虽然 CPU 先录 D 再录 C，但 C 属于 B 的循环体，所以执行顺序由图结构决定。
    // 初值 3 时，A 打印 3 并写入 2，C 打印 2 并写入 1，再打印 1 并写入 0，最后 D 才执行。
    capturedWhileKernel<<<1, 1, 0, bodyStream>>>(dPtr, handle);
    checkCudaErrors(cudaStreamEndCapture(bodyStream, nullptr));
    checkCudaErrors(cudaStreamDestroy(bodyStream));

    // 现在子图也已填充，实例化一次就能用两组不同输入验证“跳过循环”和“多轮循环”。
    checkCudaErrors(cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0));

    // Initialize device memory and launch the graph
    // Device memory is zero, so the conditional node will not execute
    // 准确地说，B 仍要判断一次。A 打印 0 并写入条件 0，B 跳过 C，随后 D 打印一次收尾信息。
    checkCudaErrors(cudaMemset(dPtr, 0, 1)); // Set dPtr to 0
    printf("Host: Launching graph with loop counter set to 0\n");
    checkCudaErrors(cudaGraphLaunch(graphExec, 0));
    checkCudaErrors(cudaDeviceSynchronize());

    // Initialize device memory and launch the graph
    // 初值 10 时，A 打印 10 并写入 9。C 打印 9 到 1 共九次，最后条件为 0，D 执行一次。
    // 日志里十行 counter 来自 A 一次和 C 九次。前一例的十行都来自循环体内的 D。
    checkCudaErrors(cudaMemset(dPtr, 10, 1)); // Set dPtr to 10
    printf("Host: Launching graph with loop counter set to 10\n");
    checkCudaErrors(cudaGraphLaunch(graphExec, 0));
    checkCudaErrors(cudaDeviceSynchronize());

    // Cleanup
    // 输入由两次图启动共用，第二次同步已经等到 D 完成，此时才能安全释放这一个字节。
    checkCudaErrors(cudaGraphExecDestroy(graphExec));
    checkCudaErrors(cudaGraphDestroy(graph));
    checkCudaErrors(cudaFree(dPtr));

    printf("capturedWhileGraph: Complete\n\n");
}

/*
 * Create a graph containing two nodes.
 * The first node, A, is a kernel and the second node, B, is a conditional IF node containing two graphs.
 * The first graph within the conditional will be executed when the condition is true, while the second
 * graph will be executed when the conditional is false.
 * The kernel sets the condition variable to true if a device memory location
 * contains an odd number. Otherwise the condition variable is set to false.
 * There is a single kernel(C & D) within each conditional body which prints a message.
 *
 * A -> B [ C | D ]
 *
 * This example requires CUDA >= 12.8.
 */

// This kernel will only be executed if the condition is false
// 回到 IF 示例的命名。C 表示真分支，新增的 D 表示假分支。两个分支都只打印一行。
__global__ void ifGraphKernelD(void) { printf("GPU: Hello from the GPU! The condition was false.\n"); }

// Setup and launch the graph
// 对比 simpleIfGraph，只需重点看 size 和 phGraph_out 的两个下标，A 的奇偶判断完全复用。
void simpleIfElseGraph(void)
{
    cudaGraph_t     graph;
    cudaGraphExec_t graphExec;
    cudaGraphNode_t kernelNode;
    cudaGraphNode_t conditionalNode;

    void *kernelArgs[2];

    // Allocate a byte of device memory to use as input
    char *dPtr;
    checkCudaErrors(cudaMalloc((void **)&dPtr, 1));

    printf("simpleIfElseGraph: Building graph...\n");
    cudaGraphCreate(&graph, 0);

    // Create conditional handle.
    cudaGraphConditionalHandle handle;
    // 仍然由上游 A 设置条件，未指定默认值。需要用一条依赖边保证判断发生在写入之后。
    cudaGraphConditionalHandleCreate(&handle, graph);

    // Use a kernel upstream of the conditional to set the handle value
    // 实参仍是设备地址和条件句柄。输入 2 和 3 经 ifGraphKernelA 分别得到条件 0 和 1。
    cudaGraphNodeParams params = {cudaGraphNodeTypeKernel};
    params.kernel.func         = (void *)ifGraphKernelA;
    params.kernel.blockDim.x = params.kernel.blockDim.y = params.kernel.blockDim.z = 1;
    params.kernel.gridDim.x = params.kernel.gridDim.y = params.kernel.gridDim.z = 1;
    params.kernel.kernelParams                                                  = kernelArgs;
    kernelArgs[0]                                                               = &dPtr;
    kernelArgs[1]                                                               = &handle;
    checkCudaErrors(cudaGraphAddNode(&kernelNode, graph, NULL, NULL, 0, &params));

    cudaGraphNodeParams cParams = {cudaGraphNodeTypeConditional};
    cParams.conditional.handle  = handle;
    // IF/ELSE 仍使用 cudaGraphCondTypeIf。size 从 1 变成 2 后，判假时也有子图可以执行。
    cParams.conditional.type    = cudaGraphCondTypeIf;
    cParams.conditional.size    = 2; // Set size to 2 to indicate an ELSE graph will be used
    // 原例这里同样漏了 A → B。第五个参数 0 意味着不读前驱数组，若要等 A 应传 1。
    // 两张子图、一个前驱是两个独立的数量。这里不能因为 size 为 2 就读取两个前驱。
    checkCudaErrors(cudaGraphAddNode(&conditionalNode, graph, &kernelNode, NULL, 0, &cParams));

    // IF 的下标 0 对应真分支。即使条件值为 1，也应当选 [0] 里的 C。
    cudaGraph_t bodyGraph = cParams.conditional.phGraph_out[0];

    // Populate the body of the first graph in the conditional node, executed if the condition is true
    cudaGraphNode_t trueBodyNode;
    params.kernel.func         = (void *)ifGraphKernelC;
    params.kernel.kernelParams = nullptr;
    // trueBodyNode 属于子图 0。子图内只有 C，局部前驱为空。
    checkCudaErrors(cudaGraphAddNode(&trueBodyNode, bodyGraph, NULL, NULL, 0, &params));

    // Populate the body of the second graph in the conditional node, executed if the condition is false
    // 切换到子图 1，判假时只执行这里的 D。两次给 bodyGraph 赋值只是让局部变量指向不同子图。
    bodyGraph = cParams.conditional.phGraph_out[1];

    cudaGraphNode_t falseBodyNode;
    params.kernel.func         = (void *)ifGraphKernelD;
    params.kernel.kernelParams = nullptr;
    // D 和 C 分属两张子图，不需要在它们之间连边。一次 IF 判断只选择其中一张。
    checkCudaErrors(cudaGraphAddNode(&falseBodyNode, bodyGraph, NULL, NULL, 0, &params));

    checkCudaErrors(cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0));

    // Initialize device memory and launch the graph
    // 按 A → B 的设计，输入 0 得到条件 0。单分支 IF 会跳过，这里改为执行子图 1 的 D。
    checkCudaErrors(cudaMemset(dPtr, 0, 1)); // Set dPtr to 0
    printf("Host: Launching graph with device memory set to 0\n");
    checkCudaErrors(cudaGraphLaunch(graphExec, 0));
    checkCudaErrors(cudaDeviceSynchronize());

    // Initialize device memory and launch the graph
    // 第二轮输入 1，条件为真，执行子图 0 的 C。这两次启动共用包含两条分支的 graphExec。
    checkCudaErrors(cudaMemset(dPtr, 1, 1)); // Set dPtr to 1
    printf("Host: Launching graph with device memory set to 1\n");
    checkCudaErrors(cudaGraphLaunch(graphExec, 0));
    checkCudaErrors(cudaDeviceSynchronize());

    // Cleanup
    checkCudaErrors(cudaGraphExecDestroy(graphExec));
    checkCudaErrors(cudaGraphDestroy(graph));
    checkCudaErrors(cudaFree(dPtr));

    printf("simpleIfElseGraph: Complete\n\n");
}

/*
 * Create a graph containing two nodes.
 * The first node, A, is a kernel and the second node, B, is a conditional SWITCH node containing four graphs.
 * The nth graph within the conditional will be executed when the condition is n. If conditional >= n,
 * no graph will be executed.
 * Kernel A sets the condition variable to the value stored in a device memory location.
 * This device location is updated from the host with each launch to demonstrate the behavior.
 * There is a single kernel(nodes C, D, E and F) within each conditional body which prints a message.
 *
 * A -> B [ C | D | E | F ]
 *
 * This example requires CUDA >= 12.8.
 */

// SWITCH 与 IF 的主要区别在 A 如何写入条件，以及 B 如何解释这个数。
__global__ void switchGraphKernelA(char *dPtr, cudaGraphConditionalHandle handle)
{
    // 取整个输入值，保留下标信息。若也写成 *dPtr & 1，输入 2 会变成 0，就无法选到子图 2。
    unsigned int value = *dPtr;
    cudaGraphSetConditional(handle, value);
    printf("GPU: Handle set to %d\n", value);
}

// C、D、E、F 分别属于四张独立的子图。给它们起不同名字是为了在日志中认出选中了哪一张。
__global__ void switchGraphKernelC(void) { printf("GPU: Hello from switchGraphKernelC(), running on the GPU!\n"); }

__global__ void switchGraphKernelD(void) { printf("GPU: Hello from switchGraphKernelD(), running on the GPU!\n"); }

__global__ void switchGraphKernelE(void) { printf("GPU: Hello from switchGraphKernelE(), running on the GPU!\n"); }

__global__ void switchGraphKernelF(void) { printf("GPU: Hello from switchGraphKernelF(), running on the GPU!\n"); }

// Setup and launch the graph
void simpleSwitchGraph(void)
{
    cudaGraph_t     graph;
    cudaGraphExec_t graphExec;
    cudaGraphNode_t kernelNode;
    cudaGraphNode_t conditionalNode;

    void *kernelArgs[2];

    // Allocate a byte of device memory to use as input
    char *dPtr;
    checkCudaErrors(cudaMalloc((void **)&dPtr, 1));

    printf("simpleSwitchGraph: Building graph...\n");
    cudaGraphCreate(&graph, 0);

    // Create conditional handle.
    cudaGraphConditionalHandle handle;
    // 同样没有默认值，每次都要先由 switchGraphKernelA 写入本轮的选择值。
    cudaGraphConditionalHandleCreate(&handle, graph);

    // Use a kernel upstream of the conditional to set the handle value
    cudaGraphNodeParams params = {cudaGraphNodeTypeKernel};
    // 仍用一个线程，A 读显存中的单字节值，写入与 B 共享的条件句柄。
    params.kernel.func         = (void *)switchGraphKernelA;
    params.kernel.blockDim.x = params.kernel.blockDim.y = params.kernel.blockDim.z = 1;
    params.kernel.gridDim.x = params.kernel.gridDim.y = params.kernel.gridDim.z = 1;
    params.kernel.kernelParams                                                  = kernelArgs;
    kernelArgs[0]                                                               = &dPtr;
    kernelArgs[1]                                                               = &handle;
    checkCudaErrors(cudaGraphAddNode(&kernelNode, graph, NULL, NULL, 0, &params));

    cudaGraphNodeParams cParams = {cudaGraphNodeTypeConditional};
    cParams.conditional.handle  = handle;
    // SWITCH 直接用条件值作从 0 开始的下标。size 为 4，合法下标只有 0、1、2、3。
    cParams.conditional.type    = cudaGraphCondTypeSwitch;
    cParams.conditional.size    = 4;
    // 原例第三处缺边。这里的 0 也应改为 1 才能保证先 A 后 B，和四张子图的数量无关。
    checkCudaErrors(cudaGraphAddNode(&conditionalNode, graph, &kernelNode, NULL, 0, &cParams));

    // Populate the four graph bodies within the SWITCH conditional graph
    // 四次调用复用 bodyNode 这个输出变量。前一次加好的节点已经存入对应子图，不会被下一次覆盖。
    cudaGraphNode_t bodyNode;
    // 四个分支都不带参数，共用相同的单线程配置，每次只切换核函数和目标子图。
    params.kernel.kernelParams = nullptr;
    params.kernel.func         = (void *)switchGraphKernelC;
    checkCudaErrors(cudaGraphAddNode(&bodyNode, cParams.conditional.phGraph_out[0], NULL, NULL, 0, &params));
    params.kernel.func = (void *)switchGraphKernelD;
    checkCudaErrors(cudaGraphAddNode(&bodyNode, cParams.conditional.phGraph_out[1], NULL, NULL, 0, &params));
    // 以输入 2 为例。按设计 A 写入 2，B 直接选择 phGraph_out[2]，只有 E 会打印。
    params.kernel.func = (void *)switchGraphKernelE;
    checkCudaErrors(cudaGraphAddNode(&bodyNode, cParams.conditional.phGraph_out[2], NULL, NULL, 0, &params));
    params.kernel.func = (void *)switchGraphKernelF;
    checkCudaErrors(cudaGraphAddNode(&bodyNode, cParams.conditional.phGraph_out[3], NULL, NULL, 0, &params));

    checkCudaErrors(cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0));

    // CPU 在图外循环五次，依次改变输入并启动同一张图。按 A → B 的设计，前四次分别运行 C、D、E、F。
    // 第五次输入 4，A 仍会打印条件值。没有下标 4，也没有额外的默认分支，B 跳过全部子图。
    for (char i = 0; i < 5; i++) {
        // Initialize device memory and launch the graph
        checkCudaErrors(cudaMemset(dPtr, i, 1));
        printf("Host: Launching graph with device memory set to %d\n", i);
        checkCudaErrors(cudaGraphLaunch(graphExec, 0));
        // 等待本轮完成再进入下一轮，便于把每条 GPU 日志与上面的输入对应起来。
        checkCudaErrors(cudaDeviceSynchronize());
    }

    // Cleanup
    checkCudaErrors(cudaGraphExecDestroy(graphExec));
    checkCudaErrors(cudaGraphDestroy(graph));
    checkCudaErrors(cudaFree(dPtr));

    printf("simpleSwitchGraph: Complete\n\n");
}

int main(int argc, char **argv)
{
    // 先用 Samples 的辅助函数选择当前设备。五个函数各自建图、启动、等待并清理，互不共用句柄。
    int device = findCudaDevice(argc, (const char **)argv);

    int driverVersion = 0;

    // 这里查询驱动支持的 CUDA 版本，编码为主版本 × 1000 + 次版本 × 10。例子中 13020 表示 13.2。
    // 它与 nvcc 的编译器版本、显卡的计算能力是三个不同的量。编译时仍需有声明这些接口的工具包。
    cudaDriverGetVersion(&driverVersion);
    printf("Driver version is: %d.%d\n", driverVersion / 1000, (driverVersion % 100) / 10);

    // 第一道检查要求至少 12.3，满足后运行单分支 IF 和两种 WHILE。
    if (driverVersion < 12030) {
        printf("Skipping execution as driver does not support Graph Conditional Nodes\n");
        return 0;
    }

    // 先看 A 写条件、B 选分支，再比较两种 WHILE 的第一次判断分别依靠默认值和前置核函数。
    simpleIfGraph();
    simpleDoWhileGraph();
    capturedWhileGraph();

    // 第二道检查要求至少 12.8。两个跳过路径都返回 0，确认覆盖范围时还要看日志中有哪些 Complete。
    if (driverVersion < 12080) {
        printf("Skipping execution as driver does not support if/else and switch type Graph Conditional Nodes\n");
        return 0;
    }

    // 最后对照 IF/ELSE 的真假分支与 SWITCH 的整数下标。
    simpleIfElseGraph();
    simpleSwitchGraph();

    return 0;
}
