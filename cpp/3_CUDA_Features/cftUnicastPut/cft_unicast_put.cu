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

/*
 * Unicast point-to-point data movement with Compute Fabric Transport (CFT)
 * logical endpoints.
 *
 * MPI example on a ring: rank r sends to (r+1)%N and receives from (r-1+N)%N.
 * Default mode uses plain fabric puts; a separate one-thread kernel then flags the
 * send neighbor over the same endpoint and waits on the receive neighbor's flag.
 * Pass --counted for counted fabric puts and a counter which counts bytes arrival
 * for receive completion.
 */

#include <cassert>
#include <climits>
#include <cstddef>
#include <cuda.h>
#include <cuda/atomic>
#include <cuda/ptx>
#include <cuda_awbarrier_helpers.h>
#include <cuda_runtime.h>
#include <memory>
#include <mpi.h>
#include <numeric>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#ifndef EXIT_WAIVED
#define EXIT_WAIVED 2
#endif

#define MPI_CHECK(cmd)                                                     \
    do {                                                                   \
        int e = cmd;                                                       \
        if (e != MPI_SUCCESS) {                                            \
            printf("Failed: MPI error %s:%d '%d'\n", __FILE__, __LINE__, e); \
            exit(EXIT_FAILURE);                                            \
        }                                                                  \
    } while (0)

static void checkCuda(CUresult result, const char *func, const char *file, int line)
{
    if (result != CUDA_SUCCESS) {
        const char *name = nullptr;
        cuGetErrorName(result, &name);
        fprintf(stderr,
                "CUDA driver error at %s:%d code=%d(%s) \"%s\"\n",
                file,
                line,
                static_cast<int>(result),
                name ? name : "<unknown>",
                func);
        exit(EXIT_FAILURE);
    }
}

static void checkCuda(cudaError_t result, const char *func, const char *file, int line)
{
    if (result != cudaSuccess) {
        fprintf(stderr,
                "CUDA runtime error at %s:%d code=%d(%s) \"%s\"\n",
                file,
                line,
                static_cast<int>(result),
                cudaGetErrorName(result),
                func);
        exit(EXIT_FAILURE);
    }
}

#define checkCudaErrors(val) checkCuda((val), #val, __FILE__, __LINE__)

// Round value up to the next multiple of alignment (alignment need not be a power of two).
// 建议先从 main 跟踪三个 MPI 进程的环形关系，再分别读默认的两个核函数和 --counted 的单核函数。
// 下面固定 myRank=1。它向 2 发送、从 0 接收，收与发使用不同方向的邻居。
constexpr size_t alignUp(size_t value, size_t alignment)
{
    return (value + alignment - 1) / alignment * alignment;
}

// 查询导入端点的就绪状态。端点可以被引用，与本批数据已经传完、下游已经消费是不同的条件。
void waitForEndpointReady(CUlogicalEndpointId leId)
{
    while (true) {
        int ready = 0;
        checkCudaErrors(cuLogicalEndpointQuery(leId, 1, &ready));
        if (ready > 0)
            break;
    }
}

// 每块发送 8192 字节，即 2048 个 int。默认共 100 个块，因此每个进程有 819200 个有效数据字节。
static constexpr uint32_t FABRIC_CHUNK_SIZE = 8192;
// A b128 fabric put moves 16 bytes at a time, and mbarrier complete_tx::16B
// counts transferred bytes in 16-byte units. So an expected-tx count is always
// the byte count divided by this granularity.
// 本块 mbarrier 的传输计数以 16 字节为单位。发一个数据块对应 512 个单位，发一次标志对应 1 个单位。
static constexpr uint32_t FABRIC_TX_GRANULARITY_BYTES = 16;
// Sync region placed after the payload on a 256-byte boundary, reused per mode:
//   default : a 16-byte inter-GPU flag that the receive neighbor sets with a
//             fabric put (b128 puts move 16 bytes at a time).
//   --counted : an 8-byte delivered-byte counter.
// 两条路径共用数据区后的同步区域。默认模式写入 16 字节的通知，计数模式使用其中 8 字节的累计计数器。
static constexpr size_t INTER_GPU_FLAG_BYTES = 16;
static constexpr size_t SYNC_REGION_BYTES    = 16; // max of counter (8B) and flag (16B)
// The counter targeted by counted fabric puts must be 256-byte aligned, so the
// whole sync region is placed on a 256-byte boundary.
static constexpr size_t SYNC_REGION_ALIGN_BYTES = 256;
static constexpr int    WARP_SIZE               = 32;

#ifndef NDEBUG
// Debug builds: cap spin-waits at 30 s so a stuck fabric op prints instead of hanging.
static constexpr uint64_t CFT_WAIT_TIMEOUT_NS = 30ULL * 1000 * 1000 * 1000;

inline __device__ uint64_t readGlobalTimerNs()
{
    uint64_t t = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
#endif

// Spin while pred() is true. Returns true when pred() becomes false; in debug
// builds returns false after CFT_WAIT_TIMEOUT_NS and prints `what` to identify
// the stall. Release builds spin forever. Caller must handle false (e.g. __trap()).
// pred 为真表示还要等。调试版本约 30 秒后报告超时，返回 false 后调用者执行 __trap()。
// 定义 NDEBUG 后没有这段超时保护；若参与者未按约定发送，等待条件可能长期无法满足。
template <typename Predicate>
inline __device__ bool waitWithDebugTimeout(Predicate &&pred, const char *what)
{
#ifndef NDEBUG
    uint64_t start = readGlobalTimerNs();
    while (pred()) {
        uint64_t now = readGlobalTimerNs();
        if (now - start > CFT_WAIT_TIMEOUT_NS) {
            printf("%s timeout after %llu ns (block=%u)\n", what, (unsigned long long)(now - start), blockIdx.x);
            return false;
        }
    }
#else
    (void)what;
    while (pred()) {
    }
#endif
    return true;
}

// Decode and print the fabric errors captured in the mbarrier's report value.
// Decode it with cudaFabricOpStatusSourceMbarrierV1: first query the error count, then
// retrieve each decoded error. Call this only when the report predicate is set.
// 屏障阶段结束后还要检查错误报告。此函数解析并打印状态。发生部分传输时不能直接把整个计数请求重发，
// 否则同一部分可能重复计入接收端累计值。
inline __device__ void reportFabricError(uint8_t *reportValue, uint64_t offset)
{
    const unsigned long long off      = offset;
    unsigned int             errCount = 0;
    if (cudaFabricOpErrorStatusCount(reportValue, cudaFabricOpStatusSourceMbarrierV1, &errCount) != cudaSuccess) {
        printf("cudaFabricOpErrorStatusCount failed at offset %llu\n", off);
        return;
    }
    for (unsigned int i = 0; i < errCount; ++i) {
        cudaFabricOpStatusInfo info = cudaFabricOpStatusInfoSuccess;
        if (cudaFabricOpErrorStatusGet(reportValue, cudaFabricOpStatusSourceMbarrierV1, i, &info) == cudaSuccess) {
            printf("fabric put error[%u/%u] at offset %llu: status=%d\n", i, errCount, off, (int)info);
        }
        else {
            printf("cudaFabricOpErrorStatusGet failed for error[%u/%u] at offset %llu\n", i, errCount, off);
        }
    }
}

// Each block sends one FABRIC_CHUNK_SIZE slice to the peer's logical endpoint (putLeId).
// blockIdx.x selects the chunk: offset = blockIdx.x * FABRIC_CHUNK_SIZE. Launch
// gridDim.x = totalBytes / FABRIC_CHUNK_SIZE so every chunk is covered by one block.
//
// expectedBytes is how many bytes this rank expects to receive (tracked in our
// local counter by the peer's puts).
// --counted 同时处理两个方向。putLeId 和 counterOffset 指向下游，counterPtr 指向本卡供上游更新的计数器。
__global__ void cftTryPutCountedKernel(uint32_t  putLeId,
                                       uint64_t  counterOffset,
                                       int       myRank,
                                       uint64_t *counterPtr,
                                       uint64_t  expectedBytes)
{
    constexpr int elems = FABRIC_CHUNK_SIZE / sizeof(int);
    __shared__ alignas(16) int smemBuf[elems];
    __shared__ __mbarrier_t putBar;

    // 每个块各有一个 putBar，只有线程 0 负责提交并到达。其余线程仍须参与填数和后面的块内同步。
    if (threadIdx.x == 0) {
        cuda::ptx::mbarrier_init(cuda::ptx::layout_v1, &putBar, 1);
    }

    // Fill shared memory with a rank-tagged pattern before streaming it to the peer.
    // 每块一个 warp，线程 6 从 6 开始每次加 32，第 17 次取到 i=518。rank 1 填入 1×2048+518=2566。
    for (int i = threadIdx.x; i < elems; i += blockDim.x) {
        smemBuf[i] = myRank * elems + i;
    }
    // 等所有线程把自己的位置写好。接下来只有线程 0 发送，但需要让传输机制读到整个块的共享数据。
    __syncthreads();

    // Thread 0 issues one counted fabric put for this block's chunk.
    if (threadIdx.x == 0) {
        // 不同块选择不同的数据偏移。块 4 从 4×8192=32768 字节开始。所有块共用同一个远端 counterOffset。
        const uint64_t offset = blockIdx.x * FABRIC_CHUNK_SIZE;
        // Make the staged shared-memory source visible to the async proxy before the put reads it.
        // 块级同步协调线程，代理栅栏处理普通共享内存写入与异步传输读取之间的可见性。
        cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
        // 一次请求指明远端端点、数据偏移、计数器偏移、本地共享缓冲区和大小。接收方计的是到达的字节数。
        cuda::ptx::fabric_try_put_counted(cuda::ptx::space_shared,
                                          cuda::ptx::sem_relaxed,
                                          cuda::ptx::scope_sys,
                                          putLeId,
                                          offset,
                                          counterOffset,
                                          smemBuf,
                                          FABRIC_CHUNK_SIZE,
                                          &putBar);
        cuda::ptx::fabric_submit();
        // 本地到达 1 次，并登记 8192/16=512 个传输计数单位。不要拿这个数字和远端应收到的 819200 字节比较。
        cuda::ptx::mbarrier_arrive_expect_tx(cuda::ptx::sem_relaxed,
                                             cuda::ptx::scope_cta,
                                             cuda::ptx::space_shared,
                                             &putBar,
                                             (FABRIC_CHUNK_SIZE / FABRIC_TX_GRANULARITY_BYTES));
        // Spin while the barrier's phase hasn't flipped yet. The report outputs
        // are only valid once the barrier completes, so inspect them afterward.
        bool    isReportSeen = false;
        uint8_t reportValue  = 0;
        // 等待本块本次提交完成。若有错误状态，再根据 reportValue 和本块偏移定位请求。
        bool    complete     = waitWithDebugTimeout(
            [&]() {
                return !cuda::ptx::mbarrier_try_wait_parity(cuda::ptx::mbarrier_phase_primary,
                                                            cuda::ptx::sem_relaxed,
                                                            cuda::ptx::scope_cta,
                                                            isReportSeen,
                                                            reportValue,
                                                            &putBar,
                                                            /*phaseParity=*/0);
            },
            "cftTryPutCountedKernel: mbarrier try_wait parity");
        if (!complete) {
            __trap();
        }
        if (isReportSeen) {
            reportFabricError(&reportValue, offset);
        }
    }
    // Block 0 waits until our receive byte counter reaches expectedBytes. System
    // scope is required because the peer's counted fabric puts update this
    // counter in our fabric-bound memory, not via threads in this CTA.
    // A relaxed load suffices: the fabric-proxy is a strong proxy in the PTX
    // memory model, so fabric-delivered writes are eventually observable
    // 只有块 0 的线程 0 等上游发给自己的字节总量。同卡其他块可继续发送；CPU 最后还要等整个核函数结束。
    // 中间值只给出累计到达量，没有说明具体哪些区间已到。计数依赖初值为零、发送总量正确、每段恰好发送一次。
    // 单卡模拟特意漏发块 0、重发块 4，最终计数仍是 819200，逐项检查却发现 2048 个错误。
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        cuda::atomic_ref<uint64_t, cuda::thread_scope_system> ref(*counterPtr);
        if (!waitWithDebugTimeout([&]() { return ref.load(cuda::memory_order_relaxed) != expectedBytes; },
                                  "cftTryPutCountedKernel: receive byte counter")) {
            __trap();
        }
    }
}

// Non-counted variant: each block sends one FABRIC_CHUNK_SIZE chunk via plain
// fabric.try_put (no byte counter). This kernel only moves payload; the inter-GPU
// completion handshake happens in cftSignalFlagKernel, launched next on the same
// stream. The kernel boundary is the cross-block sync point -- once this kernel
// returns, every block's put has been issued and its source SMEM consumed.
// 默认模式的第一个核函数只发数据。所有块结束后，同一条流才会执行 cftSignalFlagKernel。
__global__ void cftTryPutKernel(uint32_t putLeId, int myRank)
{
    constexpr int elems = FABRIC_CHUNK_SIZE / sizeof(int);
    __shared__ alignas(16) int smemBuf[elems];
    __shared__ __mbarrier_t putBar;

    if (threadIdx.x == 0) {
        cuda::ptx::mbarrier_init(cuda::ptx::layout_v1, &putBar, 1);
    }

    // 块号只改变远端落点。每块按 myRank 和块内下标填入同一组数，所以接收方能用下标取余复算期望值。
    for (int i = threadIdx.x; i < elems; i += blockDim.x) {
        smemBuf[i] = myRank * elems + i;
    }
    // 块内 32 个线程共同写 2048 项，等全部写完后再由线程 0 发出整块。一个线程发起不等于只发送它自己的元素。
    __syncthreads();

    if (threadIdx.x == 0) {
        // 块 4 的第 518 个元素（从 0 计）落在远端字节偏移 32768+518×4=34840，对应 int 下标 8710。
        const uint64_t offset = blockIdx.x * FABRIC_CHUNK_SIZE;
        // Make the staged shared-memory source visible to the async proxy before the put reads it.
        cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
        cuda::ptx::fabric_try_put(cuda::ptx::space_shared,
                                  cuda::ptx::sem_relaxed,
                                  cuda::ptx::scope_sys,
                                  putLeId,
                                  offset,
                                  smemBuf,
                                  FABRIC_CHUNK_SIZE,
                                  &putBar);
        cuda::ptx::fabric_submit();
        cuda::ptx::mbarrier_arrive_expect_tx(cuda::ptx::sem_relaxed,
                                             cuda::ptx::scope_cta,
                                             cuda::ptx::space_shared,
                                             &putBar,
                                             (FABRIC_CHUNK_SIZE / FABRIC_TX_GRANULARITY_BYTES));
        // Spin while the barrier's phase hasn't flipped yet. The report outputs
        // are only valid once the barrier completes, so inspect them afterward.
        bool    isReportSeen = false;
        uint8_t reportValue  = 0;
        bool    complete     = waitWithDebugTimeout(
            [&]() {
                return !cuda::ptx::mbarrier_try_wait_parity(cuda::ptx::mbarrier_phase_primary,
                                                            cuda::ptx::sem_relaxed,
                                                            cuda::ptx::scope_cta,
                                                            isReportSeen,
                                                            reportValue,
                                                            &putBar,
                                                            /*phaseParity=*/0);
            },
            "cftTryPutKernel: mbarrier try_wait parity");
        if (!complete) {
            __trap();
        }
        if (isReportSeen) {
            reportFabricError(&reportValue, offset);
        }
    }
}

// Inter-GPU completion signal for the default (non-counted) path, launched with one
// after cftTryPutKernel. Because it is ordered on the same stream, the payload
// kernel has already finished, so we issue a single flag put to signal completion.
//
// Note: this kernel could be overlapped with the tail of cftTryPutKernel using
// Programmatic Dependent Launch (PDL) to hide its launch latency. The prologue
// (barrier init, staging smemFlag) may run early, but the flag put must still be
// gated on payload completion via cudaGridDependencySynchronize(), so we keep the
// kernels plainly stream-ordered here for clarity.
// 默认模式只用一个线程发一次标志。与上一个核函数同流，保证之前各数据块都已走完本地完成检查。
__global__ void cftSignalFlagKernel(uint32_t putLeId, uint64_t interGpuFlagOffset, uint32_t *interGpuFlag)
{
    __shared__ alignas(16) uint32_t smemFlag[INTER_GPU_FLAG_BYTES / sizeof(uint32_t)];
    __shared__ __mbarrier_t putBar;

    // This kernel is a single-thread, single-block signal: it is launched <<<1, 1>>>
    // and its one thread issues the flag put and waits on the neighbor's flag.
    assert(blockDim.x == 1 && gridDim.x == 1);

    cuda::ptx::mbarrier_init(cuda::ptx::layout_v1, &putBar, 1);
    // A b128 fabric put moves 16 bytes. Initialize the full source even though
    // the receiver treats a non-zero first word as the signal.
    for (size_t i = 0; i < INTER_GPU_FLAG_BYTES / sizeof(uint32_t); ++i) {
        smemFlag[i] = 1;
    }
    cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
    // 仍然向 sendRank 发送，不过这次目标为数据区后的通知区域。此处一次写 16 字节。
    cuda::ptx::fabric_try_put(cuda::ptx::space_shared,
                              cuda::ptx::sem_relaxed,
                              cuda::ptx::scope_sys,
                              putLeId,
                              interGpuFlagOffset,
                              smemFlag,
                              INTER_GPU_FLAG_BYTES,
                              &putBar);
    cuda::ptx::fabric_submit();
    cuda::ptx::mbarrier_arrive_expect_tx(cuda::ptx::sem_relaxed,
                                         cuda::ptx::scope_cta,
                                         cuda::ptx::space_shared,
                                         &putBar,
                                         (INTER_GPU_FLAG_BYTES / FABRIC_TX_GRANULARITY_BYTES));
    // Spin while the barrier's phase hasn't flipped yet. The report outputs are
    // only valid once the barrier completes, so inspect them afterward.
    bool    isReportSeen = false;
    uint8_t reportValue  = 0;
    bool    complete     = waitWithDebugTimeout(
        [&]() {
            return !cuda::ptx::mbarrier_try_wait_parity(cuda::ptx::mbarrier_phase_primary,
                                                        cuda::ptx::sem_relaxed,
                                                        cuda::ptx::scope_cta,
                                                        isReportSeen,
                                                        reportValue,
                                                        &putBar,
                                                        /*phaseParity=*/0);
        },
        "cftSignalFlagKernel: mbarrier try_wait parity");
    if (!complete) {
        __trap();
    }
    if (isReportSeen) {
        reportFabricError(&reportValue, interGpuFlagOffset);
    }

    // Wait for the receive neighbor to set our flag via a fabric put.
    cuda::atomic_ref<uint32_t, cuda::thread_scope_system> ref(*interGpuFlag);
    // 现在等的是 recvRank 发来的通知，读本卡同步区的首字。该标志表示上游发完，不表示下游已消费本卡的数据。
    if (!waitWithDebugTimeout([&]() { return ref.load(cuda::memory_order_relaxed) == 0; },
                              "cftSignalFlagKernel: inter-GPU flag")) {
        __trap();
    }
}

// Confirm the device exposes the capabilities this example relies on: fabric
// handles are always required; counted logical-endpoint ops only in --counted mode.
// Returns false when the sample is not supported on this device (caller should
// exit with EXIT_WAIVED, not EXIT_FAILURE).
// 逐项确认本设备支持 VMM、单播、相应 Fabric 句柄。选计数模式还要有额外的硬件支持。
static bool requireDeviceCapabilities(CUdevice dev, bool needCounted)
{
    int vmmSupported = 0;
    checkCudaErrors(cuDeviceGetAttribute(&vmmSupported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev));
    if (!vmmSupported) {
        fprintf(stderr, "device does not support virtual memory management\n");
        return false;
    }

    int unicastSupported = 0;
    checkCudaErrors(cuDeviceGetAttribute(&unicastSupported, CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_UNICAST_SUPPORTED, dev));
    if (!unicastSupported) {
        fprintf(stderr, "device does not support unicast logical endpoints\n");
        return false;
    }

    int fabricSupported = 0;
    checkCudaErrors(cuDeviceGetAttribute(&fabricSupported, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, dev));
    if (!fabricSupported) {
        fprintf(stderr, "device does not support fabric handles\n");
        return false;
    }

    // Bitmask of CUlogicalEndpointIpcHandleType.
    int leHandleTypes = 0;
    checkCudaErrors(cuDeviceGetAttribute(&leHandleTypes, CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_SUPPORTED_HANDLE_TYPES, dev));
    if ((leHandleTypes & CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_FABRIC) == 0) {
        fprintf(stderr, "device does not support fabric IPC for logical endpoints\n");
        return false;
    }

    if (needCounted) {
        int countedSupported = 0;
        checkCudaErrors(
            cuDeviceGetAttribute(&countedSupported, CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_COUNTED_OPS_SUPPORTED, dev));
        if (!countedSupported) {
            fprintf(stderr, "device does not support counted logical-endpoint ops\n");
            return false;
        }
    }
    return true;
}

// 不传块数时以这里的 100 为准。想验证 1000 块时需显式传入数量。
static constexpr int DEFAULT_CHUNK_CNT = 100;

static void printUsage(const char *prog)
{
    fprintf(stderr,
            "Usage: mpirun -np <N> %s [chunkCnt] [--counted]\n"
            "  <N>         number of MPI ranks (must be >= 2)\n"
            "  [chunkCnt]  number of %u-byte chunks each rank sends (default: %d)\n"
            "  --counted   use counted fabric puts with a byte-arrival counter\n"
            "Example: mpirun -np 2 %s\n",
            prog,
            FABRIC_CHUNK_SIZE,
            DEFAULT_CHUNK_CNT,
            prog);
}

int main(int argc, char *argv[])
{
    int  chunkCnt   = DEFAULT_CHUNK_CNT;
    bool useCounted = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--counted") == 0) {
            useCounted = true;
        }
        else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printUsage(argv[0]);
            return EXIT_SUCCESS;
        }
        else {
            char *end = nullptr;
            const long parsed = strtol(argv[i], &end, 10);
            if (end == argv[i] || *end != '\0' || parsed <= 0 || parsed > INT_MAX) {
                fprintf(stderr, "error: invalid argument '%s'\n", argv[i]);
                printUsage(argv[0]);
                return EXIT_FAILURE;
            }
            chunkCnt = static_cast<int>(parsed);
        }
    }
    // totalBytes 只计算业务数据。下面的分配还须容纳同步区、对齐余量和分配粒度的向上取整。
    const size_t totalBytes = static_cast<size_t>(FABRIC_CHUNK_SIZE) * chunkCnt;

    // ---- MPI setup: ring topology, rank i sends to (i+1)%N. ----
    int myRank   = 0;
    int numRanks = 0;
    MPI_CHECK(MPI_Init(&argc, &argv));
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &myRank));
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &numRanks));
    if (numRanks < 2) {
        if (myRank == 0) {
            fprintf(stderr, "error: this example needs at least 2 MPI ranks (got %d)\n", numRanks);
        }
        MPI_CHECK(MPI_Finalize());
        return EXIT_FAILURE;
    }
    if (myRank == 0) {
        printf("mode = %s, chunkCnt = %d, totalBytes = %zu, ranks = %d\n",
               useCounted ? "counted" : "put",
               chunkCnt,
               totalBytes,
               numRanks);
    }
    // Ring neighbors: put to sendRank; receive completion from recvRank.
    // 三个 rank 构成 0→1→2→0 的环。rank 1 的 sendRank=2、recvRank=0。加 numRanks 避免 rank 0 取负余数。
    const int sendRank = (myRank + 1) % numRanks;
    const int recvRank = (myRank + numRanks - 1) % numRanks;

    // ---- Device context and stream. ----
    // Device ordinals are node-local, so select a device using this process's
    // rank among the MPI processes on the same node.
    // MPI 全局编号决定邻居。单机上选择哪张卡用节点内的 localRank，多机时不能直接把全局 rank 当设备号。
    MPI_Comm localComm = MPI_COMM_NULL;
    MPI_CHECK(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, myRank, MPI_INFO_NULL, &localComm));
    int localRank = 0;
    MPI_CHECK(MPI_Comm_rank(localComm, &localRank));

    int deviceCount = 0;
    checkCudaErrors(cudaGetDeviceCount(&deviceCount));
    if (localRank >= deviceCount) {
        fprintf(stderr,
                "error: local MPI rank %d cannot be assigned a unique device; "
                "only %d device(s) are visible on this node\n",
                localRank,
                deviceCount);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        return EXIT_FAILURE;
    }
    const int deviceOrdinal = localRank;

    checkCudaErrors(cudaSetDevice(deviceOrdinal));
    CUdevice cuDevice;
    checkCudaErrors(cuInit(0));
    checkCudaErrors(cuDeviceGet(&cuDevice, deviceOrdinal));
    // 所有参与者都要具备所选路径的能力。T400 只做过普通显存和 MPI 的单卡对照，未执行实际 CFT 传输。
    int localSupported = requireDeviceCapabilities(cuDevice, useCounted) ? 1 : 0;
    int allSupported   = 0;
    MPI_CHECK(MPI_Allreduce(&localSupported, &allSupported, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));
    if (!allSupported) {
        MPI_CHECK(MPI_Comm_free(&localComm));
        MPI_CHECK(MPI_Finalize());
        return EXIT_WAIVED;
    }
    CUstream stream;
    checkCudaErrors(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));

    // Query how many cliques this device is a member of:
    size_t cliqueCount = 0; // not modified if there are errors
    checkCudaErrors(cuDeviceGetCliqueCount(&cliqueCount, cuDevice));
    if (cliqueCount == 0) {
        fprintf(stderr, "This GPU is not a member of any clique.");
    }

    // Query the clique info for all cliques
    std::vector<CUcliqueInfo> cliqueInfos(cliqueCount);
    if (cliqueCount > 0) {
        checkCudaErrors(cuDeviceGetCliqueInfo(cliqueInfos.data(), &cliqueCount, cuDevice));
    }
    unsigned int localCliqueId = 0;
    bool         found         = false;
    for (size_t idx = 0; idx < cliqueCount; ++idx) {
        if (cliqueInfos[idx].type == CU_CLIQUE_TYPE_UNICAST_LOGICAL_ENDPOINT) {
            localCliqueId = cliqueInfos[idx].id;
            found         = true;
            break;
        }
    }
    if (cliqueCount != 0 && !found) {
        fprintf(stderr, "This GPU is not a member of a clique with unicast logical endpoint support.");
    }
    int localCliqueOk = found ? 1 : 0;
    int allCliqueOk   = 0;
    MPI_CHECK(MPI_Allreduce(&localCliqueOk, &allCliqueOk, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));
    if (!allCliqueOk) {
        checkCudaErrors(cuStreamDestroy(stream));
        MPI_CHECK(MPI_Comm_free(&localComm));
        MPI_CHECK(MPI_Finalize());
        return EXIT_WAIVED;
    }

    // Verify that all MPI ranks found the same clique id:
    std::vector<unsigned int> allCliqueIds(numRanks);
    MPI_CHECK(MPI_Allgather(&localCliqueId,
                            sizeof(unsigned int),
                            MPI_BYTE,
                            allCliqueIds.data(),
                            sizeof(unsigned int),
                            MPI_BYTE,
                            MPI_COMM_WORLD));
    // 每个进程还须处于可互通的同一组设备中。检查成功后才继续分配端点资源。
    for (int i = 0; i < numRanks; i++) {
        if (allCliqueIds[i] != localCliqueId) {
            fprintf(stderr,
                    "Rank %d: Clique id %u does not match expected %u\n",
                    myRank,
                    allCliqueIds[i],
                    localCliqueId);
            return EXIT_FAILURE;
        }
    }

    // Reserve enough local ids for this rank's endpoint and all imported peers.
    CUlogicalEndpointId leId = 0;
    // 保留本进程的端点编号范围。对端传来的可共享句柄需要导入，不能直接拿另一个进程的本地编号使用。
    checkCudaErrors(cuLogicalEndpointIdReserve(&leId, (uint32_t)numRanks));

    // ---- Describe the fabric-shareable allocation and query its granularity. ----
    CUmemAllocationProp exportAllocProp  = {};
    exportAllocProp.type                 = CU_MEM_ALLOCATION_TYPE_PINNED;
    exportAllocProp.location.type        = CU_MEM_LOCATION_TYPE_DEVICE;
    exportAllocProp.location.id          = cuDevice;
    exportAllocProp.requestedHandleTypes = CU_MEM_HANDLE_TYPE_FABRIC;
    size_t granularity                   = 0;
    checkCudaErrors(cuMemGetAllocationGranularity(&granularity, &exportAllocProp, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));

    // ---- Describe the logical endpoint (unicast; counted ops optional). ----
    CUlogicalEndpointProp endpointProp{};
    endpointProp.type           = CU_LOGICAL_ENDPOINT_TYPE_UNICAST;
    endpointProp.unicast        = {.device = cuDevice};
    endpointProp.ipcHandleTypes = CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_FABRIC;
    // 创建时声明是否启用计数功能。启动带计数操作前，要保证端点本身已经具备相应属性。
    endpointProp.flags          = useCounted ? CU_LOGICAL_ENDPOINT_FLAG_COUNTED_OPS : CU_LOGICAL_ENDPOINT_FLAG_NONE;
    cuuint64_t bindAlignment;
    cuuint64_t maxSize;
    checkCudaErrors(cuLogicalEndpointGetLimits(&bindAlignment, &maxSize, &endpointProp));
    // Make the allocation and endpoint size a multiple of both independent
    // alignment requirements.
    // 将 VMM 分配粒度和端点绑定对齐要求取最小公倍数，再计算能满足两者的最终长度。
    const size_t requiredAlignment = std::lcm(granularity, static_cast<size_t>(bindAlignment));

    // ---- Allocate payload, sync region, and alignment padding. ----
    size_t exportSize = alignUp(totalBytes + SYNC_REGION_ALIGN_BYTES + SYNC_REGION_BYTES, requiredAlignment);
    if (exportSize > maxSize) {
        fprintf(stderr,
                "error: required endpoint size %zu exceeds maximum %llu\n",
                exportSize,
                static_cast<unsigned long long>(maxSize));
        MPI_CHECK(MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE));
        return EXIT_FAILURE;
    }
    endpointProp.size = exportSize;

    // ---- Create the local endpoint, then exchange handles with send neighbor. ----
    // 创建自己的接收端点。rank 1 需要让 rank 0 能写入自己，也需要拿到 rank 2 的接收端点。
    checkCudaErrors(cuLogicalEndpointCreate(leId + myRank, &endpointProp));
    // Export our own endpoint to a fabric IPC handle, hand it to the peers that
    // need it, and import each peer's handle to a locally reserved id.
    CUlogicalEndpointFabricHandle localHandle;
    CUlogicalEndpointFabricHandle sendRankHandle;
    checkCudaErrors(cuLogicalEndpointExport(&localHandle, leId + myRank, CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_FABRIC));
    // 这里交换的是端点句柄，传递方向和后面的数据流相反。把自己的句柄发给 0，从 2 收到句柄。
    MPI_CHECK(MPI_Sendrecv(&localHandle,
                           sizeof(CUlogicalEndpointFabricHandle),
                           MPI_BYTE,
                           recvRank,
                           0,
                           &sendRankHandle,
                           sizeof(CUlogicalEndpointFabricHandle),
                           MPI_BYTE,
                           sendRank,
                           0,
                           MPI_COMM_WORLD,
                           MPI_STATUS_IGNORE));
    // 导入后，在本进程用 leId+2 表示下游。后面发送时用这个本地编号和字节偏移定位远端目标。
    checkCudaErrors(cuLogicalEndpointImport(leId + sendRank, &sendRankHandle, CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_FABRIC));
    // Create and import are non-blocking, so wait until both endpoints are ready.
    waitForEndpointReady(leId + myRank);
    waitForEndpointReady(leId + sendRank);

    // ---- Allocate and bind memory after sharing the endpoint. ----
    CUmemGenericAllocationHandle exportHandle;
    CUdeviceptr                  exportPtr = 0;
    // 接收显存只有一份。cuMemMap 让本卡能通过 exportPtr 读取，稍后 BindMem 让上游可经端点写入。
    checkCudaErrors(cuMemCreate(&exportHandle, exportSize, &exportAllocProp, 0));
    checkCudaErrors(cuMemAddressReserve(&exportPtr, exportSize, granularity, 0, 0));
    checkCudaErrors(cuMemMap(exportPtr, exportSize, 0, exportHandle, 0));
    CUmemAccessDesc accessDesc = {};
    accessDesc.location.type   = CU_MEM_LOCATION_TYPE_DEVICE;
    accessDesc.location.id     = exportAllocProp.location.id;
    accessDesc.flags           = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    checkCudaErrors(cuMemSetAccess(exportPtr, exportSize, &accessDesc, 1));
    // Zero the whole allocation before the first transfer or barrier handshake.
    // 每次使用计数器前都要有明确初值。若带着上次结果进入本轮，达到目标值就不再能说明本轮进度。
    checkCudaErrors(cuMemsetD8(exportPtr, 0, exportSize));
    // 256-byte-aligned sync region after the payload (required for counted fabric puts).
    std::byte *const basePtr   = reinterpret_cast<std::byte *>(exportPtr);
    void            *syncPtr   = basePtr + totalBytes;
    size_t           syncSpace = exportSize - totalBytes;
    // 数据区后向上对齐到 256 字节。默认 819200 已经对齐，两个模式用相同偏移但对同步区的解释不同。
    syncPtr                    = std::align(SYNC_REGION_ALIGN_BYTES, SYNC_REGION_BYTES, syncPtr, syncSpace);
    assert(syncPtr != nullptr); // guaranteed by the SYNC_REGION_ALIGN_BYTES slack reserved above
    const size_t syncRegionOffset = static_cast<std::byte *>(syncPtr) - basePtr;
    // counted mode (--counted): local byte counter the peer's counted puts accumulate into.
    uint64_t *const counterPtr = reinterpret_cast<uint64_t *>(syncPtr);
    // default mode: local inter-GPU flag, set by the receive neighbor's fabric put.
    uint32_t *const interGpuFlag = reinterpret_cast<uint32_t *>(syncPtr);
    // Bind the whole backing allocation at endpoint offset 0, by allocation handle.
    // 将接收显存绑定到自己的端点。所有进程在屏障汇合后，才允许其他进程发起对端写入。
    checkCudaErrors(cuLogicalEndpointBindMem(leId + myRank, cuDevice, 0, exportHandle, 0, exportSize, 0));
    // No rank may issue an operation until every destination has been bound.
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // ---- Push data to sendRank. The kernel writes into the neighbor's endpoint
    //      (leId + sendRank); the receive neighbor's puts land in our own buffer. ----
    const uint32_t sendLe             = leId + sendRank;
    const uint64_t counterOffset      = syncRegionOffset;
    const uint64_t interGpuFlagOffset = syncRegionOffset;

    // Launch one block per chunk: gridDim.x == totalBytes / FABRIC_CHUNK_SIZE.
    // 两种模式二选一。计数模式由数据传输同时维护远端计数，默认模式在数据核函数后另起一个通知核函数。
    if (useCounted) {
        cftTryPutCountedKernel<<<chunkCnt, WARP_SIZE, 0, stream>>>(sendLe,
                                                                   counterOffset,
                                                                   myRank,
                                                                   counterPtr,
                                                                   /*expectedBytes=*/totalBytes);
    }
    else {
        // Payload first, then a one-thread flag kernel; same-stream ordering guarantees
        // the payload puts are done before the inter-GPU flag handshake runs.
        cftTryPutKernel<<<chunkCnt, WARP_SIZE, 0, stream>>>(sendLe, myRank);
        cftSignalFlagKernel<<<1, 1, 0, stream>>>(sendLe, interGpuFlagOffset, interGpuFlag);
    }
    // CPU 等本地流完成才拷回接收数据，包括等上游发来足够字节或完成通知。
    checkCudaErrors(cuStreamSynchronize(stream));

    // ---- Check the payload the receive neighbor pushed into our endpoint. ----
    // Every sending block stages the same rank-tagged pattern, so the expected
    // value at int index i is recvRank * elemsPerChunk + (i % elemsPerChunk).
    constexpr size_t elemsPerChunk = FABRIC_CHUNK_SIZE / sizeof(int);
    const size_t     totalElems    = totalBytes / sizeof(int);
    std::vector<int> received(totalElems);
    checkCudaErrors(cuMemcpyDtoH(received.data(), exportPtr, totalBytes));

    size_t mismatches = 0;
    for (size_t i = 0; i < totalElems; ++i) {
        // rank 2 应收到来自 1 的数据，下标 8710 的期望值为 1×2048+8710%2048=2566。
        // 三进程单卡对照中，rank 0、1、2 在该位置分别为 4614、518、2566，只用于验证方向和下标公式。
        const int expected = static_cast<int>(recvRank * elemsPerChunk + i % elemsPerChunk);
        if (received[i] != expected) {
            if (mismatches == 0) {
                fprintf(stderr,
                        "rank %d: first mismatch at int index %zu: got %d, expected %d\n",
                        myRank,
                        i,
                        received[i],
                        expected);
            }
            ++mismatches;
        }
    }

    int localFailed = (mismatches != 0) ? 1 : 0;
    int anyFailed   = 0;
    MPI_CHECK(MPI_Allreduce(&localFailed, &anyFailed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD));
    if (myRank == 0) {
        printf("Result = %s\n", anyFailed ? "FAIL" : "PASS");
    }

    // ---- Clean up endpoints and free the backing allocation. ----
    // Once every rank's stream has synchronized, all fabric puts
    // have completed and no rank will issue another operation. Making that global
    // with a barrier ensures no peer still targets an endpoint we clean up below.
    // 所有参与者使用完毕后再拆除通信关系，先销毁导入端点，再解绑、销毁自己的端点并归还编号。
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // Destroy the imported endpoint (the peer target our puts addressed). An import
    // is only a local reference to the peer's endpoint id and maps no peer memory,
    // so once our puts have drained this just drops that reference.
    checkCudaErrors(cuLogicalEndpointDestroy(leId + sendRank));

    // Unbind and destroy our owned endpoint, then release the reserved id range.
    checkCudaErrors(cuLogicalEndpointUnbind(leId + myRank, cuDevice, 0, exportSize));
    checkCudaErrors(cuLogicalEndpointDestroy(leId + myRank));
    checkCudaErrors(cuLogicalEndpointIdRelease(leId, numRanks));

    // Free the backing allocation in VMM cleanup order: unmap the range, release
    // the physical handle, then free the reserved virtual address range.
    // 本地 VMM 资源仍需依次撤销映射、释放分配句柄、归还虚拟地址，和端点本身的生命周期分开管理。
    checkCudaErrors(cuMemUnmap(exportPtr, exportSize));
    checkCudaErrors(cuMemRelease(exportHandle));
    checkCudaErrors(cuMemAddressFree(exportPtr, exportSize));

    checkCudaErrors(cuStreamDestroy(stream));
    MPI_CHECK(MPI_Comm_free(&localComm));
    MPI_CHECK(MPI_Finalize());

    return anyFailed ? EXIT_FAILURE : EXIT_SUCCESS;
}
