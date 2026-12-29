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
 * Simple kernel for ptxjit demonstration.
 *
 */
// 【1】从这两行 GPU 代码开始。构建时看 CMakeLists.txt 的 -ptx，运行时回到 ptxjit.cpp 的 ptxJIT。
// 同目录 ptxjit.html 可以换 block 和线程，对照这两行生成的 PTX 与 T400 上的 SASS。
// extern "C" 让导出的入口保留名字 myKernel，主机才能按这个字符串调用 cuModuleGetFunction。
// __global__ 标出可启动的核函数。所有线程收到相同的 data 指针值，用各自的 tid 选写入位置。
// 这次 64 位 PTX 把参数声明成 .param .u64。ld.param.u64 取得指针，cvta.to.global.u64
// 把通用地址转成全局地址空间中的地址。读参数时还没有读取 data[tid] 的内容。
extern "C" __global__ void myKernel(int *data)
{
    // 例子中的下标从 0 开始。每块 256 个线程，block 2 之前有 512 个线程，块内线程 6 得到 518。
    // PTX 的 %ctaid.x、%ntid.x、%tid.x 分别给出 2、256、6，mad.lo.s32 完成 2 × 256 + 6。
    // 这一版 sm_75 的 SASS 用 S2R 取块号和线程号，用 IMAD 算出 R5 = 518，块大小来自常量区。
    // R5 是指令里编码的寄存器编号。不同线程各有自己的寄存器值，PTX 的 %r4 也不要求映射到 R4。
    int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    // data + 518 按 int 计数。按字节寻址时要加 518 × 4 = 2072 = 0x818，写入的值仍是 518。
    // 假设 data 的地址是 0x10000000，目标地址就是 0x10000818。这是便于手算的假设地址。
    // PTX 先 mul.wide.s32 再 add.s64 求地址。这里的 SASS 把两步合成 IMAD.WIDE，结果占 R2、R3
    // 两个 32 位寄存器。STG.E.SYS [R2], R5 把 R5 的 4 字节写到这个地址，随后 EXIT。
    // 64 × 256 个线程恰好对应 16384 个 int，最后一个写 data[16383]。没有越界判断，也没有跨线程读写。
    // 若修改启动规模，必须同步核对分配的长度。寄存器编号和指令选择都以这次编译为例。
    data[tid] = tid;
}
