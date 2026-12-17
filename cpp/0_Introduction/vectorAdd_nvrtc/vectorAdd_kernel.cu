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

/**
 * CUDA Kernel Device code
 *
 * Computes the vector addition of A and B into C. The 3 vectors have the same
 * number of elements numElements.
 */

/*
 * 主机程序通过 NVRTC 编译这个文件，再用 cuModuleGetFunction 按名字查找入口。
 * __global__ 声明可以由主机发起、在 GPU 上执行的核函数。extern "C" 让导出名保持为 vectorAdd。
 * 在临时副本中只去掉 extern "C"，编译和加载仍然成功，符号却变成了 _Z9vectorAddPKfS0_Pfi。
 * 主程序继续查找 "vectorAdd" 就会得到 CUDA_ERROR_NOT_FOUND，尚未执行下面的任何一条加法。
 *
 * 对照 GLSL 计算着色器，下面的 i 相当于 gl_GlobalInvocationID.x。
 * 一个 block 对应一个工作组，blockIdx.x 是组号，threadIdx.x 是组内编号，均从 0 开始。
 * 这里每组 256 个线程由主机启动时传入，对应 GLSL 中 layout(local_size_x = 256) 的组大小。
 */
extern "C" __global__ void vectorAdd(const float *A, const float *B, float *C, int numElements)
{
    // 最后一块的 79 号线程算出 i = 195 × 256 + 79 = 49999，对应每个数组首地址后 199996 字节。
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    // 80 号线程算出 50000，已经越界。最后一块的 80～255 号线程均跳过读写。
    if (i < numElements) {
        // 在 T400 的一次实测中，79 号线程读到约 0.664940238 和 0.307642996，写回 C[49999] ≈ 0.972583234。
        // 它只负责这一项。主机稍后从显存拷回整个 C，才会在 h_C[49999] 读到这个值。
        C[i] = A[i] + B[i];
    }
}
