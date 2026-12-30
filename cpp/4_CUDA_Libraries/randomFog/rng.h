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

#include <curand.h>
#include <string>

// RNGs
// randomFog 的主机端封装。对外每次返回一个 float，对内由 cuRAND 在 GPU 生成一整批，再拷回 CPU。
class RNG
{
public:
    // 三种取样规则共用下面的接口。曲面形状由 randomFog.cpp 决定，生成器只给出 (0,1] 内的均匀样本。
    enum RngType { Pseudo, Quasi, ScrambledQuasi };
    // main 传入 12345、1、100000，分别是伪随机种子、准随机初始维数、每批的标量容量。
    RNG(unsigned long prngSeed, unsigned int qrngDimensions, unsigned int nSamples);
    virtual ~RNG();

    // 在主机端调用。大多数时候从缓存读一个数。取完一批后，再次调用才会启动下一批生成。
    float getNextU01(void);
    void  getInfoString(std::string &msg);
    void  selectRng(RngType type);
    void  resetSeed(void);
    void  resetDimensions(void);
    void  incrementDimensions(void);

private:
    // Generators
    // 三个生成器各有自己的句柄。m_pCurrent 指向其中一个成员，调用 cuRAND 时再解引用得到句柄本身。
    curandGenerator_t *m_pCurrent;
    curandGenerator_t  m_prng;
    curandGenerator_t  m_qrng;
    curandGenerator_t  m_sqrng;

    // Parameters
    unsigned long m_prngSeed;
    // 维数决定如何把不同维度的分量组合成一组。它和画面是二维还是三维、GPU 每块多少线程无关。
    unsigned int  m_qrngDimensions;

    // Batches
    // 以三维 Sobol 为例，目标容量为 100000，实际生成 99999，剩余量从 99999 逐次递减到 0。
    // 每个计数都按 float 个数解释。只有分配或拷贝内存时才需要乘 sizeof(float)。
    const unsigned int m_nSamplesBatchTarget;
    unsigned int       m_nSamplesBatchActual;
    unsigned int       m_nSamplesRemaining;
    void               generateBatch(void);

    // Helpers
    void updateDimensions(void);
    void setBatchSize(void);

    // Buffers
    // 两个缓冲区各申请一次。生成器写 m_d_samples，拷回后由 getNextU01 在 m_h_samples 上转换下标。
    float *m_h_samples;
    float *m_d_samples;

    static const unsigned int s_maxQrngDimensions;
};
