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

#ifndef _VOLUMERENDER__H_
#define _VOLUMERENDER__H_

#include <cuda_runtime.h>

#include "volume.h"

extern "C"
{
    void VolumeRender_init();
    void VolumeRender_deinit();

    void VolumeRender_setPreIntegrated(int state);
    void VolumeRender_setTextureFilterMode(bool bLinearFilter, Volume *volume);
    // d_output 是二维屏幕像素缓冲，imageW、imageH 描述它的分辨率。最后的 tex 才指定被观察的三维体。
    // 追踪滤波是否参与显示，要到 volumeFiltering.cpp 核对这个实参和滤波函数返回值的关系。
    void VolumeRender_render(dim3                gridSize,
                             dim3                blockSize,
                             uint               *d_output,
                             uint                imageW,
                             uint                imageH,
                             float               density,
                             float               brightness,
                             float               transferOffset,
                             float               transferScale,
                             cudaTextureObject_t tex);
    void VolumeRender_copyInvViewMatrix(float *invViewMatrix, size_t sizeofMatrix);
};

#endif
