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
 * CPU 对照版用单通道 float。复习时可以先从文件末尾的 computeGold 看两次调用。
 * 一张图按行连续存储，(x, y) 对应数组下标 y * w + x。下面的下标全部从 0 算起。
 * 用同目录 boxFilter.html 的 8×8 输入跟踪像素 (3, 0)，半径 r = 2。
 *
 * 这个文件的外层循环遍历所有行或所有列。到 boxFilter_kernel.cu 中，外层的行号或列号
 * 交给不同 GPU 线程，内层沿同一行或同一列的滑动仍由一个线程依次完成。
 * 茶壶图的 runSingleTest 直接比较两张 PPM。这里的 float 计算没有 RGBA 纹理插值和字节量化。
 */
////////////////////////////////////////////////////////////////////////////////
// export C interface
extern "C" void computeGold(float *id, float *od, int w, int h, int r);

// CPU implementation
void hboxfilter_x(float *id, float *od, int w, int h, int r)
{
    // 窗口内有 2*r + 1 个数。每次只在写出时乘倒数，t 一直保存完整的窗口和。
    float scale = 1.0f / (2 * r + 1);

    // 每行重新初始化 t。第 0 行取 10、20、30、40、50、100、70、80，第 y 行每项再加 10*y。
    for (int y = 0; y < h; y++) {
        float t;
        // do left edge
        // 为中心 x=0 左边缺的两格各补一个行首值。循环还会加到第 0 列本身。
        // 第 0 行的第一个和为 10×2 + (10+20+30) = 80，写到 od[0] 的均值为 16。
        t = id[y * w] * r;

        for (int x = 0; x < r + 1; x++) {
            t += id[y * w + x];
        }

        od[y * w] = t * scale;

        // 窗口从 x=0 走到 x=1、2 时，移出的两项都来自左侧补值。固定减去这一行的 id[y*w]。
        for (int x = 1; x < r + 1; x++) {
            int c = y * w + x;
            t += id[c + r];
            t -= id[y * w];
            od[c] = t * scale;
        }

        // main loop
        // c 是当前中心的一维下标。上一个中心为 c-1，所以离开的那一项在 c-1-r。
        // 第 0 行从 x=2 到 x=3，t 从 150 变为 150+100-10=240，写出 48。
        for (int x = r + 1; x < w - r; x++) {
            int c = y * w + x;
            t += id[c + r];
            t -= id[c - r - 1];
            od[c] = t * scale;
        }

        // do right edge
        // 右侧越界时重复当前行最后一个值。第 0 行最终为 16、22、30、48、58、68、76、82。
        for (int x = w - r; x < w; x++) {
            int c = y * w + x;
            t += id[(y * w) + w - 1];
            t -= id[c - r - 1];
            od[c] = t * scale;
        }
    }
}

void hboxfilter_y(float *id, float *od, int w, int h, int r)
{
    float scale = 1.0f / (2 * r + 1);

    // 固定列 x，y 向下走。id 已经换成横向处理过的中间图，相邻两行的同一列相距 w 个 float。
    for (int x = 0; x < w; x++) {
        float t;
        // do left edge
        // 沿列看，上方缺行时复制顶行。以 x=3 为例，id[3] 是刚才得到的 48。
        t = id[x] * r;

        for (int y = 0; y < r + 1; y++) {
            t += id[y * w + x];
        }

        // 全图下标 3、3、3、11、19 对应 48、48、48、58、68，和为 270，写入 od[3] 的值为 54。
        od[x] = t * scale;

        // 中心 y 仍在靠上位置，加入第 y+r 行、移出一份第 0 行的值。
        for (int y = 1; y < r + 1; y++) {
            int c = y * w + x;
            t += id[c + r * w];
            t -= id[x];
            od[c] = t * scale;
        }

        // main loop
        // 横向移动一个元素的步长是 1，纵向步长是 w。移出旧窗口顶部就是 c - (r+1)*w。
        for (int y = r + 1; y < h - r; y++) {
            int c = y * w + x;
            t += id[c + r * w];
            t -= id[c - (r * w) - w];
            od[c] = t * scale;
        }

        // do right edge
        // 到达底边后，用第 h-1 行的当前列继续补足窗口，分母仍为 2*r+1。
        for (int y = h - r; y < h; y++) {
            int c = y * w + x;
            t += id[(h - 1) * w + x];
            t -= id[c - (r * w) - w];
            od[c] = t * scale;
        }
    }
}

////////////////////////////////////////////////////////////////////////////////
//! Compute reference data set
//! @param image      pointer to input data
//! @param temp       pointer to temporary store
//! @param w          width of image
//! @param h          height of image
//! @param r          radius of filter
////////////////////////////////////////////////////////////////////////////////

void computeGold(float *image, float *temp, int w, int h, int r)
{
    // 第一步读取 image，写入独立的 temp，避免一边滑动一边覆盖后面还要减去的输入。
    hboxfilter_x(image, temp, w, h, r);
    // 第二步只读 temp，可以把最终结果写回 image。函数返回后 image 是最终图，temp 仍是横向图。
    hboxfilter_y(temp, image, w, h, r);
}
