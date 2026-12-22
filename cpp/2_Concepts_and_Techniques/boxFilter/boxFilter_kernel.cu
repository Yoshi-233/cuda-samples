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
 * 两次课可以分两条路径复习。对照同目录 boxFilter.html，所有下标从 0 开始。
 *
 * 第一次先读 d_boxfilter_x，再看 d_boxfilter_y 和名字以 _global 结尾的两个核函数。
 * 取 w=h=8、r=2，横向线程 0 写出 temp[3]=48，纵向线程 3 算出 out[3]=54。
 *
 * 第二次从文件末尾的 boxFilterRGBA 往回找 d_boxfilter_rgba_x 和 d_boxfilter_rgba_y。
 * 这是 boxFilter.cpp 实际调用的版本。用茶壶图 (782,132) 对照纹理采样、颜色转换和合并访存。
 * 读到多轮循环时，留意总轮数 iterations 与当前轮号 i 的区别。学习分支保留了示例原来的条件。
 */
#ifndef _BOXFILTER_KERNEL_CH_
#define _BOXFILTER_KERNEL_CH_

#include <helper_functions.h>
// 这里提供 float4 的分量加减、向量乘标量等运算符，下面一条 t += ... 同时更新四个分量。
#include <helper_math.h>

// 四个纹理对象绑定到两个 CUDA 数组。原图在 d_array，多轮处理的中间图可以放在 d_tempArray。
// 主机保存这些句柄，启动时选择一个传给核函数。rgbaTex 和 rgbaTexTempArray 供彩色版本使用。
// 要和参数 d_temp 区分开，后者是 cudaMalloc 的线性缓冲，负责同一轮里横向到纵向的数据传递。
cudaTextureObject_t tex;
cudaTextureObject_t texTempArray;
cudaTextureObject_t rgbaTex;
cudaTextureObject_t rgbaTexTempArray;
cudaArray          *d_array, *d_tempArray;

////////////////////////////////////////////////////////////////////////////////
// These are CUDA Helper functions

// This will output the proper CUDA error strings in the event that a CUDA host
// call returns an error
// 宏把调用位置一起传给本地的检查函数。遇到非 cudaSuccess 的返回值就打印文件、行号和错误说明。
#define checkCudaErrors(err) __checkCudaErrors(err, __FILE__, __LINE__)

inline void __checkCudaErrors(cudaError err, const char *file, const int line)
{
    if (cudaSuccess != err) {
        fprintf(stderr, "%s(%i) : CUDA Runtime API error %d: %s.\n", file, line, (int)err, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

/*
  Perform a fast box filter using the sliding window method.

  As the kernel moves from left to right, we add in the contribution of the
  new sample on the right, and subtract the value of the exiting sample on the
  left. This only requires 2 adds and a mul per output value, independent of the
  filter radius. The box filter is separable, so to perform a 2D box filter we
  perform the filter in the x direction, followed by the same filter in the y
  direction. Applying multiple iterations of the box filter converges towards a
  Gaussian blur. Using CUDA, rows or columns of the image are processed in
  parallel. This version duplicates edge pixels.

  Note that the x (row) pass suffers from uncoalesced global memory reads,
  since each thread is reading from a different row. For this reason it is
  better to use texture lookups for the x pass.
  The y (column) pass is perfectly coalesced.

  Parameters
  id - pointer to input data in global memory
  od - pointer to output data in global memory
  w  - image width
  h  - image height
  r  - filter radius

  e.g. for r = 2, w = 8:

  0 1 2 3 4 5 6 7
  x - -
  - x - -
  - - x - -
    - - x - -
      - - x - -
        - - x - -
          - - x -
            - - x
*/

// process row
/*
 * 假设一行已经定位好，id 和 od 都指向本行开头。一个线程从左到右写完这一行。
 * h 是整图高度，行内滑动只需要 w 和 r。半径 2 时，每个窗口含左 2 项、中心、右 2 项。
 *
 * 源码上方的 0～7 表示下标。课堂另选下面的输入值，配合同目录交互图的第 0 行。
 *   下标           0    1    2    3    4    5    6    7
 *   输入          10   20   30   40   50  100   70   80
 *   当前窗口和    80  110  150  240  290  340  380  410
 *   输出均值      16   22   30   48   58   68   76   82
 *
 * 直接求每个窗口会重复读取中间四项。第一次按半径建立窗口，之后每步只加一项、减一项。
 * 下面分段处理边界的写法要求半径非负、w >= 2*r+1。比如第二段最后会读 id[2*r]。
 */
__device__ void d_boxfilter_x(float *id, float *od, int w, int h, int r)
{
    // r << 1 相当于这里的 2*r。r=2 时 scale=1/5，最后乘一次即可把和变成平均值。
    float scale = 1.0f / (float)((r << 1) + 1);

    float t;
    // do left edge
    // 中心 x=0 需要下标 -2、-1、0、1、2。出界位置复制最近的边缘值。
    // 先只算缺少的两项，t=10×2=20，真实的第 0 列留给下面的循环。
    t = id[0] * r;

    // 再依次加入 id[0]、id[1]、id[2]，t 从 20 变成 30、50、80。第 0 列一共使用三次。
    for (int x = 0; x < (r + 1); x++) {
        t += id[x];
    }

    // 只把均值 16 写入结果。t 必须保留 80，下次移出和加入的都是原始数值。
    od[0] = t * scale;

    // 左边界。x=1 加入下标 3，移出一份补的 10，t=80+40-10=110。
    // x=2 加入下标 4，再移出一份 10，t=110+50-10=150。此时窗口刚好是第 0～4 列。
    for (int x = 1; x < (r + 1); x++) {
        t += id[x + r];
        t -= id[0];
        od[x] = t * scale;
    }

    // main loop
    // 中间区域。w=8、r=2 时，x 依次取 3、4、5。中心向右走一格后，只有左右端点变化。
    for (int x = (r + 1); x < w - r; x++) {
        // 以 x=3 为例，旧窗口 [0,4]，新窗口 [1,5]。新加入的是 x+r=5，值为 100。
        t += id[x + r];
        // 为什么还要减 1？x 是新中心，旧中心是 x-1，旧窗口最左端就是 (x-1)-r。
        // 这里移出 id[0]=10，复用第 1～4 列，t=150+100-10=240，写到 od[3] 的值为 48。
        t -= id[x - r - 1];
        od[x] = t * scale;
    }

    // do right edge
    // 右边界。x=6、7 分别要读到第 8、9 列，都拿第 7 列的 80 来补。
    // 最后一个窗口实际取下标 5、6、7、7、7，和为 100+70+80×3=410，输出 82。
    for (int x = w - r; x < w; x++) {
        t += id[w - 1];
        t -= id[x - r - 1];
        od[x] = t * scale;
    }
}

// process column
/*
 * 纵向仍用同一个滑动公式。固定某一列后，每走一行，地址要跨过 w 个 float。
 * d_boxfilter_y_global 传入的是 &中间图[x] 和 &输出图[x]，这里已经包含列偏移。
 * 以 x=3、w=8 为例，局部 id[0]、id[8]、id[16] 对应全图下标 3、11、19。
 * 英文注释里的 left / right 放到纵向理解就是顶边和底边，要求 h >= 2*r+1。
 */
__device__ void d_boxfilter_y(float *id, float *od, int w, int h, int r)
{
    float scale = 1.0f / (float)((r << 1) + 1);

    float t;
    // do left edge
    // 现在第 0 行上方缺两行，用顶行的横向结果 48 各补一次，t=96。
    t = id[0] * r;

    // 课堂的下一行每项都比上一行多 10。加入第 0、1、2 行的 48、58、68，得到 270。
    for (int y = 0; y < (r + 1); y++) {
        t += id[y * w];
    }

    // 列首的 od[0] 就是全图的 out[3]。像素 (3,0) 从原始 40 到横向 48，再到纵向 54。
    od[0] = t * scale;

    // 中心逐渐离开顶边，加入下面一行，减去一份顶行补值。
    for (int y = 1; y < (r + 1); y++) {
        t += id[(y + r) * w];
        t -= id[0];
        od[y * w] = t * scale;
    }

    // main loop
    // y=3、r=2 时，加入第 5 行，移出第 0 行。下标 ((y-r)*w)-w 等于 (y-r-1)*w。
    for (int y = (r + 1); y < (h - r); y++) {
        t += id[(y + r) * w];
        t -= id[((y - r) * w) - w];
        od[y * w] = t * scale;
    }

    // do right edge
    // 靠近底边后，新加入的项始终读取本列的最后一行。
    for (int y = h - r; y < h; y++) {
        t += id[(h - 1) * w];
        t -= id[((y - r) * w) - w];
        od[y * w] = t * scale;
    }
}

// 这两个 _global 核函数方便单独跟踪浮点数组。8×8 实验各用 <<<1,8>>> 启动一次，
// 先横向再纵向，放在同一流中。这里没有多余线程的越界保护，启动规模要恰好覆盖各行或各列。
__global__ void d_boxfilter_x_global(float *id, float *od, int w, int h, int r)
{
    // 横向让线程编号决定行号 y。线程 3 从全图下标 3×8=24 开始，顺序写出第 3 行的 8 个值。
    unsigned int y = blockIdx.x * blockDim.x + threadIdx.x;
    d_boxfilter_x(&id[y * w], &od[y * w], w, h, r);
}

__global__ void d_boxfilter_y_global(float *id, float *od, int w, int h, int r)
{
    // 纵向让线程编号决定列号 x。线程 3 从全图下标 3 开始，依次写 3、11、19、27 等位置。
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    d_boxfilter_y(&id[x], &od[x], w, h, r);
}

// texture version
// texture fetches automatically clamp to edge of image
// 纹理版让采样器处理边界，内层不用再写三段循环。能否复制边缘取决于实际的纹理描述。
// 这里传的是整数尺度的坐标。阅读时要核对 initTexture 中相应句柄的 normalizedCoords 和寻址模式。
// 默认茶壶图走下面的 d_boxfilter_rgba_x，课堂的 8×8 浮点实验直接调用前面的 _global 版本。
__global__ void d_boxfilter_x_tex(float *od, int w, int h, int r, cudaTextureObject_t tex)
{
    float        scale = 1.0f / (float)((r << 1) + 1);
    unsigned int y     = blockIdx.x * blockDim.x + threadIdx.x;

    float t = 0.0f;

    // 先取中心在 x=0 时的整段窗口。r=2 就把 -2、-1、0、1、2 依次作为采样坐标。
    for (int x = -r; x <= r; x++) {
        t += tex2D<float>(tex, x, y);
    }

    od[y * w] = t * scale;

    // 从第 1 列开始只读取两个端点。t 是当前线程私有的累加和，其他线程可同时处理自己的行。
    for (int x = 1; x < w; x++) {
        t += tex2D<float>(tex, x + r, y);
        t -= tex2D<float>(tex, x - r - 1, y);
        od[y * w + x] = t * scale;
    }
}

// 这个版本也能把沿列的两次读取写成 tex2D。文件末尾的两个封装实际都选择了普通显存做纵向读取。
__global__ void d_boxfilter_y_tex(float *od, int w, int h, int r, cudaTextureObject_t tex)
{
    float        scale = 1.0f / (float)((r << 1) + 1);
    unsigned int x     = blockIdx.x * blockDim.x + threadIdx.x;

    float t = 0.0f;

    for (int y = -r; y <= r; y++) {
        t += tex2D<float>(tex, x, y);
    }

    od[x] = t * scale;

    // 沿列移动时，传给 tex2D 的第一个坐标 x 不变，输出仍按 y*w+x 排在行主序数组里。
    for (int y = 1; y < h; y++) {
        t += tex2D<float>(tex, x, y + r);
        t -= tex2D<float>(tex, x, y - r - 1);
        od[y * w + x] = t * scale;
    }
}

// RGBA version
// reads from 32-bit unsigned int array holding 8-bit RGBA

// convert floating point rgba color to 32-bit integer
/*
 * 茶壶图的一个像素占 4 字节，R、G、B、A 各 8 位。计算时用 float4 分通道累加，
 * 避免把打包好的整数直接相加，让某个通道的进位破坏相邻通道。
 *
 * 以下数值来自半径 14、单轮处理 teapot1024.ppm 时，在 T400 上回读的 (782,132)。
 *                            R     G     B     A        按 32 位整数查看
 *   原始纹素                135   126    90     0          0x005A7E87
 *   横向写入 d_temp         134   127    93     0          0x005D7F86
 *   纵向写入 d_dest         105   100    73     0          0x00496469
 * 注意这里的四个分量属于同一像素。上个 FunctionPointers 示例的 uchar4 装的是四个灰度像素。
 */
__device__ unsigned int rgbaFloatToInt(float4 rgba)
{
    // __saturatef 逐分量限幅。比如 -0.5 变成 0，0.6 保持原值，1.8 变成 1。
    rgba.x = __saturatef(rgba.x); // clamp to [0.0, 1.0]
    rgba.y = __saturatef(rgba.y);
    rgba.z = __saturatef(rgba.z);
    rgba.w = __saturatef(rgba.w);
    // 从 [0,1] 乘回 255 后转 unsigned int，非负值的小数部分会被舍去。
    // R 放在最低 8 位，G、B、A 分别左移 8、16、24 位，再按位或成 0xAABBGGRR。
    // 横向先写回一次字节图，纵向再读出来，因此中间已经量化过。
    return ((unsigned int)(rgba.w * 255.0f) << 24) | ((unsigned int)(rgba.z * 255.0f) << 16)
         | ((unsigned int)(rgba.y * 255.0f) << 8) | ((unsigned int)(rgba.x * 255.0f));
}

__device__ float4 rgbaIntToFloat(unsigned int c)
{
    float4 rgba;
    // 例子取 c=0x005D7F86。右移让目标字节落到低 8 位，& 0xff 清掉其他位。
    // 依次取出 0x86、0x7F、0x5D、0x00，就是 134、127、93、0。常数约等于 1/255。
    // 横向纹理读取时硬件按配置完成颜色归一化，纵向读取的是打包整数，在这里手动做同样的尺度转换。
    rgba.x = (c & 0xff) * 0.003921568627f;         //  /255.0f;
    rgba.y = ((c >> 8) & 0xff) * 0.003921568627f;  //  /255.0f;
    rgba.z = ((c >> 16) & 0xff) * 0.003921568627f; //  /255.0f;
    rgba.w = ((c >> 24) & 0xff) * 0.003921568627f; //  /255.0f;
    return rgba;
}

// row pass using texture lookups
/*
 * 横向核函数。原图由参数 rgbaTex 提供，输出 od 指向 d_temp。
 * 每块 64 个线程，图高 1024，启动 16 个块。块 2 的线程 4 负责 y=2×64+4=132。
 * 这个线程从第 0 列顺序滑到第 1023 列。半径 14 时，保留的 t 包含 29 个采样结果的和。
 *
 * 横向读取若用普通行主序指针，同一 warp 在同一步会去取不同的行，间隔 1024×4 字节。
 * 本例用二维纹理读取邻近区域，利用二维空间局部性，也让硬件完成边界处理、插值和格式转换。
 * 实际收益取决于访问方式和 GPU。下面写 od 时仍是跨行写，可以在 boxFilter.html 的访存区观察。
 */
__global__ void d_boxfilter_rgba_x(unsigned int *od, int w, int h, int r, cudaTextureObject_t rgbaTex)
{
    float        scale = 1.0f / (float)((r << 1) + 1);
    unsigned int y     = blockIdx.x * blockDim.x + threadIdx.x;

    // as long as address is always less than height, we do work
    // 边界判断可以挡住超出图高的线程。外层启动用整数除法，不能靠这里把漏掉的尾行补回来。
    if (y < h) {
        // float4 t 同时保存四个通道各自的窗口和。它只属于当前线程，不需要和别的行同步。
        float4 t = make_float4(0.0f);

        // 先计算 x=0 对应的 29 次采样，横坐标从 -14 到 14。这里传的是纹理坐标，
        // 边界规则由 initTexture 决定。负坐标落在左边缘，行内其余位置继续使用线性过滤。
        for (int x = -r; x <= r; x++) {
            t += tex2D<float4>(rgbaTex, x, y);
        }

        // 第 132 行第一个输出落在下标 132×1024=135168。乘 1/29 只在写出均值时进行。
        od[y * w] = rgbaFloatToInt(t * scale);

        // 看从 x=781 到 x=782 这一步。原采样坐标是 767～795，新窗口是 768～796。
        for (int x = 1; x < w; x++) {
            // 右边新加 x+r=796。T400 实测将这个采样的 R 乘回 255 后约为 135.75。
            t += tex2D<float4>(rgbaTex, x + r, y);
            // 左边减去 x-r-1=767，R 约为 132.25。红通道的和换回字节尺度约为
            // 3890.26 + 135.75 - 132.25 = 3893.76，除以 29 得约 134.27，转整数后为 134。
            t -= tex2D<float4>(rgbaTex, x - r - 1, y);
            // 写 d_temp[132×1024+782]，即下标 135950，字节偏移为 543800，打包值为 0x005D7F86。
            // 块 2 的第一个 warp 分管第 128～159 行。固定 x=782，同一条写指令中相邻线程相差 4096 字节。
            od[y * w + x] = rgbaFloatToInt(t * scale);
        }
    }
}

// column pass using coalesced global memory reads
/*
 * 纵向核函数。输入是刚才得到的中间图 d_temp，输出是 d_dest。
 * 块 12 的线程 14 负责 x=12×64+14=782。本线程沿第 782 列从 y=0 一直算到 1023。
 *
 * 单个线程下一次循环会跨一行，但同一步中，相邻线程读的是同一行的相邻列。
 * 块 12 的第一个 warp 覆盖第 768～799 列，每个像素 4 字节，一次连续访问 128 字节。
 * 对照本例的对齐地址，横向写入覆盖 32 个 32 字节区段，纵向读取仅覆盖 4 个。
 * 这是按一条线性内存指令的地址算的，不能用区段数量直接推断实际访问显存的次数。
 */
__global__ void d_boxfilter_rgba_y(unsigned int *id, unsigned int *od, int w, int h, int r)
{
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    // 先把两个指针移到该列顶端。例如 id[0] 此后表示 d_temp[782]，id[y*w] 表示
    // d_temp[y*w+782]。列号已经加过一次，后面的数组下标只需保留跨行部分。
    id             = &id[x];
    od             = &od[x];

    float scale = 1.0f / (float)((r << 1) + 1);

    float4 t;
    // do left edge
    // 这里直接读线性显存，需要手动补上边界。第 0 行上方缺 14 项，每一项都复制第 0 行。
    t = rgbaIntToFloat(id[0]) * r;

    // 再加上真实的第 0～14 行，共 14+15=29 项。每次从 uint32 里取出四个分量再相加。
    for (int y = 0; y < (r + 1); y++) {
        t += rgbaIntToFloat(id[y * w]);
    }

    od[0] = rgbaFloatToInt(t * scale);

    // 前 14 次移动，移出的都是第 0 行的补值。随着下边进入新行，窗口逐步移入图像内部。
    for (int y = 1; y < (r + 1); y++) {
        t += rgbaIntToFloat(id[(y + r) * w]);
        t -= rgbaIntToFloat(id[0]);
        od[y * w] = rgbaFloatToInt(t * scale);
    }

    // main loop
    // 追踪同一线程的两个时刻。y=118 时，底部新加入第 132 行，此时读入 d_temp[135950]。
    // y=132 时，先前读入的这个像素仍在 t 中，并没有为了算中心像素再去读它一次。
    for (int y = (r + 1); y < (h - r); y++) {
        // 中心从第 131 行移到第 132 行。新加入第 146 行，全图下标为 146×1024+782=150286。
        t += rgbaIntToFloat(id[(y + r) * w]);
        // 移出第 117 行，下标为 120590。旧窗口 117～145 行变为 118～146 行。
        t -= rgbaIntToFloat(id[((y - r) * w) - w]);
        // 读回这 29 个中间像素，按字节求和得到 RGB (3067,2924,2141)，其中第 118～122 行为黑色。
        // 除以 29 约为 (105.76,100.83,73.83)，舍去小数得到 (105,100,73)，写 d_dest[135950]。
        // 代码在归一化的浮点尺度上计算，这里用 0～255 的尺度展示，便于对照图像。
        od[y * w] = rgbaFloatToInt(t * scale);
    }

    // do right edge
    // 纵向的末尾对应图片底部。越过最后一行时，重复加入本列第 h-1 行的值。
    for (int y = h - r; y < h; y++) {
        t += rgbaIntToFloat(id[(h - 1) * w]);
        t -= rgbaIntToFloat(id[((y - r) * w) - w]);
        od[y * w] = rgbaFloatToInt(t * scale);
    }
}

/*
 * initCuda(true) 传入主机图像，依次准备两份数组及各自的采样方式。
 *   d_array     ← 主机原图，rgbaTex 读取它。
 *   d_tempArray ← 另一轮需要的上轮结果，rgbaTexTempArray 读取它。
 * 一份数组能绑定多个纹理对象。对象描述如何读取，像素数据本身存在数组里。
 */
extern "C" void initTexture(int width, int height, void *pImage, bool useRGBA)
{
    // copy image data to array
    cudaChannelFormatDesc channelDesc;
    if (useRGBA) {
        // 四个无符号 8 位通道，每个 CUDA 数组元素正好占 4 字节。
        channelDesc = cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKindUnsigned);
    }
    else {
        channelDesc = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
    }
    // cudaMallocArray 传宽高，单位分别为元素和行。本例 1024×1024 个 RGBA 元素。
    checkCudaErrors(cudaMallocArray(&d_array, &channelDesc, width, height));

    size_t bytesPerElem = (useRGBA ? sizeof(uchar4) : sizeof(float));
    // 从目标数组的 (0,0) 开始。两个 width*bytesPerElem 分别是主机行跨度与每行复制宽度，
    // 单位都是字节。默认从主机向设备复制 1024 行，每行 4096 字节，共 4 MiB。
    checkCudaErrors(cudaMemcpy2DToArray(
        d_array, 0, 0, pImage, width * bytesPerElem, width * bytesPerElem, height, cudaMemcpyHostToDevice));

    // 这里只分配空间，尚未填入有效像素。第一轮必须先从 d_array 读，这和文件末尾的多轮问题有关。
    checkCudaErrors(cudaMallocArray(&d_tempArray, &channelDesc, width, height));

    // set texture parameters
    cudaResourceDesc texRes;
    memset(&texRes, 0, sizeof(cudaResourceDesc));

    // texRes 决定从哪份存储读取，下面的 texDescr 决定读到什么。
    texRes.resType         = cudaResourceTypeArray;
    texRes.res.array.array = d_array;

    cudaTextureDesc texDescr;
    memset(&texDescr, 0, sizeof(cudaTextureDesc));

    // 坐标按纹素计，如 (782,132)。它和 readMode 分别控制输入坐标与输出数值的尺度。
    texDescr.normalizedCoords = false;
    // 双线性插值下，纹素 (782,132) 的中心在 (782.5,132.5)。本例传整数坐标，
    // 取到的是第 781、782 列与第 131、132 行交叉处四个纹素的插值，四个权重均为 1/4。
    // 绿色分量为 (128+129+124+126)/4=126.75。加 0.5 后会取到原纹素的 126。
    texDescr.filterMode       = cudaFilterModeLinear;
    // 虽然填入 Wrap，CUDA 在非归一化坐标下会将它切换为 Clamp。越界时取最近的边缘值。
    texDescr.addressMode[0]   = cudaAddressModeWrap;
    texDescr.addressMode[1]   = cudaAddressModeWrap;
    // 按无符号 8 位通道读取，tex2D<float4> 返回 [0,1] 的四个浮点分量。
    // 取 (782,132) 时，将结果乘 255 后实测约为 (134,126.751,92,0)。这是单次采样，之后还要做 29 项平均。
    texDescr.readMode         = cudaReadModeNormalizedFloat;

    // 这里无条件创建 RGBA 纹理。单独测试 initTexture(..., false) 时，输入改成了单通道 float，
    // 在本次 CUDA 13.2 环境下用归一化读取方式创建该对象会报错。默认的 true 路径可以正常创建。
    checkCudaErrors(cudaCreateTextureObject(&rgbaTex, &texRes, &texDescr, NULL));

    memset(&texRes, 0, sizeof(cudaResourceDesc));

    texRes.resType         = cudaResourceTypeArray;
    // 换绑另一份数组。每轮实际写入 d_tempArray 的地方是下方的 cudaMemcpy2DToArray。
    texRes.res.array.array = d_tempArray;

    memset(&texDescr, 0, sizeof(cudaTextureDesc));

    texDescr.normalizedCoords = false;
    texDescr.filterMode       = cudaFilterModeLinear;
    texDescr.addressMode[0]   = cudaAddressModeClamp;
    texDescr.addressMode[1]   = cudaAddressModeClamp;
    texDescr.readMode         = cudaReadModeNormalizedFloat;

    // 下一轮拿到同一个纹理句柄即可读取更新后的数组，创建对象本身不会把原图复制到这里。
    checkCudaErrors(cudaCreateTextureObject(&rgbaTexTempArray, &texRes, &texDescr, NULL));

    memset(&texRes, 0, sizeof(cudaResourceDesc));

    texRes.resType         = cudaResourceTypeArray;
    texRes.res.array.array = d_array;

    memset(&texDescr, 0, sizeof(cudaTextureDesc));

    // 下面的 tex 和 texTempArray 另用归一化坐标、点采样、原始元素类型。它们和上面的
    // RGBA 对象是两套配置。若复用浮点纹理核函数，应同时核对坐标单位和寻址模式。
    texDescr.normalizedCoords = true;
    texDescr.filterMode       = cudaFilterModePoint;
    texDescr.addressMode[0]   = cudaAddressModeWrap;
    texDescr.addressMode[1]   = cudaAddressModeWrap;
    texDescr.readMode         = cudaReadModeElementType;

    checkCudaErrors(cudaCreateTextureObject(&tex, &texRes, &texDescr, NULL));

    memset(&texRes, 0, sizeof(cudaResourceDesc));

    texRes.resType         = cudaResourceTypeArray;
    texRes.res.array.array = d_tempArray;

    memset(&texDescr, 0, sizeof(cudaTextureDesc));

    texDescr.normalizedCoords = true;
    texDescr.filterMode       = cudaFilterModePoint;
    texDescr.addressMode[0]   = cudaAddressModeWrap;
    texDescr.addressMode[1]   = cudaAddressModeWrap;
    texDescr.readMode         = cudaReadModeElementType;

    checkCudaErrors(cudaCreateTextureObject(&texTempArray, &texRes, &texDescr, NULL));
}

extern "C" void freeTextures()
{
    // 清理时先销毁四个采样句柄，再释放实际存放像素的两份数组。d_temp 在 boxFilter.cpp 单独释放。
    checkCudaErrors(cudaDestroyTextureObject(tex));
    checkCudaErrors(cudaDestroyTextureObject(texTempArray));
    checkCudaErrors(cudaDestroyTextureObject(rgbaTex));
    checkCudaErrors(cudaDestroyTextureObject(rgbaTexTempArray));
    checkCudaErrors(cudaFreeArray(d_array));
    checkCudaErrors(cudaFreeArray(d_tempArray));
}

/*
    Perform 2D box filter on image using CUDA

    Parameters:
    d_temp - pointer to temporary storage in device memory
    d_dest - pointer to destination image in device memory
    width  - image width
    height - image height
    radius - filter radius
    iterations - number of iterations

*/
// 单通道浮点封装选用横向纹理核函数和纵向全局内存核函数。
// boxFilter.cpp 中的三个运行入口都调用下一段 boxFilterRGBA。两者共享的多轮判断问题见下方。
extern "C" double boxFilter(float              *d_temp,
                            float              *d_dest,
                            int                 width,
                            int                 height,
                            int                 radius,
                            int                 iterations,
                            int                 nthreads,
                            StopWatchInterface *timer)
{
    // var for kernel timing
    double dKernelTime = 0.0;

    // sync host and start computation timer_kernel
    checkCudaErrors(cudaDeviceSynchronize());

    for (int i = 0; i < iterations; i++) {
        sdkResetTimer(&timer);
        // use texture for horizontal pass
        // 此处使用的是总轮数。只要总轮数大于 1，连 i=0 都会读取尚未写入的临时数组。
        if (iterations > 1) {
            d_boxfilter_x_tex<<<height / nthreads, nthreads, 0>>>(d_temp, width, height, radius, texTempArray);
        }
        else {
            d_boxfilter_x_tex<<<height / nthreads, nthreads, 0>>>(d_temp, width, height, radius, tex);
        }

        // d_temp 存横向结果，随后被纵向核函数读取。两个启动都走默认流，依靠流内顺序交接。
        d_boxfilter_y_global<<<width / nthreads, nthreads, 0>>>(d_temp, d_dest, width, height, radius);

        // sync host and stop computation timer_kernel
        checkCudaErrors(cudaDeviceSynchronize());
        dKernelTime += sdkGetTimerValue(&timer);

        // 准备下一轮横向采样所需的二维数组。复制方向为设备到设备，行宽换算为字节。
        if (iterations > 1) {
            // copy result back from global memory to array
            checkCudaErrors(cudaMemcpy2DToArray(d_tempArray,
                                                0,
                                                0,
                                                d_dest,
                                                width * sizeof(float),
                                                width * sizeof(float),
                                                height,
                                                cudaMemcpyDeviceToDevice));
        }
    }

    return ((dKernelTime / 1000.) / (double)iterations);
}

// RGBA version
/*
 * 从 boxFilter.cpp 的 runSingleTest、display 或 runBenchmark 进入这个主机函数。
 * 参数 d_temp 和 d_dest 是设备地址。默认运行时，width=height=1024，radius=14，
 * iterations=1，nthreads=64。返回的 double 用于计时，图像结果经 d_dest 写回。
 *
 * 一轮完整滤波包含两个核函数。以单轮自动测试为例，读写方向如下。
 *   原始图 d_array → rgbaTex → 横向核函数 → d_temp → 纵向核函数 → d_dest
 *
 * 想把均值滤波做三轮，下一轮应接收上一轮的完整二维结果。原版多轮分支有问题，
 * 此处保留原算法供对照，独立修复见 NVIDIA/cuda-samples PR #492。
 */
extern "C" double boxFilterRGBA(unsigned int       *d_temp,
                                unsigned int       *d_dest,
                                int                 width,
                                int                 height,
                                int                 radius,
                                int                 iterations,
                                int                 nthreads,
                                StopWatchInterface *timer)
{
    // var for kernel computation timing
    double dKernelTime;

    for (int i = 0; i < iterations; i++) {
        // sync host and start kernel computation timer_kernel
        // 留意计时变量在循环内清零，循环结束时只剩最后一轮读数。默认基准测试指定 iterations=1。
        // 若要测多轮平均，应在循环外清零并逐轮累计。计时器还需要由调用方启动。
        dKernelTime = 0.0;
        // 主机先等先前的设备工作完成，再重置计时读数。两个核函数之间没有这次主机等待。
        checkCudaErrors(cudaDeviceSynchronize());
        sdkResetTimer(&timer);

        // use texture for horizontal pass
        // 例如 iterations=3，i 取 0、1、2 时条件都成立。第一次可能读到未初始化数据，
        // 后续调用还可能沿用上一帧的结果。本机原版测两轮和三轮时图像全黑，未初始化的值没有固定保证。
        // 修复版按 i > 0 判断，只有第 1、2 轮从临时数组读，第 0 轮从原图读。
        if (iterations > 1) {
            d_boxfilter_rgba_x<<<height / nthreads, nthreads, 0>>>(d_temp, width, height, radius, rgbaTexTempArray);
        }
        else {
            // 默认单轮走这里。图高 1024，按行分工，启动 1024/64=16 个块，每块 64 个线程。
            // 第三个参数 0 表示每块额外动态共享内存为 0。第四个参数省略，使用默认流。
            d_boxfilter_rgba_x<<<height / nthreads, nthreads, 0>>>(d_temp, width, height, radius, rgbaTex);
        }

        // 按列分工，块数取决于图宽。两个核函数提交到同一流，所有横向输出就绪后才执行纵向。
        // 这里的两个网格大小都用向下取整。1024 可被 64 整除，若改为不整除的尺寸要同时处理尾行、尾列。
        d_boxfilter_rgba_y<<<width / nthreads, nthreads, 0>>>(d_temp, d_dest, width, height, radius);

        // sync host and stop computation timer_kernel
        // CPU 等两个核函数执行结束，再读取计时器。接下来若有设备到设备的回拷，其耗时不在这次读数内。
        checkCudaErrors(cudaDeviceSynchronize());
        dKernelTime += sdkGetTimerValue(&timer);

        // 当前轮的 d_dest 已经包含整张图，下一轮的纹理读取需要将它复制到 d_tempArray。
        // 原版在最后一轮也复制一次。修复版用 i+1 < iterations 判断是否还有下一轮。
        if (iterations > 1) {
            // copy result back from global memory to array
            // 前两个零是目标数组起点。源行跨度和每行复制宽度均为 1024×4=4096 字节。
            // 复制全部 1024 行，数据始终留在设备端。这一步不同于 CPU 回读结果。
            checkCudaErrors(cudaMemcpy2DToArray(d_tempArray,
                                                0,
                                                0,
                                                d_dest,
                                                width * sizeof(unsigned int),
                                                width * sizeof(unsigned int),
                                                height,
                                                cudaMemcpyDeviceToDevice));
        }
    }

    // 计时器的毫秒数除以 1000 换算为秒。多轮时需结合循环内 dKernelTime 的清零位置解读。
    return ((dKernelTime / 1000.) / (double)iterations);
}

#endif // #ifndef _BOXFILTER_KERNEL_H_
