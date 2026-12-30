# CUDA 问题与自测

[学习进度](progress.md) · [知识笔记](knowledge.md) · [示例索引](README.md)

## 待解问题

目前没有明确遗留的问题。新增时记下具体函数、输入值和卡住的那一步。讲清楚后，把结论放进知识笔记，在本页留一个链接。

## Warp 投票

先看 [VoteAnyKernel1](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVote_kernel.cuh#L60) 和 [VoteAllKernel2](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVote_kernel.cuh#L93)。同一个 warp 里，32 号线程读到 0，33 号读到 33。这两个线程分别会把什么写进 `result[tx]`？

<details>
<summary>核对前两项测试</summary>

这里把 0 当成假，非零当成真。32～63 号线程中，偶数号输入都是 0，奇数号输入都是非零。只看 32 号和 33 号就能确定这个 warp 既有假也有真。第一个核函数问“有没有一个为真”，所以两个线程都写入 1。第二个核函数问“是否全部为真”，所以两个线程都写入 0。[输入数据生成位置](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVoteIntrinsics.cu#L81)

示例默认只打印每项测试是否通过。下表是在 T400 上用临时测试程序调用原核函数后读到的值。

| `tx` | `input[tx]` | 第一个核函数的 `result[tx]` | 第二个核函数的 `result[tx]` |
| --- | --- | --- | --- |
| 32 | 0 | 1 | 0 |
| 33 | 33 | 1 | 0 |

</details>

再看 [VoteAnyKernel3](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVote_kernel.cuh#L117)。

核函数用 96 个线程组成 3 个 warp，每个 warp 有 32 个线程。每个线程判断 `tx >= 48`。同一个 warp 内的 32 号和 50 号线程，各自的判断、`__any_sync` 和 `__all_sync` 各是什么？如果 32 号线程自己的条件为假，它为什么还能收到真的投票结果？

<details>
<summary>展开核对 32 号和 50 号线程</summary>

它们都在第二个 warp，编号范围是 32～63。32～47 号共 16 个线程条件为假，48～63 号共 16 个线程条件为真。示例用掩码 `0xffffffff` 让这个 warp 的全部 32 个线程参与。

| 线程 | 自己的条件 | 至少一个为真 `__any_sync` | 全部为真 `__all_sync` |
| --- | --- | --- | --- |
| 32 号 | 假 | 真 | 假 |
| 50 号 | 真 | 真 | 假 |

再对照源码的写入顺序。每个线程占 3 个位置，依次记录 any、自身条件、all。因此 32 号线程对应 `info[96..98]`，内容为真、假、假。50 号线程对应 `info[150..152]`，内容为真、真、假。主机先把结果缓冲区清零，核函数只在 all 为真时写入第三个位置。[主机端初始化与启动](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVoteIntrinsics.cu#L376)

</details>

### CPU 怎样数错误

如果第一次投票拷回后，将 `h_result[32]` 和 `h_result[33]` 都改成 0，会记录几次错误？如果第三项把 `hinfo[150]` 和 `hinfo[151]` 都改成 0 呢？

<details>
<summary>核对两种统计方式</summary>

第一次只记录 1 次。[checkErrors2](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVoteIntrinsics.cu#L143) 计算区间和 30，表达式 `30 != 32` 为真，转成整数是 1。第三项记录 2 次。50 号线程应写出 `[1, 1, 0]`，现在有两个位置和预期不符，[逐项检查](../cpp/0_Introduction/simpleVoteIntrinsics/simpleVoteIntrinsics.cu#L236) 会累加两次。

</details>

### 最后一批只有三个点

一个 warp 分批处理 35 个点，第二轮只有 32 和 34 号点落在左上区域。哪些 lane 读了点？哪些 lane 参加投票？位图和计数是多少？

<details>
<summary>先算 lane 编号，再看位图</summary>

lane 0、1、2 分别读取下标 32、33、34。所有 32 个 lane 都参加投票，其中只有 0 和 2 投真，位图为 `0b0101`，即 5。`__popc(5)` 数出两个 1。其余 29 个 lane 必须避免读取范围外的数据。[核函数和三次循环条件判断](simpleVoteIntrinsics.md#让一个-warp-分批处理-35-个点)

</details>

## L2 缓存

把 [128 KiB 窗口](../cpp/0_Introduction/simpleAttributes/simpleAttributes.cu#L282) 的 `hitRatio` 改为 0.5，另外两个字段保持原样。约多少数据会优先保留？`trash` 会受 `missProp` 控制吗？能用 `atomicAdd(&hit, 1)` 的结果算出实际命中率吗？

<details>
<summary>核对窗口内外和计数器的含义</summary>

窗口内约 64 KiB 使用 `Persisting`，另外约 64 KiB 使用 `Normal`，具体选中哪些段由硬件决定。`trash` 在这个窗口外。`hit` 是块内的循环计数器，无论数据来自 L2 还是显存，走完一轮都会加 1，因而无法推算命中率。[跟踪一次具体读取](knowledge.md#l2-缓存访问策略)

</details>

## 块内最小值和计时

假设在 [clock.cu 初始化之后](../cpp/0_Introduction/clock/clock.cu#L179)、拷入 GPU 之前，只把 `input[356]` 改为 `-5.0f`。在 block 3 里，哪个线程读到它？哪个线程写该 warp 的结果？谁写 `output[3]`？其余 63 个块会得到什么？

<details>
<summary>跟踪一个来自输入数组后半段的最小值</summary>

`356 - 256 = 100`，所以 100 号线程读到 100 和 -5，局部最小值是 -5。它位于 warp 3 的 lane 4。这个 warp 的 lane 0 是 96 号线程，由它把 -5 写入共享内存。块内 0 号线程再合并 8 组的结果，把 -5 写到 `output[3]`。每块读的都是同一份输入，64 个输出都应为 -5。[对照原始输入的归约过程](knowledge.md#块内归约和时钟计数)

即使换了最小值，block 3 仍由 0 号线程写 `timer[3]` 和 `timer[67]`。程序[仅拷回计时数组](../cpp/0_Introduction/clock/clock.cu#L194)，因此不会在终端看到这 64 个最小值。

</details>

## 每块的共享内存

保留 [fp16ScalarProduct 的静态数组](../cpp/0_Introduction/fp16ScalarProduct/fp16ScalarProduct.cu#L146)，只把核函数启动参数改成 `<<<128, 128, 512>>>`。每块共有多少字节共享内存？可以直接用 `shArray[128]` 吗？

<details>
<summary>核对数组长度和启动参数</summary>

每块原有 `128 × 4 = 512` 字节静态共享内存，另加 512 字节动态空间，共 1024 字节。原数组的合法下标仍是 0～127，访问 `shArray[128]` 会越界。想用额外的空间，可以另行声明 `extern __shared__ half2 scratch[];`。[三种申请方式](knowledge.md#静态和动态共享内存)

</details>

## 半精度累加

假设在最后一轮归约时，`v[0].x = 2048`，`v[1].x = 1`。两种写法都用半精度相加，再转成 `float`。如果其他部分完全相同，程序还能打印 `PASSED` 吗？

<details>
<summary>区分两种写法一致和结果精确</summary>

可以。两种写法都可能把 2049 舍入为 2048，得到相同的结果。[主机比较的只是两次总和的差](../cpp/0_Introduction/fp16ScalarProduct/fp16ScalarProduct.cu#L354)。要保留这一项，需要在这次相加之前提高精度。[对照 FP32 累加](knowledge.md#fp16-什么时候能加速)

</details>

## 纹理采样位置

假设把 [transformKernel](../cpp/0_Introduction/simpleTexture/simpleTexture.cu#L90) 的旋转角度设为 0，保留双线性过滤。输出 `(256, 256)` 会直接拿到原图同下标的灰度 196 吗？怎样才能正好采到这一格的中心？

<details>
<summary>核对半张图和半个像素的区别</summary>

角度为 0 时，减去再加回的半张图相互抵消，最终 UV 为 `(x / width, y / height)`，这里的除法按浮点数计算。代入得到 `(0.5, 0.5)`，恰好处在四个纹素的交界处，插值结果对应灰度 195.5。

要在零旋转时正好采到原图同一格的中心，使用 `((x + 0.5f) / width, (y + 0.5f) / height)`。本例两个方向各多走 `0.5 / 512`，对应灰度 196。[查看四个邻点的数值](knowledge.md#纹素中心在哪里)

</details>

## 分层纹理的读写

仍看 [transformKernel 的最后一行](../cpp/0_Introduction/simpleLayeredTexture/simpleLayeredTexture.cu#L102)。把层号从 2 换成 3，观察同一位置 `(300, 256)`。传给纹理的 UV、读到的值、写入的值和输出下标，哪些发生了变化？

<details>
<summary>先固定层内位置，再计算整层偏移</summary>

UV 仍是 `(300.5 / 512, 256.5 / 512)`。原例每层都从 0 开始填数，所以两次都读到 `256 × 512 + 300 = 131372`。层号加 1，写入值也加 1，从 -131370 变成 -131369。输出位置向后移动一整层，数组下标由 655660 变成 `655660 + 262144 = 917804`。[查看五层推算表](knowledge.md#同一位置换一层会变什么)

</details>

如果只把 `tex2DLayered` 的最后一个参数固定为 0，另外两处 `layer` 保留原样，[默认校验](../cpp/0_Introduction/simpleLayeredTexture/simpleLayeredTexture.cu#L309)能发现读错了层吗？怎样改变输入让这个错误暴露出来？

<details>
<summary>给每层同一位置填入不同的值</summary>

原例的五层内容完全相同，读错层也能通过比较。假设把[输入值](../cpp/0_Introduction/simpleLayeredTexture/simpleLayeredTexture.cu#L148)换成 `layer × 1000000 + i`。在层号 2、层内下标 100 处，CPU 期望 `-2000100 + 2 = -2000098`。误读第 0 层只会得到 `-100 + 2 = -98`。这两个值足以让校验失败。[对照输入初始化和校验规则](knowledge.md#怎样验证读对了层)

</details>

## 立方体贴图的方向

保持线程的列和行为 `(36, 32)`。把 [面 0](../cpp/0_Introduction/simpleCubemapTexture/simpleCubemapTexture.cu#L120) 换成 [面 2](../cpp/0_Introduction/simpleCubemapTexture/simpleCubemapTexture.cu#L142)，哪一个方向分量固定为 1？沿图向下移动，哪个分量会增大？原位置的输出数组下标是多少？

<details>
<summary>先固定面内偏移，再换朝向</summary>

面内偏移保持 `u = 9/64、v = 1/64`。面 2 朝 +Y，方向为 `(u, 1, v)`，固定的是 `cy`。向下移动时 `v` 增大，`cz` 随之增大。移动前的输出下标为 `2 × 4096 + 32 × 64 + 36 = 10276`，写入值为 -10276。[用交互图核对](../cpp/0_Introduction/simpleCubemapTexture/simpleCubemapTexture.html)

</details>

假设只把 [+X 面的 `cz = -u`](../cpp/0_Introduction/simpleCubemapTexture/simpleCubemapTexture.cu#L120) 写成 `cz = u`，其他代码保持原样。线程 `(36, 32)` 还会读到 +X 面吗？会把什么值写到哪里？

<details>
<summary>把输入采样位置与输出下标分开算</summary>

`cx = 1` 仍是绝对值最大的分量，所以仍选 +X。采样器用 `-cz` 还原横向偏移，读到的列变成 `63 - 36 = 27`，行仍为 32。采样值为 `32 × 64 + 27 = 2075`。写地址仍由原来的 `x、y、face` 计算，结果是 `g_odata[2084] = -2075`，与期望的 -2084 不符。[查看正负号的推导](knowledge.md#从方向推回纹素)

</details>

## 行跨度和回绕寻址

打开[行跨度交互图](../cpp/0_Introduction/simplePitchLinearTexture/simplePitchLinearTexture.html)，仍选 B2，假设 GPU 行跨度从 32 字节变为 24 字节。CPU 与 GPU 两边的 `float` 下标、字节偏移和 [cudaMemcpy2D](../cpp/0_Introduction/simplePitchLinearTexture/simplePitchLinearTexture.cu#L238) 每行的拷贝量分别是多少？

<details>
<summary>先算两端各自的行跨度，再看有效宽度</summary>

B2 是第 1 行第 2 列。CPU 每行 5 个元素，下标为 `1 × 5 + 2 = 7`，偏移 28 字节。GPU 每行跨过 `24 / 4 = 6` 个元素，下标为 `1 × 6 + 2 = 8`，偏移 32 字节。每行仍只复制 5 个 float，即 20 字节，跳过 GPU 行尾的 4 字节填充。[查看单位对照](knowledge.md#宽度和行跨度分别用什么单位)

</details>

在 [shiftPitchLinear](../cpp/0_Introduction/simplePitchLinearTexture/simplePitchLinearTexture.cu#L105) 中，输出坐标为 `(2043, 2041)` 的线程读取哪个输入纹素？循环执行 100 次后，这个输出位置的值会变吗？

<details>
<summary>看两轴什么时候刚好越过边界</summary>

两个分量加上偏移后恰好都是 2048，归一化后为 `(1, 1)`。Wrap 将它们都回绕到 0，读到输入 `(0, 0)` 的值 0。每次都从原输入纹理采样并覆盖同一输出位置，最后仍是 0。[查看线程的读写过程](knowledge.md#从输出位置找输入纹素)

</details>

## Surface 写入和纹理读取

在 [surfaceWriteKernel](../cpp/0_Introduction/simpleSurfaceWrite/simpleSurfaceWrite.cu#L91) 中，第 276 行的第 300 列应当传入哪两个 Surface 坐标？如果只把 `x * 4` 改成 `x`，这一列会写到哪里？`cudaBoundaryModeTrap` 能发现这一次写错吗？

<details>
<summary>用行内字节偏移核对</summary>

正确坐标是 `(1200, 276)`。如果传 `(300, 276)`，300 字节对应第 75 列。这个地址在行内且恰好按 4 字节对齐，单看这次写入不会触发越界错误。其他列可能还会遇到对齐问题。[对照寻址单位](knowledge.md#四个写入线程怎样影响一个输出像素)

</details>

将[交互图](../cpp/0_Introduction/simpleSurfaceWrite/simpleSurfaceWrite.html)恢复原图后，只把左下格灰度从 196 改为 0。输出位置 `(300, 256)` 会比只把左上格改为 0 时更亮还是更暗？预热和计时两次旋转会累积吗？

<details>
<summary>看四个邻点的权重，再追踪两次旋转的输入</summary>

左下格在采样中的权重约为 52.71%，大于左上格的 35.92%。把左下格清零后，推算灰度约为 91.62，截去小数得到 91，比只改左上格时的 125 更暗。两次旋转都从 `cuArray` 读取并写回 `dData`，所以角度不会累加。[两块存储的分工](knowledge.md#surface-和-texture-共用一个数组)

</details>

## 三维采样和像素缓冲区

在[交互图](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D.html)里保持 `w = 0.5`，从 Linear 切到 Point。输出像素 `(128, 128)` 对应哪个体素？PBO 的四个字节和写入偏移怎么变？

<details>
<summary>先选体素，再按小端字节序排列</summary>

点采样对 `(0.25, 0.25, 0.5) × 32` 各分量向下取整，得到 `(8, 8, 16)`，读到的原始值为 115。输出从十六进制 `63 00 00 00` 变为 `73 00 00 00`，偏移仍是 `(128 × 512 + 128) × 4 = 262656` 字节。线程和输出位置都没变。[八个邻点的原始值](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D_kernel.cu#L65)

</details>

[render](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D.cpp#L164) 和 [runAutoTest](../cpp/0_Introduction/simpleTexture3D/simpleTexture3D.cpp#L379) 都把 `d_output` 传给同一个 `render_kernel`。为什么只有自动测试调用 `cudaFree(d_output)`？下一帧能直接复用上次得到的指针吗？

<details>
<summary>找出两条路径中分配缓冲区的 API</summary>

交互模式由 GL 的 `glBufferData` 分配存储，CUDA 每帧映射后取指针，解除映射后就不能再用这个指针。下一次映射返回的地址可能不同。退出时先注销资源，再调用 `glDeleteBuffers`。自动测试由 `cudaMalloc` 分配，所以使用 `cudaFree`。[查看资源归属和同步顺序](knowledge.md#一块-pbo-由谁访问和释放)

</details>

## 从窗口反查纹素和线程

在[交互图](../cpp/0_Introduction/simpleCUDA2GL/simpleCUDA2GL.html)里保留窗口像素 `(37, 10)`，只勾选四个角都改用 `1 − v`。现在是哪一个线程生成了这个位置显示的颜色？四边形左下角在窗口中的位置会变吗？

<details>
<summary>先算纹素行号，再除以块高</summary>

新 v 为 `1 − 10.5/512 = 501.5/512`，最近点采样读到纹素 `(37, 501)`。`37 = 2 × 16 + 5`，`501 = 31 × 16 + 5`，所以是块 `(2, 31)` 的线程 `(5, 5)`。它写入下标 `501 × 512 + 37 = 256549`。两个坐标的第 5 位都是 1，红、蓝各为 100，显示紫色。只改 UV 时顶点位置不变，四边形左下角仍在窗口边界 `(0, 0)`。[对照顶点与 UV](knowledge.md#顶点位置和-uv-原点)

</details>

在 [generateCUDAImage](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L269) 的 `#else` 分支中，如果已经拿到 `texture_ptr`，此时纹理里有本帧的颜色了吗？能否直接用 `texture_ptr[5157]` 读取像素？

<details>
<summary>区分取得访问权限与拷贝数据</summary>

此时核函数的输出目标是 `cuda_dest_resource`。取到 `texture_ptr` 只获得本次映射的 CUDA 数组句柄，不能用普通指针下标读取。随后 `cudaMemcpyToArray` 才把线性显存中的像素拷入纹理，解除映射后 GL 可以使用它。[两种资源的交接顺序](knowledge.md#映射缓冲区和映射纹理)

</details>

[`gl_TexCoord[0].xy`](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L232) 与 [`glUniform1i(id, 0)`](../cpp/0_Introduction/simpleCUDA2GL/main.cpp#L379) 都有一个 0。如果换用纹理单元 1，还能继续用第 0 组 UV 吗？

<details>
<summary>区分采样坐标与纹理来源</summary>

可以。第一个 0 选第 0 组纹理坐标，第二个 0 让采样器从纹理单元 0 读取。将目标纹理绑定到单元 1，并把采样器的值设为 1，仍能用原来的第 0 组 UV 决定采样位置。[着色器如何传递 UV](knowledge.md#顶点位置和-uv-原点)

</details>

## 跨 API 启动向量加法

读 [args 数组](../cpp/0_Introduction/simpleDrvRuntime/simpleDrvRuntime.cpp#L214)。在这次 64 位环境里，`args[0]` 和 `args[3]` 都占 8 字节。驱动从这两个地址分别读取多少字节？哪一步搬运 A 的 200000 字节？

<details>
<summary>把指针数组和核函数形参分开看</summary>

驱动从 `&d_A` 读 8 字节，得到 A 的设备首地址。从 `&N` 读 4 字节，得到整数 50000。两个地址存放在主机端的数组里。A 的数据由之前提交的 [cudaMemcpyAsync](../cpp/0_Introduction/simpleDrvRuntime/simpleDrvRuntime.cpp#L192) 搬运。[对照最后一个有效线程的读写](knowledge.md#从主机参数到最后一个线程)

</details>

保持当前上下文不变，A、B 的拷入和 C 的拷回仍在原来的非阻塞流上，只有 [cuLaunchKernel](../cpp/0_Introduction/simpleDrvRuntime/simpleDrvRuntime.cpp#L229) 换到另一条非阻塞流。只在最后等待原来的流，结果可靠吗？

<details>
<summary>找出两处需要跨流等待的地方</summary>

不可靠。计算流要等输入流完成两次拷入，拷贝流还要等计算流写完 C 才能拷回。可以在两次拷入后记录一个事件，让计算流等它，再在核函数之后记录另一个事件，让拷贝流等它。最后由 CPU 等待拷回完成。[上下文和流各管什么](knowledge.md#上下文和流各管什么)

</details>

在这次 T400 的构建目录里保留可执行文件和 `vectorAdd_kernel64.fatbin`，只修改源文件中的加法，直接再次启动程序会执行新算法吗？如果换成 [vectorAdd_nvrtc](../cpp/0_Introduction/vectorAdd_nvrtc/vectorAdd.cpp#L72) 呢？

<details>
<summary>先找程序启动时实际读取的文件</summary>

`simpleDrvRuntime` 加载的是之前构建的 fatbin，需要重新生成它才会用上新代码。`vectorAdd_nvrtc` 运行时读取它自己的 `vectorAdd_kernel.cu`。如果改的是它实际读到的那份源码，且编译成功，就会执行改后的代码。若 CPU 仍按加法校验，改变运算还可能导致校验失败。[动态加载和运行时编译](knowledge.md#动态加载和运行时编译)

</details>

## 参数数组和字节偏移

读 [vectorAddDrv 的 else](../cpp/0_Introduction/vectorAddDrv/vectorAddDrv.cpp#L193)。如果只把 `void *argBuffer[16]` 改成 `void *argBuffer[256]`，在 64 位环境中，写入 `d_B` 的起点会从偏移 64 变到偏移 8 吗？

<details>
<summary>先算一个数组元素的大小</summary>

不会。增加元素个数只会扩大容量。写完 `d_A` 后 `offset = 8`，表达式 `&argBuffer[8]` 仍然跨过 8 个指针，每个 8 字节。用字节数组才能让下标 8 直接表示偏移 8 字节。[四个参数的位置](knowledge.md#offset-在数什么)

</details>

假设已经把四个实参正确放入了 `unsigned char packed[28]`。现在能直接把 `packed` 强转成 `void **` 传给 `extra` 吗？为什么还要传 `&used`？

<details>
<summary>分清参数值、配置项和长度</summary>

不能。缓冲区开头是 `d_A` 的设备地址值，驱动从 `extra` 开头要读取的却是配置项标记。配置表用 `CU_LAUNCH_PARAM_BUFFER_POINTER` 指出数据地址，用 `CU_LAUNCH_PARAM_BUFFER_SIZE` 后的 `&used` 指出到哪里读取 `size_t` 类型的字节数，最后用 `CU_LAUNCH_PARAM_END` 收尾。[对照 config 写法](knowledge.md#extra-如何描述打包好的参数)

</details>

如果没有定义 `_DEBUG`，[cuCtxSynchronize](../cpp/0_Introduction/vectorAddDrv/vectorAddDrv.cpp#L281) 不会执行。CPU 在 `cuLaunchKernel` 返回后能直接校验 `h_C` 吗？在哪一步之后才能读到结果？

<details>
<summary>追踪最后一次写入 h_C 的操作</summary>

核函数异步写入的是显存中的 `d_C`。同一默认流上的 `cuMemcpyDtoH` 接着把结果拷回 `h_C`。这个调用成功返回后，CPU 才能读取完整的结果。[两例的等待方式](knowledge.md#从混用两套-api-到只用-driver)

</details>

## 虚拟地址和显存分段

原例中 `N = 50000`，T400 的最小分配粒度为 2 MiB。为什么 [cuMemcpyHtoD](../cpp/0_Introduction/vectorAddMMAP/vectorAddMMAP.cpp#L237) 只传 200000，而 [simpleFreeMultiDeviceMmap](../cpp/0_Introduction/vectorAddMMAP/vectorAddMMAP.cpp#L280) 要传 2097152？块 195 的线程 80 能用剩下的空间多算一个元素吗？

<details>
<summary>区分数组长度与映射容量</summary>

主机数组只有 50000 个 float，共 200000 字节。设备端实际预留并映射了 2097152 字节，释放时要归还完整范围。线程 80 的下标为 50000，已经超过最后一个有效下标 49999。即使地址仍落在映射区内，也没有对应的有效输入。[按单卡粒度取整](knowledge.md#为什么只拷贝-200000-字节却释放-2-mib)

</details>

刚执行完 [cuMemRelease](../cpp/0_Introduction/vectorAddMMAP/multidevicealloc_memmap.cpp#L189)，还未执行 `cuMemSetAccess`。此时物理显存还在吗？核函数可以读取 `A[0]` 吗？

<details>
<summary>分别看资源是否存在和设备有没有权限</summary>

映射成功后，映射仍引用那份物理分配，释放句柄不会立即释放显存。此时访问权限仍为 0，要等 `cuMemSetAccess` 给执行核函数的 GPU 授权后才能访问。[分配与映射的生命周期](knowledge.md#从预留地址到解除映射)

</details>

在[交互图](../cpp/0_Introduction/vectorAddMMAP/vectorAddMMAP.html)中选“双卡 4 MiB”。假设 `residentDevices = {0, 1}`，`mappingDevices = {0}`，哪张卡执行读取 `A[524288]` 的线程？这个数在第几段，距该段起点多少字节？

<details>
<summary>从数组下标算出虚拟地址和段内偏移</summary>

本例在 GPU 0 上启动计算。块 2048 的线程 0 读取的下标为 524288，距 `d_A` 的偏移为 2097152 字节，恰好是 GPU 1 提供的第二段起点，段内偏移为 0。前一个元素仍在 GPU 0 的显存中。[跨过两段的边界](knowledge.md#连续地址怎样跨过两段显存)

</details>

## 运行时编译与核函数入口

运行时打印了两次 `Using CUDA Device [0]`。核函数也启动了两次吗？如果只改 `numElements`，已经拿到的函数句柄还可以用吗？

<details>
<summary>分别数一数选卡、编译和启动调用</summary>

[编译和加载各选了一次设备](knowledge.md#从源码到函数句柄)。本例只调用一次 `nvrtcCompileProgram` 和一次 `cuLaunchKernel`。在同一有效上下文和模块中，长度作为普通实参传入，可以复用函数句柄。改变长度时还要检查数组容量、拷贝长度、网格和校验范围。

</details>

只改目标选项，把 `sm_75` 换成 `compute_75`。假设编译成功，为什么不能继续照搬原来的 CUBIN 提取流程？

<details>
<summary>区分虚拟架构和实际架构</summary>

`compute_75` 是虚拟架构。这种设置下 CUBIN 大小为 0，应先取得 PTX，再交给驱动编译加载。[架构和编译时机](knowledge.md#什么时候值得运行时编译)

</details>

两个实验分别在什么阶段出现问题？一个去掉了 `extern "C"`，另一个只让块 195 的线程 79 做减法。用计算着色器的写法定位后者，`gl_GlobalInvocationID.x` 是多少？

<details>
<summary>从导出符号和数组下标分别找证据</summary>

前者在主机查找函数名称时失败。后者成功运行到 CPU 校验，错误位置为 `195 × 256 + 79 = 49999`，也就是 [计算着色器里的全局下标](knowledge.md#和计算着色器对照)。[两个实测结果](knowledge.md#从报错定位到源码)

</details>

## 分块点积和线程协作

打开[分块矩阵乘法交互图](../cpp/0_Introduction/matrixMulDrv/matrixMulDrv.html)，先选“只留 2 和 3”。第二轮 `k = 5` 时，线程 `(3, 7)` 自己搬进来的两个数都是 0。它怎样算出 6？

<details>
<summary>区分自己写入的格子和本项读取的格子</summary>

它写 `As[7][3]`、`Bs[7][3]`。本项读取的 `As[7][5]` 来自线程 `(5, 7)`，`Bs[5][3]` 来自线程 `(3, 5)`。这两个格子分别为 2 和 3。第一次同步确保全块写好，第二次同步保护还在使用它们的线程。[追踪三个线程](knowledge.md#自己搬入的数和乘法所读的数)

</details>

保持稀疏输入，改算 `C[39][36]`。负责计算的线程、读取的 As 和 Bs、写回位置分别怎么变？

<details>
<summary>先确定哪个坐标沿着列移动</summary>

仍在块 `(1, 1)`，线程改为 `(4, 7)`。第二轮 `k = 5` 时，仍然读取 `As[7][5] = 2`，配对的 `Bs[5][4]` 来自 `B[37][36]`，值为 0。其余项也都为 0，最终将 0 写到 `C[39 × 128 + 36]` 即 `C[5028]`。[固定一行，换一列](knowledge.md#四轮怎样算出同一个元素)

</details>

选“原例常量”，点“回到示例”恢复 `C[39][35]`，再切到第 4 轮。`aEnd = 4223`，为什么这一轮却从 `a = 4192` 开始？`k = 31` 时，原矩阵里配对的是哪两个元素？

<details>
<summary>分开算小块左上角和线程实际读取的元素</summary>

`a` 从 4096 开始，每轮向右跨 32 列。第四轮是 `4096 + 3 × 32 = 4192`，下一次 4224 已超过上界 4223。此时 `p = 3 × 32 + 31 = 127`，最后一项取 `A[39][127]` 和 `B[127][35]`。本项之后，线程还要等本块通过第二道屏障，退出外层循环才写回 `C[5027]`。[四轮的起点与累计值](knowledge.md#四轮怎样算出同一个元素)

</details>

## 从入口到寄存器

[主程序](../cpp/0_Introduction/matrixMulDynlinkJIT/matrixMulDynlinkJIT.cpp#L121)把两个参数传给 `cuInit`。[驱动的函数类型](../cpp/0_Introduction/matrixMulDynlinkJIT/cuda_drvapi_dynlink_cuda.h#L1364)只接收一个参数。第二个参数交给谁了？找到了 `cuLaunchKernel` 的地址，是否已经找到了矩阵乘法的入口？

<details>
<summary>分别找一次 CPU 符号和 GPU 入口</summary>

样例的 [cuInit 包装函数](../cpp/0_Introduction/matrixMulDynlinkJIT/cuda_drvapi_dynlink.c#L416) 用第二个参数选择驱动符号版本，只把第一个参数 0 传给真正的 `_cuInit`。`cuLaunchKernel` 是提交任务用的 CPU 函数。还需加载设备模块，调用 [cuModuleGetFunction](../cpp/0_Introduction/matrixMulDynlinkJIT/matrixMulDynlinkJIT.cpp#L271) 取得 `matrixMul_bs32_32bit` 的句柄。[加载顺序](knowledge.md#动态加载和即时编译各做什么)

</details>

打开[单步图](../cpp/0_Introduction/matrixMulDynlinkJIT/matrixMulDynlinkJIT.html)，看默认的 `p = 37`。[PTX 第 430 行](../cpp/0_Introduction/matrixMulDynlinkJIT/extras/matrixMul_kernel_64.ptx#L430)里 `%f19` 和 `%f21` 是两个名字，为什么 [SASS 的 R9](../cpp/0_Introduction/matrixMulDynlinkJIT/sm75/matrixMul_bs32_32bit.sass#L94) 能同时出现在源和目的位置？下一项用哪一个值？

<details>
<summary>沿着 R9 读到下一条乘加</summary>

旧 R9 是 `As[7][5]`，约为 `0.843488455`。这一条先读旧值，再将乘加结果约 `7.614089489` 写进 R9。点“下一项”，查看 `0x0400` 的最后一个操作数，那里读到的是新的部分和。[实测值和寄存器复用](knowledge.md#从一条乘加读懂寄存器复用)

</details>

把视角切到“同一指令”，从 lane 3 移到 lane 4。哪一个乘数不变？看到两行都写 R9，会互相覆盖吗？将每线程寄存器上限从 32 调到 24，T400 的一个 SM 能否同时驻留本例的两个块？

<details>
<summary>先分清每线程的值，再数每块的 warp</summary>

两者都读 `A[39][37]`，后一线程改读 `B[37][36]`，计算 `C[39][36]`。同一指令的寄存器编号相同，每个线程保留自己的值。每块有 32 个 warp，已经达到这张卡每个 SM 的 warp 上限。即使每线程占用更少寄存器，也无法同时容纳两个这样的块。[每个 SM 的限制](knowledge.md#一个块怎样在-sm-上执行)

</details>

## 纹理句柄和灰度值

[手工打包分支](../cpp/0_Introduction/simpleTextureDrv/simpleTextureDrv.cpp#L266)写完 `angle` 后，`offset` 等于 20。接下来要写 8 字节的 `TexObject`，为什么不能直接写到 20？这一点对默认运行有影响吗？

<details>
<summary>对照核函数实际的参数偏移</summary>

本次核函数要求句柄从偏移 24 开始，20～23 留给对齐填充，整段参数占 32 字节。手工传递大小还需要 `size_t *`。默认走 `if (1)` 中的参数地址数组，驱动会安排布局。[参数对齐](knowledge.md#手工打包纹理句柄)

</details>

[线程 (4, 0)](../cpp/0_Introduction/simpleTextureDrv/simpleTexture_kernel.cu#L43) 在块 `(37, 32)` 内写出约 `0.76447612`。保存再重读后，为什么同一位置的值变了？这和 `CU_TRSF_NORMALIZED_COORDINATES` 有关系吗？

<details>
<summary>把坐标、浮点灰度和文件灰度分开看</summary>

这个标志决定 UV 的单位。该线程写到 `256 × 512 + 300 = 131372`。保存时将浮点灰度乘 255 得到约 194.9414，转字节得到 194，重读时再除以 255。变化来自文件量化。[查看四个邻点和读写过程](knowledge.md#跟踪一个茶壶像素)

</details>

## 多卡提交和归约

把 [cudaStreamSynchronize](../cpp/0_Introduction/simpleMultiGPU/simpleMultiGPU.cu#L218) 移到提交循环内每张卡的回传操作之后，GPU 0 和 GPU 1 还能同时执行本例的核函数吗？

<details>
<summary>先看 CPU 什么时候能给第二张卡提交任务</summary>

不能。只有一个 CPU 线程提交任务。它等 GPU 0 回传完成才能进入下一轮，此时 GPU 0 的核函数已经执行完了。[切换等待顺序](../cpp/0_Introduction/simpleMultiGPU/simpleMultiGPU.html)

</details>

假设两张卡均分数据，输入全为 1。块 3 的线程 5 在调用 [BlockReduce](../cpp/0_Introduction/simpleMultiGPU/simpleMultiGPU.cu#L112) 前得到多少？谁把什么值写到 `d_Result[3]`？

<details>
<summary>分清线程的局部和与块的部分和</summary>

每个线程累加 `16777216 / 8192 = 2048` 个 1。块内 256 个线程一起归约，块 3 的线程 0 把 `2048 × 256 = 524288` 写入本卡的 `d_Result[3]`。原例使用随机输入，这里用全 1 便于手算。[查看数据量变化](knowledge.md#多卡分段求和)

</details>

## 谁在读另一张卡的显存

假设只执行了 `cudaSetDevice(0)` 和 `cudaDeviceEnablePeerAccess(1, 0)` 这一组授权。[第一次核函数调用](../cpp/0_Introduction/simpleP2P/simpleP2P.cu#L259)读 `g0` 写 `g1`，已经具备所需权限了吗？

<details>
<summary>先确定核函数在哪张卡上运行</summary>

还缺 GPU 1 访问 GPU 0 的权限。第一次是 GPU 1 发起读取，数据从 GPU 0 回到 GPU 1。需要先选 GPU 1，再调用 `cudaDeviceEnablePeerAccess(0, 0)`。[对照两次调用的方向](knowledge.md#跨卡拷贝和远端读取)

</details>

在[交互图](../cpp/0_Introduction/simpleP2P/simpleP2P.html)中把下标换成 4095，哪一个线程负责它？两次核函数分别写入什么值？

<details>
<summary>跟踪块边界上的最后一个线程</summary>

`4095 = 7 × 512 + 511`，对应块 7 的线程 511。初值为 4095，GPU 1 写 `g1[4095] = 8190`，GPU 0 再写 `g0[4095] = 16380`。前面 100 次带宽拷贝发生在校验输入初始化之前。[对照初始化和校验顺序](knowledge.md#拷贝测速与计算校验)

</details>

## 进程屏障和跨进程事件

两个子进程都已经从 [barrierWait](../cpp/0_Introduction/simpleIPC/simpleIPC.cu#L206) 返回，进程 0 能省去下一轮对缓冲区 1 的事件等待吗？

<details>
<summary>分别检查提交和完成</summary>

不能。此时进程 1 已提交事件记录，GPU 可能仍在写入。进程 0 的流要等这次写入完成才能覆盖缓冲区 1。反过来，只保留事件等待又可能在对方记录事件之前就开始等。[对照两种等待](knowledge.md#进程和流各等什么)

</details>

若有三个子进程，进程 1 按轮次依次写哪几块缓冲区？它最后回读哪一块，应该读到什么值？

<details>
<summary>先找每轮目标，再找最后的写入者</summary>

进程 1 依次写缓冲区 1、2、0，每次写入 1。它最后读回缓冲区 1，最后一轮由进程 2 写入，因为 `(2 + 2) % 3 = 1`，每个字节应为 2。[对照轮转公式](knowledge.md#跨进程共享显存和事件)

</details>

## 主机线程和分段下标

两张 GPU，假设 [OpenMP 并行区](../cpp/0_Introduction/cudaOpenMP/cudaOpenMP.cu#L140)实际有四个 CPU 线程。CPU 线程 2 选哪张卡，负责哪段数据？它启动的块 1 中线程 5 会把哪个主机元素改成多少？

<details>
<summary>先算分段起点，再加段内下标</summary>

`2 % 2 = 0`，选 GPU 0。每段 `16384 / 4 = 4096` 个元素，线程 2 负责 `a[8192..12287]`，启动 32 个块。块 1 中线程 5 对应段内下标 133，写回 `a[8325] = 8328`。线程 0 也选 GPU 0，但只处理 `a[0..4095]`。[对照选卡和分段公式](knowledge.md#主机线程选卡和数组分段)

</details>

CPU 线程 0 从[设备到主机的拷贝](../cpp/0_Introduction/cudaOpenMP/cudaOpenMP.cu#L181)返回后，就能立即读整个数组做校验吗？

<details>
<summary>区分一段完成和全部完成</summary>

这次返回只保证自己的数据段已拷完。其他线程可能仍在计算或回传。源码将校验放到并行区之外，让主线程在隐式屏障处等齐所有线程。[回传和汇合顺序](knowledge.md#主机线程选卡和数组分段)

</details>

## 进程编号和局部和

两个进程使用同样的网格，块 3 的线程 5 都得到 `tid = 773`。它们会处理原数组里的同一个数吗？rank 1 一定在 GPU 1 上执行吗？

<details>
<summary>先看接收数组的起点，再看是否选卡</summary>

rank 0 处理原数组下标 773，rank 1 处理下标 `2560000 + 773 = 2560773`。MPI 已经分好段。源码没有按 rank 选卡，同一台机器上的两个进程可能都使用 GPU 0。[跟踪段内下标](knowledge.md#从原始下标到段内下标)

</details>

假设 rank 0 收到的 256 万个数全是 0.25，rank 1 收到的 256 万个数全是 1。[MPI_Reduce](../cpp/0_Introduction/simpleMPI/simpleMPI.cpp#L139) 的计数为什么是 1？最后输出的平均值是多少？

<details>
<summary>分别算平方根、局部和与平均值</summary>

GPU 开平方后两段的元素分别为 0.5 和 1。每个进程的 CPU 已经把整段累加为一个 float，局部和分别为 1280000 和 2560000。归约得到 3840000，最后除以 5120000 得到 0.75。[对照分发和归约的计数](knowledge.md#按进程分发数据和汇总局部和)

</details>

## 设备属性与驻留上限

[cudaGetDeviceCount](../cpp/1_Utilities/deviceQuery/deviceQuery.cpp#L87) 的返回值是 0，接下来却打印了 `Detected 1 CUDA Capable device(s)`。这两个数字分别从哪里读出来？

<details>
<summary>分开看返回值和输出参数</summary>

`error_id = 0` 表示查询成功，Runtime 通过传入的地址把 1 写进了 `deviceCount`。如果查询失败，先处理错误。只看变量初始化时的 0 无法判断有几张卡。[对照隐藏设备时的运行结果](knowledge.md#接口返回值和输出参数)

</details>

T400 的[块维度上限](../cpp/1_Utilities/deviceQuery/deviceQuery.cpp#L256)为 `(1024, 1024, 64)`，每块最多 1024 个线程。仅按这两项检查，`dim3(16,16,4)`、`dim3(64,32,1)` 和 `dim3(1,1,128)` 哪些能通过？

<details>
<summary>分别检查各维长度和三维乘积</summary>

只有第一组能通过，三个维度都在范围内，乘积正好是 1024。第二组的乘积为 2048。第三组虽然只有 128 个线程，z 维却超过了 64。[对照两个 1024 的含义](../cpp/1_Utilities/deviceQuery/deviceQuery.cpp#L238)

</details>

矩阵乘法的 32 × 32 块只用了 8 KiB 共享内存，一个 SM 有 64 KiB，为什么不能同时放 8 个这样的块？将边长减半后，每个 SM 又能放几个？

<details>
<summary>看一个块需要多少个 warp</summary>

T400 的每个 SM 最多驻留 1024 个线程，即 32 个 warp。一个 32 × 32 的块就占满了这 32 个 warp。一个 16 × 16 的块只占 8 个 warp，本次对后者查询得到每个 SM 最多驻留 4 块。两者的速度还需要另行测量。[对照共享内存和寄存器用量](knowledge.md#一个-sm-能同时放几个块)

</details>

## 设备句柄与显存查询

[查询 SM 数](../cpp/1_Utilities/deviceQueryDrv/deviceQueryDrv.cpp#L133)时出现了 16、6、0 三个数。哪一个是属性枚举值，哪一个是 SM 数量，哪一个是成功状态？驱动把 6 写到了哪里？

<details>
<summary>跟踪包装函数里的指针</summary>

CUDA 13.2 中属性枚举值为 16。设备 0 有 6 个 SM，驱动通过传入的地址把 6 写到主机变量 `multiProcessorCount`。返回码 0 表示 `CUDA_SUCCESS`。包装函数的 `attribute` 已是输出地址，可以直接传给底层接口。[从调用处跟进头文件](knowledge.md#跟踪一次属性查询)

</details>

同一个 CPU 线程上，`cuInit(0)` 和 `cuDeviceTotalMem` 都成功了，`cuMemGetInfo` 却返回 201。再调用一次 `cuDeviceGet(&dev, 0)` 能解决吗？

<details>
<summary>看当前线程关联的上下文</summary>

`cuDeviceGet` 只取得设备句柄。先用 `cuCtxGetCurrent` 确认当前上下文。本次实验中读到 `NULL`，用 `cuCtxCreate` 创建并设为当前上下文后，查询成功。[对照两次显存查询](knowledge.md#查总量和查空闲量为什么不同)

</details>

## 互连方向和原子操作

假设程序看见两张 GPU，所有查询均成功，但只有 0 → 1 的 `accessSupported` 为 1。会调用几次 `cudaDeviceGetP2PAttribute`？打印几组 GPU 间结果和几组 GPU 与主机的结果？

<details>
<summary>先数查询，再数输出</summary>

两个方向各查三项，共 6 次。打印时只保留 0 → 1 这一组。第二段对两张卡各查一次主机连接，打印两组结果。只有一张可见 GPU 时，以上三个数字依次变为 0、0、1。[对照循环和打印条件](knowledge.md#怎样读两张卡的输出)

</details>

假设 [GPU 与主机的查询](../cpp/1_Utilities/topologyQuery/topologyQuery.cu#L100) 返回 `cudaSuccess`，但屏幕上打印了 `Atomic Supported: no`。这说明调用失败了吗？GPU 线程还能对本卡显存中的整数使用 `atomicAdd` 吗？

<details>
<summary>核对状态码和查询所针对的内存</summary>

查询成功，驱动写回的属性值为 0。这里问的是 GPU 与主机之间的原生原子操作能力。本卡显存中的整数仍能使用 `atomicAdd`。[区分两类计数器](knowledge.md#只有一张卡时还会查什么)

</details>

## 归约中的线程和分组

一个块有 128 个线程，输入连续整数 1～256。线程 100 在第 8 版把局部和写到哪里？第 9 版里，它属于哪个组，能写组和吗？

<details>
<summary>区分块内线程号和组内编号</summary>

线程 100 先读下标 100、228，得到 `101 + 229 = 330`。[第 8 版](../cpp/2_Concepts_and_Techniques/reduction/reduction.html#k8) 写入 `sdata[100]`，随后线程 36 算出 `202 + 330 = 532`，再由线程 4 算出 `404 + 532 = 936`。[第 9 版](../cpp/2_Concepts_and_Techniques/reduction/reduction.html#k9) 把块分成两个 64 线程组，线程 100 在第 1 组，组内编号为 36，硬件 lane 编号为 4。写 `sdata[1]` 的是组内编号为 0 的块内线程 64。[推导和实测值](knowledge.md#两种分组怎样合并局部和)

</details>

[第 1 版](../cpp/2_Concepts_and_Techniques/reduction/reduction.html#banks) 用 64 个线程，首轮 `s = 1`。线程 0 和 16 读左操作数时发生冲突吗？切到右操作数呢？

<details>
<summary>分开看两条读指令</summary>

左边读下标 0 和 32，落到 Bank 0 的两个不同字。右边读下标 1 和 33，落到 Bank 1 的两个不同字。两次都是同一 warp 内的两路冲突。换成第 2 版，线程 0 的两个读地址虽然同在 Bank 0，却属于不同的请求。[按一次请求判断](knowledge.md#按一次请求判断-bank-conflict)

</details>

## 前缀和的分组边界

输入连续整数 1～1024。每个数组长度为 16 时，块 0 的线程 4 读到 17、18、19、20。它写出的第一项是 0 还是 136？如果数组长度改为 32 呢？

<details>
<summary>对照数组的起点和线程的起点</summary>

长度 16 时，17 是新数组的第一项，前面没有元素，输出为 0。长度 32 时，17 仍在第一个数组内，前面 1～16 的和为 136。[跟踪共享内存中的前缀和](knowledge.md#每个线程怎样得到自己前面的和) · [在图中选 T4，切换长度 16 和 32](../cpp/2_Concepts_and_Techniques/scan/scan.html#vector)

</details>

输入同样是 1～4096，按两个长度 2048 的数组计算，和按一个长度 4096 的数组计算，下标 2048 的最终结果各是多少？

<details>
<summary>块 2 的偏移量由谁决定</summary>

第一步两次都从块 2 的开头算出 0。两个数组时，块 2 是第二个数组的首块，`d_Buf[2] = 0`。单个数组时，块 2 的前面还有块 0 和 1，`d_Buf[2] = 524800 + 1573376 = 2098176`。两次最终结果分别为 0 和 2098176，已在 T400 上核对。[三次启动各做什么](knowledge.md#一个数组跨越多个块时怎样接上前缀和) · [在图中选 B2 和 T0，切换分组](../cpp/2_Concepts_and_Techniques/scan/scan.html#blocks)

</details>

## Shuffle 从哪个线程取数

块 0 的线程 37 在偏移 4 时取到线程 33 的值。输入全是 1，为什么取到 2？偏移变成 8 时，会加上线程 29 的值吗？

<details>
<summary>核对线程 33 此前做过的加法</summary>

线程 33 是 warp 1 的 lane 1。偏移 1 时它已经合并了下标 32 和 33，偏移 2 时没有继续加。线程 37 在偏移 4 时取到这个 2。偏移 8 时，线程 37 的 lane 编号 5 小于 8，跳过加法。线程 29 属于另一个 warp。[逐轮读数](knowledge.md#线程-37-怎样用-shuffle-得到前缀和) · [选择下标 37 和偏移 4](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.html#scan-37)

</details>

## 偏移后的块号

原数组下标 549 在第一次、第三次启动时分别归哪个块的哪个线程处理？第三次应该读取哪个块和？

<details>
<summary>对照数据起点和块和起点</summary>

549 = 2 × 256 + 37。第一次是块 2 的线程 37，块内值为 38。第三次从下标 256 开始，局部下标为 293，由块 1 的线程 37 处理。它加上 `d_partial_sums[1] = 512`，得到 550。[三次启动的实测读数](knowledge.md#从块内的-38-到全局的-294) · [切到下标 549](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.html#scan-549)

</details>

## 积分图里一个线程的输入和输出

输入为原例的全 1 图像。块 2 的线程 37 处理的最后一个像素在哪一列？行扫描后和列扫描后分别是多少？

<details>
<summary>按输入字节数和行列下标核对</summary>

最后一列的下标为 37 × 16 + 15 = 607。行扫描结果为 608。行下标为 2，包含前三行，积分为 608 × 3 = 1824。[跟踪同一线程的第 5 号位置](knowledge.md#积分图的一行怎样分给-120-个线程) · [定位列 607](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.html#row-607)

</details>

## 四个线程怎样分配写入位置

第一次交换后 T0 的 x、y、z、w 分别保存 V0、V5、V10、V15。[第二次写入](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_integral_image.cuh#L313)时它选哪个字段？它写入的向量在这一行的下标是多少？

<details>
<summary>对照两个位运算和加 8 的位置</summary>

T0 的 `idShift = 0`，`idSwizzle = (0 + 2) & 3 = 2`。它选择 z 字段的 V10，行内写入下标 0 + 2 + 8 = 10。T2 在同一步选择 x，写下标 8。[三次字段排布和四次写入](knowledge.md#行扫描结果由谁写回) · [查看 V10 的第二次写入](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.html#xor-v10)

</details>

## 同一列的下一批从哪里接上

块号 18 的线程 (21, 2) 进入 `step=1`。它读的像素坐标是多少？再加哪一格共享内存和多少 `stepSum`？如果直接加 `sums[21][2]` 会怎样？

<details>
<summary>按行号划开三段</summary>

x = 18 × 32 + 21 = 597，y = 8 + 2 = 10。行 0～7 的和 4784 留在 `stepSum`，行 8、9 的和 1196 在 `sums[21][1]`，行 10 的 598 留在 `sum`。三者相加写回 6578。`sums[21][2]` 已含行 10，若把它加到 598 和 4784 上，结果就会多出 598。[对照各轮的线程分工](knowledge.md#积分图怎样跨行累加) · [定位下一批的行 10](../cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.html#column-10)

</details>

## 同一批字节怎样分桶

只读输入的头 8 个字节 59、21、126、181、165、211、57、169。64 桶的第 14 号桶是多少？256 桶中要把哪几个桶相加才能得到同一个数？

<details>
<summary>对照桶号和计数</summary>

桶 14 覆盖 56～59，57 和 59 各出现一次，所以计数是 2。256 桶中下标 56、57、58、59 的计数分别为 0、1、0、1，相加也是 2。[追踪首个 uint4 和完整输入](knowledge.md#同一批字节怎样分成-64-桶和-256-桶) · [修改输入](../cpp/2_Concepts_and_Techniques/histogram/histogram.html#bins)

</details>

## 直方图的写入位置与合并

假设块 0 的 T0、T16 和 T37 都读到 59。64 桶版分别写哪个字节？256 桶版哪些线程会更新同一格？

<details>
<summary>核对两个版本的寻址单位</summary>

64 桶版都更新第 14 号桶，行基址是 896，三个字节下标分别为 896、897、918。256 桶版 T0、T16 在 warp 0，都更新 uint 下标 59。T37 在 warp 1，更新下标 315。[线程重排](../cpp/2_Concepts_and_Techniques/histogram/histogram.html#private) · [warp 内共享](../cpp/2_Concepts_and_Techniques/histogram/histogram.html#warp)

</details>

第一阶段共有 4370 张 64 桶直方图。第二阶段合并桶 14 时，T17 和 T18 各读几项？如果换成 256 桶版，T240 到 T255 能否在读取局部表后直接跳过归约？

<details>
<summary>核对最后一行和块同步</summary>

4370 = 17 × 256 + 18。T17 读 18 项，最后一项是第 4369 行。T18 只读 17 项。256 桶版有 240 行，最后 16 个线程要在共享内存中放入 0，其他线程在第一轮会读取这些位置，所以它们仍要执行原例的初始化和同步。[逐轮合并](../cpp/2_Concepts_and_Techniques/histogram/histogram.html#merge)

</details>

## 一个线程负责哪些乘积

在 [scalarProdGPU](../cpp/2_Concepts_and_Techniques/scalarProd/scalarProd_kernel.cuh#L78) 中，块 1 正在处理行 1。T38 填完 `accumResult[38]` 后，下一个共享位置是哪一个？它要读 A、B 中的哪四个下标？

<details>
<summary>核对两个步长</summary>

换共享位置加线程数 256，得到 38 + 256 = 294。行首是 4096，第一个下标为 4096 + 294 = 4390。取同一个位置的后续乘积时加 1024，四个下标为 4390、5414、6438、7462。[对照 T37 的分工](knowledge.md#批量点积的三层循环)

</details>

## 哪个线程负责最后一次加法

在 [reductionMultiBlockCG 的写回部分](../cpp/2_Concepts_and_Techniques/reductionMultiBlockCG/reductionMultiBlockCG.cu#L192)，2 个块各有 64 个线程。块 1 的 T0 能通过哪一个 `if`？如果只让两个 T0 调用 `cg::sync(grid)`，其余线程跳过，是否可行？

<details>
<summary>核对编号、同步范围和最后一次写入</summary>

块 1 的 T0 在块内编号是 0，在全网格编号是 64。它通过第一个条件，写入 `g_odata[1]`。网格同步要求全部 128 个线程参加，只让两个 T0 调用会违反同步要求。通过第二个条件的只有块 0 的 T0，它把 20544 加到原来的 12352 上。[查看线程和数据的交接](knowledge.md#一次启动怎样合并多个块的结果)

</details>

## 最后一张票的编号

假设有 4 个块，计数器从 0 开始。各块的 T0 按块 2、0、3、1 的顺序执行 [atomicInc](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh#L251)。哪个块收尾？最后一次取号后、手动清零前，计数器是多少？

<details>
<summary>区分块号、返回的旧值和写入的新值</summary>

四张票依次为 0、1、2、3。块 1 取得 3，满足 `ticket == gridDim.x - 1`，此时计数器已写成 4。块 1 的 T0 设置本块的 `amLast`，块同步后由块 1 全体线程参与最终归约。[两个块的实测对照](knowledge.md#最后一个取号的块怎样收尾)

</details>

## 哪一步保证能读到局部和

块 1 的 T0 先写 24640 再取号，块 0 取得最后一张票。块 0 的哪个线程读 24640？把 [__threadfence()](../cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh#L245) 换成一次 `cg::sync(cta)` 可以吗？

<details>
<summary>分清跨块发布和块内交接</summary>

块 0 的 T1 从 `i = tid = 1` 开始，读取 `g_odata[1]`。块内同步只能让本块线程会合，不能代替块 1 向块 0 发布数据所需的跨块顺序约束。原有的块同步还承担了把 T0 写入的 `amLast` 传给本块线程的任务。[查看原例和显式 acq_rel 对照](knowledge.md#设备级栅栏与块内同步)

</details>

## 排好序后应该读哪个粒子

原始网格编号为 `[3, 1, 3, 2, 1, 0]`。排序后的原下标数组是 `[5, 1, 4, 3, 0, 2]`。负责新位置 4 的线程应该读哪个粒子的位置？把最后两个原下标交换，键的有序性会变吗？

<details>
<summary>核对从新位置查找原下标的方向</summary>

先读下标数组第 4 项得到 0，再将 `oldPos[0]` 写到 `sortedPos[4]`。原粒子 0 和 2 的网格编号都为 3，交换它们仍然有序。只有要求相等键保持原来顺序时，才需要稳定排序。[固定输入和粒子系统的对应关系](knowledge.md#排序后怎样找回原来的数据)

</details>

## 双调排序中线程负责哪两个位置

块 0 的 T2 从全局内存加载了哪两项？当 `arrayLength = 8` 时，同一线程在 `stride = 1、2、4` 各比较哪两个共享内存下标？为什么改变步长前需要全块同步？

<details>
<summary>把加载时的下标和比较时的下标分开计算</summary>

T2 先搬下标 2、514。比较时用 `pos = 4 - (2 & (stride - 1))`，三种步长分别对应 (4, 5)、(4, 6)、(2, 6)。例如第一轮 T3 写入位置 6，第二轮 T2 读取这个位置，需要等上一轮写完。[回看六轮结果](knowledge.md#双调排序中八项怎样合并)

</details>

## 步长只剩一时还会跨段吗

降序排 2048 项，分界在下标 1023 和 1024 之间。把步长缩到 1，看全局编号 512 的线程。[双调合并](../cpp/2_Concepts_and_Techniques/sortingNetworks/bitonicSort.cu#L272)和[奇偶归并](../cpp/2_Concepts_and_Techniques/sortingNetworks/oddEvenMergeSort.cu#L137)各自比较哪一对？为什么前者能把最后十轮合在一次启动里？

<details>
<summary>先试着画出中线，再核对下标</summary>

双调合并每块 512 个线程，全局编号 512 是块 1 的 T0。共享内存下标 (0,1) 加上块起点 1024，得到 (1024,1025)。步长从 512 降到 1 的所有配对都在各自的 1024 项内，块内同步就够了。

奇偶归并的全局合并每块 256 个线程，编号 512 是块 2 的 T0。此时 `offset = 512`，`pos = 1024`，比较 `pos - 1` 和 `pos`，正好是 (1023,1024)。[切换步长看边界](../cpp/2_Concepts_and_Techniques/sortingNetworks/sortingNetworks.html#merge) · [回看 8 项的 (3,4)](knowledge.md#奇偶归并为什么一直跨段)

</details>

## 释放后池里还有多少显存

看[输入释放、结果拷回和输出释放的顺序](../cpp/2_Concepts_and_Techniques/streamOrderedAllocation/streamOrderedAllocation.cu#L128)。如果 CPU 提交 `cudaFreeAsync(d_a, stream)` 时核函数还在运行，为什么它仍能读 A？能否把 `d_c` 的释放也挪到输出拷回前？第 20 轮同步后池仍持有 32 MiB，是否说明 C 还活着？

<details>
<summary>按每个数组的最后一次使用核对</summary>

同一流按序执行。核函数用完 A、B 后才轮到它们的释放。C 的最后一次使用是拷贝回主机，释放必须排在这次拷贝之后。同步后池的在用量为 0，说明三个分配都已归还。池还保留的 32 MiB 可以服务后续分配，旧指针不能继续使用。[回看第 7～10 步](../cpp/2_Concepts_and_Techniques/streamOrderedAllocation/streamOrderedAllocation.html) · [两种内存池读数](knowledge.md#流里的释放和池里的保留)

</details>

## 跨进程共享显存要传哪两样东西

父进程导出池，得到文件描述符 40。若把整数 40 和 `exportPtrData[0]` 都放进主机共享内存，子进程能直接用这两个值导入显存吗？为什么单卡也要在启动屏障中等待两个进程？

<details>
<summary>对照两个进程各自的编号和角色</summary>

整数 40 只在父进程的文件描述符表中有对应含义。原例通过 Unix 域套接字传递描述符，子进程这次取得 5。它先导入池，再结合共享内存里的分配记录导入设备指针。单卡时有一个计算子进程，启动屏障还要算上创建资源的父进程，所以等待数量为 2。[读两条传递路径](knowledge.md#跨进程共享池和池中的分配)

</details>

## 只等自己的流够不够

两卡推演中，进程 1 在第 0 轮写 B1，进程 0 在第 1 轮写 B1。只保留 `cudaStreamSynchronize` 会怎样？只保留 `barrierWait` 呢？最后进程 1 回读 B1 应该看到几？

<details>
<summary>沿 B1 的两次写入核对</summary>

只等自己的流，进程 0 写完 B0 就可能提前开始写 B1，进程 1 还在写 B1。只等进程到齐，两个子进程都已提交任务，GPU 仍可能在写。两处等待都保留时，先由进程 1 写完 1，再由进程 0 写完 0，最后进程 1 回读 B1 应该看到全 0。[轮转图](../cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/streamOrderedAllocationIPC.html) · [同步和校验](knowledge.md#子进程轮流写哪一块显存)

</details>

## 能访问显存就能马上读吗

GPU 1 已获得 GPU 0 默认池的访问权限，能否省略 `cudaStreamWaitEvent`？为什么原例允许把 GPU 0 的输入排在 GPU 1 的流中释放？

<details>
<summary>沿输入的写入、读取和释放核对</summary>

权限只决定谁能读写。GPU 0 记录事件时，输入拷贝已排在事件之前。GPU 1 在等待点后启动核函数，保证读取发生在拷贝完成之后。输入最后一次被核函数读取，输出最后一次被回传操作读取，两次释放都排在这两步后面，所以满足顺序要求。[回看两条流](knowledge.md#一张卡上的线程怎样读另一张卡的显存)

</details>

## 一个线程弹出上下文会影响另一个线程吗

两个 CPU 工作线程都把 C0 压到各自的上下文栈上。线程 0 调用 `cuCtxPopCurrent(NULL)` 后，线程 1 还能使用 C0 吗？如果线程 0 改为销毁 C0 会怎样？

<details>
<summary>看操作改变的是线程栈还是上下文本身</summary>

弹出只改变线程 0 的栈顶，线程 1 仍以 C0 为当前上下文。销毁会使 C0 和它所管理的资源失效，仍在使用它的线程也受影响。因此主线程必须确保工作线程都已停止使用该上下文。原例通过 `pthread_join` 等待它们退出。[上下文栈交互图](../cpp/2_Concepts_and_Techniques/threadMigration/threadMigration.html) · [查看上下文和两份数组](knowledge.md#两个主机线程怎样共用一个上下文)

</details>

## 换块之后如何计算线程束内的编号

一维网格仍写 1000 个元素。把每块的线程数从 256 改成 250，谁会写 `d_ptr[263]`？原来的 CPU 参考函数会算出什么？

<details>
<summary>先求块内下标，再找 warp 内的位置</summary>

块 1 从全局下标 250 开始，块内线程 13 对应全局下标 263，在第一个 warp 内的位置是 13。GPU 写入 13，原 CPU 公式 `263 % 32` 得到 7。[线程编号交互图](../cpp/2_Concepts_and_Techniques/inlinePTX/inlinePTX.html) · [实测与推导](knowledge.md#用内联汇编读取线程束内的编号)

</details>

## 两个滤波函数分别在哪里选择

在茶壶图像素 (391, 66) 上，亮度为 1，先按 T，再按 P，最后按 B。每一步得到多少？传给核函数的编号和函数指针分别发生了什么变化？

<details>
<summary>从初始 blockOp = 0、pointOp = 1 出发</summary>

T 进入纹理模式，GPU 用编号 0 选择 Sobel，空的后处理指针使结果保留为 200。P 让主机选中阈值函数的设备指针，200 变为 255。B 把邻域编号改为 1，GPU 改用均值滤波，38 经过同一个阈值函数后变为 0。[试按这三个键](../cpp/2_Concepts_and_Techniques/FunctionPointers/FunctionPointers.html) · [两条选择路径](knowledge.md#用设备函数指针组合图像滤波)

</details>

上一帧已经拿到了 `data`，下一帧能否跳过映射直接把这个地址传给 `sobelFilter`？关闭窗口时该由谁释放缓冲？

<details>
<summary>区分 PBO、注册句柄和本次映射的地址</summary>

可以保留 PBO 和注册句柄。解除映射后不能再用旧指针，下一帧要重新映射并取地址。结束时由 CUDA 注销资源，GL 删除 PBO。只有无窗口测试中自行分配的 `d_result` 需要调用 `cudaFree`。[复习一帧的映射顺序](knowledge.md#为什么每帧都要重新取得映射指针)

</details>

## 为什么要多减一格

第 0 行为 `10 20 30 40 50 100 70 80`，半径 2，从第 2 列移到第 3 列时，为什么移出 `id[0]`，而 `id[1]` 仍留在窗口中？这一步之后 `t` 和 `od[3]` 分别是多少？

<details>
<summary>先写出新旧两个窗口覆盖的下标</summary>

从 0～4 移到 1～5，旧中心是 2，旧窗口最左一项在 2 − 2 = 0。用新中心 3 表示就是 3 − 2 − 1。上一次总和为 150，本次加 100、减 10，保留的和为 240，写出的均值为 48。[逐格推导](knowledge.md#第一个窗口和移出项) · [交互图](../cpp/2_Concepts_and_Techniques/boxFilter/boxFilter.html)

</details>

假设 8×8 输入的每一行都比上一行增加 10，横向计算完毕，纵向哪个线程产生 `out[3]`？为什么有三个位置读到了 48？

<details>
<summary>把列指针还原为全图下标</summary>

纵向线程 3 从 `&temp[3]` 出发。中心处于第 0 行，上边缺两行，每行都取第 0 行的值。全图下标依次是 3、3、3、11、19，输出为 54。[两次启动的分工](knowledge.md#两个线程怎样接力计算同一个像素)

</details>

## 纵向线程为什么能合并访存

一行有 1024 个 RGBA 像素。块 12 的线程 14 每次下移一行，相邻两次循环的输入地址差 4096 字节。为什么它所在的 warp 还能合并读取？线程 15 在同一步读哪个元素？

<details>
<summary>跟踪 y = 118 时新加入的第 132 行</summary>

线程 14 和 15 的列号分别为 782 和 783。它们在同一条读指令上访问 `d_temp[135950]` 和 `d_temp[135951]`，仅相差 4 字节。整个 warp 读取这一行的第 768～799 列，共覆盖 4 个对齐的 32 字节区段。[同一条指令的地址](knowledge.md#一个线程与整个线程束的访问顺序)

</details>

开启线性过滤，`normalizedCoords = false`，`readMode = cudaReadModeNormalizedFloat`。用什么坐标能取到原图第 782 列、第 132 行的纹素中心？返回值属于哪个范围？

<details>
<summary>分别看坐标和颜色</summary>

坐标用 (782.5, 132.5)，每个通道返回 [0,1] 的浮点数。直接用整数坐标会在邻近四个纹素之间插值。[两组坐标的实测结果](knowledge.md#整数纹理坐标与颜色打包)

</details>

## 窗口两端分别是谁搬的

在 [行卷积交互图](../cpp/2_Concepts_and_Techniques/convolutionSeparable/convolutionSeparable.html) 中选 x = 782。块 (6, 33) 的线程 (14, 0) 算第一个输出，窗口左右两端分别由哪个线程、在哪一轮加载？它们有什么不同？

<details>
<summary>先求共享内存下标，再除以 16 看商和余数</summary>

中心下标为 14 + 16 = 30。两端下标是 22 和 38，除以 16 的余数都为 6，商分别为 1 和 2。线程 (6, 0) 分两次搬入原图第 774 和 790 列。同步之后，线程 (14, 0) 在同一个输出里把它们分别乘上 K[16] 和 K[0]，得到 54 和 132。[十七项乘加](knowledge.md#一个输出的十七项乘加)

</details>

固定线程 (14, 0)，切到 i = 8。它算哪一列，窗口里有几个值从本块右边额外的一组读取？这些值需要补零吗？

<details>
<summary>对比块边界和图像边界</summary>

第 766 + 8 × 16 = 894 列。窗口是第 886～902 列，本块只输出到第 895 列，右侧额外的一组提供 896～902 共 7 个值。这 7 列仍在图内，实际读入原值。换成 x = 3070 时，窗口又超过了 7 列，但这次第 3072～3078 列已越过整张图，都填 0。[行内的分组范围](knowledge.md#一个线程怎样算八个输出)

</details>

## 多一格后哪两个线程仍然冲突

在 [列卷积交互图](../cpp/2_Concepts_and_Techniques/convolutionSeparable/convolutionSeparable.html#column) 选 i = 1、j = 0。为什么只看 ty = 4 的 16 个线程，容易误以为 81 已经消除了所有冲突？

<details>
<summary>把另半个 warp 也列出来</summary>

一个线程块沿 x 只有 16 个线程，这个 warp 还包含 ty = 5 的 16 个线程。lane 0 和 lane 31 分别读偏移 12 和 1228，两个地址相差 1216 个 float，正好是 32 的 38 倍。它们访问同一 bank 中的不同地址，不能广播。[完整地址表](knowledge.md#多出一格怎样改变访问的存储体)

</details>

选 j = −1。线程 (14, 4) 需要第 131 行的值。哪个线程搬入它？只让当前 warp 同步够吗？

<details>
<summary>由共享内存下标 11 反推加载线程</summary>

11 = 3 + 8 × 1。线程 (14, 3) 在加载阶段的 i = 1 把 906 写入 s_Data[14][11]。它属于 warp 1，消费数据的线程属于 warp 2，仅同步后者无法保证前者已经写完，所以这里同步整个块。[两个核函数的先后和块内同步](knowledge.md#纵向卷积怎样接住横向结果)

</details>

## 同一个纹理能直接读到线性输出吗

在 [交互图](../cpp/2_Concepts_and_Techniques/convolutionTexture/convolutionTexture.html) 里停在行卷积刚结束的时刻。此时 (782,132) 的横向结果是 864。只等行核函数执行结束，能否让列核函数通过 texSrc 读到 864？

<details>
<summary>先看纹理对象绑定的存储</summary>

还需要把 d_Output 复制到 a_Src。GPU 已经写完 d_Output，但 texSrc 仍从 a_Src 读出 13。等待可以保证顺序，无法把一块存储的内容移动到另一块存储。[两次读取与中间复制](knowledge.md#同一个纹理对象为什么读到不同的值)

</details>

输出列号为 3 时，第一项对应模板参数 i = 16。它的采样坐标、实际列号和权重各是多少？

<details>
<summary>把模板参数还原成输入偏移</summary>

偏移 8−16=−8，采样横坐标 3.5−8=−4.5。这里非归一化坐标下的 Wrap 按 Clamp 处理，读到第 0 列的 4，系数 K[16] 为 4，贡献 16。[坐标中心与边界](knowledge.md#坐标中心与边界)

</details>

## 只保留两个系数能还原什么

在 [dct8x8 交互图](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8.html) 选“上下渐变”。F[0][0] 为 981.625，步长为 32。量化值、写回 ImgF2 的值、只保留该项时的输出灰度分别是多少？

<details>
<summary>分清三个数各自在哪一步出现</summary>

981.625 / 32 取整后是 31，乘回 32 得 992。这个直流系数对每个像素贡献 992 / 8 = 124，加回 128 就得到 252。[量化和逆变换](knowledge.md#为什么最后一行全变成了-246)

</details>

切回“原例量化”。现在 F′[1][0] 也保留下来，值为 33。为什么块内第 7 行的 8 个输出相同，而第 0 行与第 7 行不同？

<details>
<summary>看系数的两个下标各控制哪个方向</summary>

两项的横向频率 u 都为 0，整行中 D[x][0] 恒为 1/√8。同一行的所有列得到相同的贡献。第二项的纵向频率 v 为 1，从上往下权重由正变负，第 0 行加约 5.72，第 7 行减约 5.72。以 252 为基准，加完取整并限幅，得到 255 和 246。[余弦图案与图块位置](knowledge.md#从一行乘一列到一块图像)

</details>

## 共享下标由谁写给谁读

在 [第二讲交互图](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8.html#gpu) 选“上下变化”。CUDA 2 的块 (2,13) 中，哪个线程搬入 block[41]？哪个线程改写它？计算 F[1][0] 时又由谁读取？

<details>
<summary>把列号、行号和列号依次代入</summary>

41=1×33+8。线程 (0,1,0) 从显存列 72 搬入灰度减 128 后的 126。第一次同步后，线程 (1,1,0) 处理第 1 行，写入 356.735352。第二次同步后，线程 (0,1,0) 处理第 0 列并读回这个中间值。F[1][0] 最终写入 dst[107080]。[线程分工](knowledge.md#同一个位置怎样交给不同的线程)

</details>

切到“取整边界”。步长 32，两个直流系数仅相差约 0.000061，为什么写回值差 32？

<details>
<summary>先看除法，再看取整</summary>

912 / 32 刚好为 28.5，另一边略小于 28.5。roundf 分别得到 29 和 28，相差一个量化级，乘回步长后即差 32。[量化与逆变换](knowledge.md#量化与逆变换怎样接上)

</details>

## 谁把整数系数搬回显存

在 [第三讲交互图](../cpp/2_Concepts_and_Techniques/dct8x8/dct8x8.html#short) 切换第 72 列和第 73 列。两个输入由同一线程搬进共享内存，后面谁做列变换？为什么行变换后还要同步？

<details>
<summary>看同一对数据由谁搬运、谁计算</summary>

线程 (4,0,2) 对应 warp 2 的 4 号线程，成对搬入局部列 8、9。列变换时 4 号线程处理列 8，20 号线程处理列 9。第 17 行的变换由 warp 1 的 17 号线程处理。最后仍是 warp 2 的 4 号线程成对搬回显存，需要等另一个 warp 写完结果。[跟踪共享下标 586](knowledge.md#同一格如何在两个线程束之间传递)

</details>

原图与 CUDA short 的 PSNR 为 32.50 dB，为什么 Test passed？把短整数版本和 Gold 2 比较时，能保证每个像素的误差都小于 3 吗？

<details>
<summary>先看对照组，再看统计量</summary>

原图对重建图只用于展示量化等过程造成的差异。参与判定的是三组 CPU 与 GPU 重建图，Gold 2 对 short 得到 40.96 dB。它衡量全图平均的平方误差，均方根误差约 2.28，单个像素最大仍可相差 24。[测试条件](knowledge.md#怎样读最后的测试结果)

</details>

## 线程三为什么得到第二小的值

打开 [eigenvalues 交互图](../cpp/2_Concepts_and_Techniques/eigenvalues/eigenvalues.html) 的第 2 轮，选线程 1。它的 `mid_count` 等于 3，为什么左半段只有一个特征值？

<details>
<summary>区分整条数轴的计数和区间里的个数</summary>

小于中点 1.260193 的特征值有 3 个，其中 2 个已经小于左端点 0.250445。左半段只有 3 − 2 = 1 个，右半段还有 4 − 3 = 1 个。线程 1 把左半段写回槽 1，把右半段追加到槽 2。[中点处的计数](knowledge.md#线程怎样知道左边有几个值)

</details>

第 3 轮线程 0 分出了两个非空子区间。第二个写到哪个槽？最后 CPU 把那个槽的值写到哪个下标？

<details>
<summary>先按前缀和找槽，再按名次写结果</summary>

已经有 3 个槽，线程 0 前面没有其他新增任务，所以它把右半段写到槽 3。下一轮线程 3 开始处理这个区间，左端计数是 1，最终值约为 −0.79633236。因此 CPU 执行的是 `eigenvalues[1] = left[3]`，写入第 2 小的值。[对照第 3 轮和最终输出](knowledge.md#新区间为什么交给线程三)

</details>

## 为什么读入和写出的位置不同

打开 [2048 阶交互图](../cpp/2_Concepts_and_Techniques/eigenvalues/eigenvalues.html#large)，看单值区间第 1 轮的计数。为什么线程 0 能直接执行 `right = mid`？另外 224 个没拿到区间的线程能提前退出吗？

<details>
<summary>先数右半段，再看共享数据由谁搬</summary>

中点和右端点的计数都是 37，右半段没有特征值，保留左半段即可。线程 32～255 还要搬运每一批里的相应行，并参加块同步。提前退出会让计算线程缺少输入。[分批读取](knowledge.md#每次计数怎样读完两千多行) · [单值分支](knowledge.md#单值区间只需比较一次计数)

</details>

选择块 1 的第 419 小的值。这个块一开始只有 27 个区间，为什么线程 27 后来能拿到任务？它最后写到哪里？

<details>
<summary>从线程 0 的右半段跟到 CPU</summary>

线程 0 读多值表下标 27，将含 7 个值的区间拆成 2 个和 5 个。右半段是本轮第一个新增任务，放在原先的 27 个槽之后，由线程 27 接手。最终它写 GPU 下标 164 + 27 = 191，名次为 419。CPU 放进下标 418。[三种下标](knowledge.md#从输入下标到临时下标再到名次)

</details>

## 右邻权重很小还有贡献吗

打开 [imageDenoising 交互图](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising.html)，选择 (219,219)，在右邻和上邻之间切换。为什么 KNN 更偏向右邻，NLM 更偏向上邻？

<details>
<summary>把空间距离固定，再比较颜色与周围图案</summary>

两者都离中心一格。右邻的中心 RGB 只差 (5,4,6)，但两个图块里还有相差 (140,62,79) 的一对。按 49 对颜色的累计平方距离计算，右邻约 5.492，上邻约 2.847。因此 NLM 给上邻的权重更大。[对应像素和对应图块](knowledge.md#同样离一格为什么选择不同)

</details>

右邻的 NLM 权重约 0.071911，低于 0.10。它会从平均值中被剔除吗？切到 (195,347)，为什么 NLM 混入了更多原色？

<details>
<summary>分开看 sumWeights 和 fCount</summary>

右邻仍贡献颜色和权重，约占均值的 1.74%，只是不增加 fCount。在 (195,347) 只有一个候选超过 0.10，1/49 也没有超过混色门槛 0.10，因此 lerpQ = 0.8，保留 80% 原色。[两个阈值的作用](knowledge.md#权重很小的像素还会不会参与)

</details>

## 同一个权重乘的是同一个像素吗

打开 [NLM2 交互图](../cpp/2_Concepts_and_Techniques/imageDenoising/imageDenoising.html#nlm2)，选中右邻第 28 项，在 (219,219) 和 (216,216) 之间切换。谁写了这一项？两次分别读取哪个像素？再选第 63 项，线程 (0,0) 为什么需要等另一个 warp？

<details>
<summary>按下标还原偏移</summary>

线程 (4,3) 写第 3×8+4 = 28 项。减去块内参考点 (3,3) 得偏移 (1,0)，所以同一个 0.071911 分别乘 (220,219) 和 (217,216) 的颜色。第 63 项由第二个 warp 的线程 (7,7) 写，代表 (+4,+4)。线程 (0,0) 属于第一个 warp，读这一项时要乘 (220,220) 的颜色。块同步保证写完再读。[跟踪第 28 项](knowledge.md#跟踪-fweights-的第-28-项)

</details>

切到 (71,229)。如果只多加 15 个候选就足以解释红色通道从 253 降到 124，交互图中间一列应该是什么样？实际呢？

<details>
<summary>分开看两个变化</summary>

只扩大窗口时红色仍为 253，自己算的 64 个权重里只有一项大于 0.10。换成参考点 (67,227) 的表后，26 项通过，保留原色从 80% 降至 20%，加权均值也变了。这个点的大幅变化来自共用权重。[窗口与权重对照](knowledge.md#窗口和权重分别改变了什么)

</details>

窗口按 4 再按 *，块 (8,28) 的蓝色能证明正常 NLM2 保留了 80% 原色吗？

<details>
<summary>找出两个循环各自控制的范围</summary>

原版不能依此判断。两条路径都读取 64 个权重，但计算单个权重时，正常版比较 49 对 RGB，诊断版比较 64 对。这个块实际有 26 项通过，正常版只保留 20% 原色。诊断版算出 3 项，画成蓝色。要对齐的是比较图块的两层循环，遍历权重表仍要读满 64 项。[修复与整图验证](knowledge.md#窗口和权重分别改变了什么)

</details>

## 第一次分叉能把两个根分开吗

打开 [interval 回放](../cpp/2_Concepts_and_Techniques/interval/interval.html)选线程 32768。第一步得到两段，为什么两个菱形都留在 part2？基础版下一步处理哪一段？

<details>
<summary>观察栈顶和解析根的位置</summary>

第一步的 part1 从约 2.008034 开始，0.5 和 2 都落在另一段。基础版后压 part2，所以先取这段。第二次分叉后才把两个根分开，最早压入的 part1 到最后才被排除。[前两轮数值](knowledge.md#线程-32768-的两次分叉)

</details>

线程 32768 的第一项写到 buffer[32768]，为什么第二项写到 buffer[98304]？换成优化版，第一项覆盖哪个根？

<details>
<summary>分开看结果地址和处理顺序</summary>

每行容纳 65536 个线程的同序号结果，下一个下标增加 65536。地址布局与处理先后独立，优化版在这个线程先写覆盖 2 的区间，基础版先写覆盖 0.5 的区间。[工作栈与结果栈](knowledge.md#为什么用两种栈)

</details>

线程 0 的方程只有重根 1。回放中点“多出的候选”，看第二段为什么没有包含 1 却能写回。

<details>
<summary>看 is_minimal 里的逻辑或</summary>

第二段完全在 1 的右侧，函数值变化范围的宽度约为 1.85×10⁻⁷，已符合停止条件。函数值变化小无法证明它能取到零。[候选与实根](knowledge.md#候选区间和实根有什么区别)

</details>

若只改坏线程 32768 的第二个区间，原版程序会返回失败吗？

<details>
<summary>区分计算范围与检查范围</summary>

CPU 遍历了所有编号，原版检查却只读第 0 列。线程 32768 的第二个区间在下标 98304，出错也会漏过。独立修复后该项会参与比较，同时保留允许整列逆序的逻辑。[验证方法](knowledge.md#复现区间求根和核对计时)

</details>

## 同格的两个粒子各读哪个下标

切到 [particles 第 50 步](../cpp/2_Concepts_and_Techniques/particles/particles.html#s50)。格 4161 的范围是 `[704, 706)`，原编号依次为 703、729。负责 703 号的碰撞线程应该跳过哪个 j、从哪里读邻居、最后把自己的新速度写到哪里？

<details>
<summary>先辨认两处下标的含义</summary>

`index = 704`，循环只取 704、705，跳过 704。`oldPos[705]` 和 `oldVel[705]` 是排序副本中 729 号的数据。最后通过 `gridParticleIndex[704] = 703` 写回 `newVel[703]`。如果误读排序副本的 703，读到的是 728 号。[排序与写回](knowledge.md#同一格为什么能用两个下标表示)

</details>

[第 1 步](../cpp/2_Concepts_and_Techniques/particles/particles.html#block)的重排线程 256 是本块第一个线程。本块没有线程 −1，怎样知道上一个格号？需要等上一个线程块完成吗？

<details>
<summary>核对 sharedHash 的前两项</summary>

排序已完成。线程 0 从全局内存补读 `gridParticleHash[255] = 597` 放到 `sharedHash[0]`，自己的 598 放到 `sharedHash[1]`。只做块内同步。比较后同时写 `cellEnd[597] = 256`、`cellStart[598] = 256`。[257 个元素的分工](knowledge.md#同一格为什么能用两个下标表示)

</details>

[第 100 步](../cpp/2_Concepts_and_Techniques/particles/particles.html#s100)的 703、754 号都在格 8257，能直接判定重叠吗？27 格最多只查 26 颗邻居吗？

<details>
<summary>区分格数、粒子数和重叠数</summary>

格宽 0.03125，两颗球心距离约 0.03607023，同格也可以不重叠。每格可能为空，也可能有多颗粒子。703 号查 27 格，排除自己还剩 53 颗，只有 11 颗满足距离条件。[实测邻域](knowledge.md#27-格能筛掉多少候选)

</details>

## 竖直速度增加为什么仍会下落

[第 50 步](../cpp/2_Concepts_and_Techniques/particles/particles.html#collision)的 703 号和 729 号分别由碰撞线程 704、705 处理。这一对会计算两次，为什么 703 号只受到一次来自 729 号的作用？

<details>
<summary>核对每个线程的输出下标</summary>

704 和 705 都只读排序副本。线程 704 把 729 号的影响累加到自己的局部变量，最后写入 `newVel[703]`。线程 705 反过来计算，最终写入 `newVel[729]`。两次计算服务于不同的输出。[输入与写回](knowledge.md#两个线程都算这次碰撞会重复吗)

</details>

碰撞前 `vy ≈ −0.00152313`，四颗邻居合计给出 `Δvy ≈ +0.00068203`。第 50 步画面中的球心会马上上移吗？第 51 步呢？

<details>
<summary>核对更新顺序</summary>

第 50 步积分已经结束，碰撞只改变速度。碰撞后 `vy ≈ −0.00084110`，仍然为负。第 51 步计入重力再积分，y 从 −0.96299034 降至约 −0.96348590。[两步的读数](knowledge.md#两个线程都算这次碰撞会重复吗)

</details>

## 着色器算出的高度写进深度缓冲了吗

在[点精灵交互图](../cpp/2_Concepts_and_Techniques/particles/particles.html#sprite)依次选圆心、右上、圆外。哪些位置改变颜色？哪些位置保留原深度？

<details>
<summary>对照 N.z 和片元深度</summary>

圆心的 `N.z = 1`，右上取样点约为 0.7071。光从右上前方照来，右上反而更亮。片元着色器只写颜色，两个位置都写入同一个点的深度。圆外执行 `discard`，颜色和深度都保留原值。[灰度与深度读数](knowledge.md#离屏实测怎样核对)

</details>

## 为什么读最后一条边却选了左邻居

在[原图 1281 号](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTreeThrust.html#pixel)依次点边 3842、3843、3844。它们分别指向谁？为什么 `getSuccessors` 读取位置 3844，最后写入的却是 1280？

<details>
<summary>对照原始终点和前缀最小值</summary>

三条边的终点依次是 2561、1280、1282。前两条色差都是 √3，编号较小的 1280 胜出。最后一条的色差 2 大于 √3。`edges[3844]` 保存原始终点 1282，`minScannedEdges[3844]` 保存整段胜者 1280。[四条边的推导](knowledge.md#1281-号的四条边)

</details>

## 一次选择能走到区域代表吗

打开[六像素小图](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTreeThrust.html#six)，先看 4 号，再看 5 号。4 号选谁，属于哪个区域？5 号找不到 `vertices[6]`，怎样知道要读哪个位置？

<details>
<summary>沿两个像素的箭头各走一遍</summary>

4 号选中 1，解环后沿 `4 → 1 → 0 → 0` 得到代表 0。5 号是最后一个顶点，总边数 14 给出了开区间右端，读 `minScannedEdges[13]` 得到 2。2 与 5 互选后让 2 指向自己，代表为 2。[直接邻居和区域代表](knowledge.md#直接邻居和区域代表)

</details>

## 为什么旧边 11 由新线程 1 处理

打开[重建图](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTreeThrust.html#merge)，先点旧像素 2，再点旧边 11。哪个线程写 `mapping[2]`？新线程 1 为什么能找到旧边 11 的颜色距离？

<details>
<summary>检查两个不同的排序位置</summary>

第一次按代表和旧像素号排序，位置 4 对应像素 2，因此 `getVerticesMapping` 的线程 4 写 `mapping[2] = 1`。第二次按新起点和旧边号排序，有效旧边号是 `[4, 11, 6, 13]`。`makeNewEdges` 的线程 1 找到旧边 11，读出终点 5 和权重 189，写 `newEdges[1] = mapping[5] = 1` 和 `newWeights[1] = 189`。[新边的生成过程](knowledge.md#为什么两个区域还剩四条边)

</details>

## 为什么两次换组标记的首项不同

给区域分配编号时，换组标记的首项设为 0。找新图出边的段首时，首项却设为 1。对调会影响什么？

<details>
<summary>看标记交给谁使用</summary>

给区域编号时交给前缀和，首项为 0 才能从区域 0 开始。找出边时交给 `copy_if`，首项为 1 才能把位置 0 复制进偏移表。对调会使区域编号整体加一，并且漏掉第一段的起点。[分配编号](knowledge.md#排序位置怎样换回原像素编号) · [提取段首](knowledge.md#为什么两个区域还剩四条边)

</details>

## 区域 484 有六个像素吗

用[分割树](../cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentationTreeThrust.html#levels)查看第 1 轮。484 的出边区间是 `[3364, 3370)`，成员区间是 `[2013, 2016)`。它含几个像素？要打开哪个输出文件？

<details>
<summary>核对表的用途和合并方向</summary>

前者有 6 条出边，后者有 3 个原始像素，分别是 1280、1281、2560。默认图共合并 10 轮，从最后保存的一层往回导出，所以第一轮对应 `level_09.ppm`。第二轮 176 号区域有 12 个子区域，向下展开得到 46 个原始像素。[十层追踪](knowledge.md#原图的-1281-号去了哪里)

</details>

## 采样更多为什么单次误差反而变大

在[误差实验](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/MC_EstimatePiInlineP.html#spread)里点击种子 1272，比较 10 万和 40 万点的估计值。这个结果与 `1/√N` 矛盾吗？

<details>
<summary>分别看所选种子和整行的分布</summary>

同一种子的估计值从 3.141600 变成 3.144150，单次误差确实增大。256 个种子的样本标准差却从 0.005080 降到 0.002642。公式描述重复试验的典型波动，无法保证同一条序列随时都更接近 π。[误差推导](knowledge.md#为什么样本量乘四才大约稳一倍)

</details>

## 同样是十万点为什么挤向左边会高估面积

打开[落点对照](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/MC_EstimatePiInlineP.html#points)，选择 100,000，依次使用三种采样和计分方式。为什么第三种方式没减少命中数，估计值却变了？

<details>
<summary>从横坐标的换元看每个样本代表多少面积</summary>

`x=u²` 使一半样本落在左侧四分之一宽的区域。直接数命中会过分强调圆内较多的左边。`dx=2u du`，每个命中点改为贡献 `2u`，此时累计的是加权贡献，命中数仍然是 87292。[面积与采样密度](knowledge.md#为什么随机撒点能估算圆周率)

</details>

## 线程 671 和 672 为什么相差一个点

在[线程回放](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/MC_EstimatePiInlineP.html#thread)中选这两个线程。哪一个取到了最后一个样本？为什么不能直接平均每个线程各自的命中率？

<details>
<summary>代入网格步长 12416</summary>

`671 + 8 × 12416 = 99999` 仍合法，`672 + 8 × 12416 = 100000` 已越界。前者处理 9 个点，后者处理 8 个。等权平均各线程的命中率会使每个点的权重不同。原例先加总命中次数再除以总样本数。[一次真实的线程计算](knowledge.md#一个线程怎样贡献七次命中)

</details>

## 两个 Sobol 版本为何相差 85 次命中

在[线程分工图](../cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineQ/MC_EstimatePiInlineQ.html#offset)中，选 100000 个点和线程 672。InlineQ 没取到哪个预留的序号？将点数换成 100352 后，同一个线程和批量 Q 读取的序号是否完全一样？

<details>
<summary>分清一个线程和整个网格</summary>

线程 672 预留 6048～6056，只用前 8 个，线程 673 从 6057 开始。两个版本都取足 10 万个点，集合不同。换成 100352 个点，每个线程恰好用满 8 个位置。整个网格取到的序号集合相同，线程 672 个人的首个序号仍不同，批量 Q 用 672，InlineQ 用 `672×8=5376`。[逐点对照](knowledge.md#为什么两个-sobol-结果不一样)

</details>

## 末日价格更低为什么反而有收益

[路径 13697 和 26113](../cpp/2_Concepts_and_Techniques/MC_SingleAsianOptionP/MC_SingleAsianOptionP.html#payoff)的最后一天都低于 35。哪一条有收益？如果把两条路径的均价先合起来再判定，结果相同吗？

<details>
<summary>先按路径求均价，再按样本求平均收益</summary>

26113 的均价约为 37.3781，收益约为 2.3781。13697 的均价约为 34.7728，收益为 0。两条路径的收益平均约 1.1891。若先平均两条均价再与 35 比较，约为 1.0755。两次平均之间的 `max` 决定了计算次序。[从一个点到一条路径](knowledge.md#从一个点到一条路径)

</details>

## 消费者释放了帧为什么生产者还要收回

在[交接回放](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/EGLStream_CUDA_Interop.html#handoff)里切换第一帧和最后一帧。消费者释放的是哪一种权利？原例为什么只有 7 次成功的 ReturnFrame？

<details>
<summary>看调用端和下一次提交的位置</summary>

消费者用 ReleaseFrame 结束本次访问。生产者通过 ReturnFrame 确认收回了哪一帧，之后才能安排对应缓冲区的复用。原例把收回放在下一次 cudaProducerTest 中，第 8 帧之后直接清理。不能根据消费者释放成功就断定显存已经释放。[交接顺序与复用限制](knowledge.md#提交和归还一帧的顺序)

</details>

## 为什么宽度 720 却会读到 2880

将[偏移图](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/EGLStream_CUDA_Interop.html#layout)切换到 ARGB。坐标 (101, 51) 在紧密排列的文件中对应哪 4 个字节？能否直接把该偏移加到 CUarray 上？

<details>
<summary>区分像素坐标、字节与数组句柄</summary>

一行 720 个像素，每个像素 4 字节，所以首字节偏移是 `51 × 2880 + 101 × 4 = 147284`，占 147284～147287。这个结果可用于紧密排列的原始文件。线性设备地址要考虑实际 pitch，CUarray 是不透明句柄，不能对它做这样的指针运算。[四种布局与单位](knowledge.md#四种图像传输与像素偏移)

</details>

## 为什么发送 47 却收到 20

在[跨进程回放](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/EGLStream_CUDA_CrossGPU.html#ipc)里找出应用的两个通信 socket。若把 47 当作普通整数发送，生产者能直接导入吗？若接收端拿到的是一张 NV12 图像的 dma-buf fd，又该怎么判断导入接口？

<details>
<summary>从文件描述符表查到它引用的对象</summary>

45 和 21 是两端用来通信的 socket。`SCM_RIGHTS` 让内核给接收进程安装一个引用相同对象的 fd。发送端的 47 在这次接收时变成了 20，单发整数无法完成这一步。这里对象是 EGLStream，交给 `eglCreateStreamFromFileDescriptorKHR`。图像 dma-buf 要按格式、偏移、行距等信息导入 EGLImage，或通过 PRIME 交给 DRM。[对照传递过程](knowledge.md#为什么消费者先发-fd)

</details>

## 同一轮两份缓冲区的字节为什么一样

把[逐帧回放](../cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/EGLStream_CUDA_CrossGPU.html#byte)从第 2 帧切到第 3 帧。A、B 两块显存如何从第一轮的 1 变成下一轮的 2？换成跨卡后能否保证生产者也会读到消费者写的 4？

<details>
<summary>对照轮号 j 和收回次数 flag</summary>

第 1、2 帧共用 j=0，单卡时都是 1 → 7 → 4 → 2。生产者每收回一帧递增一次 flag，只有旧 flag 为偶数才递增重置值。因此第 3、4 帧都从 2 开始。跨卡分支跳过生产者的旧值检查，归还缓冲区不保证把消费者的写入复制回来。[字节变化](knowledge.md#一块缓冲区里的三次写入)与[设备条件](knowledge.md#怎样验证跨进程和跨设备)

</details>

## 图什么时候读取输入

查看 [捕获时的拷入](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_capture.cu#L80)和[图外的循环](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_capture.cu#L132)。捕获时缓冲区全是 0，第一次启动前全改为 1，等流结束后全改为 2 再启动。两次分别打印多少？为什么图里已经规定了先拷入后计算，仍不宜直接删掉循环里的同步？

<details>
<summary>核对两次回放</summary>

第一次打印 16777216，第二次打印 33554432。拷贝节点引用同一地址，每次运行时读取那一轮的数据。图内的依赖只约束图中的操作。若 CPU 提前执行下一轮 `init_input`，会有覆盖上一轮 H2D 正在读取的数据的风险。见[两层依赖与回调](knowledge.md#哪些语句会被反复执行)和[交互演示](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs.html#steps)。

</details>

## 清空前驱列表会删掉图里的边吗

在[手动建图演示](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs.html#manual)中单步走过 `cudaGraphAddNode`、`clear` 和 `push_back`。哪一步会改变边数？如果创建 `reduce` 时传入前驱数 0，再把整张图交给同一个流，能保证先拷入后计算吗？

<details>
<summary>核对第一条边</summary>

添加 `reduce` 节点并传入一个前驱时，图中增加 H2D → reduce。后两步只更新主机列表。若传入数量为 0，图中缺少这条边。提交整张图的流不会补上图内漏掉的依赖。见[两个版本的实测](knowledge.md#手动建图时谁在等谁)。

</details>

## 不清空列表时 C 要等谁

按[交互图](../cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs.html#manual)里的顺序建 A、B、C、D、E。只跳过第一次 clear 时，列表里有哪些前驱？把三次 clear 都跳过，C 会和 A 相互等待吗？

<details>
<summary>核对直接依赖与间接依赖</summary>

两种情况下创建 C 时都传入 `[A, B]`。A 已经在 B 前面，新增的 A → C 只重复保证顺序。图中没有从 C 回到 A 的路径。只跳过一次得到 5 条边，全部跳过得到 10 条。见[四种建图结果](knowledge.md#跳过-clear-会产生循环依赖吗)。

</details>

## 条件节点的两个数量分别表示什么

查看 [IF/ELSE 节点](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L482)。`conditional.size` 是 2，若希望 B 等待 A 一个前驱，`cudaGraphAddNode` 的第五个参数应是多少？修复后输入 2，IF、IF/ELSE、SWITCH 各执行哪个分支？

<details>
<summary>核对前驱和子图</summary>

传入的前驱数量应为 1。`size = 2` 表示可选的子图有两个。输入 2 的最低位为 0，因此 IF 跳过，IF/ELSE 选子图 1 中的 D。SWITCH 使用原值 2，选子图 2 中的 E。[切换输入与依赖](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.html) · [核对三种分支](knowledge.md#三种分支的区别)

</details>

## 同样从 10 开始为什么 C 只执行九次

在 [capturedWhileGraph](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L312) 中，A 和 C 分别打印哪些值？改为 1 时，C 和 D 各执行几次？只删掉 [更新捕获前驱](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.cu#L371)的调用，D 仍能保证在循环结束后执行吗？

<details>
<summary>核对计数和父图中的箭头</summary>

A 先打印 10 并写入条件 9。C 打印 9 到 1，最后把条件改成 0。输入 1 时，A 已把条件设为 0，C 跳过，D 仍执行一次。省掉前驱更新会得到 A → D，无法保证 D 等到 B 的循环结束。[对照两套计数顺序](knowledge.md#两种-while-写法为什么循环次数不同) · [切换依赖关系](../cpp/3_CUDA_Features/graphConditionalNodes/graphConditionalNodes.html#handoff)

</details>

## 先算完负平方能否马上释放平方

打开[显存依赖图](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.html)，选「完成取负」再点「释放平方」。若这时还在把平方拷回主机，哪些数组可以释放？反过来，若回传先结束呢？

<details>
<summary>分别检查哪一项操作还在读</summary>

取负完成时，`d_input` 早已释放，`d_square` 要等平方回传完成，`d_negSquare` 在默认路径下要等负平方回传完成。反过来，若只完成了平方回传，`d_square` 还要等取负。两者均完成后，即使负平方仍在回传，也可以释放 `d_square`。[核对三个数组的最后一次读取](knowledge.md#释放平方为什么必须等两条分支)

</details>

## 两次漏等有何区别

在 [doNegateSquaresInStream](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L369) 中，只去掉第二次等待和只去掉第三次等待，哪一种仍能生成图却缺少一条必要依赖？为什么 [main 的最后三轮](../cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L630)可以使用同一个设备地址，每轮分别释放一次？

<details>
<summary>核对捕获结果和分配次数</summary>

少第二次等待时，辅助流可能在取负核函数还没读完时释放平方。少第三次等待时，辅助流没有汇合回原始捕获流，结束捕获失败。[捕获对照结果](knowledge.md#只在一条流开始录制为什么能录到另一条流)

每次启动计算图都会再次执行分配节点。三轮使用相同的设备地址，分配和释放各发生三次。最后一轮的释放图只含一个节点，校验与释放的先后由图外的同一条流保证。[核对三次图外释放](knowledge.md#同一张计算图怎样在图外释放三次)

</details>

## 同样八张图为什么差八倍

[单流复用](../cpp/3_CUDA_Features/graphMemoryFootprint/graphMemoryFootprint.cu#L215)和[图内不释放](../cpp/3_CUDA_Features/graphMemoryFootprint/graphMemoryFootprint.cu#L357)均创建 8 张图。每个分配都是 64 MiB，为什么前者只观察到 64 MiB，后者达到 512 MiB？后者调用八次 `cudaFree` 后，读数仍是 512 MiB，可以继续用旧指针吗？

<details>
<summary>区分地址、分配生存期与驱动保留的空间</summary>

前者每次都释放，下一张图可复用前一张图的物理内存。后者的八个分配在各自图完成后仍有效。主机同步并逐个释放后，旧指针已经不能访问，CUDA 仍可以保留物理映射。之后再 trim，本次读数降到零。[核对四个观察点](knowledge.md#释放后为什么还有-512-mib) · [逐步重放](../cpp/3_CUDA_Features/graphMemoryFootprint/graphMemoryFootprint.html)

</details>

## 最后一轮的解在哪个数组

[普通迭代](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L475) 里，核函数始终写自己的 `x_new[i]`。第 2 轮写到 `main` 的哪个数组？第 2954 轮结束后，应该把哪个地址传给 `finalError`？为什么第 2953 轮的解与全 1 向量的总距离已经不到 0.01，却还要再算一轮？

<details>
<summary>沿着第 4、5 个参数看输入和输出</summary>

轮次比循环变量 `k` 大 1。第 2 轮和第 2954 轮的 `k` 都是奇数，读 `d_x_new`，写 `d_x`，所以最后读 `d_x`。第 2953 轮与精确解的总距离约为 0.00500736，但这轮改动总量约为 0.01003432。CPU 用后者判断停止。[两种求和的区别](knowledge.md#为什么第-2953-轮还不能停) · [切换最后两轮](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobiCudaGraphs.html)

</details>

## 第二轮录对了为什么还会算错

在模式 1 的第 2 轮，已经[捕获了读取 x_new、写入 x 的核函数](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobi.cu#L392)。如果此时跳过整图更新，直接用之前的 `graphExec` 启动，Block 1 的线程 3 最后写哪个数组？如果模式 0 正常更新实例，再查原图中核函数的参数，看到的方向是什么？

<details>
<summary>对照图定义和可执行实例</summary>

模式 1 的新定义已交换地址，旧实例仍读 `d_x`、写 `d_x_new`。于是 `d_x_new[11]` 又被写成 1.996101365，`d_x[11]` 仍为 0。模式 0 正常更新实例后，原图里依然是 `d_x → d_x_new`，实例已改为 `d_x_new → d_x`。[四组临时实验](knowledge.md#第二轮漏更新会发生什么) · [切换录制和执行方向](../cpp/3_CUDA_Features/jacobiCudaGraphs/jacobiCudaGraphs.html#methods)

</details>

## 先等低优先级流会改变调度吗

[两条流的四次提交](../cpp/3_CUDA_Features/StreamPriorities/StreamPriorities.cu#L198)完成后，CPU 先等 `ev_end_low`，再等 `ev_end_hi`。这是否让高优先级流必须后完成？假设高优先级核函数要读取低优先级流写出的结果，设置优先级能代替同步吗？

<details>
<summary>区分 CPU 的等待、就绪工作的选择和数据依赖</summary>

两条流的操作都已经提交，主机先等哪个事件不会给两个流之间添加依赖。高优先级流可能早已结束。若两个流共享有先后要求的数据，应在生产者完成写入的节点之后记录事件，让消费者在读之前等待该事件。消费者只有满足依赖后才有机会按优先级调度。[事件测到了什么](knowledge.md#两条时间线分别包含什么) · [对调优先级的实测数据](../cpp/3_CUDA_Features/StreamPriorities/StreamPriorities.html)

</details>

## 一个 warp 里为什么能有两个 0 号线程

看 [分组和归约](../cpp/3_CUDA_Features/binaryPartitionCG/binaryPartitionCG.cu#L92)。首轮的前四个值是 33、36、27、15。哪个 lane 会给全局奇数个数加 17，哪个 lane 会更新偶数和？为什么 lane 3 拿到了 433 却不做原子加？如果只有 lane 3 读到了奇数，它还用写回吗？

<details>
<summary>对照原 lane 和子组 rank</summary>

lane 0 读到 33，是奇数组的 0 号，负责更新奇数个数和奇数和。lane 1 读到 36，是偶数组的 0 号，负责更新偶数和。lane 3 在奇数组内是 2 号，已经有人代它写回。若只有 lane 3 读到奇数，它自己就是该组的 0 号，要更新计数和总和。[对照三次写回](knowledge.md#一轮为什么只用三次原子加) · [切换到单个奇数](../cpp/3_CUDA_Features/binaryPartitionCG/binaryPartitionCG.html)

</details>

## 组内编号不变为什么输出下标会变

在[课堂输入 A](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.html) 中，只有 lane 1、3、4、6、7 通过。计数从 100 开始，另一组 B 要 3 个位置。A 先申请时，lane 6 写到哪里？如果让 B 先申请，广播的值、lane 6 的组内编号和最终计数各有什么变化？

<details>
<summary>核对两组旧值与输出区间</summary>

A 的组长是 lane 1，lane 6 在 A 内始终排第 4，rank 为 3。A 先申请时，[atomicAdd](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L63) 返回 100，lane 6 把 1 写到 103。B 先申请时先占用 100～102，A 得到的旧值变成 103，lane 6 写到 106。两次最终计数都是 108。[对照两次输出](knowledge.md#两组先后申请会改变什么)

</details>

## 最大值来自 lane 7 为什么由 lane 3 写回

在[分桶演示](../cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.html#buckets)中把桶 2 设为已有 3 项、最大值 99。lane 3 和 7 都属于桶 2，参与比较的值为 12 和 90。两个原下标各自写到哪一格？谁提交本组最大值？这次完成后，桶 2 的下一写入位置和最大值各是多少？

<details>
<summary>分开看两个核函数的输出</summary>

组长 lane 3 一次加 2 拿到旧值 20,000,003。两个成员分别加 0、1，写 `indicesBuckets[20000003] = 3` 和 `indicesBuckets[20000004] = 7`，计数器变成 20,000,005。独立的最大值核函数中，lane 7 提供 90，经归约两人都拿到 90，组长 lane 3 调用 `atomicMax`。桶里已有 99，所以最大值保持 99。[对照三组初始值](knowledge.md#最大值来自谁又由谁提交)

</details>

## 自己的拷贝完成了为什么还要等全块

在[单阶段核函数](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L441)中，线程 (3, 2) 已经从 `pipe.consumer_wait()` 返回。固定块 (1, 1)、第一轮、k = 5，下一次乘法读取的两个共享内存元素分别由谁搬入？如果删掉第二个 `__syncthreads()`，哪次写入会影响这一轮的读取？

<details>
<summary>分别检查读之前与覆盖之前的条件</summary>

当前线程搬的是 As[2][3] 和 Bs[2][3]。乘法需要的 As[2][5] 由线程 (5, 2) 搬入，Bs[5][3] 由线程 (3, 5) 搬入。第一次块同步让全块都完成各自的等待后再计算。第二次块同步保证慢线程读完本轮数据后，快线程才能让下一轮的拷贝覆盖同一格。[拖动 k 检查来源](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.html) · [三种等待](knowledge.md#交给流水线与交给全块的等待)

</details>

## 四个槽为什么还要等读完

[4 号核函数](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L532)中，假设一共 5 段。把预取上界改为严格小于之后，外层 i = 1 时先写哪个槽、再读哪个槽？刚才 i = 0 的慢线程可能还在读哪个槽？

<details>
<summary>对照 i、iStage 和上一轮读槽</summary>

首轮预取段 0～3。进入 i = 1 时 iStage = 4，所以先向槽 0 提交段 4，再从槽 1 读段 1。虽然这一轮的读写槽不同，慢线程可能仍在读上一轮的槽 0。当前例子的线程级 consumer_release 不会等待其他 warp，所以复用前需要全块完成读取。[五段演示](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.html#stages) · [为什么还要同步](knowledge.md#改预取上界后为什么还要同步)

</details>

## 没搬数据的线程能算哪一列

[切换到 x = 11](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.html#roles)。固定 Block (1, 1)、线程 (11, 2)、第 0 段、k = 5，A 是 32 × 80，B 是 80 × 48。这个线程在 7 号里是否搬数据？它要写哪个 C？7 号和 3 号各由谁提供这次乘法的两个数？

<details>
<summary>先算 t4x，再把 k 分别代入两张小表</summary>

t4x = 44，超出表宽 16，所以跳过搬运。它写 C[18][27]，下标 891。乘法读取 As[2][5] 和 Bs[5][11]。7 号分别由 (1, 2) 和 (2, 5) 填入，正确的 B 源地址应为 B[5][27]，原版误读了 B[35][11]。3 号在槽 0 中分别由 (5, 16) 和 (11, 17) 填入。[线程分工](knowledge.md#一次搬四个数由谁负责) · [地址对照](knowledge.md#为什么默认通过换成带列标记的数据只得到-26)

</details>

## 第五段什么时候允许写回槽零

在 [3 号核函数](../cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu#L656)中，第 0～3 段都已提交，线程 (3, 2) 已读完第 0 段，但另一个消费者还没读完。生产者现在能把段 4 写入槽 0 吗？为什么与 4 号不同？

<details>
<summary>找出这次 acquire 要等的 release</summary>

还不能写。3 号在块内共享流水线状态，256 个消费者都释放槽 0 之后生产者才能复用它。4 号每个线程各有一条流水线，无法通过该线程自己的释放操作获知其他线程是否还在读。[四个槽和第九个 warp](knowledge.md#额外的一个-warp-怎样填满两张表)

</details>

## 简版 WMMA 的片段归属和写回

- 两个 warp 执行同一条加载语句，是否会写到同一份 a_frag？[输入地址和局部片段的区别](knowledge.md#两个-warp-会覆盖彼此的-fragment-吗)
- num_elements 是整块的 256 还是每个线程的 8？写回 D[18][19] 之前，是否必须先找到 lane 9？[本次标号实验与映射限制](knowledge.md#从一次位置实验看-lane-和寄存器)

## 分块版 C 的寻址与分工

- block_pos = 33 已经得到大块坐标 (1, 1)，为什么 block_tile_i 和 block_tile_j 是 (8, 8)，计算显存行号时还要加 warpId 再乘 16？[三种坐标单位](knowledge.md#从大块坐标到共享内存下标)
- 同一个线程的 warpId 固定，为什么块内 [18][19] 由 warp 1 搬入又由 warp 0 读取？[同一块共享内存的两套分工](knowledge.md#同一个数经过两个-warp)

## 一次选中一张表还是一个数

先读[单个累加器](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L665)，再读[分块版的声明](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L365)。看第 0 个输出大块的 warp 0。`c[1][1]` 对应多少个输出？D[18][19] 在它的哪一行、哪一列？只执行了声明时，里面已经有 C 的值了吗？

<details>
<summary>先读类型，再读数组下标，最后找赋值</summary>

`wmma::fragment<wmma::accumulator, M, N, K, float>` 描述一次乘加所用的累加器片段。这里 M、N、K 都是 16。整个 warp 合作表示 16 × 16 个结果，每个线程只持有其中的一部分。`c[2][4]` 在声明里给出两行四列共八个片段。取 `c[1][1]` 就选中行 16～31、列 16～31 的一张表，目标在表内 [18 − 16][19 − 16] = [2][3]。

声明时还没装入 C。[载入语句](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L393)把共享内存中相应小表装入片段，再由[缩放语句](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L413)设置初值。`x[t]` 是线程局部元素下标，不能用表内坐标推断固定的 lane 或 t。[复习两种分工](knowledge.md#同一个数经过两个-warp)

</details>

## 为什么相同的下标能读到不同矩阵

[简版核函数](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L685)中，A 为 32 × 80，B 为 80 × 48。选 block (0, 0) 的线程 (41, 1) 所在的 warp，跟踪 D[18][19]。当 i = 32、段内 k = 5，A 和 B 两次载入时传入的起始偏移各是多少？这项乘法实际需要哪两个一维下标？能否写死只让 lane 9 执行 mma_sync？

<details>
<summary>区分小块起点、元素位置和参与计算的线程</summary>

两个起点均为 16 × 80 + 32 = 1312，基地址不同。全局点积下标 p = 37。A[18][37] 的偏移是 18 × 80 + 37 = 1477，按列存放的 B[37][19] 偏移是 19 × 80 + 37 = 1557。整组 32 个线程都要参加 mma_sync。lane 9 的 x[1] 只是这次编译观察到的保存位置。课堂输入到本段累计 96，完成五段后为 240，加权得到 276。[公式与实测](knowledge.md#从-fragment-到-d) · [逐段演示](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.html#trace)

</details>

## 同一个元素能从两个指针找到吗

用[第 2 讲分工图](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.html#block)核对 D[165][211]。矩阵边长 4096，设备有 6 个 SM。先算 block_pos，再问哪个 warp 搬入对应 C，哪个 warp 用它初始化哪一张小表。两种算法找到的共享内存下标是否相同？

<details>
<summary>先减掉 128 × 128 大块的起始坐标</summary>

大块位于 (1, 1)，block_pos = 33，归 blockIdx.x = 3，属于它的第 6 次处理。左上角是 [128][128]，目标的块内坐标为 [37][83]。全局下标是 165 × 4096 + 211 = 676051。

搬运由 warp 2、lane 20 即线程 84 执行，i = 5，搬列 80～83。目标下标 4096 + 5 × 128 + 4 × 20 + 3 = 4819。计算由 warp 3 负责，起点 [32][64]，子块 c[0][1] 的起点为 32 × 128 + 80 = 4176，局部坐标 [5][3]，所以 4176 + 5 × 128 + 3 = 4819。[两个指针的分工](knowledge.md#同一个数经过两个-warp)

</details>

## A 和 B 的地址与搬运

- 为何每行多留 16 个 half 后，下一行起点从 bank 0 移到 bank 8？[按 4 字节计算编号](knowledge.md#每行为什么留出十六个-half)
- 声明 int4 指针 lane_ptr 时已经把数据搬进共享内存了吗？[线程 17 从计算地址到复制数据](knowledge.md#lane_ptr-和读取数据的区别)

## 复习一次矩阵乘加

- 既然 [lane_ptr 只算地址](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.webgl.html#copy)，同一个 int4 到底包含哪八个数？[按显存、共享内存和字节偏移核对](knowledge.md#lane_ptr-和读取数据的区别)
- [第 6 次乘加](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.webgl.html#mma)的 i = 1，为什么没有重新加载 b[1]？[两张 A 和四张 B 的配对次序](knowledge.md#为什么只在-i-等于零时读-b)
- 是每轮乘一个数、算一行，还是整个 warp 算一张表？[分清一个乘积、一格的 16 项和一次 WMMA 的 256 个输出](knowledge.md#从显存跟到一次乘加)
- 搬运和计算的优化是否值得照搬？普通线性层需要手写 WMMA 吗？[使用框架、cuBLAS、cuBLASLt 或 CUTLASS 的条件](knowledge.md#实际项目如何选择矩阵乘法实现)
- 学 CUTLASS 时是否要逐个算子精读？[三次阅读的重点和官方代码位置](knowledge.md#从调用进入实现的三次阅读)

## 对照同一个线程的两次复制

在[逐线程搬运图](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.webgl.html#copy)中点“线程 17”，保持大块 33，选择 A。先切换到 i = 0，再到 i = 4。这两次读取的是哪八项？为什么第 5 轮才与 D[146][147] 有关？换成 B 后，谁搬 p = 9？

<details>
<summary>从第一行算到第 146 行，再换一组搬运线程</summary>

线程 17 是 warp 0 的 lane 17。17 除以 8 的商是 2，余数是 1。大块的起点在 A 第 128 行，第一轮到第 130 行的 8～15 项，显存 half 下标 532488～532495，写共享下标 168～175。之后每轮加 4 行。第五轮到第 146 行，读 598024～598031，写 1448～1455。p = 9 在这八项中的偏移为 1。

B 的第 147 列在大块内为第 19 列，19 % 4 = 3。warp 4 的 lane 25（线程 153）在 i = 4 时读 602120～602127，写 11768～11775。A 和 B 的 p = 9 分别落在 shmem[18][9] 和 shmem[147][9]。[点开 16 × 16 视图](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.webgl.html#mma)可以看到这对输入属于本步的第 6 次乘加。选择 p = 9 是在 16 项中选一个乘积，全 warp 仍会更新整张输出小表。

</details>

## 换一批还能找到搬运线程吗

仍然计算 D[18][19]。先看 p = 53，算出 tile_k、k_step、搬运 A 和 B 的两个线程号、写入的共享内存位置。换成 p = 117，哪些量会变？这两批之间需要哪一次同步？可在[第三讲交互图](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.html#chunks)中点 p = 53，再点“下一批 +64”核对地址。

<details>
<summary>按 64 项一批、16 项一步和 8 项一次拷贝计算</summary>

53 = 0 × 64 + 3 × 16 + 5。tile_k = 0、k_step = 3。第 18 行 A 由 warp 0 的第 2 组搬，第 19 列 B 由 warp 4 的第 3 组搬，组号从 0 开始。每组 8 个 lane，53 / 8 取整为 6，组内编号均为 6。线程号是 2 × 8 + 6 = 22 和 4 × 32 + 3 × 8 + 6 = 158。它们分别把 A[73781] 和 B[77877] 搬入 shmem[18][53] 和 shmem[147][53]，以 half 为单位的共享下标为 1493 和 11813。

117 = 1 × 64 + 3 × 16 + 5。tile_k 变为 4，两个显存下标各加 64，得到 73845 和 77941。k_step、线程号和共享内存位置保持原样。[第 566 行](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L566)等所有 warp 用完旧数据才允许覆盖。[第 499 行](../cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu#L499)再等新数据写完才允许计算。课堂输入在 p = 117 的乘积为零，可以切换到正负整数输入观察该步。[完整推导](knowledge.md#六个输入片段如何完成八次乘加)

</details>

## 同一个点积下标由谁搬运

在 [BF16 交互图](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.html)里固定 D[146][147] 和 p = 69。先按默认 CHUNK_K = 8 算出搬运线程、复制循环 i、乘加循环 k_step。再改为 4，数据类型和矩阵大小都不变，以上三个量如何变化？

<details>
<summary>核对两种配置</summary>

默认每条要 16 个 lane，条内编号为 8 的组包含 p = 64～71。第 18 行和第 19 列都在 i = 9，线程为 8 和 128 + 16 + 8 = 152。tile_k = 0，k_step = 4。

改成 4 后，每批只有 64 项，p = 69 是第二批中下标为 5 的项。每条 8 个 lane，一轮 4 条。第 18 行和第 19 列在 i = 4，线程为 2 × 8 = 16 和 128 + 3 × 8 = 152。tile_k = 4，k_step = 0。两种配置下的显存目标都仍是 A[146][69] 和 B[69][147]。[宏和共享内存预算](knowledge.md#为什么换成十六个-lane-搬一条)

</details>

## 提交复制后能立刻读吗

看 [producer_commit 和指针更新](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L622)。线程 144 在搬运第 147 列的 B，为什么它可以马上转到第 149 列，而 warp 0 还不能立即读取 B？如果把每批乘加后的块同步去掉会怎样？

<details>
<summary>区分提交、完成和允许覆盖</summary>

复制请求已经拿到了本轮的地址。下一条语句改的是局部指针，尚未改写目标内存。线程要[等待复制并在块内会合](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L632)，跨 warp 的读才有保证。若去掉[每批计算后的屏障](../cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu#L676)，快线程可能用 p = 133 的值覆盖慢线程尚在读取的 p = 5。两者的共享位置完全相同。[查看两批的地址对照](knowledge.md#换步和换批的区别)

</details>

## 半个 warp 搬一条时地址怎么变

打开 [DMMA 交互图](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.html)，固定 D[146][147]、p = 5，选 CHUNK_K = 8。先算 0 号中 A、B 的复制轮次和线程号，再看 1 号的线程组各自收到什么指针。两种方式的结果会放在同一个位置吗？

<details>
<summary>核对两种复制的输入和输出</summary>

一条 32 个 double，由 16 个 lane 处理。一个 warp 同一轮能搬两条。warp 1 的目标是 A 第 146 行，warp 5 的目标是 B 第 147 列。两者各自的起点都是 144，第一个目标在 i = 1 的前半个 warp，第二个在同一轮的后半个 warp。

- [0 号](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L599) 的组内编号都是 2。搬 A 的是 lane 2，即线程 34，搬 B 的是 lane 16 + 2，即线程 178。各取 p = 4、5 两项。
- [1 号](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L844) 的两组分别从 A[146][0]、B[0][147] 开始，各复制 256 字节，目的地址为 `shmem[18][0]`、`shmem[83][0]`。接口接收整组覆盖的范围。

两种方式都把 p = 5 放到共享偏移 18 × 36 + 5 = 653 和 83 × 36 + 5 = 2993。切回默认 CHUNK_K = 16，B 的搬运者变成线程 162，i = 3。对照[三种复制方式](knowledge.md#同一条数据的三种复制方式)。

</details>

## 换行和换批各改哪个下标

保持 DMMA 默认 CHUNK_K = 16，线程 34 在第一批、i = 2 时读 A[146][4～5]。先点一次“下一轮”，再回到目标轮把 p 从 5 换成 69。两次变化分别移动了哪个坐标？[对应源码](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L621)

<details>
<summary>核对源地址和读取顺序</summary>

下一轮改行，去 A[147][4～5]。源偏移增加 4096，共享行从 18 变成 19。换批改点积范围，目标行回到 146，线程 34 读 A[146][68～69]，复用 `shmem[18][4～5]`。读完前一批要有[块同步](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L666)，读新一批前要[等复制完成并全块会合](../cpp/3_CUDA_Features/dmmaTensorCoreGemm/dmmaTensorCoreGemm.cu#L627)。[从两次读取跟到写回](knowledge.md#谁把两个-double-交给-warp-2)

</details>

## 换一个点积下标和换一轮复制有什么区别

在 [IMMA 交互图](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.html#copy)中选默认的 CHUNK_K = 8，跟踪 D[146][147]。p = 5 时，线程 16 和 152 在复制循环的 i = 4 各搬 16 字节。如果仍算这个输出，把 p 改成 21，谁去搬？如果保持原来的两个线程和 p = 5，让复制循环走到 i = 5，它们又去哪里了？

<details>
<summary>核对线程号和共享内存地址</summary>

p 从 5 变成 21，行列不变，还在 i = 4。一个 lane 管 16 个 UINT8，所以两侧都换到组内下一个 lane。线程 17、153 分别把目标元素放在 `shmem[18][21]`、`shmem[147][21]`，字节偏移为 2901、23541。计算时从 k_step = 0 换到 1。

回到 p = 5，线程 16、152 进入 i = 5 时[源指针和共享行号一起推进](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.cu#L401)。它们去搬 A[150][0～15] 和 B[0～15][151]，共享行号变成 22 和 151。目标列偏移仍是 5。此时这两项会用于别的输出。对照[一轮搬几条](knowledge.md#同一个-int4-怎样搬两类矩阵)。

</details>

## 零点和系数分别在哪里起作用

在[第二张交互图](../cpp/3_CUDA_Features/immaTensorCoreGemm/immaTensorCoreGemm.html#math)中把两侧零点都选为 128，直接点积是 52532。为什么只乘 0.01 得不到 0.52？另取整数点积 S = 52、C = 3，把示例的 α、β 改成 2、1，两个核函数的结果会相同吗？

<details>
<summary>核对两次计算</summary>

两侧都用 128 表示实数零。要先消掉两边的零点贡献，得到 52，再乘 0.1 × 0.1 恢复为 0.52。原程序直接生成小整数，不负责[量化或零点补偿](knowledge.md#输入的小整数从哪里来)。

单独算系数，简版得到 2 × 52 + 1 × 3 = 107。分块版先用整数算 1 / 2 得到 0，C 的贡献已经消失，最后只剩 2 × 52 = 104。原例 α = β = 1 时两种写法都得到 55。对照[整数除法的影响](knowledge.md#先做整数除法会丢掉什么)。

</details>

## 四个 float 怎样凑成八项乘加

打开 [TF32 搬运图](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.html#copy)，保持 CHUNK_K = 8。一个 lane 一轮搬 4 个 float，为什么一次 WMMA 能对一个输出加入 8 项？固定 D[146][147]，从 p = 5 换到 p = 13，再换到 p = 69，哪些线程会重复使用同一对共享地址？

<details>
<summary>核对搬运者、计算者和同步位置</summary>

在 i = 9 的复制中，A 第 146 行由 warp 0 的 lane 0、1 分别搬 p = 0～3、4～7。B 第 147 列由 warp 4 的 lane 16、17 搬同样的两段。四次复制备齐了这个输出所需的前 8 对数。等全块同步后，warp 0 从共享内存装入片段，协作完成第一步矩阵乘加。

p = 5 由线程 1、145 搬入。p = 13 由线程 3、147 搬入，还在同一批，计算换到 k_step = 1。p = 69 回到线程 1、145，复用第一次的共享位置 [18][5] 和 [147][5]，两侧的显存下标各加 64。覆盖前要[等所有 warp 读完](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L679)。[从 C 的复制跟到 D 的写回](knowledge.md#从线程-1-和-145-到线程-36)

</details>

## FP32 累加能恢复输入舍入的差值吗

在[输入舍入图](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.html#precision)里依次选择 n = 4 和 n = 12。令 x = 1 + n × 2⁻¹⁴，点积为 x × 1 + 1 × (−1)。转换后的点积是多少？为什么原例很难发现这件事？

<details>
<summary>核对两个端点和校验阈值</summary>

n = 4 时 x 转成 1，点积为 0。n = 12 时 x 转成 1 + 2⁻¹⁰，点积为 2⁻¹⁰。与原结果相比绝对误差都为 2⁻¹²。乘法之前输入已经舍入，FP32 累加只能使用转换后的值。原例生成的 0、1、2 都可以精确表示，且 CPU_DEBUG 默认关闭。即使打开，单看这两次的误差也低于 0.1 的打印阈值。[精度变化与应用条件](knowledge.md#输入舍入后还剩多少精度)

</details>

## 线程 6 会取回自己压入的值吗

切换[两种线程顺序](../cpp/3_CUDA_Features/newdelete/newdelete.html#stack)。假设 8 个线程里，4、0、6、2 按这个顺序完成 push，线程 4 和 1 先后完成最初两次 pop。线程 6 写了哪个栈下标，谁会把它写进 d_result？如果刚完成原子加就允许 pop，会出什么问题？

<details>
<summary>核对取号和数据归属</summary>

第三次 push 由线程 6 执行，旧栈顶为 1，写入 s_data[2] = 6 >> 1 = 3。整个栈为 [2, 0, 3, 1]。线程 4 取到旧栈顶 3，把 1 写到 d_result[4]。线程 1 取到旧栈顶 2，把 3 写到 d_result[1]。线程号、栈下标与元素值分别由不同的表达式决定。

[原子加](../cpp/3_CUDA_Features/newdelete/container.hpp#L110) 先改变栈顶，[数据写入](../cpp/3_CUDA_Features/newdelete/container.hpp#L112)随后才发生。需要[第二次块同步](../cpp/3_CUDA_Features/newdelete/newdelete.cu#L162)保证全部压栈者都写完。第一次同步保护对象构造。[完整推演](knowledge.md#两次-placement-new-和两次同步)

</details>

## 空槽数量对不对

在[结果校验页](../cpp/3_CUDA_Features/newdelete/newdelete.html#check)选“缺少尾项”。8 个线程中有 4 个偶数线程负责压入。排序后得到 `[-1, -1, -1, -1, -1, 0, 1, 2]`，为什么原版返回 true？第一个应该报错的下标是多少？

<details>
<summary>核对原版与完整校验</summary>

[原来的条件](../cpp/3_CUDA_Features/newdelete/newdelete.cu#L273)只把最后三项和 0、1、2 比较。完整校验应知道 4 个有效值对应 4 个空槽，所以下标 4 应该是 0，实际却是 −1。若全为 −1，原版一次有效值比较都没有执行。[校验推演与独立修复](knowledge.md#为什么全是负一也会通过)

</details>

## 销毁链接状态后还能启动吗

对照[九步调用](../cpp/3_CUDA_Features/ptxjit/ptxjit.html#link)，先定位到 [cuLinkDestroy](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L210)。这时能否保存 `cuOut` 指向的内容、再次启动 `hKernel`、释放 `d_data`？把销毁提前到 [cuModuleLoadData](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L200) 之前又会发生什么？

<details>
<summary>核对三类资源的归属</summary>

此时 `cuOut` 已经失效。要保存映像，须在链接完成后、销毁前复制 `outSize` 字节。若销毁早于加载，驱动将拿到已经失效的输入地址。

模块已经装入当前上下文，`hKernel` 仍可启动。数组单独分配，不随链接状态释放。此时若释放 `d_data`，就不能把它继续传给将要执行的核函数。原例等拷回且校验完成才释放它。[查看对象的生命周期](knowledge.md#为什么销毁链接状态之后还能启动)

</details>

## 最后一个线程会不会越界

把[线程和指令](../cpp/3_CUDA_Features/ptxjit/ptxjit.html#thread)切到末项。每块 256 个线程，共 64 个块。假设 `d_data = 0x10000000`，块 63 的线程 255 写入的值、目标地址和最后一个字节分别是什么？[args](../cpp/3_CUDA_Features/ptxjit/ptxjit.cpp#L276) 装的是哪个地址？

<details>
<summary>核对元素下标、字节偏移与传参</summary>

`tid = 63 × 256 + 255 = 16383`，写入的值就是 16383。偏移 `16383 × 4 = 65532 = 0xFFFC`，写入 `0x1000FFFC` 到 `0x1000FFFF`。最后一个字节的偏移为 65535，恰好在 65536 字节的分配内。

`args[0] = &d_data` 提供主机变量的地址。驱动从那里取出 `0x10000000` 这个设备指针值。每个线程自行加上字节偏移。[查看传参](knowledge.md#为什么两次都写-d_data-的地址)和[课堂例子](knowledge.md#线程-518-究竟写到哪里)。

</details>

## 同一个表项里的两个像素颜色一样吗

在[离线图](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.html#sample)保持初始布局、全图 UV 和 y = 160，比较 x = 300、380、384。哪两个位置查到同一个句柄？同一张图为什么还会读出不同的颜色？换表后有哪些下标不会变？

<details>
<summary>对照句柄表与输出下标</summary>

每格宽 128，x = 300 和 380 都在列 2、行 1，取表项 6 的 H0。第一次采样结果相同，第二次的 u 分别为 300/512 和 380/512，花朵图上的取色点不同。x = 384 刚进入列 3，表项变为 7，本次取 H2。

换表只改每格的句柄。固定 (300,160) 时，表下标仍为 6，输出下标仍为 82220。把第二次采样换成格内 UV 后，花朵图在每个引用它的区域里完整出现。[核对计算](knowledge.md#一个线程访问的三个位置)

</details>

## 选第几层和生成第几层

打开[逐层缩小](../cpp/3_CUDA_Features/bindlessTexture/bindlessTexture.html#mip)并选海绵图。把 LOD 调到 1.25，哪些层参与取色？如果正在生成第 1 层的像素 (10,20)，Surface 的两个坐标参数是什么？

<details>
<summary>核对图层、权重和字节单位</summary>

绘制时 L1 为 320 × 240，权重 75%，L2 为 160 × 120，权重 25%。生成 L1 时只读 L0，取四次过滤结果的平均值。写出一个 uchar4 的横坐标是 10 × 4 = 40 字节，纵坐标仍是 20 行。[生成与采样](knowledge.md#生成图层和选择图层)

</details>

## 释放句柄后还能访问吗

在[分配与回收](../cpp/3_CUDA_Features/cudaCompressibleMemory/cudaCompressibleMemory.html#vmm)中跳到 [cuMemRelease](../cpp/3_CUDA_Features/cudaCompressibleMemory/compMalloc.cpp#L118)。此时物理分配还在吗？GPU 能马上用 `dptr` 读写吗？若改为申请 161 MiB，按 2 MiB 粒度应解除多大的映射？

<details>
<summary>核对句柄、映射和权限</summary>

映射仍引用物理分配。GPU 还缺 [cuMemSetAccess](../cpp/3_CUDA_Features/cudaCompressibleMemory/compMalloc.cpp#L128) 这一步授权。申请 161 MiB 要向上对齐到 81 个单位，解除映射时传入 162 MiB 对应的字节数。此例已经释放句柄，解除唯一映射后物理分配可回收，再归还虚拟地址。[逐步对照](knowledge.md#从一段地址到一次读写)

</details>

## 为什么线程 4095 比线程 4096 多算一次

打开[线程与带宽](../cpp/3_CUDA_Features/cudaCompressibleMemory/cudaCompressibleMemory.html#stride)，分别选两个线程并点击最后一轮。下标从 0 开始，哪一个线程恰好写到最后一项？每项有四个分量，为何[有效带宽](../cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu#L147)的分子只乘 3？

<details>
<summary>核对跨步循环和每项字节数</summary>

`10485760 = 1706 × 6144 + 4096`。余下的 4096 项由编号 0～4095 的线程处理。线程 4095 最后写 `z[10485759]`。线程 4096 最后写 `z[10479616]`，再加 6144 正好等于 n，被 `i < n` 拦住。四个分量已经算在 `sizeof(float4)` 里。读两份输入、写一份输出，每项共计 3 × 16 字节。[线程与带宽推导](knowledge.md#线程-6-和最后一轮)

</details>

## 三个进程怎样轮换四 MiB 缓冲区

看 [memMapIPCDrv 的循环](../cpp/3_CUDA_Features/memMapIPCDrv/memMapIpc.cpp#L404)。工作进程 P0、P1、P2 共用 B0、B1、B2。轮次从 0 开始，第 2 轮 P1 的块 4、线程 6 第一次写到哪里？最终谁读回这块缓冲区？

<details>
<summary>核对地址、写入值和验证进程</summary>

P1 选 `(2 + 1) % 3 = 0`，向 B0 写入字节 1。块 4 的线程 6 先写本进程 `d_ptr + 518`，48 块 × 128 线程时下次写 `d_ptr + 6662`。P0 从自己映射的 B0 读回，预期每个字节都是 1。两个进程的设备地址数值不必相同。[逐轮核对](knowledge.md#哪个进程最后写入)

</details>

## 两条流能自动划分显存吗

假设有两个局部域，流和池的编号分别对应域号。把 [cudaMallocFromPoolAsync](../cpp/3_CUDA_Features/localityDomains/localityDomains.cu#L153) 的池换成 `pools[0]`，流仍为 `streams[1]`。若调用成功，分配来自哪一域？在这条流上启动核函数时，使用哪组 SM？

<details>
<summary>核对两个参数</summary>

显存来自域 0 的池。该流关联的 Green Context 仍使用域 1 的 SM。流为分配操作提供顺序，不会把池的目标位置改成域 1。是否影响性能要结合实际访存模式测量。[计算与显存的两条路径](knowledge.md#localitydomains-如何配对计算与显存)

</details>

## 为什么第二段的映射偏移仍为零

[两次映射](../cpp/3_CUDA_Features/localityDomainsDrv/localityDomainsDrv.cpp#L168)各占 `G` 字节。若 A 和 B 的首字节分别要出现在 `base` 和 `base + G`，第二次 `cuMemMap` 的哪一个参数要加 `G`？释放两个句柄后，从 `base + G - 2` 读 4 字节会读到哪两段？

<details>
<summary>核对虚拟地址和分配内部偏移</summary>

第一个参数传 `base + G`。第三个参数仍为 0，因为从新分配 B 的开头映射。已设好读权限且映射还在时，能读到 A 的末两字节和 B 的前两字节。[交换 A、B 后重读同一地址的结果](knowledge.md#localitydomainsdrv-的连续虚拟地址)

</details>

## 发完自己的数据后还在等谁

三个进程按 0 → 1 → 2 → 0 传数据。rank 1 的每个 block 都已成功等完 `putBar`，随后[发出标志](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L386)。它此时轮询哪张卡上的哪个位置？谁会改写这个位置？

<details>
<summary>按数据方向核对</summary>

rank 1 向 2 写标志，然后轮询本卡接收区紧跟在数据后的第一个 32 位标志字。默认偏移是 819200 字节。rank 0 发完数据后会向这里写 1。出站和入站是两条独立的传输。[跟着 rank 1 看收发](knowledge.md#cftunicastput-的发送与接收)

</details>

## 计数到了一半能先读前一半吗

在 [counted 核函数](../cpp/3_CUDA_Features/cftUnicastPut/cft_unicast_put.cu#L206)里，rank 1 的 block 4 已完成本次发送。此时 rank 1 本地 `*counterPtr` 为 409600。能确认本卡接收区的前 409600 字节全部到齐吗？能从这个数判断 rank 2 的接收进度吗？

<details>
<summary>核对方向和单位</summary>

都不能。本地计数来自 0 → 1，覆盖哪些偏移尚不确定。1 → 2 的目标计数器在 rank 2。发送块的 `putBar` 使用 512 个 16 字节计数单位，本地接收等待使用 819200 字节。[两处计数和乱序对照](knowledge.md#cftunicastput-的两处计数)

</details>

## 每个父块只启动一次会怎样

保持 [CPU 的启动配置](../cpp/3_CUDA_Features/cdpSimplePrint/cdpSimplePrint.cu#L174)，仅在[设备端启动语句](../cpp/3_CUDA_Features/cdpSimplePrint/cdpSimplePrint.cu#L107)外加 `if (threadIdx.x == 0)`。指定 `-depth=3` 时，分别会启动多少个网格、多少个块？原来每块也只打印一行，为什么结果会变？

<details>
<summary>按每个发起线程启动一个网格核对</summary>

每层网格数为 1、2、4，共 7 个。每层块数为 2、4、8，共 14 块。原来限制的是打印者，两个线程都会启动子网格，三层总共 21 个网格、42 块。只改启动条件时，CPU 预先算的块数也需要相应调整，实测应数 GPU 打印的块记录。[对照源码和父子关系](knowledge.md#cdpsimpleprint-谁启动了子网格)

</details>

## 基准值原来的位置就是分区边界吗

[首轮取基准值](../cpp/3_CUDA_Features/cdpSimpleQuicksort/cdpSimpleQuicksort.cu#L88)时 `data[63] = 25`，中途该值被换到下标 28。最终 `rptr - data = 40`、`lptr - data = 41`。两个子网格各自处理哪一段？后续处理 `[68,100]` 的网格还会启动子网格吗？

<details>
<summary>核对下标、边界与长度</summary>

切分位置来自扫描结束后的两根指针。左段 `[0,40]`，右段 `[41,127]`，会在同一数组中独立排序。`[68,100]` 有 33 个元素，`100 - 68 = 32`，已经满足直接调用选择排序的条件。[实际交换记录与递归树](knowledge.md#cdpsimplequicksort-如何确定子区间)

</details>

## 为什么同一线程的写入位置会变

[交互图](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.html)的线程 518 在两次运行中都读到 8，前面都有 4 个同组线程。若本 Warp 的右组共 14 个元素，右侧计数器的旧值从 493 变为 494，写入下标如何变化？输入和输出下标相同是算法要求吗？

<details>
<summary>核对分区位置</summary>

右组从尾部向前预留。两次起点分别为 `1025 - 493 - 14 = 518` 与 `1025 - 494 - 14 = 517`。加上组内偏移 4，实际写入 522 和 521。运行 A 的起点恰巧与此线程的输入下标相同。再选线程 512 与 1024，对照等于基准时的两条路径。[源码推导](knowledge.md#cdpadvancedquicksort-如何分配写入位置)

</details>

## 谁接手临时数组的下标 522

首轮的线程 518 在某次运行中将 8 写到 `scratchdata[522]`。左侧有 486 个元素，右侧有 539 个。右侧收尾时哪个线程读这个 8？同一线程写回的值一定是 8 吗？[切换到 2048 个元素](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.html#dispatch)，为什么最后一次报数的全局 Warp 可以是 49？第二层的两个小段为什么都能原地排序？

<details>
<summary>核对局部下标、计数和指针</summary>

右侧核函数的线程 36 读 `522 - 486 = 36` 对应的局部位置。共享内存排序后，这个线程写回 `gpudata[522] = 5`。在 2048 那条记录中，全局 Warp 49 的 lane 0 拿到旧值 2016，加 32 恰好到 2048，和 Warp 编号大小无关。右段递归时交换指针，在 G 中分好两组。接下来的两个核函数读 G 的不同区间，分别在共享内存里排序，写回各自的区间。[调用与实测数值](knowledge.md#cdpadvancedquicksort-谁启动下一轮)

</details>

## 为什么线程 36 没有把原来的 8 写回去

在[第 3 步](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.html#bitonic)选择运行 A。线程 36 和 37 读到 8、9，为什么这次要交换？它们各自往哪里写？第 55 步后，线程 36 写回哪个下标，原始输入 518 的那个 8 又落在哪里？

<details>
<summary>核对线程和元素</summary>

`k = 4, j = 1`，`36 ^ 1 = 37`。两者的编号与 4 按位与都为 4，这组要求降序。线程 36 写格 37，线程 37 写格 36。最后线程 36 写 `G[486 + 36] = 5`，输入 518 对应的 8 由线程 388 写到 `G[874]`。切换运行 B 看另一次分区的结果。[逐步推导](knowledge.md#线程-36-的搭档和输入-518-的去向)

</details>

## 已经归还的槽位为什么还不能复用

[四槽回放](../cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.html#ring)中依次完整归还 0、2，为什么 tail 仍为 1？若两个 Warp 并发归还，最终全局 count 和 max 相同，能保证原版一定推进了 tail 吗？

<details>
<summary>核对回收边界</summary>

归还 0、2 时累计 2 条，最大编号加一为 3，编号 1 仍在用。等归还 1，才可将边界推进至 3。并发情况下，各线程手上的局部返回值对应不同时刻，可能都错过相等的判断。[原版交错顺序与复现](knowledge.md#为什么原版有时先报错再显示通过)

</details>

## 九个顶点为什么要除以八

打开[曲线 82](../cpp/3_CUDA_Features/cdpBezierTessellation/cdpBezierTessellation.html#child)。父网格的块 1、线程 18 和子线程 4 各自确定哪个下标？如果把 `idx / (nTessPoints - 1)` 改成 `idx / nTessPoints`，最后一个顶点会落在哪里？把 P₁ 放到端点中点后，会启动几个线程？

<details>
<summary>核对两层下标和端点</summary>

父线程确定曲线下标 82。子线程 4 写该曲线下标 4 的顶点，`u = 4/8 = 0.5`。9 个顶点之间有 8 段，最后一个线程用 `8/8 = 1` 得到 P₂，改用 `8/9` 就会漏掉这个端点。把 P₁ 放到 M 后得到 4 个顶点，依旧启动 32 个子线程，其中 4 个写入。[源码和实测](knowledge.md#cdpbeziertessellation-一条曲线如何分给一个-warp)

</details>

## 为什么输入 582 写到下标 395

在[根节点交互图](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.html#scan)选择输入 582。右上区第 2 列最初是 62，后来变成 378，最后变成 440。分别是谁写的，表示什么？线程 70 是 lane 6，为什么只给本轮起点加 4？切到下一轮，试着预测输入 614 的去向。

<details>
<summary>核对三个数和两次写入</summary>

Warp 2 的 lane 0 首先写入该 Warp 的 62 个右上点的计数。Warp 1 负责右上整行的前缀和，Warp 0 加上左上区总数。线程 6 再取前一格的结束下标，写入 `smem[6] = 256 + 69 + 53 = 378`。搬完后 Warp 2 的 lane 0 写回 `378 + 62 = 440`，所以这一组占 `[378,440)`。

第三轮开始前已写右上点 5 + 8 个，lane 6 之前只有 0、2、3、5 命中，因此输入 582 写到 `378 + 13 + 4 = 395`。整轮有 9 个右上点，下一轮从 `391 + 9 = 400` 开始。输入 614 还是 lane 6，这次前六个 lane 都没有命中右上，直接写 400。[推导与源码](knowledge.md#cdpquadtree-一个点写到哪里)

</details>

## 为什么 288 还要拷回 288

打开[四叉树逐层图](../cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.html#tree)，选择“582 · 追踪子节点”。深度 2 的块号为 0，层内编号为 4，整个数组的下标为 9。它为什么把 `tree + 37` 传给子网格？下一层的块 2 对应哪一个节点？对照“582 · 需要拷回”和“0 · 直接返回”，两个点最后为什么都能从 A 读取？

<details>
<summary>核对指针、线程号和最终数组</summary>

这一组从层内编号 4 开始，四兄弟在整棵树中的首地址为 `tree + 9`。减去 `4 & ~3 = 4` 后得到本层起点 5，跳过本层的 16 个位置得到下一层起点 21。层内编号 4 的孩子从 `4 × 4 = 16` 开始，子网格收到 `tree + 21 + 16 = tree + 37`。新网格块 2 接手 `tree[39]`，层内编号 18，覆盖 `[279,295)`。

输入 582 在深度 2 从 A[288] 写到 B[288]，下标相同但两份数组独立。深度 3 恰好剩 16 个点，由线程 `288 - 279 = 9` 把这个点从 B 拷回 A。输入 0 继续到深度 4，已写到 A[435]，叶子可以直接返回。[源码与逐层数值](knowledge.md#cdpquadtree-从父节点到叶子)

</details>

## 查两次 2 为什么得到两个 1

打开[边界图](../cpp/4_CUDA_Libraries/cubDeviceFind/cubDeviceFind.html#bounds)，选“有两个 2”。在 `{0,2,2,4,6,8}` 中查询 `{2,2}`，下界为何是 `{1,1}`？改查 3 或 9，边界各是多少？如果 `FindIf` 在 5 个元素中没有命中，又该怎样判断？

<details>
<summary>核对下标、重复次数和数组末尾</summary>

每个查询都独立搜索完整的有序表。两个 2 都得到下界 1、上界 3，所以相等区间为 `[1,3)`，共 2 项。查 3 得 `[3,3)`，查 9 得 `[6,6)`，两者都没有命中。后者的 6 是数组长度，不能解引用。5 项输入的 `FindIf` 无匹配时结果为 5，读取元素前判断 `index < 5`。[调用方式与实测](knowledge.md#cubdevicefind-返回哪个下标)

</details>

## 下标 6 还能看到前面的 9 吗

在[分段图](../cpp/4_CUDA_Libraries/cubDeviceSegmentedScan/cubDeviceSegmentedScan.html#offsets)中固定下标 6，把偏移表 `{0,3,5,8}` 改成 `{0,3,6,8}`。两种运算各自的输出怎样变化？为什么只看原例的最大值结果，很难判断分段有没有生效？

<details>
<summary>核对段首和当前元素</summary>

下标 6 原来是第三段的第二个元素，后来变成段首。排他求和从 6 变为 0。包含式最大值由 `max(9,7) = 9` 变为 7，因为下标 5 的 9 已在上一段。原例的 5 和 9 都是新的全局最大值，重置后恰好得到相同的前缀最大值。[实测和推导](knowledge.md#cubdevicesegmentedscan-从哪里重新开始)

</details>

## 下标 2 的 18 会写到哪里

[第二个测试](../cpp/4_CUDA_Libraries/cubDeviceTransform/cubDeviceTransform.cu#L118)对 `(10, 8)` 返回 `{18, 2}`。只将输出改为 `cuda::std::tuple{diff.begin(), sum.begin()}`，`sum[2]` 和 `diff[2]` 各是多少？如果想恢复原来的结果，同时保留这个新输出顺序，该改哪里？

<details>
<summary>按返回值的位置核对</summary>

第一个值 18 进 `diff[2]`，第二个值 2 进 `sum[2]`。保留交换后的输出顺序时，可以让 op 返回 `{x - y, x + y}`。两个输出都是 int，编译器无法从变量名推断哪一路应该接收和。[动手交换](../cpp/4_CUDA_Libraries/cubDeviceTransform/cubDeviceTransform.html#multi) · [推导与实测](knowledge.md#cubdevicetransform-同一位置的输入和输出)

</details>

## 两次读到 57 地址也相同吗

在[转置图](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.html#transpose)中选中输入 `[2][3]`。右边的 `[3][2]` 显示 57。切到[只交换步长](../cpp/4_CUDA_Libraries/libcuxxMdspan/libcuxxMdspan.html#view)仍然显示 57，两次分别读哪块显存的哪个下标？为什么只看 19 和 26 两个线程，很容易低估块内同步的作用？

<details>
<summary>核对起始指针、步长与线程所属的 warp</summary>

原例先把 57 写到 `d_out[26]`，步长为 {8,1}。对照视图以 {1,8} 读 `d_in[19]`，原元素没有搬动。线程 19、26 都在 warp 0。再选 `[2][5]`，线程 21 属于 warp 0，线程 42 属于 warp 1。线程 42 需要读线程 21 放入共享内存的 63，所以要让全块先完成写入。[推导与实测](knowledge.md#libcuxxmdspan-从一维显存到二维视图)

</details>

## 线程 2 的第二轮会写到哪里

在[采样图](../cpp/4_CUDA_Libraries/libcuxxRandom/libcuxxRandom.html#thread)选线程 2 和 `i = 1`，把块数从 64 切换到 1。比较四个样本值、四个数组中的写入下标和全体样本的统计值。为什么这一轮正态分布调用 PCG64 的次数为 0？

<details>
<summary>核对三个互相独立的概念</summary>

线程 2 的种子和抽样调用顺序保持不变，四个值仍为 `0.491071、0.463207、2、0`。每轮的写入跨度由 16,384 变为 256，故写入下标由 16,386 变为 258。参与统计的线程数也变了，整体均值和方差可以变化。该版本的正态分布在上一轮缓存了第二个样本，所以这次可以直接返回。[线程、引擎和步长](knowledge.md#libcuxxrandom-线程的种子和写入下标)

</details>

## 为什么步长必须看全部行

在[四行对照](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.html#csr)选择第 2 行。先看 `A × x`，再切到 `A × p`。同一位置 `d_Ax[2]` 为什么先是 0、后来变成 12？如果只按这一行取 `a = 1/12`，会发生什么？

<details>
<summary>从下标 5、6、7 跟到步长和残差</summary>

`I[2] = 5`、`I[3] = 8` 让这一行读取 `val[5..7] = [1,10,1]`。列号为 1、2、3。初始 x 全零，首轮 p 全为 1，两次乘法只换了输入。旧的 `Ax` 已经在更新初始残差时使用完。只取 `1/12` 会让中间两行残差归零，首尾却各差 `1/12`。沿当前方向做共轭梯度更新，使用全部行的点积 `4/(11+12+12+11) = 2/23`。此时残差为 `[1,−1,−1,1]/23`，与方向正交。`d_r[2]` 是 −1/23，`d_r1[0]` 是 4/529，程序显示 `sqrt(4/529) = 2/23`。[完整推导](knowledge.md#共轭梯度的第一轮)

</details>

## 录制后改系数会怎样

打开[回放图](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.html#replay)跟踪原例下标 2。首轮执行完，`d_p[2] = 1`。依次选捕获、实例化和第 2 轮，哪一步才改变它？若实例化后将主机的 `alpha` 从 1 改成 17，下一轮的 `cublasSaxpy` 会读 17 吗？为什么 `d_b` 又可以每轮变化？

<details>
<summary>对照同一段显存和两种标量模式</summary>

首次启动图并完成计算后 `p[2] ≈ −0.03547275 + 0.001888413 × 1 = −0.03358434`。捕获时 cuBLAS 的 HOST 系数取值为 1，改变这个主机变量不会直接改写已有图。DEVICE 系数 `d_b` 保留地址，每次回放都会重新计算并读取。把[方向系数与点积节点](../cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.html#nodes)连起来看，指针模式由句柄配置，GPU 工作才进入图。每轮最后 4 字节回传属于在 `streamForGraph` 上启动的这次执行，CPU 等这条流后才读取 `r1`。[源码和实测](knowledge.md#图里哪些值会随回放变化)

</details>

## 点积已经用了原子加还要等谁

在[初始点积](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.html#dot)中选择块 0 的线程 2，再切到块 8。哪一项使得两个块贡献的总和相差 512？每块已经用 `atomicAdd` 提交了部分和，块 0 能否加完自己的数就直接读出全网格的结果？

<details>
<summary>核对步长、两次归约和全局结果</summary>

前 4096 个线程各处理 171 个 1，后 2048 个线程各处理 170 个 1。因此块 0 的每个线程都比块 8 多一项。线程 2 在第一次归约中给 Warp 0 贡献 171，Warp 0 的 lane 0 写 `tmp[0] = 5472`。第二次归约中线程 2 读的是 Warp 2 的 `tmp[2]`。块内得到 87552，块 8 得到 87040。原子加避免并发更新丢失，但此时其他块可能尚未提交部分和。需要调用者的[网格同步](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.cu#L340)把所有更新和后续读取隔开。

</details>

在[同步回放](../cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.html#sync)选择第 4、5 次屏障。为什么不能把清零前后的两次等待合并成只等清零后？

<details>
<summary>先保护旧除数，再保护新累加</summary>

第 4 次确保所有线程已用完 `p·Ax`，否则线程 0 可能在某些线程做除法之前清零。第 5 次确保所有块开始 `r·r` 前，清零已完成，否则清零可能抹掉部分和。[六次等待的读写关系](knowledge.md#多块协作如何完成共轭梯度)

</details>

## 为什么两卡各有一个零号线程

打开[按行分工](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.html#rows)。两张卡的网格均有 6144 个线程。设备编号假设是 1 和 3，按升序启动。第二张卡的本地线程 2 负责哪几行？rank 0 计算第 6143 行时，谁写入它要读的最后一个方向分量？

<details>
<summary>对照 rank、局部编号、全局下标</summary>

设备 3 的 rank 为 1，本地线程 2 从 `1 × 6144 + 2 = 6146` 开始，每次走 12288 行，下一次是 18434。第 6143 行需要 `p[6142]、p[6143]、p[6144]`。最后一个由 rank 1 的本地线程 0 写，必须等它更新完。算完第 6143 行的线程再去算第 18431 行。[分行与所有权](knowledge.md#两张卡怎样分一条向量)

</details>

对照[本卡提交](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L430)与[全局清零](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.cu#L459)。如果将提交点积的条件改成 `peer_group.thread_rank() == 0`，第一次 `r·r` 会少掉多少？

<details>
<summary>区分两个设备变量和一个托管变量</summary>

只剩 rank 0 提交 10487808，少掉 rank 1 的 10483712。每卡有一份 `grid_dot_result`，各需要一个提交者。共用的 `dot_result` 只需要一个清零者。[点积的两层原子加](knowledge.md#每卡各加一次和全局只清一次) · [逐轮核对](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.html#dot)

</details>

在[握手回放](../cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/conjugateGradientMultiDeviceCG.html#sync)中选择 rank 1 先到。标志初值是 0，为什么它先写 1 再等待 0？如果只等本卡初始化完 `x`，可能影响哪个结果？

<details>
<summary>区分初始状态、到达和放行</summary>

1 表示本轮 rank 1 到达，协调卡读到 1 后回写 0 表示放行。每卡还各有两次本地集合，分别确保代表能报告全卡已到，以及其他线程会等到代表完成握手。第一次 `A*x` 也会跨分段读邻居，过早读取会让起始残差出错。递推残差变小后仍需独立核对原方程。[首轮对照](knowledge.md#首轮的跨卡依赖)

</details>

## 谁在等旋转完成

打开[时序图的第 3 步](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.html#wait)。线程 B 已通过 `m_condVar.wait`。此时能否删除流中的 `cudaWaitExternalSemaphoresAsync`？反过来，能否让 B 在线程 A 调用 Signal 之前就拿刚分配的 fence 提交 Wait？

<details>
<summary>分清谁等提交和谁等执行</summary>

A 提交 Signal，提供本轮 fence，随后设置谓词并通知 B。B 通过条件变量后可提交针对该 fence 的 Wait。生产者的 GPU 指令可能仍在执行，只有流 B 的 Wait 完成，后面的灰度核函数才能安全读取彩色结果。本例没有预先构造可等待的确定性 fence。两处等待都保留。[同一幅图的两次等待](knowledge.md#同一幅图的两次等待)

</details>

看[共享对象](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.html#buffers)。旋转端与灰度端都叫 `d_outputBuf`，它们的数值一定相同吗？灰度端会不会读取 `imageBufObj`？为什么它申请了读写权限？

<details>
<summary>沿着偏移 2099200 跟踪一次访问</summary>

两端分别映射同一个 `rawBufObj`，指针数值无须相同。对 1024 列的图，坐标 (512,512) 在线性区的像素下标是 524800，字节偏移 2099200。灰度线程在本端映射中读取该处原值并原地覆盖，所以要读写权限。只有旋转端把 `imageBufObj` 映射成输入纹理。[跟踪同一像素](knowledge.md#从纹理到线性缓冲区的同一个像素)

</details>

在[像素图](../cpp/4_CUDA_Libraries/cudaNvSci/cudaNvSci.html#pixel)中点 (333,256)。哪两个线程分别写了这个像素？如果显示模块还要同时读取彩色版本，原地改成灰度会有什么风险？

<details>
<summary>对照二维和一维线程，再检查缓冲区复用</summary>

旋转端是块 (41,32) 的线程 (5,0)，写入下标 262477，字节偏移 1049908。灰度端是块 256 的线程 333。普通 CUDA 对照得到 `(81,76,57,0) → (75,75,75,0)`。若其他使用方仍需要彩色版本，要保护它读完再覆盖，或给灰度结果另设输出区。只等生产者完成写入不能说明所有读者都已用完。

</details>

## 为什么有乘加仍可能有函数调用

打开[链接与指令对照](../cpp/4_CUDA_Libraries/jitLto/jitLto.html#link)，先在普通设备链接和原例之间切换。两个版本都有 `FFMA`，如何确认 `compute` 是否仍作为函数被调用？只有一条 `cuLaunchKernel` 能说明内联了吗？

<details>
<summary>从调用点往下跟到写回</summary>

两个版本都只发射 `saxpy`。普通链接在 `saxpy` 里看到 `CALL`，乘加在独立的 `compute` 里，随后 `RET` 返回写出。原例在 `saxpy` 的两次读和一次写之间直接执行 `FFMA`。再切到禁止内联，能看到同一代码段内的相对调用。这次即使仍开了 LTO，函数调用也保留下来了。[实测指令](knowledge.md#乘加落在哪个函数里)

</details>

仍然执行[两次编译](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L182)，但漏掉[第二次加入](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L221)。在 `nvrtcCompileProgram`、`nvJitLinkComplete`、`cuModuleGetFunction` 中，哪一步先失败？

<details>
<summary>区分有声明、提供了定义和能加载入口</summary>

第一段有声明，可重定位编译允许保留外部引用。第二段的函数体已在内存里，但没有传入同一个链接句柄。第一个失败点是 [nvJitLinkComplete](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L231)。还没有可加载的 cubin，自然不会走到按名查找 `saxpy`。[故障复现](knowledge.md#复现三份机器码和一次链接错误)

</details>

在[线程图](../cpp/4_CUDA_Libraries/jitLto/jitLto.html#thread)里选 block 1、线程 3。该从哪个地址读取 `x`？若只改 `a`，能否复用已加载的函数？

<details>
<summary>从主机参数走到一次全局内存访问</summary>

`tid = 1 × 128 + 3 = 131`，GPU 从 `dX` 基址往后 524 字节读 131，同样从 `dY` 读 262。`a` 是[发射参数](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L283)，重用同一上下文里的有效函数句柄，再传新的值即可。未改参数时显示 `930.1`。原例只检查 [4095 号元素](../cpp/4_CUDA_Libraries/jitLto/jitLto.cpp#L312)，无法仅凭 `PASSED!` 判断 131 号元素也正确。[线程推演](knowledge.md#从主机参数到第-131-号元素)

</details>

## 看得见更高的山吗

先打开[剖面图](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.html#profile)，眼高是 2，第 3 步的高度是 6。第 4 步已经高到 7，为什么还会被挡住？把它调到 8 会怎样？

<details>
<summary>把眼睛和第 3 步的连线再延长一步</summary>

斜率为 `(6 − 2) / 3 = 4/3`。第 4 步的视线高度是 `2 + 4 × 4/3 ≈ 7.333`。地形高 7 时在下面，高 8 时越过这条线。使用默认地形的[第 272 号样本](knowledge.md#第-272-号点为什么被挡住)也可以这样推。

</details>

在[前缀表](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.html#scan)选第 6 步。第 3、6 步仰角相同。为什么 GPU 和 CPU 各给了一个答案？能否直接把 [GPU 的 `<=`](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.cu#L360) 改成 `<`？

<details>
<summary>区分第一次达到最高角和后来追平它</summary>

包含式扫描满足 `P[i] = max(P[i−1], A[i])`，所以 `P[i] < A[i]` 对有限角始终不成立。若按 [CPU 参考](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.cu#L387) 的严格规则，第 6 步是下标 5，应判断 `A[5] > P[4]`。两者都是 `atan(4/3)`，结果为 0。下标 0 单独使用初始角 −90°，避免读负下标。[实测和修复](knowledge.md#共线时到底比较谁)

</details>

在[默认实测图](../cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.html#trace)输入下标 272。谁读取高度图，谁写标记？如果在下标 256 和 512 处分别重新扫描，会丢失什么？

<details>
<summary>区分线程块边界、纹理地址和数组下标</summary>

两个自写内核中都是 block 1、thread 16。第一个在第 273 步读取纹素 (273, 2)，对应主机下标 20273，写 `angles[272]`。第二个读取两个角度数组的第 272 项，写 `visibilities[272]`。前缀覆盖整条射线。重启会丢掉 0～255 的最高角，恰好本例 256 自己又创了新高，不能据此认为可以任意切段。再选 512，它的角仅约 4.264°，重启会丢掉 271 的最高角 10.985°，这次会误判。[三个阶段](knowledge.md#同一条射线的三步计算)

</details>

## 一个频率对应一个顶点吗

在[离线页](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.html#trace)选择“只留一对波”，时间调到 0，列和行都设为 128。左侧的复数是 0，右侧的高度也应该为 0 吗？

<details>
<summary>从一对波算出中心顶点的高度</summary>

只保留频率偏移 (+1,0) 和 (−1,0)，中心的零频只决定整张表的平均值。空间坐标 x=128 时，两项的空间相位因子都是 −1。首帧这一对系数互为共轭，所以高度约为 `−2 × 0.006740547 = −0.013481094`。y 方向的波数为 0，换一行仍是同样的高度。见[频域和空间域](knowledge.md#同一个下标跨过逆变换)。

</details>

回到完整海面的 (129,128)。[写完高度](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp#L480)就立刻解除高度 VBO 的映射，只保留坡度 VBO，下一次核函数还能读邻居吗？

<details>
<summary>沿一次真实读写核对映射期</summary>

不能。坡度线程要通过 `g_hptr` 读取 32896、32898、32641、33153 四个高度。它们来自同一份仍需映射的高度 VBO。当前流先完成高度写入，再计算坡度，最后把两份资源交还给 GL。见[两个缓冲区的交接](knowledge.md#一份高度要留到什么时候)。

</details>

[顶点 32897](../cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.html#pixel) 的世界法线 y 分量约 0.46983。为什么 [ocean.frag](../cpp/4_CUDA_Libraries/oceanFFT/data/ocean.frag#L25) 在像素 (258,256) 得到的漫反射强度约 0.48631？自动测试能发现片元程序里写错颜色吗？

<details>
<summary>分清顶点、片元和文件测试</summary>

三个顶点的属性会先按透视校正权重插值，片元把插值后的法线重新归一化，再与向上的光线点乘。原 `-qatest` 走虚部高度和坡度的文件比较，不执行 GL 着色。见[一个像素的读回](knowledge.md#从顶点到一个真实像素)与[实部对照测试](knowledge.md#海面测试究竟检查了什么)。

</details>

## 连取三个数就是三维点吗

在[立方体投影](../cpp/4_CUDA_Libraries/randomFog/randomFog.html#cloud)里选择普通 Sobol、三维、64 个点。点号从 0 开始。第 2 号点的 Y 用的是第 7 号标量，为什么要去读 `m_h_samples[33335]`？如果开启直接顺读会出现什么？

<details>
<summary>把一维序号换成行列下标</summary>

每一维有 ⌊100000 / 3⌋ = 33333 个值。第 7 号标量的维号为 7 % 3 = 1，样本号为 7 / 3 = 2，所以物理下标为 1 × 33333 + 2。若直接读取 6、7、8，就取了第一维三个不同样本，XY 投影可能出现条纹。见[三维数据的布局](knowledge.md#三维-sobol-的点-2-在哪)。

</details>

改成三维 Sobol，生成 20 万个立方体点，不跳过任何标量。[第 7 批](../cpp/4_CUDA_Libraries/randomFog/rng.cpp#L362)取几个数？XORWOW 的第 33333 号点是否恰好从新批开始？

<details>
<summary>区分标量容量和完整的点</summary>

三维 Sobol 每批 33333 个完整点，六批有 199998 个点，还需两点共六个数。XORWOW 每批 100000 项，点 33333 的 X 在首批末尾，Y 和 Z 在下一批开头。见[批量边界](knowledge.md#六批和七批)。

</details>

打开[半径统计](../cpp/4_CUDA_Libraries/randomFog/randomFog.html#sphere)。若实心球半径直接取 U，半径 0.5 以内的点会多还是少？改成球壳后用几个数就够？

<details>
<summary>半径与体积的关系</summary>

直接取 U 预计有一半落入内球。该区域只占总体积 1/8，理想的均匀分布应有约 25000 个点。本次默认输出实测 25117 个。球壳固定 r=1，只需方位角和纬度对应的两个样本。见[球内采样](knowledge.md#为什么半径要开三次方)。

</details>

## 第五章查代码时先看哪里

这三题供回查 [22 个备查示例](knowledge.md#第五章按问题查源码)时选做，可以直接进入[第 1 讲](progress.md#第五章选读顺序)。所有下标从 0 开始。

**像素地址**　宽 1024 的灰度图中，列 391、行 530 的像素在 [SobelShared 写出时](../cpp/5_Domain_Specific/SobelFilter/SobelFilter_kernels.cu#L195)落在第几个 `uchar4` 的哪个分量？换成[逐像素路径](../cpp/5_Domain_Specific/SobelFilter/SobelFilter_kernels.cu#L214)，由哪个线程处理？

<details>
<summary>把两条路径还原成字节下标</summary>

行内 `391 / 4 = 97`，余数 3 选 `w`。块 (1,132) 的线程 (1,2) 在 `ib=17` 时写 `pSobel[80+17]`。逐像素路径是块 530 的线程 7 第二次迭代，列为 `7+384`。两者都写到下标 `530×1024+391=543111`。用[同一个邻域](../cpp/5_Domain_Specific/SobelFilter/SobelFilter_kernels.cu#L71)可算出灰度 72。

</details>

**跨度单位**　`fluidsGL` 的同一个分量缓冲，为什么[实数下标](../cpp/5_Domain_Specific/fluidsGL/fluidsGL_kernels.cu#L150)按 514 跨行，[频域下标](../cpp/5_Domain_Specific/fluidsGL/fluidsGL_kernels.cu#L191)只按 257 跨行？反变换后按哪个宽度归一化？

<details>
<summary>先算第 16 行的起始字节</summary>

实数表用 `16×514×4=32896`，复数表用 `16×257×8=32896`，行首地址相同。第 3 列的实数下标为 8227，复数下标为 4115。空间样本和频点的物理含义不同。原图每行有 512 个有效格点，[逆变换恢复尺度](../cpp/5_Domain_Specific/fluidsGL/fluidsGL_kernels.cu#L252)按 512×512 计算。

</details>

**同步**　`simpleD3D11` 的 [CUDA 等待](../cpp/5_Domain_Specific/simpleD3D11/sinewave_cuda.cu#L140)和 [D3D11 等待](../cpp/5_Domain_Specific/simpleD3D11/simpleD3D11.cpp#L569)都用了 `key++`。第一帧结束后，下次传给 CUDA 的键是什么？CPU 上的变量已经加一，顶点就写完了吗？

<details>
<summary>跟着两边真正发布的键走</summary>

从 0 开始，CUDA 等 0，在同一流中写顶点后[发布 1](../cpp/5_Domain_Specific/simpleD3D11/sinewave_cuda.cu#L148)。D3D11 等 1，读顶点绘制后[发布 2](../cpp/5_Domain_Specific/simpleD3D11/simpleD3D11.cpp#L575)。下一次 CUDA 等 2，避免过早覆盖上一帧。CPU 自增只准备参数，资源交接取决于对应的等待和释放。

</details>

## 已讨论的问题

| 想回顾什么 | 推导和代码 |
| --- | --- |
| CUB、cuBLAS、cuDNN 能在同一条推理流程里一起用吗？ | [卷积、矩阵乘法与候选框处理](knowledge.md#与-cublas-和-cudnn-怎样配合) |
| DMA-BUF 和 DRM PRIME 如何对应？拿到 fd 并 import 就得到虚拟地址了吗？ | [导入、映射和完成通知](knowledge.md#从-drm-prime-到-cuda-外部内存) · [CUDA 导入调用](../cpp/3_CUDA_Features/dmabufInterop/dmabufInterop.cu#L133) |
| 前四个 GEMM 和 simple 版也用 Tensor Core 吗？看到 `wmma::` 就能确定正在做矩阵乘加吗？ | [五个简版的乘加位置与 WMMA 分工](knowledge.md#前四个-gemm-也用-tensor-core-吗) · [对照 TF32 的转换与乘加](../cpp/3_CUDA_Features/tf32TensorCoreGemm/tf32TensorCoreGemm.cu#L789) |
| 流捕获和手动建图怎样选？五次提交变一次怎么算？和 TensorFlow 1.x 有什么相似之处？ | [选型、开销与执行层次](knowledge.md#哪些场合用流捕获或显式建图) |
| 没有 clear 会不会让三个节点相互等待？ | [多出直接依赖和成环的区别](knowledge.md#跳过-clear-会产生循环依赖吗) |
| push_back 和 clear 会修改已经建好的图吗？ | [图的依赖和 CPU 临时列表](knowledge.md#手动建图时谁在等谁) |
| 直接用 EGL 建 GLES 上下文，还需要 GLFW 吗？ | [区分窗口库、上下文和绘制入口](knowledge.md#嵌入式-linux-从一帧像素看图形栈) |
| GLES、EGL、GBM、Gallium、Vulkan 和 DRM 分别管什么？用 GBM 写色条为什么能省掉 GLES？ | [从三角形到硬件命令](knowledge.md#同一个三角形怎样走到-adreno) · [五种显示和离屏路径](knowledge.md#gbm-用例究竟测到了什么) |
| 第 3 章的高级特性要全部精读吗？ | [按学习目标选择代表例](knowledge.md#第-3-章哪些值得精读) |
| GL 和 ES 都要经过 EGL 吗？ISP 与显示共享图像时，dma-buf、GEM、PRIME 和 EGLImage 分别负责什么？ | [接口层次、直显路径与 T400 实测](knowledge.md#eglmesa-和-linux-图像共享) |
| 游戏里的碰撞检测也会先查附近的物体吗？物理计算会用到 CUDA 吗？ | [粗检测、精检测、响应与 CPU/GPU 分工](knowledge.md#游戏里的碰撞检测也会用到-cuda-吗) |
| 实际 CUDA 排序常用双调吗？一个大数组和很多组短数组分别怎么选？ | [基数排序、归并排序与双调排序的适用场景](knowledge.md#实际排序怎么选) |
| `__threadfence()` 和 Arm 的 DMB、DSB 有什么相似之处？能推断两次写入分别停在 L1、L2 吗？ | [访存顺序与缓存位置](knowledge.md#访存顺序与缓存位置) |
| 同一个线程先后读写 Bank 0 会冲突吗？不同 warp 访问同一个 Bank 会排队吗？ | [按一次请求判断 Bank Conflict](knowledge.md#按一次请求判断-bank-conflict) |
| 输入是 1、2、3… 吗？为什么 lane 31 写入 32？ | [原例全 1 的输入和块内扫描结果](knowledge.md#从块内的-38-到全局的-294) |
| Shuffle 和 Redux 各做什么？掩码选中 4 个线程会给其他位置补 0 吗？ | [从 Shuffle 到 Redux](knowledge.md#从-shuffle-到-redux) |
| `cudaMallocManaged` 的数据在哪里？为什么 `cudaMalloc` 要传 `&d_A`？ | [内存分配与指针](knowledge.md#主机内存与显存) |
| T400 有 2 GiB 独立显存，为什么只显示 1679？`Integrated GPU sharing Host Memory: No` 和主机内存映射的 `Yes` 矛盾吗？ | [对照显存预留量、硬件类型和映射能力](knowledge.md#独立显存与映射主机内存) |
| 算 `C[39][35]` 时，A、B 两个起点为什么都不为 0？ | [跟踪一个线程](knowledge.md#一个线程怎样算出矩阵乘积) |
| 每个线程都按顺序执行循环，为什么还要同步两次？ | [共享数组的读写顺序](knowledge.md#两次同步各在等什么) |
| 同一流、跨流、CPU 读取结果分别要等谁？ | [流与事件](knowledge.md#流与事件) |
| 连续算 300 次的时间怎样换成 GFLOP/s？ | [计时和换算](knowledge.md#矩阵乘法计时) |
| 100 号线程为什么自动和 96～127 号一起投票？`mask` 的每一位代表谁？ | [组内编号与掩码](simpleVoteIntrinsics.md#谁跟谁投票) |
| 为什么写入用 `tx * 3`，检查用 `i % 3`？为什么阈值是 96、144、192？ | [按行写入与按列检查](simpleVoteIntrinsics.md#第三项测试每个线程写三列) |
| 图像分割、点集统计、异常上报和迭代收敛中，什么时候要集体判断？ | [四个应用场景](simpleVoteIntrinsics.md#四个应用场景) |
| 一个 SM 只能运行一个 block 吗？为什么每块动态共享内存按 warp 数量申请？ | [两种矩阵分块的驻留上限](knowledge.md#一个-sm-能同时放几个块)和[每个 warp 保存一个局部和](../cpp/0_Introduction/simpleAWBarrier/simpleAWBarrier.cu#L405) |
| 一个 warp 的 32 个线程都会写同一个 `tmp` 下标吗？写完谁来读？ | [各 warp 的 lane 0 写入](../cpp/0_Introduction/simpleAWBarrier/simpleAWBarrier.cu#L127) 和 [warp 0 读出](../cpp/0_Introduction/simpleAWBarrier/simpleAWBarrier.cu#L149) |
| 块内屏障、两次网格同步和 CPU 等待流分别在等谁？ | [块内归约和网格同步](knowledge.md#块内归约和网格同步) |
| `hitRatio = 1` 时首次访问还会去读显存吗？`hitProp` 和 `missProp` 分别管哪些地址？ | [L2 缓存访问策略](knowledge.md#l2-缓存访问策略) |
| 图像处理、矩阵乘法和推理中，哪些数据适合优先保留在 L2？ | [从一张 128 KiB 的查找表看复用](knowledge.md#哪些数据值得优先保留) |
| 归约时为什么只有 0 号线程写 `block_min`？为什么不能用每块平均周期数乘以块数求总耗时？ | [块内归约和时钟计数](knowledge.md#块内归约和时钟计数) |
| `__shared__` 数组由哪些线程共享？启动参数里的动态共享内存大小也是按每个块计算的吗？ | [静态和动态共享内存](knowledge.md#静态和动态共享内存) |
| FP16 把输入字节数减半，运行时间也会减半吗？实际有哪些应用？ | [性能、舍入和混合精度的应用](knowledge.md#fp16-什么时候能加速) |
| 本例的 UV 原点在左上角吗？绕中心旋转后，为什么要在 `tex2D` 里各加 `0.5f`？ | [从输出像素到输入采样位置](knowledge.md#纹理坐标和双线性插值) |
| 为什么分层二维纹理用 `cudaMalloc3DArray`？行跨度为 2048 字节，为什么拷贝宽度只写 512？ | [层数、深度和行跨度](knowledge.md#同样的三个尺寸怎样区分层和深度) |
| `simpleTexture` 和 `simpleLayeredTexture` 都加了 0.5，怎样分清半张图和半个像素？ | [图心平移](knowledge.md#为什么旋转后要加回-05) 和[纹素中心](knowledge.md#纹素中心在哪里) |
| 立方体的中心和面内的原点在哪里？为什么 `2U - 1` 的取值范围和 NDC 一样？ | [两个中心和面内坐标](knowledge.md#两个中心和面内坐标) |
| 面 0 必须是 +X 吗？十字展开图的排法也固定吗？ | [面号和展开方式](knowledge.md#面号和展开方式) |
| 看向 +X 时，为什么上面是 +Y？六个分支里 `u、v` 的正负号怎样确定？ | [每个面的向右和向下](knowledge.md#每个面的向右和向下) |
| Surface 写进去的数据，普通 Texture 能直接采样吗？实际在哪些场景会共用这张图？ | [共用同一个 CUDA 数组](knowledge.md#surface-和-texture-共用一个数组) 和[摄像头、图像模糊的例子](knowledge.md#什么时候直接写入数组) |
| `simpleTexture3D.cpp` 和 `_kernel.cu` 怎样跨文件调用？GLUT 在何时触发绘制和清理？ | [跟踪一帧的调用顺序](knowledge.md#从两个文件跟踪一帧) 和 [OpenGL 如何读取 PBO](knowledge.md#一块-pbo-由谁访问和释放) |
| 为什么本例的 `(-1, -1)` 在左下角，UV 原点也恰好贴在那里？NDC 之前是什么坐标？ | [相机坐标、裁剪坐标、NDC 和 UV](knowledge.md#顶点位置和-uv-原点) |
| 同一个 CUDA 核函数怎样分别配合 PBO 与映射纹理？为什么只有一条路径手动除以 255？ | [两条显示路径的对照](knowledge.md#映射缓冲区和映射纹理) |
| Runtime 能理解成驱动上层的封装吗？Driver API 和 Linux 的 `ioctl` 有什么关系？生产项目怎样选？ | [Runtime 和 Driver 怎么选](knowledge.md#runtime-和-driver-怎么选) |
| `cudaMalloc` 分配的指针和 Runtime 创建的流，为什么能直接交给 `cuLaunchKernel`？ | [当前上下文与流的执行顺序](knowledge.md#上下文和流各管什么) |
| PTX、CUBIN 和 fatbin 哪些地方像 `.so`？运行时加载代码包会调用 NVRTC 吗？ | [设备代码与 Linux 共享库](knowledge.md#设备代码与-linux-共享库) 和 [NVRTC 编译源码的步骤](knowledge.md#动态加载和运行时编译) |
| 游戏显示“正在准备着色器”时，也在动态编译吗？ | [对照上一例的 GLSL 编译、链接和游戏管线缓存](knowledge.md#游戏为什么要准备着色器) |
| `vectorAddDrv` 与 `simpleDrvRuntime` 主要差在 `cuLaunchKernel` 吗？哪些操作从 Runtime 换成了 Driver？ | [两个示例的分配、拷贝和启动对照](knowledge.md#从混用两套-api-到只用-driver) |
| `else` 里的 `offset` 怎么累加？为什么原来的手动打包方式会出错？ | [按字节推算四个位置](knowledge.md#offset-在数什么) 和 [extra 配置表](knowledge.md#extra-如何描述打包好的参数) |
| 单卡程序需要 VMM 吗？让多张卡一起计算，或者让一张卡读另一张卡的显存，有哪些现成接口？ | [单卡扩容、多卡分工和 P2P](knowledge.md#什么时候需要自己管理映射) |
| 两张 8 GiB 卡怎样各出 6 GiB 显存并返回一个连续地址？需要自己实现整个分配函数吗？ | [复用示例分配函数的条件和限制](knowledge.md#两张卡怎样提供一个-12-gib-数组) |
| 动态编译是因为显卡型号多吗？普通 CUDA 项目也常用 NVRTC 吗？ | [跨架构兼容、提前编译与按需生成核函数](knowledge.md#什么时候值得运行时编译) |
| 运行时读取的 `.cu` 像 Shader 吗？工作组、组内编号和全局下标怎样对应？ | [对照 OpenGL 计算着色器](knowledge.md#和计算着色器对照) |
| 从应用往下追时，怎样知道该查构建、编译、驱动还是核函数？ | [用最后成功的调用缩小范围](knowledge.md#从报错定位到源码) |
| `matrixMulDrv` 和 `vectorAddDrv` 的启动方式相似，为什么乘法要让一个块的线程共享两张表？ | [从主机到设备入口](knowledge.md#从主机找到矩阵乘法入口)和[同一行、同一列的复用](knowledge.md#自己搬入的数和乘法所读的数) |
| 做点积时，As、Bs 分别固定哪个下标？为什么改算同一行的下一列能复用 As？ | [以 C 的一个元素走完四轮](knowledge.md#四轮怎样算出同一个元素)和[交互图](../cpp/0_Introduction/matrixMulDrv/matrixMulDrv.html) |
| 实际开发有现成的 CUDA 矩阵乘法吗？怎样把本例的行主序数据传给它？ | [cuBLAS 的 cublasSgemm 和三组跨度](knowledge.md#工程中怎样调用现成的矩阵乘法) |
| 本例是 C++ 自己编译 PTX 吗？运行时会去读 `extras` 中的文件吗？ | [动态加载、内嵌数组与驱动 JIT](knowledge.md#动态加载和即时编译各做什么) |
| PTX 如何变成 SASS？寄存器号如何分配，GPU 怎样执行这些指令？ | [R9 复用的实测记录](knowledge.md#从一条乘加读懂寄存器复用)和 [warp 调度与驻留限制](knowledge.md#一个块怎样在-sm-上执行) |
| PTX 和 SASS 有什么关系？怎样在纹理示例中找到 GPU 实际执行的采样指令？ | [PTX 与目标机器码](knowledge.md#从-ptx-到-sass)和[茶壶图的 TEX 与 STG](knowledge.md#跟踪一个茶壶像素) |
