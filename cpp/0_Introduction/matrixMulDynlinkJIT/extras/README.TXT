The auto-generated pair of files named matrixMul_ptxdump.c and
matrixMul_ptxdump.h can be acquired by treating matrixMul_kernel.ptx
as binary file and representing its contents as an array of chars.

An example of the script written in Python language that performs 
such translation can be found in "extras" directory of the sample. 

The matrixMul_kernel.ptx contains the same PTX code as the file in
"data" directory of matrixMulDrv sample after compilation by nvcc.

The command line for generation using Python script is as follows:
> python ptx2c.py matrixMul_kernel.ptx matrixMul

从 PTX 追到 T400 的一条乘加
===========================

先打开 matrixMul_kernel_64.ptx 第 333 行，再打开 ../sm75/matrixMul_bs32_32bit.sass。
第一次可以直接跳到下面的第 4 步。配套的 ../matrixMulDynlinkJIT.html 可以逐项切换数值。
以下行号均对应本目录的 64 位 PTX。矩阵下标 [行][列]、线程坐标 (x, y) 从 0 开始。

1. 主程序到底给了驱动什么

   主程序把一个以 0 结尾的数组传给 cuModuleLoadDataEx。数组是构建时编进可执行文件的。
   这里的两份 PTX 供阅读和打包练习使用。只改它们不会改变已经内嵌的指令。
   可读版本声明 .target sm_20，原数组声明 sm_10，还带有旧的 .file 信息。
   对照时先找到相同的 .entry，再对比指令。本文讲的入口在两份 64 位文本里指令相同。
   .version 1.4 是 PTX 指令集版本。本次 JIT 针对 T400，反汇编可见 sm_75。

   第 330～331 行   .shared .b8 按字节给每块留两张表。32 × 32 个 float 各占 4096 字节。
   第 333～338 行   bs32 对应块边长 32，_32bit 对应两个 .s32 行宽。前三个 .u64 是 C、A、B 的地址。
   第 340～343 行   %r、%rd、%f、%p 分别是这段 PTX 声明的 32 位整数、64 位整数、浮点数和谓词。
                   %f<100> 允许使用 %f0 至 %f99。JIT 可以让使用区间不重叠的值复用一个寄存器号。
                   .loc 是旧编译器留下的源码位置，不能当成当前 .ptx 文件的行号。

2. 跟踪一个线程，先区分自己搬的数和真正参与点积的数

   第 347～359 行   %ctaid 对应 blockIdx，%tid 对应 threadIdx。取块 (1,1) 的线程 (3,7)。
                   它负责 C[1×32+7][1×32+3] = C[39][35]。wA = wB = 128，单位是元素。
                   %r6 是 aBegin = 4096，%r8 是 aEnd = 4223，%p1 为假，跳过空点积的分支。
   第 360～389 行   %rd14 和 %rd15 用于写 As[7][3] 和 Bs[7][3]。相对各自表头都是 908 字节。
                   %rd8 是读 As 的行首 &As[7][0]，%rd6 是读 Bs 的列首 &Bs[0][3]。
                   一个 float 占 4 字节。共享内存中的行宽为 32，整张输入矩阵的行宽为 128。
   第 390～401 行   %rd23 起初指向 A[39][3] = A[4995]，%rd19 指向 B[7][35] = B[931]。
                   %f1 在循环外清零。四轮属于同一个点积，轮与轮之间保留上一轮的部分和。

3. 第 402～411 行，协作装入当前一对小块

   ld.global.f32 从全局内存读一个 float 到寄存器。st.shared.f32 把该值写进本块的共享内存。
   第二轮 t = 1，线程 (3,7) 自己搬 A[39][35] 和 B[39][35]，各写到对应表的 [7][3]。
   其他 1023 个线程填充各自的格子。bar.sync 0 等本块所有参与线程到达，随后可以读其他线程写的值。
   这里 0 是屏障编号。矩阵其他块各自同步。

4. 第 413～508 行，32 项点积已经展开。重点看第 428～430 行

   ld.shared.f32 %f19, [%rd8+20]       // 从 As[7][0] 向右走 5 列，5 × 4 = 20 字节。
   ld.shared.f32 %f20, [%rd6+640]      // 从 Bs[0][3] 向下走 5 行，5 × 32 × 4 = 640 字节。
   mad.f32 %f21, %f19, %f20, %f18     // 目的在前，%f21 = %f19 × %f20 + %f18。

   此时 k = 5。第二轮的全局点积下标 p = 32 × 1 + 5 = 37。前面已经累加 p = 0～36。
   线程 (5,7) 写的 As[7][5] 是 A[39][37] = A[5029]。线程 (3,5) 写的 Bs[5][3] 是 B[37][35] = B[4771]。
   这才是线程 (3,7) 此刻要用的数。ty = 7 的 32 个线程都读 As[7][5]，它们各算一列。

   在本次生成的 SASS 中，按核函数内字节偏移查找下面的指令。一次向量装载可以满足多次 PTX 读取。

   0x0350   LDS.U R12, [R17+0x280]        // 0x280 = 640，R12 得到 Bs[5][3]。
   0x0370   LDS.U.128 R8, [R16+0x10]     // 一次取 As[7][4～7]，R8～R11 中的 R9 得到 As[7][5]。
   0x03c0   FFMA.FTZ R8, R8, R26, R15    // 完成 k = 4，R8 变为部分和。
   0x03e0   FFMA.FTZ R9, R12, R9, R8     // 先读旧 R9，算 R12 × R9 + R8，再把结果写回 R9。
   0x0400   FFMA.FTZ R10, R21, R10, R9   // 下一项把刚刚得到的 R9 当作加数。

   三个输入约为 0.726605535、0.843488455、7.001205921，融合乘加后 R9 约为 7.614089489。
   这里 %f19 和 %f21 对应同一条指令前后的 R9。追踪它们时要同时看指令位置和寄存器号。
   在 ../sm75/liveness.sass 找到这行，R9 列的 x 表示读后重写。实际值在 ../sm75/registers.txt。
   同一 warp 的 32 个线程各有自己的 R9。此刻它们读取同一个 A 元素，却会乘不同列的 B 元素。
   R9 是机器指令使用的线程寄存器编号，不能由此算出寄存器文件的物理位置或 SoC 的 MMIO 地址。

5. 第 508～537 行，换块和写回

   最后一项把部分和交回 %f1。第二次 bar.sync 0 保证本块读完当前数据才允许下轮覆盖两张表。
   A 向右移动 32 个 float，即 128 字节。B 向下移动 32 行，即 32 × 128 × 4 = 16384 字节。
   读 A 的下标依次为 4995、5027、5059、5091。再加 32 得到 5123，超过本线程的上界 5122，结束循环。
   SASS 把下标更新提前到了 0x0240。因此在第二轮的 0x03e0 观察到 R0 = 5059，已指向下一轮。
   第 533 行 st.global.f32 对应 0x07e0 的 STG.E.SYS [R2], R11。最终写 C[5027]，约为 26.44959259。
   回到 ../matrixMul_gold.cpp，CPU 内层循环的 k 对应这里的全局 p。CPU 以 double 累加，最后转回 float。

6. 寄存器由谁分配，指令何时能执行

   JIT 编译器选择目标指令、安排先后顺序、分配寄存器号。读完一个数后，若后面再也不用它，
   新值就可以占用原来的编号。以 R9 为例，0x0040 读入 ty，0x0210 读入待搬的 B 元素，
   0x0370 又改作 As[7][5]，0x03e0 再变成部分和。看 R9 时一定要带上线程和当前的指令位置。

   启动时，硬件要为驻留块保留寄存器、共享内存和线程等资源。本次每线程使用 30 个通用寄存器，
   直接相乘是 30 × 1024 = 30720 个 32 位寄存器。硬件分配有粒度要求，不能把乘积当作实际预留数。
   T400 的一个 SM 最多驻留 32 个 warp。这里一个块就有 1024 ÷ 32 = 32 个 warp，已经达到上限。

   线程 (3,7) 在块中的线性编号为 7 × 32 + 3 = 227。除以 32，商 7 是块内 warp 编号，余数 3 是 lane。
   Turing 的一个 SM 有 4 个 warp 调度器，各从分给它的 warp 中选取就绪指令发射。例如 0x03e0
   要用 0x03c0 生成的 R8。若数据还没就绪，调度器可以发射其他就绪 warp 的指令来利用这段时间。
   仅凭这份反汇编无法还原本次每一个周期的调度顺序。0x03c0 和 0x03e0 相差 32 字节，不代表相差 32 周期。

附录一  在另一台电脑上对照寄存器

   只用仓库中的文本就能复习。从仓库根目录切到用例目录，分别看 PTX、反汇编和两份单步记录中的相同位置。

   cd cpp/0_Introduction/matrixMulDynlinkJIT
   nl -ba extras/matrixMul_kernel_64.ptx | sed -n '428,430p'
   grep -F '/*03e0*/' sm75/*.sass | grep -F 'FFMA.FTZ'
   grep -E '^[[:space:]]*(3[[:space:]]+C|37[[:space:]]+5[[:space:]])' sm75/registers.txt

   最后一条命令显示两种视角下的同一次乘加。固定 p = 37 取 lane 3，或者固定 lane 3 取 p = 37，
   都会看到结果 7.614089489。要看第一条 FFMA 的来源，可以改查 0x0340。

   以下命令仅用于手里已有本次 JIT 模块副本的情况。上面的文本已收录，二进制留在采集机器上。
   样例平时只加载模块。此次额外使用 CUPTI，在模块加载回调里保存了驱动提供的 CUBIN。
   这一步没有改变原例。单独运行样例不会生成 matrixMul-jit.cubin。

   在包含该文件的目录中执行以下命令。先查 ELF 符号表，下面的 8 只适用于这份 CUBIN 的目标函数。

   readelf -Ws matrixMul-jit.cubin | grep 'FUNC.* matrixMul_bs32_32bit$'
   cuobjdump -sass -fun matrixMul_bs32_32bit matrixMul-jit.cubin
   nvdisasm -c -plr -fun 8 matrixMul-jit.cubin

   第一条命令中 FUNC 对应的符号序号为 8，函数的代码段共 2176 字节。cuobjdump 给出指令和编码，
   nvdisasm 的 -plr 显示寄存器活跃范围。换架构、驱动或寄存器上限，都可能改变指令偏移和寄存器号。

附录二  在临时目录观察 ptx2c.py 的输出

   从仓库根目录执行以下命令。脚本在当前目录创建两个文件，第二个参数同时用作 C 标识符的一部分。

   src="$PWD/cpp/0_Introduction/matrixMulDynlinkJIT/extras"
   work=$(mktemp -d)
   (cd "$work" && python3 "$src/ptx2c.py" "$src/matrixMul_kernel_64.ptx" matrixMul_kernel_64)
   grep 'unsigned char' "$work"/matrixMul_kernel_64_ptxdump.[ch]
   tail -n 3 "$work"/matrixMul_kernel_64_ptxdump.c

   查看 .h 的 extern 声明和 .c 的数组定义是否等长，最后一项应为 0x00。
   输入文件包含行尾注释，生成的长度会变化。仓库自带的 64 位数组含终止符共 26489 字节。
   原脚本逐字符调用 ord，每个值要能装进一个字节。因此两个 .ptx 内只添加 ASCII 注解，中文说明放在这里。
