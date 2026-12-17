#!/usr/bin/env python
# -*- coding: utf-8 -*-
from string import *
import os, getopt, sys, platform

g_Header = '''/* Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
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

////////////////////////////////////////////////////////////////////////////////
// This file is auto-generated, do not edit
////////////////////////////////////////////////////////////////////////////////
'''


# 这是准备主机源码的工具，打包时只把文本转换为数字。真正的 PTX 即时编译发生在驱动加载模块时。
# 建议在空的临时目录试验，两个输出文件都用 'w' 打开。同名文件会被覆盖，别直接覆盖样例自带的数组。
def Usage():
    print("Usage: ptx2c.py in out")
    print("Description: performs embedding in.cubin or in.ptx file into out.c and out.h files as character array")
    sys.exit(0)


# 例如首字符为制表符，ord 得到 9，hex 得到 0x9，补齐后写成 0x09。'.' 和 'v' 分别是 0x2e 和 0x76。
# Python 3 下 ord 返回字符的码点。这里按一个字符对应一个 unsigned char 处理，适用于这两份 ASCII PTX。
# 把中文写进输入会产生超过 0xff 的数值。中文逐条解析放在同目录的 README.TXT 和上一层的交互图中。
def FormatCharHex(d):
    s = hex(ord(d))
    if len(s) == 3:
        s = "0x0" + s[2]
    return s


# 第一个参数是输入 PTX 路径。第二个参数同时用作文件名前缀、变量名的一部分，使用 matrixMul_kernel_64 这样的标识符。
args = sys.argv[1:]
if not(len(sys.argv[1:]) == 2):
    Usage()

# 生成的 .h 供主程序引用，.c 提供数组的实际存储。CMake 使用了仓库原有的两对文件。
out_h = args[1] + "_ptxdump.h"
out_c = args[1] + "_ptxdump.c"


# 这里按文本读取。源文件虽然叫 source_bytes，Python 3 下内容仍是 str，不能据此把任意二进制 CUBIN 当文本读。
h_in = open(args[0], 'r')
source_bytes = h_in.read()
source_bytes_len = len(source_bytes)

h_out_c = open(out_c, 'w')
h_out_c.writelines(g_Header)
h_out_c.writelines("#include \"" + out_h + "\"\n\n")
# 多留一个字节给末尾的 0。主机把数组首地址交给 cuModuleLoadDataEx 时，PTX 文本需要有结束标记。
h_out_c.writelines("unsigned char " + args[1] + "_ptxdump[" + str(source_bytes_len+1) + "] = {\n")

h_out_h = open(out_h, 'w')
macro_h = "__" + args[1] + "_ptxdump_h__"
h_out_h.writelines(g_Header)
h_out_h.writelines("#ifndef " + macro_h + "\n")
h_out_h.writelines("#define " + macro_h + "\n\n")
h_out_h.writelines('#if defined __cplusplus\nextern "C" {\n#endif\n\n')
# extern 声明与上面定义的数组同名同大小。extern "C" 让 C++ 调用方可引用 C 源文件中定义的符号。
h_out_h.writelines("extern unsigned char " + args[1] + "_ptxdump[" + str(source_bytes_len+1) + "];\n\n")
h_out_h.writelines("#if defined __cplusplus\n}\n#endif\n\n")
h_out_h.writelines("#endif //" + macro_h + "\n")

# 每行 16 个数只是生成的 C 文件的排版。它与一条 sm_75 机器指令占 16 字节没有对应关系。
newlinecnt = 0
for i in range(0, source_bytes_len):
    h_out_c.write(FormatCharHex(source_bytes[i]) + ", ")
    newlinecnt += 1
    if newlinecnt == 16:
        newlinecnt = 0
        h_out_c.write("\n")
# 这个 0x00 在 PTX 最后一个字符之后，数组长度已经预留了它。
h_out_c.write("0x00\n};\n")

h_in.close()
h_out_c.close()
h_out_h.close()

print("ptx2c: CUmodule " + args[0] + " packed successfully")
