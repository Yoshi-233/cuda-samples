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

#include <stdio.h>
#include <stdlib.h>

#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
#pragma warning(disable : 4996) // disable deprecated warning
#endif

// 随例 BMP 的文件头与信息头紧密排列。这里按 1 字节对齐读取结构体，避免编译器插入填充。
// 这个简化读取器面向已知格式的示例图片，按 24 位、未压缩、正高度的 BMP 来走下面的循环。
#pragma pack(1)

typedef struct
{
    short type;
    int   size;
    short reserved1;
    short reserved2;
    int   offset;
} BMPHeader;

typedef struct
{
    int      size;
    int      width;
    int      height;
    short    planes;
    short    bitsPerPixel;
    unsigned compression;
    unsigned imageSize;
    int      xPelsPerMeter;
    int      yPelsPerMeter;
    int      clrUsed;
    int      clrImportant;
} BMPInfoHeader;

// Isolated definition
typedef struct
{
    unsigned char x, y, z, w;
} uchar4;

// 两个入口都传入 &h_Src、&imageW、&imageH。函数在 CPU 上分配像素数组并回填地址和尺寸。
// 调用方把数据复制给 CUDA，窗口路径还用它初始化 GL 对象，最后由调用方 free(h_Src)。
extern "C" void LoadBMPFile(uchar4 **dst, int *width, int *height, const char *name)
{
    BMPHeader     hdr;
    BMPInfoHeader infoHdr;
    int           x, y;

    FILE *fd;

    printf("Loading %s...\n", name);

    if (sizeof(uchar4) != 4) {
        printf("***Bad uchar4 size***\n");
        exit(EXIT_SUCCESS);
    }

    if (!(fd = fopen(name, "rb"))) {
        printf("***BMP load error: file access denied***\n");
        exit(EXIT_SUCCESS);
    }

    // 按文件顺序读两个头。小端读取文件开头的 B、M 两字节得到 0x4D42，hdr.offset 指向像素区。
    fread(&hdr, sizeof(hdr), 1, fd);

    if (hdr.type != 0x4D42) {
        printf("***BMP load error: bad file format***\n");
        exit(EXIT_SUCCESS);
    }

    fread(&infoHdr, sizeof(infoHdr), 1, fd);

    if (infoHdr.bitsPerPixel != 24) {
        printf("***BMP load error: invalid color depth***\n");
        exit(EXIT_SUCCESS);
    }

    if (infoHdr.compression) {
        printf("***BMP load error: compressed image***\n");
        exit(EXIT_SUCCESS);
    }

    *width  = infoHdr.width;
    *height = infoHdr.height;
    // 原图 320×408，文件中每像素 3 字节。内存里每像素按 uchar4 留 4 字节，共 522240 字节。
    // 下方只给 x、y、z 赋值，w 未初始化。滤波只计算 RGB，写结果时显式传入 alpha = 0。
    *dst    = (uchar4 *)malloc(*width * *height * 4);

    printf("BMP width: %u\n", infoHdr.width);
    printf("BMP height: %u\n", infoHdr.height);

    // 当前位置已越过两个头。相对当前位置只需再跳过尚未读到的部分，不能重复跳过整个 offset。
    fseek(fd, hdr.offset - sizeof(hdr) - sizeof(infoHdr), SEEK_CUR);

    // 文件里的行序直接成为内存行序。这张 BMP 高度为正，第一行对应显示图的最下方，
    // 所以内存里 y 增大，在 imageDenoising.html 的图上向上走。
    for (y = 0; y < infoHdr.height; y++) {
        for (x = 0; x < infoHdr.width; x++) {
            // BMP 依次存 B、G、R。填到 z、y、x 后，纹理的 x、y、z 分量依次就是 R、G、B。
            // 例如内存像素 (219,219) 在第 219×320+219 = 70299 项，读到 53、133、167。
            (*dst)[(y * infoHdr.width + x)].z = fgetc(fd);
            (*dst)[(y * infoHdr.width + x)].y = fgetc(fd);
            (*dst)[(y * infoHdr.width + x)].x = fgetc(fd);
        }

        // 每行 BMP 数据补齐到 4 字节边界。宽 320 时 3×320 = 960，补 0 字节。宽 321 则要跳过 1 字节。
        for (x = 0; x < (4 - (3 * infoHdr.width) % 4) % 4; x++)
            fgetc(fd);
    }

    if (ferror(fd)) {
        printf("***Unknown BMP load error.***\n");
        free(*dst);
        exit(EXIT_SUCCESS);
    }
    else
        printf("BMP file loaded successfully!\n");

    fclose(fd);
}
