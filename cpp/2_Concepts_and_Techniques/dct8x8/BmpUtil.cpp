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
**************************************************************************
* \file BmpUtil.cpp
* \brief Contains basic image operations implementation.
*
* This file contains implementation of basic bitmap loading, saving,
* conversions to different representations and memory management routines.
*/

#include "BmpUtil.h"

#include "Common.h"

#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
#pragma warning(disable : 4996) // disable deprecated warning
#endif

/**
**************************************************************************
*  The routine clamps the input value to integer byte range [0, 255]
*
* \param x          [IN] - Input value
*
* \return Pointer to the created plane
*/
// 逆变换后灰度可能超出 0～255。先限幅再存入 byte，避免直接转换发生回绕。
int clamp_0_255(int x) { return (x < 0) ? 0 : ((x > 255) ? 255 : x); }

/**
**************************************************************************
*  Float round to nearest value
*
* \param num            [IN] - Float value to round
*
* \return The closest to the input float integer value
*/
float round_f(float num)
{
    // 对幅值加 0.5 后截断，再恢复符号。恰好半整数时向远离零的一侧舍入，如 −2.5 得 −3。
    float NumAbs  = fabs(num);
    int   NumAbsI = (int)(NumAbs + 0.5f);
    float sign    = num > 0 ? 1.0f : -1.0f;
    return sign * NumAbsI;
}

/**
**************************************************************************
*  Memory allocator, returns aligned format frame with 8bpp pixels.
*
* \param width          [IN] - Width of image buffer to be allocated
* \param height         [IN] - Height of image buffer to be allocated
* \param pStepBytes     [OUT] - Step between two sequential rows
*
* \return Pointer to the created plane
*/
byte *MallocPlaneByte(int width, int height, int *pStepBytes)
{
    // 每行字节数向上取到 16 的整数倍。byte 每项一个字节，返回的跨度也等于每行元素数。
    // main 负责释放一张输入和五张重建图，行末填充区不参与变换和误差统计。
    byte *ptr;
    *pStepBytes = ((int)ceil(width / 16.0f)) * 16;
    // #ifdef __ALLOW_ALIGNED_MEMORY_MANAGEMENT
    //   ptr = (byte *)_aligned_malloc(*pStepBytes * height, 16);
    // #else
    ptr = (byte *)malloc(*pStepBytes * height);
    // #endif
    return ptr;
}

/**
**************************************************************************
*  Memory allocator, returns aligned format frame with 16bpp float pixels.
*
* \param width          [IN] - Width of image buffer to be allocated
* \param height         [IN] - Height of image buffer to be allocated
* \param pStepBytes     [OUT] - Step between two sequential rows
*
* \return Pointer to the created plane
*/
short *MallocPlaneShort(int width, int height, int *pStepBytes)
{
    short *ptr;
    // 分配时按字节算，返回前除以 sizeof(short)。宽度 512 时每行 1024 字节，下一行的 short 下标加 512。
    *pStepBytes = ((int)ceil((width * sizeof(short)) / 16.0f)) * 16;
    // #ifdef __ALLOW_ALIGNED_MEMORY_MANAGEMENT
    //   ptr = (float *)_aligned_malloc(*pStepBytes * height, 16);
    // #else
    ptr = (short *)malloc(*pStepBytes * height);
    // #endif
    *pStepBytes = *pStepBytes / sizeof(short);
    return ptr;
}

/**
**************************************************************************
*  Memory allocator, returns aligned format frame with 32bpp float pixels.
*
* \param width          [IN] - Width of image buffer to be allocated
* \param height         [IN] - Height of image buffer to be allocated
* \param pStepBytes     [OUT] - Step between two sequential rows
*
* \return Pointer to the created plane
*/
float *MallocPlaneFloat(int width, int height, int *pStepBytes)
{
    float *ptr;
    // float 版同理。宽 512 的图每行占 2048 字节，StrideF 返回 512，给二维拷贝时再换回字节。
    *pStepBytes = ((int)ceil((width * sizeof(float)) / 16.0f)) * 16;
    // #ifdef __ALLOW_ALIGNED_MEMORY_MANAGEMENT
    //   ptr = (float *)_aligned_malloc(*pStepBytes * height, 16);
    // #else
    ptr = (float *)malloc(*pStepBytes * height);
    // #endif
    *pStepBytes = *pStepBytes / sizeof(float);
    return ptr;
}

/**
**************************************************************************
*  Copies byte plane to float plane
*
* \param ImgSrc             [IN] - Source byte plane
* \param StrideB            [IN] - Source plane stride
* \param ImgDst             [OUT] - Destination float plane
* \param StrideF            [IN] - Destination plane stride
* \param Size               [IN] - Size of area to copy
*
* \return None
*/
// i 是行号，j 是列号。源与目标按各自的跨度寻址，只遍历有效宽度。这里仍保留 0～255 的数值。
void CopyByte2Float(byte *ImgSrc, int StrideB, float *ImgDst, int StrideF, ROI Size)
{
    for (int i = 0; i < Size.height; i++) {
        for (int j = 0; j < Size.width; j++) {
            ImgDst[i * StrideF + j] = (float)ImgSrc[i * StrideB + j];
        }
    }
}

/**
**************************************************************************
*  Copies float plane to byte plane (with clamp)
*
* \param ImgSrc             [IN] - Source float plane
* \param StrideF            [IN] - Source plane stride
* \param ImgDst             [OUT] - Destination byte plane
* \param StrideB            [IN] - Destination plane stride
* \param Size               [IN] - Size of area to copy
*
* \return None
*/
void CopyFloat2Byte(float *ImgSrc, int StrideF, byte *ImgDst, int StrideB, ROI Size)
{
    // 进入这里之前 Wrapper 已加回 128。图块 (72,208) 的第 0 行约为 257.72，取整后限幅到 255。
    // 第 7 行约为 246.28，保存为 246。即便中间的浮点值略有差异，写出的灰度也可能相同。
    for (int i = 0; i < Size.height; i++) {
        for (int j = 0; j < Size.width; j++) {
            ImgDst[i * StrideB + j] = (byte)clamp_0_255((int)(round_f(ImgSrc[i * StrideF + j])));
        }
    }
}

/**
**************************************************************************
*  Memory deallocator, deletes aligned format frame.
*
* \param ptr            [IN] - Pointer to the plane
*
* \return None
*/
void FreePlane(void *ptr)
{
    // #ifdef __ALLOW_ALIGNED_MEMORY_MANAGEMENT
    //   if (ptr)
    //   {
    //       _aligned_free(ptr);
    //   }
    // #else
    // 对应 MallocPlaneByte、MallocPlaneFloat 和 MallocPlaneShort 的主机分配。显存走 cudaFree。
    if (ptr) {
        free(ptr);
    }

    // #endif
}

/**
**************************************************************************
*  Performs addition of given value to each pixel in the plane
*
* \param Value              [IN] - Value to add
* \param ImgSrcDst          [IN/OUT] - Source float plane
* \param StrideF            [IN] - Source plane stride
* \param Size               [IN] - Size of area to copy
*
* \return None
*/
void AddFloatPlane(float Value, float *ImgSrcDst, int StrideF, ROI Size)
{
    // 只平移有效像素。正变换前加 −128，逆变换后加 128。
    for (int i = 0; i < Size.height; i++) {
        for (int j = 0; j < Size.width; j++) {
            ImgSrcDst[i * StrideF + j] += Value;
        }
    }
}

/**
**************************************************************************
*  Performs multiplication of given value with each pixel in the plane
*
* \param Value              [IN] - Value for multiplication
* \param ImgSrcDst          [IN/OUT] - Source float plane
* \param StrideF            [IN] - Source plane stride
* \param Size               [IN] - Size of area to copy
*
* \return None
*/
void MulFloatPlane(float Value, float *ImgSrcDst, int StrideF, ROI Size)
{
    for (int i = 0; i < Size.height; i++) {
        for (int j = 0; j < Size.width; j++) {
            ImgSrcDst[i * StrideF + j] *= Value;
        }
    }
}

/**
**************************************************************************
*  This function performs acquisition of image dimensions
*
* \param FileName       [IN] - Image name to load
* \param Width          [OUT] - Image width from file header
* \param Height         [OUT] - Image height from file header
*
* \return Status code
*/
// 返回 0 表示通过，1～4 分别对应打开失败、签名错误、位深不符和压缩类型不符。
// 调用者从 Width、Height 取回尺寸。像素在另一次打开文件的 LoadBmpAsGray 中才被读取。
int PreLoadBmp(char *FileName, int *Width, int *Height)
{
    BMPFileHeader FileHeader;
    BMPInfoHeader InfoHeader;
    FILE         *fh;

    if (!(fh = fopen(FileName, "rb"))) {
        return 1; // invalid filename
    }

    fread(&FileHeader, sizeof(BMPFileHeader), 1, fh);

    if (FileHeader._bm_signature != 0x4D42) {
        return 2; // invalid file format
    }

    fread(&InfoHeader, sizeof(BMPInfoHeader), 1, fh);

    if (InfoHeader._bm_color_depth != 24) {
        return 3; // invalid color depth
    }

    if (InfoHeader._bm_compressed) {
        return 4; // invalid compression property
    }

    *Width  = InfoHeader._bm_image_width;
    *Height = InfoHeader._bm_image_height;

    fclose(fh);
    return 0;
}

/**
**************************************************************************
*  This function performs loading of bitmap luma
*
* \param FileName       [IN] - Image name to load
* \param Stride         [IN] - Image stride
* \param ImSize         [IN] - Image size
* \param Img            [OUT] - Prepared buffer
*
* \return None
*/
void LoadBmpAsGray(char *FileName, int Stride, ROI ImSize, byte *Img)
{
    BMPFileHeader FileHeader;
    BMPInfoHeader InfoHeader;
    FILE         *fh;
    fh = fopen(FileName, "rb");

    // 复核输入时要区分文件像素起点和已读结构体的长度。本分支读了 14+40=54 字节后就取 B、G、R。
    // 随附 teapot512.bmp 的信息头有 124 字节，FileHeader._bm_bitmap_data 标明像素从偏移 138 开始。
    // 本例每个像素 3 字节，因此原版早读 84 字节，相当于 28 个像素，行首也可能读到前一段数据。
    // 把文件位置设到头部给出的偏移后，独立实验的 262144 个灰度全部与单独解码相符。见上游 PR #377。
    fread(&FileHeader, sizeof(BMPFileHeader), 1, fh);
    fread(&InfoHeader, sizeof(BMPInfoHeader), 1, fh);

    // 这张 BMP 按自底向上的顺序存行，倒着填写行下标，内存中第 0 行对应图片顶部。
    // 课堂数值使用此函数读出的 Img，和图片查看器里按文件头定位到的像素有偏差。
    for (int i = ImSize.height - 1; i >= 0; i--) {
        for (int j = 0; j < ImSize.width; j++) {
            int r = 0, g = 0, b = 0;
            fread(&b, 1, 1, fh);
            fread(&g, 1, 1, fh);
            fread(&r, 1, 1, fh);
            // B、G、R 以整数权重求灰度，524288 等于 2 的 19 次方，右移 20 位前先加半个单位做舍入。
            int val             = (313524 * r + 615514 * g + 119537 * b + 524288) >> 20;
            Img[i * Stride + j] = (byte)clamp_0_255(val);
        }
    }

    fclose(fh);
    return;
}

/**
**************************************************************************
*  This function performs dumping of bitmap luma on HDD
*
* \param FileName       [OUT] - Image name to dump to
* \param Img            [IN] - Image luma to dump
* \param Stride         [IN] - Image stride
* \param ImSize         [IN] - Image size
*
* \return None
*/
void DumpBmpAsGray(char *FileName, byte *Img, int Stride, ROI ImSize)
{
    FILE *fp = NULL;
    fp       = fopen(FileName, "wb");

    if (fp == NULL) {
        return;
    }

    BMPFileHeader FileHeader;
    BMPInfoHeader InfoHeader;

    // init headers
    // 这里生成的文件确实使用 14+40 字节的头部，因此像素偏移写 0x36，即十进制 54。
    FileHeader._bm_signature            = 0x4D42;
    FileHeader._bm_file_size            = 54 + 3 * ImSize.width * ImSize.height;
    FileHeader._bm_reserved             = 0;
    FileHeader._bm_bitmap_data          = 0x36;
    InfoHeader._bm_bitmap_size          = 0;
    InfoHeader._bm_color_depth          = 24;
    InfoHeader._bm_compressed           = 0;
    InfoHeader._bm_hor_resolution       = 0;
    InfoHeader._bm_image_height         = ImSize.height;
    InfoHeader._bm_image_width          = ImSize.width;
    InfoHeader._bm_info_header_size     = 40;
    InfoHeader._bm_num_colors_used      = 0;
    InfoHeader._bm_num_important_colors = 0;
    InfoHeader._bm_num_of_planes        = 1;
    InfoHeader._bm_ver_resolution       = 0;

    fwrite(&FileHeader, sizeof(BMPFileHeader), 1, fp);
    fwrite(&InfoHeader, sizeof(BMPInfoHeader), 1, fp);

    // 从最后一行开始写，B、G、R 三个通道使用同一个灰度。示例宽度为 8 的倍数，每行无需额外补齐。
    for (int i = ImSize.height - 1; i >= 0; i--) {
        for (int j = 0; j < ImSize.width; j++) {
            fwrite(&(Img[i * Stride + j]), 1, 1, fp);
            fwrite(&(Img[i * Stride + j]), 1, 1, fp);
            fwrite(&(Img[i * Stride + j]), 1, 1, fp);
        }
    }

    fclose(fp);
}

/**
**************************************************************************
*  This function performs dumping of 8x8 block from float plane
*
* \param PlaneF         [IN] - Image plane
* \param StrideF        [IN] - Image stride
* \param Fname          [OUT] - File name to dump to
*
* \return None
*/
// 调试 8×8 小块时可把 PlaneF 指向整图中的左上角，同时传整图的 StrideF，方便逐项核对系数。
void DumpBlockF(float *PlaneF, int StrideF, char *Fname)
{
    FILE *fp = fopen(Fname, "wb");

    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 8; j++) {
            fprintf(fp, "%.*f  ", 14, PlaneF[i * StrideF + j]);
        }

        fprintf(fp, "\n");
    }

    fclose(fp);
}

/**
**************************************************************************
*  This function performs dumping of 8x8 block from byte plane
*
* \param Plane          [IN] - Image plane
* \param Stride         [IN] - Image stride
* \param Fname          [OUT] - File name to dump to
*
* \return None
*/
// 和 DumpBlockF 一样固定导出 8 行 8 列，这个版本用于核对 8 位输入或重建灰度。
void DumpBlock(byte *Plane, int Stride, char *Fname)
{
    FILE *fp = fopen(Fname, "wb");

    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 8; j++) {
            fprintf(fp, "%.3d  ", Plane[i * Stride + j]);
        }

        fprintf(fp, "\n");
    }

    fclose(fp);
}

/**
**************************************************************************
*  This function performs evaluation of Mean Square Error between two images
*
* \param Img1           [IN] - Image 1
* \param Img2           [IN] - Image 2
* \param Stride         [IN] - Image stride
* \param Size           [IN] - Image size
*
* \return Mean Square Error between images
*/
float CalculateMSE(byte *Img1, byte *Img2, int Stride, ROI Size)
{
    // 注意此处保留了上游原版的 32 位累加器。一个差值的平方最大为 255²，整图相加可能越界。
    // 两张 512×512 纯色图分别为 0 和 128，平方误差和为 2³²，uint32 回绕后为 0。
    // 这会让下方 PSNR 误报无穷大。改用 64 位累加后得到正确的约 5.99 dB，单独修复见上游 PR #493。
    uint32 Acc = 0;

    for (int i = 0; i < Size.height; i++) {
        for (int j = 0; j < Size.width; j++) {
            // 两张图都是 8 位灰度。逐像素先求差再平方，正负差不会相互抵消。
            int TmpDiff = Img1[i * Stride + j] - Img2[i * Stride + j];
            TmpDiff *= TmpDiff;
            Acc += TmpDiff;
        }
    }

    // 除以有效像素数，跳过行末填充。Gold 2 对 CUDA short 的平方误差和 1367016，MSE 约 5.214752。
    return ((float)Acc) / (Size.height * Size.width);
}

/**
**************************************************************************
*  This function performs evaluation of Peak Signal to Noise Ratio between
*  two images
*
* \param Img1           [IN] - Image 1
* \param Img2           [IN] - Image 2
* \param Stride         [IN] - Image stride
* \param Size           [IN] - Image size
*
* \return Peak Signal to Noise Ratio between images
*/
float CalculatePSNR(byte *Img1, byte *Img2, int Stride, ROI Size)
{
    // 255 是 8 位灰度的峰值。MSE 越小分数越高，MSE 为 0 时本机得到正无穷大。
    // 40 dB 对应均方根误差 2.55。这里的全图统计不能保证单个像素的最大误差也小于 2.55。
    float MSE = CalculateMSE(Img1, Img2, Stride, Size);
    return 10 * log10(255 * 255 / MSE);
}
