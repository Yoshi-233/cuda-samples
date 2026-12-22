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
#include <string.h>

#include "sortingNetworks_common.h"

////////////////////////////////////////////////////////////////////////////////
// Validate sorted keys array (check for integrity and proper order)
////////////////////////////////////////////////////////////////////////////////
extern "C" uint
validateSortedKeys(uint *resKey, uint *srcKey, uint batchSize, uint arrayLength, uint numValues, uint dir)
{
    uint *srcHist;
    uint *resHist;

    // 调用者传入的是拷回主机的结果和原始输入。每组不到两项时没有相邻对要比较，直接返回成功。
    if (arrayLength < 2) {
        printf("validateSortedKeys(): arrayLength too short, exiting...\n");
        return 1;
    }

    printf("...inspecting keys array: ");

    // 复习 histogram。一个桶对应一种可能的键，桶内保存该键在当前组里出现了几次。
    // 本例 numValues = 65536，两张表各占 256 KiB。只分配一次，每检查下一组时再清零。
    srcHist = (uint *)malloc(numValues * sizeof(uint));
    resHist = (uint *)malloc(numValues * sizeof(uint));

    int flag = 1;

    // 两个指针一起移动，每次只比较同一组的输入和输出。组长为 64 时，第二组从全局位置 64 开始。
    // 不要求上一组的最后一个键与下一组的第一个键满足降序关系。
    for (uint j = 0; j < batchSize; j++, srcKey += arrayLength, resKey += arrayLength) {
        // Build histograms for keys arrays
        memset(srcHist, 0, numValues * sizeof(uint));
        memset(resHist, 0, numValues * sizeof(uint));

        for (uint i = 0; i < arrayLength; i++) {
            // 用键当数组下标之前先检查范围，合法下标是 0～numValues - 1。
            if (srcKey[i] < numValues && resKey[i] < numValues) {
                srcHist[srcKey[i]]++;
                resHist[resKey[i]]++;
            }
            else {
                flag = 0;
                break;
            }
        }

        if (!flag) {
            printf("***Set %u source/result key arrays are not limited properly***\n", j);
            goto brk;
        }

        // Compare the histograms
        // 输入 [5,3,5,8] 降序后应为 [8,5,5,3]。若结果是 [8,5,3,3]，相邻顺序也正确，
        // 但 5 少了一次，3 多了一次。对比各个桶能把这种错误找出来。
        for (uint i = 0; i < numValues; i++)
            if (srcHist[i] != resHist[i]) {
                flag = 0;
                break;
            }

        if (!flag) {
            printf("***Set %u source/result keys histograms do not match***\n", j);
            goto brk;
        }

        // 每种键的数量相同，也可能排列错误。升序不允许后项更小，降序不允许后项更大，两者都容许相等。
        if (dir) {
            // Ascending order
            for (uint i = 0; i < arrayLength - 1; i++)
                if (resKey[i + 1] < resKey[i]) {
                    flag = 0;
                    break;
                }
        }
        else {
            // Descending order
            for (uint i = 0; i < arrayLength - 1; i++)
                if (resKey[i + 1] > resKey[i]) {
                    flag = 0;
                    break;
                }
        }

        if (!flag) {
            printf("***Set %u result key array is not ordered properly***\n", j);
            goto brk;
        }
    }

brk:
    // 正常结束和中途检查失败都走到这里，释放主机端的临时直方图。
    free(resHist);
    free(srcHist);

    if (flag)
        printf("OK\n");

    return flag;
}

extern "C" int validateValues(uint *resKey, uint *resVal, uint *srcKey, uint batchSize, uint arrayLength)
{
    // correctFlag 记录键与原位置是否匹配。stableFlag 记录相等键是否保持输入中的相对顺序。
    int correctFlag = 1, stableFlag = 1;

    printf("...inspecting keys and values array: ");

    // 这里仅移动结果指针。main 写入的 Val 是整批原下标，所以 srcKey 要始终指向整批的起点。
    // 例如第二组从 64 开始，resVal[0] = 71 时直接回查 srcKey[71]。若再加 64 就会读错位置。
    for (uint i = 0; i < batchSize; i++, resKey += arrayLength, resVal += arrayLength) {
        for (uint j = 0; j < arrayLength; j++) {
            // 8 项算例的第一项为 (8,5)，原数组的 srcKey[5] 确实等于 8。
            // 这句假设原下标有效。若要严格验证重排，还需先检查下标属于本组，并且每个下标只出现一次。
            // 例如两个相等键都带上了同一个原下标，单靠下式和键直方图都可能发现不了。
            if (resKey[j] != srcKey[resVal[j]])
                correctFlag = 0;

            // 原先 (5,0) 排在 (5,2) 前面。如果排序后两者相邻且顺序变成 (5,2)、(5,0)，
            // 键值对应仍然正确，但 2 > 0 说明相等键的原始次序被打乱了。
            if ((j < arrayLength - 1) && (resKey[j] == resKey[j + 1]) && (resVal[j] > resVal[j + 1]))
                stableFlag = 0;
        }
    }

    printf(correctFlag ? "OK\n" : "***corrupted!!!***\n");
    printf(stableFlag ? "...stability property: stable!\n" : "...stability property: NOT stable\n");

    // 返回值只取决于键值对应关系。本例可以同时输出 OK 和 NOT stable，并由 main 判定测试通过。
    return correctFlag;
}
