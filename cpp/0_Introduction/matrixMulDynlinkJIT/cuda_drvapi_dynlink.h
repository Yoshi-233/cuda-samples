/*
 * Copyright 1993-2015 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */


#ifndef __cuda_drvapi_dynlink_h__
#define __cuda_drvapi_dynlink_h__

// 主程序和动态加载器通过这个入口共用一份声明。查 cuInit 时注意有两个签名。
// cuda_drvapi_dynlink_cuda.h 里的 tcuInit 只接收 Flags，指向它的 _cuInit 在 .c 文件里定义。
// 同一头文件末尾声明的双参数 cuInit 由本例实现，负责打开驱动库并填写函数指针。
#include "cuda_drvapi_dynlink_cuda.h"

#endif //__cuda_drvapi_dynlink_h__
