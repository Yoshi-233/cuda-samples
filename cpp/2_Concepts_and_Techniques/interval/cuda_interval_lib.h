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

#ifndef CUDA_INTERVAL_LIB_H
#define CUDA_INTERVAL_LIB_H

#include "cuda_interval_rounded_arith.h"

// Interval template class and basic operations
// Interface inspired from the Boost Interval library (www.boost.org)

// 区间用两个端点表示。I(l,u) 构造 [l,u]，I(v) 构造点区间 [v,v]。
// 类和构造器同时供主机和设备使用。主机按值传给核函数，线程在设备端对区间执行下面的运算。
template <class T> class interval_gpu
{
public:
    __device__ __host__ interval_gpu();
    __device__ __host__ interval_gpu(T const &v);
    __device__ __host__ interval_gpu(T const &l, T const &u);

    __device__ __host__ T const &lower() const;
    __device__ __host__ T const &upper() const;

    static __device__ __host__ interval_gpu empty();

private:
    T low;
    T up;
};

// Constructors
// 默认构造没有给端点赋值。需要空区间时应显式调用 I::empty()，不能依赖默认构造的值。
template <class T> inline __device__ __host__ interval_gpu<T>::interval_gpu() {}

template <class T>
inline __device__ __host__ interval_gpu<T>::interval_gpu(T const &l, T const &u)
    : low(l)
    , up(u)
{
}

template <class T>
inline __device__ __host__ interval_gpu<T>::interval_gpu(T const &v)
    : low(v)
    , up(v)
{
}

template <class T> inline __device__ __host__ T const &interval_gpu<T>::lower() const { return low; }

template <class T> inline __device__ __host__ T const &interval_gpu<T>::upper() const { return up; }

// 示例用两个 NaN 标记空区间。后面的 empty(x) 利用了 NaN 与自身不相等这一性质。
// 注意这里检查端点之和，若输入为 [−∞,+∞]，相加也会得到 NaN，不能把这个测试照搬到所有区间库。
template <class T> inline __device__ __host__ interval_gpu<T> interval_gpu<T>::empty()
{
    rounded_arith<T> rnd;
    return interval_gpu<T>(rnd.nan(), rnd.nan());
}

template <class T> inline __device__ __host__ bool empty(interval_gpu<T> x)
{
    T hash = x.lower() + x.upper();
    return (hash != hash);
}

// 求解器用宽度判断停止和收缩。空区间在这里返回 0，is_minimal 另有非空检查，避免把空集写进结果。
template <class T> inline __device__ T width(interval_gpu<T> x)
{
    if (empty(x))
        return 0;

    rounded_arith<T> rnd;
    return rnd.sub_up(x.upper(), x.lower());
}

// Arithmetic operations

// Unary operators
template <class T> inline __device__ interval_gpu<T> const &operator+(interval_gpu<T> const &x) { return x; }

// 区间取负会反转两个端点的大小关系。例如 −[1,3] = [−3,−1]。
template <class T> inline __device__ interval_gpu<T> operator-(interval_gpu<T> const &x)
{
    return interval_gpu<T>(-x.upper(), -x.lower());
}

// Binary operators
// 两区间相加的最小值来自两个下界，最大值来自两个上界。分别向下、向上舍入，尽量包住精确结果。
template <class T> inline __device__ interval_gpu<T> operator+(interval_gpu<T> const &x, interval_gpu<T> const &y)
{
    rounded_arith<T> rnd;
    return interval_gpu<T>(rnd.add_down(x.lower(), y.lower()), rnd.add_up(x.upper(), y.upper()));
}

// 区间减法要交叉取端点。例如 [1,2]−[3,5] = [1−5,2−3] = [−4,−1]。
// 求根时常用 I(m)−[l,u] = [m−u,m−l]。第一段商在负半轴，减去它后就出现在中点右边。
template <class T> inline __device__ interval_gpu<T> operator-(interval_gpu<T> const &x, interval_gpu<T> const &y)
{
    rounded_arith<T> rnd;
    return interval_gpu<T>(rnd.sub_down(x.lower(), y.upper()), rnd.sub_up(x.upper(), y.lower()));
}

inline __device__ float min4(float a, float b, float c, float d) { return fminf(fminf(a, b), fminf(c, d)); }

inline __device__ float max4(float a, float b, float c, float d) { return fmaxf(fmaxf(a, b), fmaxf(c, d)); }

inline __device__ double min4(double a, double b, double c, double d) { return fmin(fmin(a, b), fmin(c, d)); }

inline __device__ double max4(double a, double b, double c, double d) { return fmax(fmax(a, b), fmax(c, d)); }

// 乘积最小值和最大值可能落在任意一对端点上，尤其是区间含负数时。
// 四种端点组合分别向下舍入取最小值、向上舍入取最大值。专门的 square(x) 还利用了两个因子相同的性质。
template <class T> inline __device__ interval_gpu<T> operator*(interval_gpu<T> const &x, interval_gpu<T> const &y)
{
    // Textbook implementation: 14 flops, but no branch.
    rounded_arith<T> rnd;
    return interval_gpu<T>(min4(rnd.mul_down(x.lower(), y.lower()),
                                rnd.mul_down(x.lower(), y.upper()),
                                rnd.mul_down(x.upper(), y.lower()),
                                rnd.mul_down(x.upper(), y.upper())),
                           max4(rnd.mul_up(x.lower(), y.lower()),
                                rnd.mul_up(x.lower(), y.upper()),
                                rnd.mul_up(x.upper(), y.lower()),
                                rnd.mul_up(x.upper(), y.upper())));
}

// Center of an interval
// Typically used for bisection
// 这里的 median 是区间两端的中点，用于取函数值和必要时二分。它返回一个标量。
template <class T> inline __device__ T median(interval_gpu<T> const &x)
{
    rounded_arith<T> rnd;
    return rnd.median(x.lower(), x.upper());
}

// Intersection between two intervals (can be empty)
// 交集只保留两段重叠的部分。取较大的下界和较小的上界，若两者相等还保留这个点。
// 例子中 [2.008034,+∞) 与 [0.01,4] 求交得到 [2.008034,4]，完全分离的区间则得到空集。
template <class T> inline __device__ interval_gpu<T> intersect(interval_gpu<T> const &x, interval_gpu<T> const &y)
{
    rounded_arith<T> rnd;
    T const         &l = rnd.max(x.lower(), y.lower());
    T const         &u = rnd.min(x.upper(), y.upper());

    if (l <= u)
        return interval_gpu<T>(l, u);
    else
        return interval_gpu<T>::empty();
}

// Division by an interval which does not contain 0.
// GPU-optimized implementation assuming division is expensive
// 分母区间不含 0。按分子、分母符号选择最值对应的端点，只需做两次定向除法。
// 例如 [1,2]/[3,5] 的下界取 1/5，上界取 2/3。若分母整体为负，还需考虑端点次序反转。
template <class T> inline __device__ interval_gpu<T> div_non_zero(interval_gpu<T> const &x, interval_gpu<T> const &y)
{
    rounded_arith<T>        rnd;
    typedef interval_gpu<T> I;
    T                       xl, yl, xu, yu;

    if (y.upper() < 0) {
        xl = x.upper();
        xu = x.lower();
    }
    else {
        xl = x.lower();
        xu = x.upper();
    }

    if (x.upper() < 0) {
        yl = y.lower();
        yu = y.upper();
    }
    else if (x.lower() < 0) {
        if (y.upper() < 0) {
            yl = y.upper();
            yu = y.upper();
        }
        else {
            yl = y.lower();
            yu = y.lower();
        }
    }
    else {
        yl = y.upper();
        yu = y.lower();
    }

    return I(rnd.div_down(xl, yl), rnd.div_up(xu, yu));
}

// 分母从 0 延伸到正数 yu。以正分子为例，从正侧逼近 0 时商无上界，所以保留到正无穷。
template <class T> inline __device__ interval_gpu<T> div_positive(interval_gpu<T> const &x, T const &yu)
{
    // assert(yu > 0);
    if (x.lower() == 0 && x.upper() == 0)
        return x;

    rounded_arith<T>        rnd;
    typedef interval_gpu<T> I;
    const T                &xl = x.lower();
    const T                &xu = x.upper();

    if (xu < 0)
        return I(rnd.neg_inf(), rnd.div_up(xu, yu));
    else if (xl < 0)
        return I(rnd.neg_inf(), rnd.pos_inf());
    else
        return I(rnd.div_down(xl, yu), rnd.pos_inf());
}

// 分母从负数 yl 延伸到 0。以正分子为例，从负侧逼近 0 时商无下界，所以从负无穷开始。
template <class T> inline __device__ interval_gpu<T> div_negative(interval_gpu<T> const &x, T const &yl)
{
    // assert(yu > 0);
    if (x.lower() == 0 && x.upper() == 0)
        return x;

    rounded_arith<T>        rnd;
    typedef interval_gpu<T> I;
    const T                &xl = x.lower();
    const T                &xu = x.upper();

    if (xu < 0)
        return I(rnd.div_down(xu, yl), rnd.pos_inf());
    else if (xl < 0)
        return I(rnd.neg_inf(), rnd.pos_inf());
    else
        return I(rnd.neg_inf(), rnd.div_up(xl, yl));
}

// 分母 y 的内部含 0。若分子 x 严格为正或负，商有两支，先返回负方向的一支并把 b 设为 true。
// 这里 x 是分子区间，不要和求解器里用作中点的标量 x 混淆。
template <class T>
inline __device__ interval_gpu<T> div_zero_part1(interval_gpu<T> const &x, interval_gpu<T> const &y, bool &b)
{
    if (x.lower() == 0 && x.upper() == 0) {
        b = false;
        return x;
    }

    rounded_arith<T>        rnd;
    typedef interval_gpu<T> I;
    const T                &xl = x.lower();
    const T                &xu = x.upper();
    const T                &yl = y.lower();
    const T                &yu = y.upper();

    if (xu < 0) {
        b = true;
        return I(rnd.neg_inf(), rnd.div_up(xu, yu));
    }
    else if (xl < 0) {
        b = false;
        return I(rnd.neg_inf(), rnd.pos_inf());
    }
    else {
        b = true;
        // 线程 32768 第一次迭代的分子约 0.007525，分母下界约 −2.48，商的负侧上界约为 −0.003034。
        return I(rnd.neg_inf(), rnd.div_up(xl, yl));
    }
}

// 只有调用方知道还有第二段时才进入这里。分子为负时搭配负分母，分子为正时搭配正分母。
template <class T> inline __device__ interval_gpu<T> div_zero_part2(interval_gpu<T> const &x, interval_gpu<T> const &y)
{
    rounded_arith<T>        rnd;
    typedef interval_gpu<T> I;
    const T                &xl = x.lower();
    const T                &xu = x.upper();
    const T                &yl = y.lower();
    const T                &yu = y.upper();

    if (xu < 0)
        return I(rnd.div_down(xu, yl), rnd.pos_inf());
    else
        // 同一轮分母上界为 5.5，正侧下界约 0.007525/5.5 = 0.001368。减去这段商后保留中点左侧。
        return I(rnd.div_down(xl, yu), rnd.pos_inf());
}

// 读区间除法建议先从这个分派函数看起。先看分母是否含 0，再区分 0 在左端、右端、内部还是两端重合。
// 只有内部跨零时才可能需要第二段。具体选取哪些端点由上面的辅助函数负责。
template <class T>
inline __device__ interval_gpu<T> division_part1(interval_gpu<T> const &x, interval_gpu<T> const &y, bool &b)
{
    b = false;

    if (y.lower() <= 0 && y.upper() >= 0)
        if (y.lower() != 0)
            if (y.upper() != 0)
                return div_zero_part1(x, y, b);
            else
                return div_negative(x, y.lower());
        else if (y.upper() != 0)
            return div_positive(x, y.upper());
        else
            return interval_gpu<T>::empty();
    else
        return div_non_zero(x, y);
}

// division_part1 的输出标志决定是否需要这一段。调用方还要分别更新并与原区间求交，可能有一段被排空。
template <class T>
inline __device__ interval_gpu<T> division_part2(interval_gpu<T> const &x, interval_gpu<T> const &y, bool b = true)
{
    if (!b)
        return interval_gpu<T>::empty();

    return div_zero_part2(x, y);
}

// 平方要处理同一变量的相关性。例如 [−2,3] 的平方一定在 [0,9] 内，直接做区间乘法却会给出 [−6,9]。
// 全正时沿端点顺序平方，全负时反过来，跨零时下界为 0。方程 f 中的 (x−1)² 就走这里。
template <class T> inline __device__ interval_gpu<T> square(interval_gpu<T> const &x)
{
    typedef interval_gpu<T> I;
    rounded_arith<T>        rnd;
    const T                &xl = x.lower();
    const T                &xu = x.upper();

    if (xl >= 0)
        return I(rnd.mul_down(xl, xl), rnd.mul_up(xu, xu));
    else if (xu <= 0)
        return I(rnd.mul_down(xu, xu), rnd.mul_up(xl, xl));
    else
        return I(static_cast<T>(0), rnd.max(rnd.mul_up(xl, xl), rnd.mul_up(xu, xu)));
}

#endif
