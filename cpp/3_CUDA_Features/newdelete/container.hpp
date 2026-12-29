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

////////////////////////////////////////////////////////////////////////////////
//
// Container parent class.
//
////////////////////////////////////////////////////////////////////////////////

// 配合 newdelete.cu 看。第一组用 Container<int>* 指向 Vector<int>，通过基类接口操作设备堆上的对象。
// 后两组直接使用 Vector<T>*，在每个 block 的共享内存中构造对象。模板参数 T 决定存放 int 还是结构体。
template <class T> class Container
{
public:
    // __device__ 让这些成员函数在 GPU 端执行。这里的多态对象也在 GPU 端构造。
    // 不要在 CPU 构造带虚函数的对象后，把对象字节拷进显存再从 GPU 调虚函数。两边的执行环境不同。
    __device__ Container() { ; }

    // 第一组通过基类指针 delete 对象。基类析构函数是虚函数，因此会先执行 Vector<int> 的析构函数，
    // 释放它在设备堆上另行分配的数组，再析构基类并释放对象本身。保存指针的显存槽由主机另行释放。
    __device__ virtual ~Container() { ; }

    // 末尾的 = 0 表示纯虚函数。push 按值接收元素，pop 通过引用 e 带回元素，用返回值表示是否成功。
    // 弹栈失败时 e 没有得到新值，调用者要走失败分支。示例往 d_result 写 -1 标记这次没有取到数据。
    __device__ virtual void push(T e) = 0;

    __device__ virtual bool pop(T &e) = 0;
};

////////////////////////////////////////////////////////////////////////////////
//
// Vector class derived from Container class using linear memory as data storage
// NOTE: This education purpose implementation has restricted functionality.
//       For example, concurrent push and pop operations will not work
//       correctly.
//
////////////////////////////////////////////////////////////////////////////////

// 这里的 Vector 用连续内存实现后进先出的栈，只演示先集中 push、再集中 pop 的用法。
// 它没有通用容器的容量保护和并发保证。多个线程抢到栈下标的顺序也不等于它们的线程号顺序。
template <class T> class Vector : public Container<T>
{
public:
    // Constructor, data is allocated on the heap
    // NOTE: This must be called from only one thread
    // 【设备堆路径】vectorCreate<<<1, 1>>> 中唯一的线程通过 new Vector<int>(16384) 构造对象。
    // m_top 是最后一个有效元素的下标。下标从 0 开始，因此 -1 表示空栈，0 表示栈里有一项。
    __device__ Vector(int max_size)
        : m_top(-1)
    {
        // 第二次设备端分配只为元素准备空间。T = int 时 16384 × 4 = 65536 字节，不含 Vector 对象本身。
        // 该数组的地址存在对象的 m_data 中。返回主机后对象和数组仍在，后续核函数可通过同一个指针继续访问。
        m_data = new T[max_size];
    }

    // Constructor, data uses preallocated buffer via placement new
    // 【共享内存路径】外层 new (s_buffer) 放置 Vector 对象。这里收到的 preallocated_buffer 指向 s_data。
    // s_buffer 和 s_data 已由 __shared__ 声明预留，在同一个 block 的线程间共享。
    __device__ Vector(int max_size, T *preallocated_buffer)
        : m_top(-1)
    {
        // 在调用者给出的地址上构造 max_size 个 T，m_data 记录首元素地址。此处无需再从设备堆申请数组。
        // int 和本例结构体的首次有效数据都由 push 写入，不能指望仅构造这片存储就自动把所有字段清零。
        m_data = new (preallocated_buffer) T[max_size];
    }

    // Destructor, data is freed
    // NOTE: This must be called from only one thread
    // 注意本例的所有权假设。只有第一组通过 delete 调用这个析构函数，此时 m_data 来自设备端 new[]。
    // 后两组的 m_data 指向共享数组。若直接对放置构造的对象调用此析构函数，也会错误地执行 delete[]。
    // 扩展到需要清理的复杂对象时，要先区分自有存储和借入存储，再单独设计析构与释放流程。
    __device__ ~Vector()
    {
        if (m_data)
            delete[] m_data;
    }

    // 【压栈】atomicAdd 返回修改前的值。假设前三次取得下标的顺序是 push(100)、push(200)、push(300)，
    // 旧 m_top 依次为 -1、0、1。加 1 后得到写入下标 0、1、2，最终 m_top = 2，栈顶是 300。
    __device__ virtual void push(T e)
    {
        if (m_data) {
            // Atomically increment the top idx
            // 多个线程同时加 1，每次原子更新会取得不同的旧值。它只为本线程分配位置，数据在下一条语句才写。
            // 例如旧值为 2，线程先把栈顶推进到 3。此刻若有人弹栈，可能在 m_data[3] 写好前就去读它。
            int idx         = atomicAdd(&(this->m_top), 1);
            // 调用者保证压入数量不超过容量。这里没有检查 idx + 1 的上界，m_size 也没有参与检查。
            m_data[idx + 1] = e;
        }
    }

    // 【弹栈】先看三次串行成功的情况。旧 m_top 依次是 2、1、0，直接用旧值读出 300、200、100。
    // 并行时只知道取得旧下标的原子更新顺序，不能据此断言哪个线程最先把值写进 d_result。
    __device__ virtual bool pop(T &e)
    {
        // 外层判断不能预留元素。假设 m_top = 0，有两个线程都看到非负，实际只有一个线程能取得下标 0。
        // 这里还混用了对 m_top 的普通读和其他线程的原子更新。分开 push 与 pop 只能分隔两个阶段，
        // 不能把这种普通读取变成原子读。通用并发栈还需用一致的原子访问和可靠的边界控制。
        if (m_data && m_top >= 0) {
            // Atomically decrement the top idx
            // 用 -1 做原子加，返回减之前的栈顶。上例中第二个线程若也走到这里，会拿到 -1，不能读负下标。
            // 这条原子减本身已经发生，m_top 甚至可能降到 -2。当前示例弹完直接结束，不能依赖它回到 -1 后再压栈。
            int idx = atomicAdd(&(this->m_top), -1);
            if (idx >= 0) {
                // 通过引用把完整的 T 复制给调用者。complexVector 即使只把 v.a 写回显存，这里的接口也返回整个结构体。
                e = m_data[idx];
                return true;
            }
        }
        return false;
    }

private:
    // m_size 只在此声明，两个构造函数都没有初始化它，示例也不读取它。m_data 保存数组地址，m_top 记录栈顶。
    int m_size;
    T  *m_data;

    int m_top;
};
