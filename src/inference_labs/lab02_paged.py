"""学生实现：GPU KV Block Table 与分页 Attention。"""
import math
import torch
import torch.nn.functional as F

class PagedKV:
    def __init__(self, k_pages, v_pages):
        """两个物理池的形状均为 [P,Hkv,B,D]。"""
        self.k_pages = k_pages
        self.v_pages = v_pages
        self.block_size = k_pages.shape[-2]
        self.free = set(range(k_pages.shape[0]))
        self.tables = {}
        self.lengths = {}

    def append(self, request, k, v):
        """追加 [Hkv,T,D]。成功返回 True；容量不足返回 False，不改状态或张量。"""

        # 1、获取基本信息
        B = self.block_size #获取每个物理页的容量
        L = self.lengths.get(request,0) #请求目前已有的Token数量，如果是一个新请求返回0
        T = k.shape[1] #追加的Token数量

        # 2、计算当前已有的物理页数
        curtable = self.tables.get(request, []) #如果字典查询为空，这里提供的空列表是不会自动保存到tables中的
        old_pages = len(curtable)

        # 3、计算追加后总共需要的物理页数
        total_pages = math.ceil((L+T)/B)

        # 4、计算额外需要申请的物理页数
        need_pages = total_pages - old_pages

        # 5、判断空闲物理页是否够用
        if len(self.free) < need_pages:
            return False

        # 6、 分配新的物理页
        for i in range(need_pages):
            #从空闲集合中取出一个物理页
            page = self.free.pop()

            #将物理页编号加入当前请求的块表中
            curtable.append(page)

        # 7、将更新后的块表保存到字典中
        self.tables[request] = curtable

        # 8、跨页写入K/V数据
        written = 0
        while written < T:

            #获取当前逻辑位置
            pos = L+written

            #计算逻辑页号
            logical_page = pos//B

            #查询物理页号
            physical_page = curtable[logical_page]

            #计算页内偏移
            offset = pos%B

            #计算本轮能够写入的Token数量
            count = min(T-written,B-offset)

            #写入K数据
            self.k_pages[physical_page,:,offset:offset+count,:] = k[:,written:written+count,:]

            #写入V数据
            self.v_pages[physical_page,:,offset:offset+count,:] = v[:,written:written+count,:]

            #更新written
            written += count

        # 9、更新请求的有效长度
        self.lengths[request] = L+T

        # 10、返回成功
        return True

    def close(self, request):
        """回收请求持有的块。未知请求抛出 KeyError。"""
        #将请求持有的所有物理页还给self.free,同时删除tabels中的该键
        pages = self.tables.pop(request) #不存在键时直接抛出KeyError

        #更新空闲块
        self.free.update(pages) 

        #删除该表的长度记录
        del self.lengths[request]

    def attention(self, request, q):
        """从块表读取有效 K/V。q 是 [Hq,Q,D]，对应序列末尾 Q 个位置。"""
        # 1. 获取当前请求的物理页表
        curtable = self.tables.get(request, []) #如果是空返回空列表

        # 2. 获取当前请求的有效长度 S
        S = self.lengths.get(request,0) #请求目前已有的Token数量，如果是一个新请求返回0

        # 3. 获取 Hkv 和 D
        _, Hkv, _, D = self.k_pages.shape #这里要用k_pages.shape

        # 4. 根据物理页表取出 K 和 V
        k = self.k_pages[curtable]
        v = self.v_pages[curtable]

        # 5. 对 K 和 V 交换第0、1维度
        k = k.transpose(0, 1)
        v = v.transpose(0, 1)

        # 6. 使用 reshape 合并页数和槽数
        k = k.reshape(Hkv, -1, D)
        v = v.reshape(Hkv, -1, D)

        # 7. 截取前 S 个有效 Token
        k = k[:,:S,:]
        v = v[:,:S,:]

        # 8. 从 q 的形状中获取 Hq 和 Q
        Hq,Q,_ = q.shape

        # 9. 计算每个 KV Head 对应多少个 Q Head
        times = Hq//Hkv

        # 10. 使用 repeat_interleave 对 K 和 V 进行扩展
        k = k.repeat_interleave(times,dim=0)
        v = v.repeat_interleave(times,dim=0)

        # 11. 生成所有 Key 的绝对位置
        key_positions = torch.arange(S, device=q.device)

        # 12. 生成本次 Query 的绝对位置
        query_positions = torch.arange(S - Q, S, device=q.device)

        # 13. 将 query_positions 变成列向量
        query_positions = query_positions.unsqueeze(1)

        # 14. 利用广播机制生成因果掩码
        mask = query_positions >= key_positions

        # 15. 调用 SDPA 计算 Attention
        output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask
        )

        # 16. 返回结果
        return output