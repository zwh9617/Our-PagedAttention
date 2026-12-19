"""02 自选测试。直接用手算结果核对 Attention。"""

import math

import pytest

from inference_labs.lab02_paged import PagedKV

pytestmark = pytest.mark.student
torch = pytest.importorskip("torch")


@pytest.mark.parametrize("hkv,hq", [(1, 1), (2, 4)])
def test_last_two_queries_with_nan_tail(hkv, hq):
    # 按题页给出的顺序摆放 5 个 Token，页 3 的槽 1 保留 NaN。
    pages = torch.full((5, hkv, 2, 1), torch.nan)
    pool = PagedKV(pages, pages.clone())
    pool.tables["q"] = [4, 1, 3]
    pool.lengths["q"] = 5
    pool.free = {0, 2}
    slots = [(4, 0), (4, 1), (1, 0), (1, 1), (3, 0)]
    for i, (page, offset) in enumerate(slots):
        pool.k_pages[page, :, offset, 0] = i
        pool.v_pages[page, 0, offset, 0] = i + 1
        if hkv == 2:
            pool.v_pages[page, 1, offset, 0] = i + 11

    # q 全为 0，可见位置等权。第一个 Query 取前 4 项平均，第二个取 5 项。
    actual = pool.attention("q", torch.zeros(hq, 2, 1))
    expected = [[2.5, 3.0]]
    if hkv == 2:
        expected = [[2.5, 3.0], [2.5, 3.0], [12.5, 13.0], [12.5, 13.0]]
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, torch.tensor(expected).unsqueeze(-1))


def test_single_query_uses_the_matching_key_head():
    # D=1，两个 KV 头的 V 相同，只有 K 的顺序相反。
    # softmax([0, ln(2)]) = [1/3, 2/3]，与 [0, 3] 加权得 2，反向得 1。
    pages = torch.empty(1, 2, 2, 1)
    pool = PagedKV(pages, pages.clone())
    k = torch.tensor([[0.0, math.log(2)], [math.log(2), 0.0]]).unsqueeze(-1)
    v = torch.tensor([[0.0, 3.0], [0.0, 3.0]]).unsqueeze(-1)
    assert pool.append("q", k, v) is True
    actual = pool.attention("q", torch.ones(4, 1, 1))
    expected = torch.tensor([2.0, 2.0, 1.0, 1.0]).reshape(4, 1, 1)
    torch.testing.assert_close(actual, expected)
