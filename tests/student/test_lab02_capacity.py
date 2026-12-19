"""02 自选测试：跨页追加、容量保护、回收复用和请求隔离。"""

import pytest

from inference_labs.lab02_paged import PagedKV

pytestmark = pytest.mark.student
torch = pytest.importorskip("torch")


def test_new_request_too_large_leaves_pool_unchanged():
    # 仅有一页，每页 4 个槽。一次写入 5 个 Token 需要两页。
    k_pages = torch.full((1, 1, 4, 1), -1.0)
    v_pages = torch.full_like(k_pages, -2.0)
    pool = PagedKV(k_pages, v_pages)
    before_k, before_v = k_pages.clone(), v_pages.clone()
    k = torch.arange(5, dtype=torch.float32).reshape(1, 5, 1)
    v = k + 10

    assert pool.append("q", k, v) is False
    assert pool.tables == {}
    assert pool.lengths == {}
    assert pool.free == {0}
    assert torch.equal(pool.k_pages, before_k)
    assert torch.equal(pool.v_pages, before_v)


def test_append_seven_across_three_pages():
    # 6 + 7 个 Token，第二次应分 2、4、1 三段写入。两头的数值不同。
    pages = torch.full((4, 2, 4, 1), -1.0)
    pool = PagedKV(pages, pages.clone())
    k = torch.arange(1, 27, dtype=torch.float32).reshape(2, 13, 1)
    v = k + 100
    assert pool.append("q", k[:, :6], v[:, :6]) is True
    first_pages = list(pool.tables["q"])
    assert len(first_pages) == 2 and pool.lengths["q"] == 6

    assert pool.append("q", k[:, 6:], v[:, 6:]) is True
    table = list(pool.tables["q"])
    assert table[:2] == first_pages
    assert sorted(table) == [0, 1, 2, 3] and not pool.free
    assert pool.lengths["q"] == 13
    for storage, original in ((pool.k_pages, k), (pool.v_pages, v)):
        for page, start in zip(table, (0, 4, 8, 12)):
            expected = original[:, start:start + 4]
            assert torch.equal(storage[page, :, :expected.shape[1]], expected)


def test_failed_append_preserves_tail_then_smaller_append_fits():
    # q 只剩两个尾槽，p 持有另一页。追加 3 个应失败，随后追加 2 个应成功。
    pages = torch.full((2, 1, 4, 1), -1.0)
    pool = PagedKV(pages, pages.clone())
    k = torch.arange(5, dtype=torch.float32).reshape(1, 5, 1)
    v = k + 10
    assert pool.append("q", k[:, :2], v[:, :2]) is True
    assert pool.append("p", k[:, 1:], v[:, 1:]) is True
    assert not pool.free
    table = {r: list(ids) for r, ids in pool.tables.items()}
    before_k, before_v = pool.k_pages.clone(), pool.v_pages.clone()

    assert pool.append("q", k[:, 2:], v[:, 2:]) is False
    assert pool.tables == table and pool.lengths == {"q": 2, "p": 4}
    assert not pool.free
    assert torch.equal(pool.k_pages, before_k)
    assert torch.equal(pool.v_pages, before_v)

    assert pool.append("q", k[:, 2:4], v[:, 2:4]) is True
    assert pool.tables == table and pool.lengths == {"q": 4, "p": 4}
    assert not pool.free
    for storage, original in ((pool.k_pages, k), (pool.v_pages, v)):
        assert torch.equal(storage[table["q"][0]], original[:, :4])
        assert torch.equal(storage[table["p"][0]], original[:, 1:])


def test_close_twice_after_page_reuse():
    # q 需要两页，p 需要一页。关闭 q 后，r 必须复用 q 的两页。
    pages = torch.zeros((3, 1, 2, 1))
    pool = PagedKV(pages, pages.clone())
    k = torch.arange(3, dtype=torch.float32).reshape(1, 3, 1)
    assert pool.append("q", k, k + 10) is True
    assert pool.append("p", k[:, :2] + 20, k[:, :2] + 30) is True
    released = set(pool.tables["q"])
    p_page, = pool.tables["p"]

    pool.close("q")
    assert pool.free == released
    assert pool.tables == {"p": [p_page]} and pool.lengths == {"p": 2}
    assert pool.append("r", k + 40, k + 50) is True
    r_pages = list(pool.tables["r"])
    assert set(r_pages) == released

    # 过期请求不能再次释放已被 r 使用的物理页。
    with pytest.raises(KeyError):
        pool.close("q")
    assert not pool.free
    assert pool.tables == {"p": [p_page], "r": r_pages}
    assert pool.lengths == {"p": 2, "r": 3}
    for storage, base in ((pool.k_pages, 20), (pool.v_pages, 30)):
        assert torch.equal(storage[p_page], k[:, :2] + base)
        assert torch.equal(storage[r_pages[0]], k[:, :2] + base + 20)
        assert torch.equal(storage[r_pages[1], :, :1], k[:, 2:] + base + 20)
