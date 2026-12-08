import random
import unittest

from smsrtas.module2_exact import (
    FatNodeArray,
    FenwickTree,
    HLDCategoryTree,
    LazySegmentTree,
    LinkCutTree,
    OfflineRangeDistinct,
    PersistentSegmentTree,
    SuffixArrayIndex,
    SuffixAutomaton,
    SuffixAutomatonIndex,
    dc3_guided_trace,
    naive_substring_search,
)


class TestModule2Exact(unittest.TestCase):
    def test_fenwick_and_lazy_segment_oracle(self):
        rng = random.Random(42)
        arr = [rng.randint(0, 50) for _ in range(40)]
        fw = FenwickTree(arr)
        seg = LazySegmentTree(arr)
        oracle_fw = arr[:]
        oracle_seg = arr[:]

        for _ in range(100):
            idx = rng.randrange(len(arr))
            delta = rng.randint(-10, 10)
            fw.update(idx, delta)
            oracle_fw[idx] += delta

            l = rng.randrange(len(arr))
            r = rng.randrange(l, len(arr))
            seg.range_add(l, r, delta)
            for k in range(l, r + 1):
                oracle_seg[k] += delta

            ql = rng.randrange(len(arr))
            qr = rng.randrange(ql, len(arr))
            self.assertEqual(fw.range_sum(ql, qr), sum(oracle_fw[ql:qr + 1]))
            self.assertEqual(seg.range_sum(ql, qr), sum(oracle_seg[ql:qr + 1]))

    def test_persistence_path_copy_and_fat_node(self):
        base = [10, 20, 30, 40]
        pst = PersistentSegmentTree(base)
        fat = FatNodeArray(base)
        v1 = pst.update(0, 1, 5)
        v2 = pst.update(v1, 2, -10)
        fat.update(1, 5)
        fat.update(2, -10)

        self.assertEqual(pst.range_sum(0, 0, 3), 100)
        self.assertEqual(pst.range_sum(v1, 0, 3), 105)
        self.assertEqual(pst.range_sum(v2, 0, 3), 95)
        self.assertEqual(fat.range_sum(0, 0, 3), 100)
        self.assertEqual(fat.range_sum(1, 0, 3), 105)
        self.assertEqual(fat.range_sum(2, 0, 3), 95)

    def test_suffix_array_dc3_and_automaton_parity(self):
        docs = {
            1: "Lightweight laptop for programming",
            2: "Compact 5G smartphone",
            3: "Ergonomic mesh chair",
        }
        sa_idx = SuffixArrayIndex(docs)
        sam_idx = SuffixAutomatonIndex(docs)

        for pattern in ["laptop", "ming", "5g", "absent", "programmingcompact"]:
            expected = naive_substring_search(docs, pattern)
            self.assertEqual(sa_idx.search(pattern), expected)
            self.assertEqual(sam_idx.search(pattern), expected)

        trace = dc3_guided_trace("banana")
        self.assertEqual(trace["merged_suffix_array"], [5, 3, 1, 0, 4, 2])
        sam = SuffixAutomaton("abcbc")
        self.assertGreater(sam.clone_count, 0)
        self.assertEqual(sam.distinct_substrings(), 12)

    def test_hld_and_link_cut_dynamic_forest(self):
        parent = {
            "Root": None,
            "Electronics": "Root",
            "Laptops": "Electronics",
            "Phones": "Electronics",
            "Home": "Root",
            "Furniture": "Home",
        }
        values = {
            "Root": 1,
            "Electronics": 2,
            "Laptops": 10,
            "Phones": 20,
            "Home": 3,
            "Furniture": 30,
        }
        hld = HLDCategoryTree(parent, values)
        self.assertEqual(hld.path_sum("Laptops", "Phones"), 10 + 2 + 20)
        self.assertEqual(hld.path_sum("Laptops", "Furniture"), 10 + 2 + 1 + 3 + 30)
        hld.update("Electronics", 5)
        self.assertEqual(hld.path_sum("Laptops", "Phones"), 10 + 7 + 20)

        lct = LinkCutTree(values)
        lct.link("Electronics", "Root")
        lct.link("Laptops", "Electronics")
        lct.link("Phones", "Electronics")
        lct.link("Home", "Root")
        lct.link("Furniture", "Home")
        self.assertEqual(lct.path_sum("Laptops", "Furniture"), 10 + 2 + 1 + 3 + 30)
        with self.assertRaises(ValueError):
            lct.link("Laptops", "Root")

        lct.cut("Laptops", "Electronics")
        self.assertFalse(lct.connected("Laptops", "Root"))
        lct.link("Laptops", "Home")
        self.assertEqual(lct.path_sum("Laptops", "Furniture"), 10 + 3 + 30)

    def test_mo_and_sqrt_and_sorted_block(self):
        values = [5, 2, 5, 1, 9, 2, 3, 5, 1]
        queries = [(0, 4), (2, 7), (1, 1), (0, 8)]
        offline = OfflineRangeDistinct(values)
        mo_ans = offline.mo_counts(queries)
        sqrt_ans = [offline.square_root_counts(l, r) for l, r in queries]
        self.assertEqual(mo_ans, sqrt_ans)
        self.assertEqual(mo_ans, [4, 5, 1, 5])
        self.assertEqual(offline.sorted_block_count_leq(0, 8, 3), 5)


if __name__ == "__main__":
    unittest.main()
