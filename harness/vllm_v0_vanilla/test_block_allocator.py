"""CPU regression tests for the JITServe fork's swapped-block ownership."""
from collections import Counter
from types import SimpleNamespace
import unittest

from v0_scheduler import _free_swapped_seq_safely


@unittest.skipUnless(__import__("os").environ.get("OURS_ARTIFACT_FIT"), "needs JITServe artifact")
class SwappedBlockTests(unittest.TestCase):
    def setUp(self):
        from vllm.core.block.block_table import BlockTable
        from vllm.utils import Device
        from vllm.core.block.cpu_gpu_block_allocator import CpuGpuBlockAllocator

        self.device = Device
        self.allocator = CpuGpuBlockAllocator.create("naive", 2, 1, 16)
        self.gpu = self.allocator._allocators[Device.GPU]
        self.cpu = self.allocator._allocators[Device.CPU]
        self.reserved = self.allocator.allocate_mutable_block(None, Device.GPU)
        self.block = self.allocator.allocate_mutable_block(None, Device.GPU)
        self.pool_id = self.block.pool_id
        self.gpu_block_id = self.block.block_id
        self.allocator.swap([self.block], Device.GPU, Device.CPU)
        tracker = SimpleNamespace(update_seq_blocks_last_access=lambda *args: None,
                                  remove_seq=lambda *args: None)
        self.manager = SimpleNamespace(
            block_allocator=self.allocator,
            block_tables={7: BlockTable(16, self.allocator, [self.block])},
            _last_access_blocks_tracker=tracker,
            _computed_blocks_tracker=tracker,
        )

    def test_swap_free_restores_both_object_pools(self):
        self.assertIs(self.allocator._block_ids_to_allocator[self.block.block_id], self.cpu)
        self.assertIs(self.block._allocator, self.gpu)
        self.assertEqual(self.pool_id, 1)
        cpu_pool = Counter(self.cpu._block_pool._free_ids)
        self.assertTrue(_free_swapped_seq_safely(self.manager, SimpleNamespace(seq_id=7)))
        self.assertEqual(self.allocator.get_num_free_blocks(self.device.CPU), 1)
        self.assertEqual(list(self.cpu._free_block_indices), [2])
        self.assertIn(self.pool_id, self.gpu._block_pool._free_ids)
        gpu_pool = Counter(self.gpu._block_pool._free_ids)
        self.assertEqual(Counter(self.cpu._block_pool._free_ids), cpu_pool)
        self.assertNotIn(7, self.manager.block_tables)
        reused = self.allocator.allocate_mutable_block(None, self.device.GPU)
        self.assertEqual(reused.block_id, self.gpu_block_id)
        self.assertIs(reused._allocator, self.gpu)
        self.assertEqual(reused.pool_id, self.pool_id)
        self.allocator.swap([reused], self.device.GPU, self.device.CPU)
        from vllm.core.block.block_table import BlockTable
        self.manager.block_tables[8] = BlockTable(16, self.allocator, [reused])
        self.assertTrue(_free_swapped_seq_safely(self.manager, SimpleNamespace(seq_id=8)))
        self.assertEqual(self.allocator.get_num_free_blocks(self.device.GPU), 1)
        self.assertEqual(self.allocator.get_num_free_blocks(self.device.CPU), 1)
        self.assertEqual(Counter(self.cpu._block_pool._free_ids), cpu_pool)
        self.assertEqual(Counter(self.gpu._block_pool._free_ids), gpu_pool)

    def test_null_block_is_not_returned_to_an_allocator(self):
        from vllm.core.block.block_table import BlockTable
        from vllm.core.block.cpu_gpu_block_allocator import CpuGpuBlockAllocator
        from vllm.utils import Device

        allocator = CpuGpuBlockAllocator.create("naive", 2, 1, 16)
        null = allocator.allocate_or_get_null_block()
        block = allocator.allocate_mutable_block(None, Device.GPU)
        allocator.swap([block], Device.GPU, Device.CPU)
        tracker = SimpleNamespace(update_seq_blocks_last_access=lambda *args: None,
                                  remove_seq=lambda *args: None)
        manager = SimpleNamespace(
            block_allocator=allocator,
            block_tables={1: BlockTable(16, allocator, [null, block])},
            _last_access_blocks_tracker=tracker,
            _computed_blocks_tracker=tracker,
        )
        self.assertTrue(_free_swapped_seq_safely(manager, SimpleNamespace(seq_id=1)))
        self.assertNotIn(1, manager.block_tables)
        self.assertEqual(allocator.get_num_free_blocks(Device.CPU), 1)


if __name__ == "__main__":
    unittest.main()
