import unittest

from trag_tree import hash as cuckoo_hash


@unittest.skipIf(
    cuckoo_hash.cuckoo_filter_module is None,
    "cuckoo_filter_module has not been compiled",
)
class CuckooFilterExtensionTests(unittest.TestCase):
    def test_internal_addresses_round_trip_beyond_signed_32_bit(self):
        addresses = [17, -30_001_000_001, -140_482_000_001, 2**40]
        self.assertEqual(cuckoo_hash.rebuild_cuckoo_filter({"medical": addresses}), 1)
        self.assertEqual(cuckoo_hash.cuckoo_lookup_pair_ids("medical"), addresses)

    def test_real_lookup_returns_addresses_and_updates_temperature(self):
        inserted = cuckoo_hash.rebuild_cuckoo_filter(
            {"virus": [3, 7], "football": [11]}
        )
        self.assertEqual(inserted, 2)
        self.assertEqual(cuckoo_hash.cuckoo_lookup_pair_ids("virus"), [3, 7])
        self.assertEqual(
            cuckoo_hash.cuckoo_filter_module.get_entity_temperature("virus"),
            1,
        )
        self.assertEqual(cuckoo_hash.cuckoo_lookup_pair_ids("missing"), [])


if __name__ == "__main__":
    unittest.main()
