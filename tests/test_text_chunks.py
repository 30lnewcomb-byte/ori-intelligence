import unittest

from tensorflow_core.text_chunks import make_response_chunks


class ResponseChunkingTests(unittest.TestCase):
    def test_long_response_is_supervised_completely_across_chunks(self):
        pad_id = 0
        prefix = [1, 11, 12, 13]
        response = list(range(31, 44)) + [2]

        chunks = make_response_chunks(prefix, response, context=8, pad_id=pad_id)

        self.assertEqual(len(chunks), 4)
        self.assertTrue(all(len(x) == 8 and len(y) == 8 for x, y in chunks))
        supervised = [
            token
            for _, y in chunks
            for token in y
            if token != pad_id
        ]
        self.assertEqual(supervised, response)
        self.assertEqual(chunks[0][0][0], 1)
        self.assertEqual(chunks[1][0][0], 1)

    def test_each_later_chunk_keeps_recent_response_history(self):
        prefix = [1, 10, 11, 12]
        response = list(range(30, 46)) + [2]

        chunks = make_response_chunks(prefix, response, context=8, pad_id=0)

        # Second chunk has one BOS token and the three most recent tokens
        # from the preceding response chunk as its conditioning history.
        self.assertEqual(chunks[1][0][:4], [1, 31, 32, 33])
        self.assertEqual(chunks[1][1][:3], [0, 0, 0])
        self.assertEqual(chunks[1][1][3:7], [34, 35, 36, 37])

    def test_short_response_stays_in_one_chunk(self):
        prefix = [1, 10, 11]
        response = [21, 22, 2]

        chunks = make_response_chunks(prefix, response, context=8, pad_id=0)

        self.assertEqual(len(chunks), 1)
        self.assertEqual([token for token in chunks[0][1] if token != 0], response)

    def test_rejects_missing_prefix_or_target(self):
        with self.assertRaises(ValueError):
            make_response_chunks([], [21, 2], context=8, pad_id=0)
        with self.assertRaises(ValueError):
            make_response_chunks([1, 10], [], context=8, pad_id=0)
        with self.assertRaises(ValueError):
            make_response_chunks([1, 10], [21, 2], context=2, pad_id=0)


if __name__ == "__main__":
    unittest.main()
