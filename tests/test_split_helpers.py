import unittest

from paired_av.data.splits import parse_split_line, stratified_split


class SplitHelperTest(unittest.TestCase):
    def test_parser_and_atomic_rows(self):
        line = "class_1/patient_0001 0"
        self.assertEqual(parse_split_line(line), ("class_1/patient_0001", 0))
        lines = [
            f"class_{label + 1}/patient_{label}_{index} {label}"
            for label in range(3)
            for index in range(5)
        ]
        labels = [parse_split_line(item)[1] for item in lines]
        train, val = stratified_split(lines, labels, val_ratio=0.2, seed=42)
        self.assertTrue(set(train).isdisjoint(val))
        self.assertEqual(set(train) | set(val), set(lines))


if __name__ == "__main__":
    unittest.main()

