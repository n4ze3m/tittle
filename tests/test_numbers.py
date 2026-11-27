import random
import unittest

from tittle.numbers import integer_readings, spoken_to_digits


class Numbers(unittest.TestCase):
    def test_examples(self):
        for words, digits in [
            ("twenty twenty six", "2026"),
            ("nineteen eighty four", "1984"),
            ("two thousand and five", "2005"),
            ("twenty oh five", "2005"),
            ("ten", "10"),
            ("one hundred and fifty", "150"),
            ("three hundred thousand", "300,000"),
            ("twelve thousand five hundred", "12,500"),
            ("zero", "0"),
        ]:
            self.assertEqual(spoken_to_digits(words.split()), digits, words)

    def test_not_numbers(self):
        for words in ["ten dollars", "five or six", "hundred", "and", "twenty twenty twenty", "one two"]:
            got = spoken_to_digits(words.split())
            self.assertTrue(got is None or words in integer_readings(got), words)
        self.assertIsNone(spoken_to_digits(["ten", "dollars"]))
        self.assertIsNone(spoken_to_digits(["five", "or", "six"]))

    def test_every_reading_comes_back(self):
        rng = random.Random(0)
        numbers = list(range(0, 3000)) + [rng.randrange(10**k) for k in range(4, 13) for _ in range(300)]
        for n in numbers:
            for s in {str(n), f"{n:,}"}:
                for reading in integer_readings(s):
                    back = spoken_to_digits(reading.split())
                    self.assertIsNotNone(back, reading)
                    self.assertEqual(int(back.replace(",", "")), n, reading)


if __name__ == "__main__":
    unittest.main()
