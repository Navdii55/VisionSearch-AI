import unittest

from backend.services.query_processor import prepare_query


class QueryTest(unittest.TestCase):
    def test_examples_preserve_object_descriptions(self):
        for text, expected in {
            "Find a laptop.": "a laptop.",
            "Locate all bottles.": "bottles.",
            "Find a black backpack.": "a black backpack.",
            "Detect a mobile phone and a keyboard.": "a mobile phone. a keyboard.",
            "Show me all chairs.": "chairs.",
            "Count all water bottles.": "water bottles.",
            "Find a black and white cat and a red mug.": "a black and white cat. a red mug.",
            "  Please find a red  mug, and a blue cup & a keyboard! ": "a red mug. a blue cup. a keyboard.",
        }.items():
            with self.subTest(text=text):
                query = prepare_query(text)
                self.assertEqual(query.original, text)
                self.assertEqual(query.normalized, expected)

    def test_association_requires_unambiguous_phrase(self):
        query = prepare_query("a black backpack and a red bike")
        self.assertEqual(query.matched_phrase("black backpack"), "a black backpack")
        self.assertIsNone(query.matched_phrase("backpack"))
        self.assertIsNone(prepare_query("a laptop, laptop").matched_phrase("laptop"))

    def test_empty_or_invalid_queries(self):
        for text in ("", "  ", "?", "Find", "Find all.", "321", "x" * 513):
            with self.subTest(text=text), self.assertRaises(ValueError):
                prepare_query(text)
